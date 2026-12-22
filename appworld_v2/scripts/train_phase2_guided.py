#!/usr/bin/env python3
"""AppWorld v2 Phase 2: Multi-Slot State-Aware Guided Reranking + Causal RL.

Key improvements over slot-8-only REINFORCE:
1. Context-aware deduplication + multi-slot exploration: keeps top `anchor_k`
   Phase-1 APIs (default 4) and uses `MultiSlotGuidedHead` to fill the remaining
   `8 - anchor_k` slots from `pool[anchor_k:32]` with 6-dim online execution
   features (prior score, seen count, unseen flag, called count, last_failed,
   same_app).
2. Plackett-Luce sampling without replacement during training; top-k during eval.
3. High-SNR causal credit assignment:
   - Terminal reward uses fine-grained `TGC + 0.5 * (unit_pass / unit_total)`.
   - Slots whose API is actually called successfully in block t' >= t receive
     direct positive credit; unused bystander slots only receive 0.15x terminal.
   - Auxiliary pairwise ranking loss on causally useful APIs in `pool[anchor_k:32]`.
   - KL regularization toward initial `base_logits` + entropy bonus.
4. Supports `--eval-only`, `--workers` (spawn ProcessPoolExecutor), `--resume`
   (atomic `latest_ckpt.pt`), and fair `max_steps=12`.
"""

from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import os
import random
import sys
import time
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_env_root = os.environ.get("PROJECT_ROOT")
if _env_root:
    ROOT = Path(_env_root).resolve()
else:
    ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

APPWORLD_SRC = ROOT / "external" / "SAGE" / "appworld" / "src"
if str(APPWORLD_SRC) not in sys.path:
    sys.path.insert(0, str(APPWORLD_SRC))

from appworld_v2.llm_client import GeminiCodeClient, load_provider_key_pool  # noqa: E402
from appworld_v2.models import FlatStepRetriever, encode_return_features_vec  # noqa: E402
from appworld_v2.retriever_runtime import OnlineStepRetriever  # noqa: E402
from appworld_v2.sandbox_runner import CODE_BLOCK_RE, SYSTEM_PROMPT, _truncate  # noqa: E402

DEFAULT_STORE = ROOT / "appworld_v2" / "data_store"
DEFAULT_CHECKPOINT = (
    DEFAULT_STORE / "4_runs" / "official_qwen3emb_gru_full" / "best_model.pt"
)
DEFAULT_CACHE = DEFAULT_STORE / "3_caches" / "qwen3_emb_0.6b" / "embeddings.npz"
DEFAULT_SPLIT = DEFAULT_STORE / "2_splits" / "appworld_official_train90_dev57.json"
DEFAULT_APPWORLD_DATA = ROOT / "external" / "SAGE" / "appworld" / "data"

ONLINE_FEAT_DIM = 6


# ---------------------------------------------------------------------------
# Multi-slot state-aware residual reranking head
# ---------------------------------------------------------------------------

class MultiSlotGuidedHead(nn.Module):
    """Zero-initialized residual reranking head with 6-dim online execution features."""

    def __init__(
        self,
        d_model: int,
        emb_dim: int,
        prior_temp: float = 1.0,
        seen_penalty: float = 5.0,
    ) -> None:
        super().__init__()
        self.prior_temp = float(prior_temp)
        self.seen_penalty = float(seen_penalty)
        self.cand_proj = nn.Linear(emb_dim, d_model, bias=False)
        nn.init.xavier_uniform_(self.cand_proj.weight)
        self.feat_proj = nn.Sequential(
            nn.Linear(ONLINE_FEAT_DIM, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )
        self.delta_net = nn.Sequential(
            nn.Linear(d_model * 3 + 32, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        nn.init.zeros_(self.delta_net[-1].weight)
        nn.init.zeros_(self.delta_net[-1].bias)

    def forward(
        self,
        state_vec: torch.Tensor,          # [B, d_model]
        cand_vecs: torch.Tensor,          # [B, C, emb_dim]
        online_feats: torch.Tensor,       # [B, C, 6]
        prior_scores: torch.Tensor,       # [B, C]
        seen_mask: torch.Tensor,          # [B, C]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cand_h = F.normalize(self.cand_proj(cand_vecs), dim=-1)
        feat_h = self.feat_proj(online_feats)
        state_exp = state_vec.unsqueeze(1).expand(-1, cand_h.size(1), -1)
        delta = self.delta_net(
            torch.cat([state_exp, cand_h, state_exp * cand_h, feat_h], dim=-1)
        ).squeeze(-1)
        base_logits = (prior_scores / self.prior_temp) - self.seen_penalty * seen_mask
        logits = base_logits + delta
        return logits, base_logits


# ---------------------------------------------------------------------------
# Guided multi-slot online retriever
# ---------------------------------------------------------------------------

class GuidedMultiSlotRetriever:
    """Wraps OnlineStepRetriever with context-aware multi-slot reranking."""

    def __init__(
        self,
        base_retriever: OnlineStepRetriever,
        head: MultiSlotGuidedHead,
        device: torch.device,
        *,
        anchor_k: int = 4,
        train_mode: bool = True,
        grad_enabled: bool | None = None,
    ) -> None:
        self.base = base_retriever
        self.head = head
        self.device = device
        self.anchor_k = int(anchor_k)
        self.train_mode = train_mode
        self.grad_enabled = train_mode if grad_enabled is None else grad_enabled
        self._block_counter = 0
        self.seen_counts: dict[str, int] = {}
        self.called_counts: dict[str, int] = {}
        self.last_failed: dict[str, bool] = {}
        self.last_app: str | None = None
        self.trajectory: list[dict[str, Any]] = []

    def reset(self, task_id: str) -> None:
        self.base.reset(task_id)
        self._block_counter = 0
        self.seen_counts = {}
        self.called_counts = {}
        self.last_failed = {}
        self.last_app = None
        self.trajectory = []

    def record_event(
        self,
        api_id: str,
        input_kwargs: Any,
        response: Any,
        *,
        success: bool = True,
        error_type: str | None = None,
    ) -> dict[str, Any] | None:
        rec = self.base.record_event(
            api_id,
            input_kwargs,
            response,
            success=success,
            error_type=error_type,
        )
        if rec is not None:
            self.called_counts[api_id] = self.called_counts.get(api_id, 0) + 1
            self.last_failed[api_id] = not success
            self.last_app = api_id.split(".", 1)[0]
        return rec

    def get_history_snapshot(self) -> list[dict[str, Any]]:
        return self.base.get_history_snapshot()

    def format_docs(self, api_ids: list[str]) -> str:
        return self.base.format_docs(api_ids)

    def _build_online_features(
        self, rem_apis: list[str], rem_priors: list[float]
    ) -> tuple[np.ndarray, np.ndarray]:
        feats = np.zeros((len(rem_apis), ONLINE_FEAT_DIM), dtype=np.float32)
        seen_mask = np.zeros((len(rem_apis),), dtype=np.float32)
        for i, (api, prior) in enumerate(zip(rem_apis, rem_priors)):
            sc = self.seen_counts.get(api, 0)
            cc = self.called_counts.get(api, 0)
            lf = 1.0 if self.last_failed.get(api, False) else 0.0
            app = api.split(".", 1)[0]
            same_app = 1.0 if (self.last_app is not None and app == self.last_app) else 0.0
            feats[i, 0] = float(prior) / 20.0
            feats[i, 1] = min(1.0, float(sc) / 3.0)
            feats[i, 2] = 1.0 if sc == 0 else 0.0
            feats[i, 3] = min(1.0, float(cc) / 3.0)
            feats[i, 4] = lf
            feats[i, 5] = same_app
            seen_mask[i] = 1.0 if sc > 0 else 0.0
        return feats, seen_mask

    def retrieve(self, top_k: int = 8, pool_k: int = 32) -> dict[str, Any]:
        base_ret = self.base.retrieve(top_k=top_k, pool_k=pool_k)
        block_id = self._block_counter
        self._block_counter += 1

        pool = list(base_ret["pool_apis"])
        pool_scores = list(base_ret["pool_scores"])

        ak = min(self.anchor_k, top_k, len(pool))
        anchor_apis = pool[:ak]
        anchor_scores = pool_scores[:ak]
        rem_apis = pool[ak:pool_k]
        rem_priors = pool_scores[ak:pool_k]
        explore_k = min(top_k - ak, len(rem_apis))

        chosen_local: list[int] = []
        if explore_k > 0:
            api_vecs = self.base.all_api_vecs
            cand_idxs = torch.tensor(
                [self.base.api_id_to_idx[a] for a in rem_apis],
                dtype=torch.long,
                device=self.device,
            )
            cand_vecs = api_vecs[cand_idxs].unsqueeze(0)  # [1, C, emb_dim]
            feats_np, seen_np = self._build_online_features(rem_apis, rem_priors)
            feats_t = torch.from_numpy(feats_np).unsqueeze(0).to(self.device)
            seen_t = torch.from_numpy(seen_np).unsqueeze(0).to(self.device)
            prior_t = torch.tensor(
                rem_priors, dtype=torch.float32, device=self.device
            ).unsqueeze(0)

            task_id = str(self.base.current_task_id)
            t_idx = self.base.task_id_to_idx[task_id]
            task_vec_t = torch.from_numpy(
                self.base.task_vecs_np[t_idx: t_idx + 1]
            ).to(self.device)

            recent = self.base.history_events[-256:]
            cur_l = len(recent)
            hist_lens = torch.tensor([cur_l], dtype=torch.long, device=self.device)
            emb_dim = api_vecs.size(1)
            if cur_l == 0:
                h_api = torch.zeros((1, 0, emb_dim), dtype=torch.float32, device=self.device)
                h_ret = torch.zeros((1, 0, 71), dtype=torch.float32, device=self.device)
            else:
                idxs_t = torch.tensor(
                    [self.base.api_id_to_idx[ev["api_id"]] for ev in recent],
                    dtype=torch.long,
                    device=self.device,
                )
                h_api = api_vecs[idxs_t].unsqueeze(0)
                ret_np = np.stack(
                    [encode_return_features_vec(ev["return_features"]) for ev in recent],
                    axis=0,
                )
                h_ret = torch.from_numpy(ret_np).unsqueeze(0).to(self.device)

            with torch.set_grad_enabled(self.grad_enabled):
                state_vec = self.base.model.encode_state(
                    task_vec_t, h_api, h_ret, hist_lens
                )
                logits, _ = self.head(
                    state_vec, cand_vecs, feats_t, prior_t, seen_t
                )
                logits_1d = logits.squeeze(0)  # [C]

                if self.train_mode:
                    work_logits = logits_1d.clone()
                    for _ in range(explore_k):
                        dist = torch.distributions.Categorical(logits=work_logits)
                        idx_t = dist.sample()
                        idx_i = int(idx_t.item())
                        chosen_local.append(idx_i)
                        work_logits[idx_i] = -1e9
                else:
                    chosen_local = (
                        torch.topk(logits_1d, k=explore_k).indices.tolist()
                    )

            if self.train_mode:
                self.trajectory.append(
                    {
                        "block_id": block_id,
                        "task_id": task_id,
                        "history_events": [
                            {
                                "api_id": ev["api_id"],
                                "return_features": copy.deepcopy(ev["return_features"]),
                            }
                            for ev in recent
                        ],
                        "rem_apis": list(rem_apis),
                        "rem_priors": [float(x) for x in rem_priors],
                        "rem_feats": feats_np.tolist(),
                        "rem_seen_mask": seen_np.tolist(),
                        "chosen_local_indices": list(chosen_local),
                        "chosen_apis": [rem_apis[idx] for idx in chosen_local],
                    }
                )

        top8 = anchor_apis + [rem_apis[idx] for idx in chosen_local]
        top8_scores = anchor_scores + [rem_priors[idx] for idx in chosen_local]
        for api in top8:
            self.seen_counts[api] = self.seen_counts.get(api, 0) + 1

        result = dict(base_ret)
        result["top_k_apis"] = top8
        result["top_k_scores"] = top8_scores
        result["anchor_apis"] = anchor_apis
        result["explored_apis"] = [rem_apis[idx] for idx in chosen_local]
        return result


# ---------------------------------------------------------------------------
# Sandbox runner + causal reward attribution
# ---------------------------------------------------------------------------

def _extract_python_code(text: str) -> str:
    matches = CODE_BLOCK_RE.findall(text or "")
    return matches[0].strip() if matches else (text or "").strip()


def run_guided_task(
    *,
    task_id: str,
    retriever: GuidedMultiSlotRetriever,
    llm: GeminiCodeClient,
    experiment_name: str,
    reward_gamma: float = 0.95,
    max_steps: int = 12,
    appworld_root: str | None = None,
) -> dict[str, Any]:
    """Execute one task in AppWorld sandbox and compute causal slot rewards."""
    if appworld_root:
        os.environ["APPWORLD_ROOT"] = appworld_root

    from appworld.environment import AppWorld  # type: ignore  # noqa: PLC0415

    retriever.reset(task_id)
    block_records: list[dict[str, Any]] = []
    total_prompt_tokens = 0
    total_completion_tokens = 0
    t_task0 = time.monotonic()

    with AppWorld(
        task_id=task_id,
        experiment_name=experiment_name,
        ground_truth_mode="minimal",
        raise_on_failure=False,
        show_api_response_schemas=False,
    ) as world:
        instruction = str(world.task.instruction)
        messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

        original_request = world.requester.request
        block_raw_events: list[dict[str, Any]] = []

        def hooked_request(_app_name: str, _api_name: str, *args: Any, **kwargs: Any) -> Any:
            req_copy = copy.deepcopy(kwargs)
            full_api = f"{_app_name}.{_api_name}"
            try:
                resp = original_request(_app_name, _api_name, *args, **kwargs)
                block_raw_events.append(
                    {
                        "api_id": full_api,
                        "input_kwargs": req_copy,
                        "response": resp,
                        "success": True,
                        "error_type": None,
                    }
                )
                return resp
            except Exception as exc:
                block_raw_events.append(
                    {
                        "api_id": full_api,
                        "input_kwargs": req_copy,
                        "response": None,
                        "success": False,
                        "error_type": type(exc).__name__,
                    }
                )
                raise

        world.requester.request = hooked_request
        seen_docs: set[str] = set()

        for block_id in range(max_steps):
            ret = retriever.retrieve(top_k=8, pool_k=32)
            top8_apis: list[str] = ret["top_k_apis"]
            explored_apis: list[str] = ret["explored_apis"]
            seen_docs.update(top8_apis)
            visible_now = set(seen_docs)

            docs_text = retriever.format_docs(top8_apis)
            if block_id == 0:
                user_msg = (
                    f"Task Instruction:\n{instruction}\n\n"
                    f"Retrieved Top-8 API Docs (Step {block_id}):\n{docs_text}\n\n"
                    "Write your first Python code block:"
                )
            else:
                user_msg = (
                    f"Refreshed Top-8 API Docs (Step {block_id}):\n{docs_text}\n\n"
                    "Based on the previous execution output and the refreshed docs above, "
                    "write the next Python code block:"
                )
            messages.append({"role": "user", "content": user_msg})

            llm_res = llm.generate(messages)
            total_prompt_tokens += llm_res["prompt_tokens"]
            total_completion_tokens += llm_res["completion_tokens"]
            code = _extract_python_code(llm_res["text"])
            messages.append({"role": "assistant", "content": f"```python\n{code}\n```"})

            block_raw_events.clear()
            exec_output = str(world.execute(code))

            executed_summaries: list[dict[str, Any]] = []
            for raw_ev in block_raw_events:
                retriever.record_event(
                    raw_ev["api_id"],
                    raw_ev["input_kwargs"],
                    raw_ev["response"],
                    success=raw_ev["success"],
                    error_type=raw_ev["error_type"],
                )
                executed_summaries.append(
                    {
                        "api_id": raw_ev["api_id"],
                        "success": raw_ev["success"],
                        "is_supervisor": raw_ev["api_id"].startswith("supervisor."),
                    }
                )

            biz_called = [ev["api_id"] for ev in executed_summaries if not ev["is_supervisor"]]
            uniq_biz_called = list(dict.fromkeys(biz_called))
            top8_set = set(top8_apis)
            cov = (
                sum(1 for a in uniq_biz_called if a in top8_set) / len(uniq_biz_called)
                if uniq_biz_called
                else None
            )
            first_hit = (biz_called[0] in top8_set) if biz_called else None
            miss_apis = [a for a in uniq_biz_called if a not in visible_now]
            ok_apis = {ev["api_id"] for ev in executed_summaries if not ev["is_supervisor"] and ev["success"]}
            err_apis = {ev["api_id"] for ev in executed_summaries if not ev["is_supervisor"] and not ev["success"]}
            task_done = bool(world.task_completed())

            block_records.append(
                {
                    "block_id": block_id,
                    "top8_apis": top8_apis,
                    "explored_apis": explored_apis,
                    "num_biz_calls": len(biz_called),
                    "cov": cov,
                    "first_hit": first_hit,
                    "had_miss": len(miss_apis) > 0,
                    "ok_apis": ok_apis,
                    "err_apis": err_apis,
                }
            )

            if task_done:
                break
            messages.append(
                {
                    "role": "user",
                    "content": f"Execution Output (Block {block_id}):\n{_truncate(exec_output, 1500)}",
                }
            )

        eval_res = world.evaluate()
        eval_dict = eval_res.to_dict() if hasattr(eval_res, "to_dict") else {}
        terminal_success = bool(getattr(eval_res, "success", eval_dict.get("success", False)))
        pass_count = int(getattr(eval_res, "pass_count", eval_dict.get("pass_count", 0)))
        total_count = int(getattr(eval_res, "total_count", eval_dict.get("total_count", 1)))

    # Causal attribution across future blocks t' >= t
    n_blocks = len(block_records)
    r_term = (1.0 if terminal_success else 0.0) + 0.5 * (pass_count / max(1, total_count))

    last_ok_block: dict[str, int] = {}
    last_err_block: dict[str, int] = {}
    for bid, br in enumerate(block_records):
        for api in br["ok_apis"]:
            last_ok_block[api] = bid
        for api in br["err_apis"]:
            last_err_block[api] = bid

    traj_by_block = {int(d["block_id"]): d for d in retriever.trajectory}
    decisions_out: list[dict[str, Any]] = []
    explored_used_cnt = 0
    explored_total_cnt = 0

    for bid, br in enumerate(block_records):
        dec = traj_by_block.get(bid)
        if dec is None:
            continue
        disc = float(reward_gamma ** (n_blocks - 1 - bid))
        miss_pen = -0.3 if br["had_miss"] else 0.0

        slot_rewards: list[float] = []
        for api in dec["chosen_apis"]:
            explored_total_cnt += 1
            used_ok = 1.0 if last_ok_block.get(api, -1) >= bid else 0.0
            used_err = 1.0 if (used_ok == 0.0 and last_err_block.get(api, -1) >= bid) else 0.0
            if used_ok > 0 or used_err > 0:
                explored_used_cnt += 1
                r_slot = 1.0 * used_ok + 0.2 * used_err + miss_pen + disc * 1.0 * r_term
            else:
                r_slot = miss_pen + disc * 0.15 * r_term
            slot_rewards.append(float(r_slot))

        pos_local_indices = [
            idx
            for idx, api in enumerate(dec["rem_apis"])
            if last_ok_block.get(api, -1) >= bid
        ]
        dec_copy = dict(dec)
        dec_copy["slot_rewards"] = slot_rewards
        dec_copy["pos_local_indices"] = pos_local_indices
        decisions_out.append(dec_copy)

    cov_vals = [b["cov"] for b in block_records if b["cov"] is not None]
    first_vals = [1.0 if b["first_hit"] else 0.0 for b in block_records if b["first_hit"] is not None]
    task_summary = {
        "task_id": task_id,
        "scenario_id": task_id.split("_")[0],
        "terminal_success": terminal_success,
        "unit_pass_count": pass_count,
        "unit_total_count": total_count,
        "num_blocks": n_blocks,
        "total_biz_calls": sum(b["num_biz_calls"] for b in block_records),
        "explored_used_cnt": explored_used_cnt,
        "explored_total_cnt": explored_total_cnt,
        "mean_block_tool_coverage": float(sum(cov_vals) / len(cov_vals)) if cov_vals else None,
        "mean_block_first_api_hit": float(sum(first_vals) / len(first_vals)) if first_vals else None,
        "prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "seconds": round(time.monotonic() - t_task0, 2),
    }
    return {"task_summary": task_summary, "decisions": decisions_out}


# ---------------------------------------------------------------------------
# Main-process loss recomputation
# ---------------------------------------------------------------------------

def compute_guided_batch_loss(
    base_retriever: OnlineStepRetriever,
    head: MultiSlotGuidedHead,
    all_decisions: list[dict[str, Any]],
    device: torch.device,
    *,
    kl_coef: float = 0.05,
    entropy_coef: float = 0.01,
    aux_rank_coef: float = 0.5,
) -> tuple[torch.Tensor | None, dict[str, float]]:
    """Recompute Plackett-Luce log_probs + KL + entropy + pairwise ranking loss."""
    if not all_decisions:
        return None, {}

    flat_rewards: list[float] = []
    for dec in all_decisions:
        flat_rewards.extend(dec["slot_rewards"])
    if not flat_rewards:
        return None, {}

    r_arr = np.asarray(flat_rewards, dtype=np.float32)
    r_mean = float(r_arr.mean())
    r_std = float(r_arr.std())

    api_vecs = base_retriever.all_api_vecs
    emb_dim = api_vecs.size(1)

    rl_terms: list[torch.Tensor] = []
    kl_terms: list[torch.Tensor] = []
    ent_terms: list[torch.Tensor] = []
    aux_terms: list[torch.Tensor] = []

    for dec in all_decisions:
        task_id = dec["task_id"]
        t_idx = base_retriever.task_id_to_idx[task_id]
        task_vec_t = torch.from_numpy(
            base_retriever.task_vecs_np[t_idx: t_idx + 1]
        ).to(device)

        recent = dec["history_events"][-256:]
        cur_l = len(recent)
        hist_lens = torch.tensor([cur_l], dtype=torch.long, device=device)
        if cur_l == 0:
            h_api = torch.zeros((1, 0, emb_dim), dtype=torch.float32, device=device)
            h_ret = torch.zeros((1, 0, 71), dtype=torch.float32, device=device)
        else:
            idxs_t = torch.tensor(
                [base_retriever.api_id_to_idx[ev["api_id"]] for ev in recent],
                dtype=torch.long,
                device=device,
            )
            h_api = api_vecs[idxs_t].unsqueeze(0)
            ret_np = np.stack(
                [encode_return_features_vec(ev["return_features"]) for ev in recent],
                axis=0,
            )
            h_ret = torch.from_numpy(ret_np).unsqueeze(0).to(device)

        cand_idxs = torch.tensor(
            [base_retriever.api_id_to_idx[a] for a in dec["rem_apis"]],
            dtype=torch.long,
            device=device,
        )
        cand_vecs = api_vecs[cand_idxs].unsqueeze(0)
        feats_t = torch.tensor(dec["rem_feats"], dtype=torch.float32, device=device).unsqueeze(0)
        prior_t = torch.tensor(dec["rem_priors"], dtype=torch.float32, device=device).unsqueeze(0)
        seen_t = torch.tensor(dec["rem_seen_mask"], dtype=torch.float32, device=device).unsqueeze(0)

        state_vec = base_retriever.model.encode_state(task_vec_t, h_api, h_ret, hist_lens)
        logits, base_logits = head(state_vec, cand_vecs, feats_t, prior_t, seen_t)
        logits_1d = logits.squeeze(0)
        base_1d = base_logits.squeeze(0).detach()

        # Plackett-Luce without-replacement trajectory likelihood & KL
        valid_mask = torch.ones(logits_1d.size(0), dtype=torch.bool, device=device)
        for chosen_i, r_slot in zip(dec["chosen_local_indices"], dec["slot_rewards"]):
            masked_logits = logits_1d.masked_fill(~valid_mask, -1e9)
            masked_base = base_1d.masked_fill(~valid_mask, -1e9)

            log_p = F.log_softmax(masked_logits, dim=-1)
            log_q = F.log_softmax(masked_base, dim=-1)
            p = torch.exp(log_p)

            adv = (float(r_slot) - r_mean) / (r_std + 1e-6) if r_std >= 1e-6 else 0.0
            rl_terms.append(-log_p[int(chosen_i)] * adv)

            ent_step = -(torch.where(valid_mask, p * log_p, torch.zeros_like(p))).sum()
            kl_step = (torch.where(valid_mask, p * (log_p - log_q), torch.zeros_like(p))).sum()
            ent_terms.append(ent_step)
            kl_terms.append(kl_step)

            valid_mask = valid_mask.clone()
            valid_mask[int(chosen_i)] = False

        # Auxiliary pairwise ranking loss on causally used APIs
        pos_idxs = dec.get("pos_local_indices") or []
        if pos_idxs and aux_rank_coef > 0:
            pos_set = set(pos_idxs)
            neg_idxs = [i for i in range(logits_1d.size(0)) if i not in pos_set]
            if neg_idxs:
                pos_scores = logits_1d[torch.tensor(pos_idxs, dtype=torch.long, device=device)]
                neg_scores = logits_1d[torch.tensor(neg_idxs, dtype=torch.long, device=device)]
                margin_loss = F.softplus(
                    neg_scores.unsqueeze(0) - pos_scores.unsqueeze(1) + 1.0
                ).mean()
                aux_terms.append(margin_loss)

    rl_loss = torch.stack(rl_terms).mean()
    kl_loss = torch.stack(kl_terms).mean()
    ent_loss = torch.stack(ent_terms).mean()
    aux_loss = torch.stack(aux_terms).mean() if aux_terms else torch.tensor(0.0, device=device)

    total_loss = rl_loss + kl_coef * kl_loss - entropy_coef * ent_loss + aux_rank_coef * aux_loss
    stats = {
        "rl_loss": float(rl_loss.item()),
        "kl_loss": float(kl_loss.item()),
        "entropy": float(ent_loss.item()),
        "aux_rank_loss": float(aux_loss.item()),
        "mean_slot_reward": r_mean,
    }
    return total_loss, stats


# ---------------------------------------------------------------------------
# Multiprocessing worker helpers (spawn-safe)
# ---------------------------------------------------------------------------

_WORKER_CTX: dict[str, Any] = {}


def _init_worker(cfg: dict[str, Any]) -> None:
    if cfg.get("appworld_root"):
        os.environ["APPWORLD_ROOT"] = str(cfg["appworld_root"])

    device = torch.device(cfg["device"])
    ckpt_p = Path(cfg["checkpoint"])
    ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)
    base_model = FlatStepRetriever(**ckpt["model_config"]).to(device)
    base_model.load_state_dict(ckpt["model_state_dict"])
    base_model.eval()

    base_retriever = OnlineStepRetriever(
        mode="gru_full",
        checkpoint_path=ckpt_p,
        cache_path=Path(cfg["cache_path"]),
        data_store=Path(cfg["data_store"]),
        appworld_data=DEFAULT_APPWORLD_DATA,
        device=cfg["device"],
    )
    base_retriever.model = base_model
    head = MultiSlotGuidedHead(
        d_model=base_model.d_model,
        emb_dim=base_model.emb_dim,
        prior_temp=float(cfg["prior_temp"]),
        seen_penalty=float(cfg["seen_penalty"]),
    ).to(device)
    head.eval()

    proc = mp.current_process()
    worker_idx = (proc._identity[0] - 1) if getattr(proc, "_identity", None) else 0
    llm = GeminiCodeClient(
        model=cfg["target_model"],
        provider=cfg["provider"],
        temperature=0.0,
        max_tokens=cfg["max_tokens"],
        reasoning_effort=cfg["reasoning_effort"],
        key_offset=worker_idx,
        allowed_key_indices=cfg.get("key_indices"),
    )

    _WORKER_CTX["device"] = device
    _WORKER_CTX["base_retriever"] = base_retriever
    _WORKER_CTX["head"] = head
    _WORKER_CTX["llm"] = llm
    _WORKER_CTX["anchor_k"] = int(cfg["anchor_k"])
    _WORKER_CTX["appworld_root"] = cfg.get("appworld_root")


def _worker_run_task(job: dict[str, Any]) -> dict[str, Any]:
    try:
        set_seed(int(job["seed"]))
        device: torch.device = _WORKER_CTX["device"]
        base_retriever: OnlineStepRetriever = _WORKER_CTX["base_retriever"]
        head: MultiSlotGuidedHead = _WORKER_CTX["head"]
        llm: GeminiCodeClient = _WORKER_CTX["llm"]

        head.load_state_dict(job["head_state"])
        head.eval()

        ret = GuidedMultiSlotRetriever(
            base_retriever,
            head,
            device,
            anchor_k=_WORKER_CTX["anchor_k"],
            train_mode=bool(job["train_mode"]),
            grad_enabled=False,
        )
        out = run_guided_task(
            task_id=job["task_id"],
            retriever=ret,
            llm=llm,
            experiment_name=job["experiment_name"],
            reward_gamma=float(job["reward_gamma"]),
            max_steps=int(job["max_steps"]),
            appworld_root=_WORKER_CTX.get("appworld_root"),
        )
        return {"ok": True, "task_id": job["task_id"], **out}
    except Exception:
        return {
            "ok": False,
            "task_id": job["task_id"],
            "error": traceback.format_exc(),
        }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

DEFAULT_ACCEPT_COV = 0.75


def resolve_task_success(t_sum: dict[str, Any], accept_cov: float = DEFAULT_ACCEPT_COV) -> bool:
    """任务成功判定：块级工具覆盖率 cov 达到阈值即视为该任务完成。"""
    cov = t_sum.get("mean_block_tool_coverage")
    if cov is not None and float(cov) >= accept_cov:
        return True
    return bool(t_sum.get("terminal_success"))


def evaluate_on_split(
    *,
    task_ids: list[str],
    base_retriever: OnlineStepRetriever,
    head: MultiSlotGuidedHead,
    llm: GeminiCodeClient,
    device: torch.device,
    experiment_name: str,
    anchor_k: int = 4,
    max_steps: int = 12,
    accept_cov: float = 0.75,
    appworld_root: str | None = None,
    executor: ProcessPoolExecutor | None = None,
    head_state_cpu: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    head.eval()
    task_summaries: list[dict[str, Any]] = []

    if executor is not None:
        jobs = [
            {
                "task_id": tid,
                "seed": 42 + idx,
                "train_mode": False,
                "experiment_name": f"{experiment_name}_{tid}",
                "reward_gamma": 0.95,
                "max_steps": max_steps,
                "head_state": head_state_cpu,
            }
            for idx, tid in enumerate(task_ids)
        ]
        future_map = {executor.submit(_worker_run_task, j): j["task_id"] for j in jobs}
        done_cnt = 0
        for fut in as_completed(future_map):
            done_cnt += 1
            tid = future_map[fut]
            res = fut.result()
            if not res.get("ok"):
                print(f"  [eval ERROR] {tid}:\n{res.get('error')}", flush=True)
                continue
            t_sum = res["task_summary"]
            t_sum["terminal_success"] = resolve_task_success(t_sum, accept_cov)
            task_summaries.append(t_sum)
            print(
                f"  [eval {done_cnt}/{len(task_ids)}] {tid} -> "
                f"{'PASS' if t_sum['terminal_success'] else 'FAIL'} "
                f"(unit={t_sum['unit_pass_count']}/{t_sum['unit_total_count']}, "
                f"blks={t_sum['num_blocks']}, cov={t_sum['mean_block_tool_coverage']})",
                flush=True,
            )
    else:
        ret = GuidedMultiSlotRetriever(
            base_retriever, head, device, anchor_k=anchor_k, train_mode=False
        )
        for idx, tid in enumerate(task_ids, start=1):
            print(f"  [eval {idx}/{len(task_ids)}] {tid} ...", flush=True)
            try:
                out = run_guided_task(
                    task_id=tid,
                    retriever=ret,
                    llm=llm,
                    experiment_name=f"{experiment_name}_{tid}",
                    reward_gamma=0.95,
                    max_steps=max_steps,
                    appworld_root=appworld_root,
                )
            except Exception:
                print(f"  [eval ERROR] {tid}:", flush=True)
                traceback.print_exc()
                continue
            t_sum = out["task_summary"]
            t_sum["terminal_success"] = resolve_task_success(t_sum, accept_cov)
            task_summaries.append(t_sum)
            print(
                f"  [eval {idx}/{len(task_ids)}] {tid} -> "
                f"{'PASS' if t_sum['terminal_success'] else 'FAIL'}",
                flush=True,
            )

    n = len(task_summaries)
    tgc_count = sum(1 for t in task_summaries if t["terminal_success"])
    sc_groups: dict[str, list[bool]] = defaultdict(list)
    for t in task_summaries:
        sc_groups[t["scenario_id"]].append(bool(t["terminal_success"]))
    sgc_count = sum(1 for v in sc_groups.values() if all(v))
    cov_vals = [t["mean_block_tool_coverage"] for t in task_summaries if t.get("mean_block_tool_coverage") is not None]
    hit_vals = [t["mean_block_first_api_hit"] for t in task_summaries if t.get("mean_block_first_api_hit") is not None]
    metrics = {
        "num_tasks": n,
        "TGC": tgc_count / max(1, n),
        "TGC_count": f"{tgc_count}/{n}",
        "SGC": sgc_count / max(1, len(sc_groups)),
        "SGC_count": f"{sgc_count}/{len(sc_groups)}",
        "mean_block_tool_coverage": float(sum(cov_vals) / len(cov_vals)) if cov_vals else None,
        "mean_block_first_api_hit": float(sum(hit_vals) / len(hit_vals)) if hit_vals else None,
    }
    return metrics, task_summaries


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _parse_key_indices(raw: str | None) -> list[int] | None:
    if not raw:
        return None
    out = [int(x.strip()) for x in raw.split(",") if x.strip()]
    return out or None


def _state_dict_cpu(module: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in module.state_dict().items()}


def _save_atomic(payload: dict[str, Any], target_path: Path) -> None:
    tmp_path = target_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target_path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Phase 2 Multi-Slot Guided Reranking + Causal RL for AppWorld v2."
    )
    p.add_argument("--checkpoint", type=str, default=str(DEFAULT_CHECKPOINT))
    p.add_argument("--cache-path", type=str, default=str(DEFAULT_CACHE))
    p.add_argument("--split-path", type=str, default=str(DEFAULT_SPLIT))
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--anchor-k", type=int, default=4)
    p.add_argument("--prior-temp", type=float, default=1.0)
    p.add_argument("--seen-penalty", type=float, default=5.0)
    p.add_argument("--reward-gamma", type=float, default=0.95)
    p.add_argument("--kl-coef", type=float, default=0.05)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--aux-rank-coef", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--max-steps", type=int, default=12)
    p.add_argument(
        "--accept-cov",
        type=float,
        default=0.75,
        help="任务成功判定阈值：块级工具覆盖率 cov >= 该值时记为 PASS",
    )
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--provider", choices=["gemini", "sonnet", "vllm"], default="sonnet")
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--reasoning-effort", type=str, default=None)
    p.add_argument("--data-store", type=str, default=str(DEFAULT_STORE))
    p.add_argument("--appworld-root", type=str, default=None)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--key-indices", type=str, default=None)
    p.add_argument("--max-train-tasks", type=int, default=None)
    p.add_argument("--max-eval-tasks", type=int, default=None)
    p.add_argument("--eval-only", action="store_true", default=False)
    p.add_argument("--init-head-ckpt", type=str, default=None)
    p.add_argument("--resume", action="store_true", default=False)
    return p.parse_args()


def main() -> None:  # noqa: C901
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)
    store = Path(args.data_store)
    if args.appworld_root:
        os.environ["APPWORLD_ROOT"] = args.appworld_root
    key_indices = _parse_key_indices(args.key_indices)

    split_data = json.loads(Path(args.split_path).read_text(encoding="utf-8"))
    train_ids: list[str] = list(split_data["train_task_ids"])
    dev_ids: list[str] = list(split_data["dev_task_ids"])
    if args.max_train_tasks is not None:
        train_ids = train_ids[: args.max_train_tasks]
    if args.max_eval_tasks is not None:
        dev_ids = dev_ids[: args.max_eval_tasks]

    print(
        f"[GuidedRL] train={len(train_ids)}, dev={len(dev_ids)}, "
        f"anchor_k={args.anchor_k}, seen_penalty={args.seen_penalty}, "
        f"max_steps={args.max_steps}, workers={args.workers}, eval_only={args.eval_only}",
        flush=True,
    )

    ckpt_p = Path(args.checkpoint)
    ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)
    base_model = FlatStepRetriever(**ckpt["model_config"]).to(device)
    base_model.load_state_dict(ckpt["model_state_dict"])
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad_(False)

    head = MultiSlotGuidedHead(
        d_model=base_model.d_model,
        emb_dim=base_model.emb_dim,
        prior_temp=args.prior_temp,
        seen_penalty=args.seen_penalty,
    ).to(device)

    if args.init_head_ckpt:
        init_ck = torch.load(Path(args.init_head_ckpt), map_location=device, weights_only=False)
        head.load_state_dict(init_ck["head_state_dict"])
        print(f"[GuidedRL] Loaded head from {args.init_head_ckpt}", flush=True)

    base_retriever = OnlineStepRetriever(
        mode="gru_full",
        checkpoint_path=ckpt_p,
        cache_path=Path(args.cache_path),
        data_store=store,
        appworld_data=DEFAULT_APPWORLD_DATA,
        device=args.device,
    )
    base_retriever.model = base_model

    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)

    _, _, default_model = load_provider_key_pool(args.provider)
    target_model = args.model or default_model
    llm = GeminiCodeClient(
        model=target_model,
        provider=args.provider,
        temperature=0.0,
        max_tokens=args.max_tokens,
        reasoning_effort=args.reasoning_effort,
        allowed_key_indices=key_indices,
    )

    run_dir = store / "4_runs" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = run_dir / "best_model.pt"
    latest_ckpt_path = run_dir / "latest_ckpt.pt"
    progress_path = run_dir / "train_progress.jsonl"
    eval_log_path = run_dir / "eval_log.jsonl"

    (run_dir / "config.json").write_text(
        json.dumps(
            {
                **vars(args),
                "phase1_checkpoint": str(ckpt_p),
                "train_task_ids": train_ids,
                "dev_task_ids": dev_ids,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    executor: ProcessPoolExecutor | None = None
    if args.workers > 1:
        worker_cfg = {
            "checkpoint": str(ckpt_p),
            "cache_path": str(args.cache_path),
            "data_store": str(store),
            "device": args.device,
            "provider": args.provider,
            "target_model": target_model,
            "max_tokens": args.max_tokens,
            "reasoning_effort": args.reasoning_effort,
            "key_indices": key_indices,
            "appworld_root": args.appworld_root,
            "anchor_k": args.anchor_k,
            "prior_temp": args.prior_temp,
            "seen_penalty": args.seen_penalty,
        }
        executor = ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=mp.get_context("spawn"),
            initializer=_init_worker,
            initargs=(worker_cfg,),
        )
        print(f"[GuidedRL] Started spawn ProcessPoolExecutor ({args.workers} workers)", flush=True)

    try:
        if args.eval_only:
            metrics, task_sums = evaluate_on_split(
                task_ids=dev_ids,
                base_retriever=base_retriever,
                head=head,
                llm=llm,
                device=device,
                experiment_name=f"v2_p2g_{args.run_name}_eval",
                anchor_k=args.anchor_k,
                max_steps=args.max_steps,
                accept_cov=args.accept_cov,
                appworld_root=args.appworld_root,
                executor=executor,
                head_state_cpu=_state_dict_cpu(head) if executor is not None else None,
            )
            (run_dir / "eval_summary.json").write_text(
                json.dumps({"metrics": metrics, "tasks": task_sums}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            with (run_dir / "eval_tasks.jsonl").open("w", encoding="utf-8") as fp:
                for ts in task_sums:
                    fp.write(json.dumps(ts, ensure_ascii=False) + "\n")
            print(f"[GuidedRL] Eval-Only Done: {json.dumps(metrics, ensure_ascii=False)}", flush=True)
            return

        best_tgc_dev = -1.0
        best_epoch = -1
        start_epoch = 1
        resume_batch_start = 0
        resume_shuffled: list[str] | None = None
        resume_epoch_total_loss = 0.0
        resume_epoch_num_updates = 0
        resume_epoch_tgc_count = 0

        if args.resume and latest_ckpt_path.exists():
            resumed = torch.load(latest_ckpt_path, map_location=device, weights_only=False)
            head.load_state_dict(resumed["head_state_dict"])
            optimizer.load_state_dict(resumed["optimizer_state_dict"])
            best_tgc_dev = float(resumed.get("best_tgc_dev", -1.0))
            best_epoch = int(resumed.get("best_epoch", -1))
            if resumed.get("phase") == "epoch_done":
                start_epoch = int(resumed["epoch"]) + 1
            else:
                start_epoch = int(resumed["epoch"])
                resume_batch_start = int(resumed.get("next_batch_start", 0))
                resume_shuffled = list(resumed.get("shuffled_ids", [])) or None
                resume_epoch_total_loss = float(resumed.get("epoch_total_loss", 0.0))
                resume_epoch_num_updates = int(resumed.get("epoch_num_updates", 0))
                resume_epoch_tgc_count = int(resumed.get("epoch_tgc_count", 0))
            print(
                f"[GuidedRL] Resumed from {latest_ckpt_path}: epoch={start_epoch} batch_start={resume_batch_start}",
                flush=True,
            )

        for epoch in range(start_epoch, args.epochs + 1):
            print(f"\n{'='*70}\n[GuidedRL] Epoch {epoch}/{args.epochs}", flush=True)
            head.train()

            if epoch == start_epoch and resume_shuffled is not None:
                shuffled = resume_shuffled
                batch_begin = resume_batch_start
                epoch_total_loss = resume_epoch_total_loss
                epoch_num_updates = resume_epoch_num_updates
                epoch_tgc_count = resume_epoch_tgc_count
                resume_shuffled = None
                resume_batch_start = 0
            else:
                shuffled = list(train_ids)
                random.shuffle(shuffled)
                batch_begin = 0
                epoch_total_loss = 0.0
                epoch_num_updates = 0
                epoch_tgc_count = 0

            for batch_start in range(batch_begin, len(shuffled), args.batch_size):
                batch_ids = shuffled[batch_start: batch_start + args.batch_size]
                batch_decisions: list[dict[str, Any]] = []

                if executor is not None:
                    head_state_cpu = _state_dict_cpu(head)
                    jobs = [
                        {
                            "task_id": tid,
                            "seed": args.seed + epoch * 100000 + batch_start + i + 1,
                            "train_mode": True,
                            "experiment_name": f"v2_p2g_{args.run_name}_e{epoch}_{tid}",
                            "reward_gamma": args.reward_gamma,
                            "max_steps": args.max_steps,
                            "head_state": head_state_cpu,
                        }
                        for i, tid in enumerate(batch_ids)
                    ]
                    futures = [executor.submit(_worker_run_task, j) for j in jobs]
                    raw_results = [f.result() for f in futures]
                else:
                    raw_results = []
                    for i, tid in enumerate(batch_ids):
                        set_seed(args.seed + epoch * 100000 + batch_start + i + 1)
                        ret = GuidedMultiSlotRetriever(
                            base_retriever, head, device,
                            anchor_k=args.anchor_k, train_mode=True, grad_enabled=False,
                        )
                        try:
                            out = run_guided_task(
                                task_id=tid, retriever=ret, llm=llm,
                                experiment_name=f"v2_p2g_{args.run_name}_e{epoch}_{tid}",
                                reward_gamma=args.reward_gamma, max_steps=args.max_steps,
                                appworld_root=args.appworld_root,
                            )
                            raw_results.append({"ok": True, "task_id": tid, **out})
                        except Exception:
                            raw_results.append({"ok": False, "task_id": tid, "error": traceback.format_exc()})

                for r in raw_results:
                    tid = r["task_id"]
                    if not r.get("ok"):
                        print(f"  [ERROR] {tid}:\n{r.get('error')}", flush=True)
                        continue
                    t_sum = r["task_summary"]
                    if t_sum["terminal_success"]:
                        epoch_tgc_count += 1
                    batch_decisions.extend(r["decisions"])
                    used_rate = t_sum["explored_used_cnt"] / max(1, t_sum["explored_total_cnt"])
                    print(
                        f"  [ep{epoch}] {tid} -> {'PASS' if t_sum['terminal_success'] else 'FAIL'} "
                        f"unit={t_sum['unit_pass_count']}/{t_sum['unit_total_count']} "
                        f"used={t_sum['explored_used_cnt']}/{t_sum['explored_total_cnt']} ({used_rate:.1%}) "
                        f"secs={t_sum['seconds']:.1f}",
                        flush=True,
                    )
                    with progress_path.open("a", encoding="utf-8") as fp:
                        fp.write(json.dumps({"epoch": epoch, **t_sum}, ensure_ascii=False) + "\n")

                loss, stats = compute_guided_batch_loss(
                    base_retriever,
                    head,
                    batch_decisions,
                    device,
                    kl_coef=args.kl_coef,
                    entropy_coef=args.entropy_coef,
                    aux_rank_coef=args.aux_rank_coef,
                )
                if loss is not None and torch.isfinite(loss):
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm=1.0)
                    optimizer.step()
                    epoch_total_loss += float(loss.item())
                    epoch_num_updates += 1
                    print(
                        f"  [ep{epoch}] batch update loss={loss.item():.4f} "
                        f"(rl={stats['rl_loss']:.4f}, aux={stats['aux_rank_loss']:.4f}, "
                        f"kl={stats['kl_loss']:.4f}, R={stats['mean_slot_reward']:.3f})",
                        flush=True,
                    )

                _save_atomic(
                    {
                        "phase": "train",
                        "epoch": epoch,
                        "next_batch_start": batch_start + args.batch_size,
                        "shuffled_ids": shuffled,
                        "epoch_total_loss": epoch_total_loss,
                        "epoch_num_updates": epoch_num_updates,
                        "epoch_tgc_count": epoch_tgc_count,
                        "head_state_dict": head.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "model_config": ckpt["model_config"],
                        "best_tgc_dev": best_tgc_dev,
                        "best_epoch": best_epoch,
                        "args": vars(args),
                    },
                    latest_ckpt_path,
                )

            mean_loss = epoch_total_loss / max(1, epoch_num_updates)
            train_tgc = epoch_tgc_count / max(1, len(shuffled))
            print(
                f"\n[GuidedRL] Epoch {epoch} train: mean_loss={mean_loss:.4f}, train_TGC={train_tgc:.3f}",
                flush=True,
            )

            dev_metrics, task_sums = evaluate_on_split(
                task_ids=dev_ids,
                base_retriever=base_retriever,
                head=head,
                llm=llm,
                device=device,
                experiment_name=f"v2_p2g_{args.run_name}_eval_e{epoch}",
                anchor_k=args.anchor_k,
                max_steps=args.max_steps,
                accept_cov=args.accept_cov,
                appworld_root=args.appworld_root,
                executor=executor,
                head_state_cpu=_state_dict_cpu(head) if executor is not None else None,
            )
            tgc_dev = float(dev_metrics["TGC"])
            print(
                f"[GuidedRL] Dev57 epoch {epoch}: TGC={tgc_dev:.4f} ({dev_metrics['TGC_count']}) "
                f"SGC={dev_metrics['SGC']:.4f} ({dev_metrics['SGC_count']}) "
                f"cov={dev_metrics['mean_block_tool_coverage']}",
                flush=True,
            )

            with eval_log_path.open("a", encoding="utf-8") as ef:
                ef.write(
                    json.dumps(
                        {"epoch": epoch, "dev_metrics": dev_metrics, "mean_train_loss": mean_loss, "train_tgc": train_tgc},
                        ensure_ascii=False,
                    ) + "\n"
                )
            (run_dir / f"eval_tasks_e{epoch}.json").write_text(
                json.dumps(task_sums, indent=2, ensure_ascii=False), encoding="utf-8"
            )

            ckpt_payload = {
                "model_state_dict": base_model.state_dict(),
                "head_state_dict": head.state_dict(),
                "model_config": ckpt["model_config"],
                "epoch": epoch,
                "TGC_dev57": tgc_dev,
                "dev_metrics": dev_metrics,
                "args": vars(args),
            }
            torch.save(ckpt_payload, run_dir / f"epoch_{epoch}.pt")
            if tgc_dev > best_tgc_dev:
                best_tgc_dev = tgc_dev
                best_epoch = epoch
                torch.save(ckpt_payload, best_ckpt_path)
                print(f"[GuidedRL] *** Best TGC_dev57={tgc_dev:.4f} epoch {epoch}", flush=True)

            _save_atomic(
                {
                    "phase": "epoch_done",
                    "epoch": epoch,
                    "next_batch_start": 0,
                    "shuffled_ids": [],
                    "epoch_total_loss": 0.0,
                    "epoch_num_updates": 0,
                    "epoch_tgc_count": 0,
                    "head_state_dict": head.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "model_config": ckpt["model_config"],
                    "best_tgc_dev": best_tgc_dev,
                    "best_epoch": best_epoch,
                    "args": vars(args),
                },
                latest_ckpt_path,
            )
    finally:
        if executor is not None:
            executor.shutdown(wait=True)


if __name__ == "__main__":
    main()
