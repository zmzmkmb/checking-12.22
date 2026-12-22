#!/Users/a1234/Documents/ChatGPT/ACL2027cheking/external/SAGE/.venv-local/bin/python3
"""AppWorld v2 Phase 2 REINFORCE training for the slot-8 retrieval head.

Architecture
------------
Extends Phase 1 FlatStepRetriever with a slot-8 RL head.  For every sandbox
block the Phase 1 scorer ranks all APIs; positions 1-7 are deterministically
passed to the LLM, while position 8 is replaced by one API sampled from the
pool at positions 8-32 (24 candidates) using a learned bilinear head.  The
head sees the Phase 1 state vector and the 24 candidate embeddings.

Reward modes (--reward-type)
-----------------------------
  binary  – terminal task success (TGC) applied to all blocks of the trajectory.
  tiered  – per-block decomposed reward:
              r_block = API_name_match + exec_success + reward_alpha * task_completion
  rloo    – Leave-One-Out baseline over K rollouts per task
              advantage_k = r_k – mean(r_j for j != k)

Usage (project python: /Users/a1234/.local/share/brent-model-env/bin/python3)
-----
  cd /Users/a1234/Documents/ChatGPT/ACL2027cheking
  python3 appworld_v2/scripts/train_phase2_reinforce.py \\
      --run-name phase2_reinforce_binary \\
      --reward-type binary \\
      --epochs 5 --batch-size 4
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
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Path setup
# PROJECT_ROOT env var lets the script run from any cwd (study root, etc.)
# ---------------------------------------------------------------------------
_env_root = os.environ.get("PROJECT_ROOT")
if _env_root:
    ROOT = Path(_env_root).resolve()
else:
    _candidate = Path("/Users/a1234/Documents/ChatGPT/ACL2027cheking")
    if (_candidate / "appworld_v2").exists():
        ROOT = _candidate
    else:
        _pwd = Path.cwd()
        if (_pwd / "appworld_v2").exists():
            ROOT = _pwd
        else:
            ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# openscience_track – add SDK to path if available, otherwise no-op shim
# ---------------------------------------------------------------------------
_ot_module = None
try:
    import openscience_track as _ot_module  # type: ignore
except ImportError:
    _sdk_paths = [
        Path("/Users/a1234/.openscience/projects/3f427d71-d412-4d89-91ba-7fc9bee2f605/appworld_v2/phase2_reward_study/.openscience/sdk"),
        Path("/Users/a1234/.openscience/projects/3f427d71-d412-4d89-91ba-7fc9bee2f605/appworld_v2/.openscience/sdk"),
    ]
    for _sdk_path in _sdk_paths:
        if _sdk_path.exists():
            sys.path.insert(0, str(_sdk_path))
            try:
                import openscience_track as _ot_module  # type: ignore
                break
            except ImportError:
                _ot_module = None


class _OT:
    """Wrapper around openscience_track.log with graceful no-op fallback."""

    @staticmethod
    def log(*args: Any, **kwargs: Any) -> None:
        if _ot_module is not None:
            _ot_module.log(*args, **kwargs)
        else:
            print(f"[openscience_track] (no-op) args={args} kwargs={kwargs}", flush=True)


ot = _OT()

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------
# freezegun import removed - not available in project venv
# Keep for future if needed: import freezegun

APPWORLD_SRC = ROOT / "external" / "SAGE" / "appworld" / "src"
if str(APPWORLD_SRC) not in sys.path:
    sys.path.insert(0, str(APPWORLD_SRC))

from appworld_v2.llm_client import GeminiCodeClient  # noqa: E402
from appworld_v2.models import FlatStepRetriever, encode_return_features_vec  # noqa: E402
from appworld_v2.retriever_runtime import OnlineStepRetriever  # noqa: E402
from appworld_v2.sandbox_runner import SYSTEM_PROMPT, CODE_BLOCK_RE, _truncate  # noqa: E402
from appworld_v2.schema import BlockLogEntry, read_jsonl  # noqa: E402

DEFAULT_STORE = ROOT / "appworld_v2" / "data_store"
DEFAULT_CHECKPOINT = (
    DEFAULT_STORE / "4_runs" / "official_qwen3emb_gru_full" / "best_model.pt"
)
DEFAULT_CACHE = DEFAULT_STORE / "3_caches" / "qwen3_emb_0.6b" / "embeddings.npz"
DEFAULT_SPLIT = DEFAULT_STORE / "2_splits" / "appworld_official_train90_dev57.json"
DEFAULT_APPWORLD_DATA = ROOT / "external" / "SAGE" / "appworld" / "data"


# ---------------------------------------------------------------------------
# Slot-8 RL head
# ---------------------------------------------------------------------------

class Slot8Head(nn.Module):
    """Zero-initialized residual reranking head over slot-8 candidates.

    logits_i = (prior_score_i / prior_temp) + delta(state, cand_i)

    With zero initialization on the final delta projection, step-0 eval argmax
    matches Phase 1's original slot-8 choice (pool[7]), while sampling explores
    nearby high-prior candidates in pool[7:32].
    """

    def __init__(
        self, d_model: int, emb_dim: int, prior_temp: float = 1.0
    ) -> None:
        super().__init__()
        self.prior_temp = float(prior_temp)
        self.cand_proj = nn.Linear(emb_dim, d_model, bias=False)
        nn.init.xavier_uniform_(self.cand_proj.weight)
        self.delta_net = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        nn.init.zeros_(self.delta_net[-1].weight)
        nn.init.zeros_(self.delta_net[-1].bias)

    def forward(
        self,
        state_vec: torch.Tensor,                  # [B, d_model]
        candidate_vecs: torch.Tensor,             # [B, C, emb_dim]
        prior_scores: torch.Tensor | None = None, # [B, C]
    ) -> torch.Tensor:                            # [B, C]
        cand_h = F.normalize(self.cand_proj(candidate_vecs), dim=-1)
        state_exp = state_vec.unsqueeze(1).expand(-1, cand_h.size(1), -1)
        delta = self.delta_net(
            torch.cat([state_exp, cand_h, state_exp * cand_h], dim=-1)
        ).squeeze(-1)
        if prior_scores is not None:
            return (prior_scores / self.prior_temp) + delta
        return delta


# ---------------------------------------------------------------------------
# RL-augmented retriever
# ---------------------------------------------------------------------------

CAND_START = 7
POOL_K = 32
TOP_K = 8
NUM_SLOT8_CANDIDATES = POOL_K - CAND_START  # = 25  (pool indices 7..31)


class RLOnlineRetriever:
    """Wraps OnlineStepRetriever, replacing slot-8 with a sampled API.

    In training mode it samples from the slot-8 head distribution and
    appends ``{"block_id": int, "log_prob": Tensor}`` to ``self.trajectory``
    for every block.  In eval mode it uses argmax.
    """

    def __init__(
        self,
        base_retriever: OnlineStepRetriever,
        slot8_head: Slot8Head,
        device: torch.device,
        train_mode: bool = True,
        grad_enabled: bool | None = None,
    ) -> None:
        self.base = base_retriever
        self.head = slot8_head
        self.device = device
        self.train_mode = train_mode
        self.grad_enabled = train_mode if grad_enabled is None else grad_enabled
        self._block_counter: int = 0
        # Trajectory: list of {"block_id": int, "log_prob": Tensor | None, "decision": dict}
        self.trajectory: list[dict[str, Any]] = []

    def reset(self, task_id: str) -> None:
        self.base.reset(task_id)
        self.trajectory = []
        self._block_counter = 0

    def record_event(self, *args: Any, **kwargs: Any) -> dict[str, Any] | None:
        return self.base.record_event(*args, **kwargs)

    def get_history_snapshot(self) -> list[dict[str, Any]]:
        return self.base.get_history_snapshot()

    def format_docs(self, api_ids: list[str]) -> str:
        return self.base.format_docs(api_ids)

    def retrieve(self, top_k: int = 8, pool_k: int = 32) -> dict[str, Any]:
        """Retrieve top-32 candidates, then replace slot-8 via RL head.

        Extra keys returned:
          "sampled_slot8_api"  – API placed at position 8 (may equal the
                                 Phase 1 original if no candidates available)
          "sampled_log_prob"   – log-prob Tensor (None in fallback / eval argmax)
        """
        base_ret = self.base.retrieve(top_k=top_k, pool_k=pool_k)
        block_id = self._block_counter
        self._block_counter += 1

        top8 = list(base_ret["top_k_apis"])
        top8_scores = list(base_ret["top_k_scores"])
        pool = list(base_ret["pool_apis"])
        pool_scores = list(base_ret["pool_scores"])

        # Pool positions 7..31 are the slot-8 candidates (preserving Phase 1 pool[7]).
        candidates = pool[CAND_START:POOL_K]  # 25 items
        prior_scores = pool_scores[CAND_START:POOL_K]

        log_prob_tensor: torch.Tensor | None = None
        slot8_replaced = False

        if len(candidates) >= 2:
            # Build candidate embedding matrix [1, C, emb_dim]
            api_vecs = self.base.all_api_vecs  # [num_apis, emb_dim], on device
            cand_idxs = torch.tensor(
                [self.base.api_id_to_idx[a] for a in candidates],
                dtype=torch.long, device=self.device,
            )
            cand_vecs = api_vecs[cand_idxs].unsqueeze(0)  # [1, C, emb_dim]
            prior_scores_t = torch.tensor(
                prior_scores, dtype=torch.float32, device=self.device
            ).unsqueeze(0)  # [1, C]

            # Compute Phase 1 state vector
            task_id = self.base.current_task_id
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
                    dtype=torch.long, device=self.device,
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
                )  # [1, d_model]
                logits = self.head(state_vec, cand_vecs, prior_scores_t).squeeze(0)  # [C]

                if self.train_mode:
                    dist = torch.distributions.Categorical(logits=logits)
                    chosen_local = dist.sample()
                    log_prob_tensor = dist.log_prob(chosen_local) if self.grad_enabled else None
                else:
                    chosen_local = logits.argmax()

            chosen_idx = int(chosen_local.item())
            chosen_api = candidates[chosen_idx]
            slot8_replaced = bool(chosen_idx != 0)

            # Stitch into slot-8
            top8 = top8[:7] + [chosen_api]
            top8_scores = top8_scores[:7] + [
                prior_scores[chosen_idx]
            ]

            if self.train_mode:
                decision_rec = {
                    "block_id": block_id,
                    "task_id": task_id,
                    "history_events": [
                        {
                            "api_id": ev["api_id"],
                            "return_features": copy.deepcopy(ev["return_features"]),
                        }
                        for ev in recent
                    ],
                    "candidates": list(candidates),
                    "prior_scores": [float(s) for s in prior_scores],
                    "chosen_idx": chosen_idx,
                }
                self.trajectory.append(
                    {
                        "block_id": block_id,
                        "log_prob": log_prob_tensor,
                        "decision": decision_rec,
                    }
                )
        else:
            # Fallback: not enough candidates, keep Phase 1 slot-8 as-is
            chosen_api = top8[7] if len(top8) >= 8 else None

        result = dict(base_ret)
        result["top_k_apis"] = top8
        result["top_k_scores"] = top8_scores
        result["sampled_slot8_api"] = chosen_api
        result["sampled_log_prob"] = log_prob_tensor
        result["slot8_replaced"] = slot8_replaced
        return result


# ---------------------------------------------------------------------------
# Sandbox runner with RL policy
# ---------------------------------------------------------------------------

def _extract_python_code(text: str) -> str:
    matches = CODE_BLOCK_RE.findall(text or "")
    return matches[0].strip() if matches else (text or "").strip()


def run_rl_task(
    *,
    task_id: str,
    retriever: RLOnlineRetriever,
    llm: GeminiCodeClient,
    experiment_name: str,
    reward_type: str,
    reward_alpha: float,
    reward_gamma: float = 0.95,
    max_steps: int = 12,
    appworld_root: str | None = None,
) -> tuple[dict[str, Any], list[BlockLogEntry]]:
    """Execute one task in the AppWorld sandbox with the RL slot-8 policy.

    Returns (task_summary dict, list of BlockLogEntry with reward filled in).
    The sandbox and LLM calls are identical to Phase 1 except that slot-8 is
    sampled rather than taken greedily.
    """
    if appworld_root:
        os.environ["APPWORLD_ROOT"] = appworld_root

    from appworld.environment import AppWorld  # type: ignore  # noqa: PLC0415

    retriever.reset(task_id)
    block_logs: list[BlockLogEntry] = []
    total_prompt_tokens = total_completion_tokens = 0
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
                block_raw_events.append({
                    "api_id": full_api, "input_kwargs": req_copy,
                    "response": resp, "success": True, "error_type": None,
                })
                return resp
            except Exception as exc:
                block_raw_events.append({
                    "api_id": full_api, "input_kwargs": req_copy,
                    "response": None, "success": False,
                    "error_type": type(exc).__name__,
                })
                raise

        world.requester.request = hooked_request
        seen_docs: set[str] = set()

        for block_id in range(max_steps):
            ret = retriever.retrieve(top_k=8, pool_k=32)
            top8_apis: list[str] = ret["top_k_apis"]
            top8_scores: list[float] = ret["top_k_scores"]
            pool_8_to_32: list[str] = ret["pool_apis"][CAND_START:POOL_K]
            sampled_api: str | None = ret["sampled_slot8_api"]
            slot8_replaced: bool = bool(ret.get("slot8_replaced", False))
            pre_history = retriever.get_history_snapshot()
            prev_docs_visible = sorted(seen_docs)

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
            seen_docs.update(top8_apis)

            llm_res = llm.generate(messages)
            total_prompt_tokens += llm_res["prompt_tokens"]
            total_completion_tokens += llm_res["completion_tokens"]
            code = _extract_python_code(llm_res["text"])
            messages.append({"role": "assistant", "content": f"```python\n{code}\n```"})

            block_raw_events.clear()
            exec_output = str(world.execute(code))

            executed_summaries: list[dict[str, Any]] = []
            for raw_ev in block_raw_events:
                rec = retriever.record_event(
                    raw_ev["api_id"], raw_ev["input_kwargs"], raw_ev["response"],
                    success=raw_ev["success"], error_type=raw_ev["error_type"],
                )
                executed_summaries.append({
                    "api_id": raw_ev["api_id"],
                    "success": raw_ev["success"],
                    "error_type": raw_ev["error_type"],
                    "is_supervisor": raw_ev["api_id"].startswith("supervisor."),
                    "return_features": rec["return_features"] if rec else None,
                })

            biz_called = [ev["api_id"] for ev in executed_summaries if not ev["is_supervisor"]]
            uniq_biz_called = list(dict.fromkeys(biz_called))
            top8_set = set(top8_apis)
            cov = (
                sum(1 for a in uniq_biz_called if a in top8_set) / len(uniq_biz_called)
                if uniq_biz_called else None
            )
            first_hit = (biz_called[0] in top8_set) if biz_called else None
            task_done = bool(world.task_completed())

            # Per-block RL stats for tiered reward (direct attribution to slot-8)
            sampled_api_events = [
                ev for ev in executed_summaries
                if (not ev["is_supervisor"]) and sampled_api and ev["api_id"] == sampled_api
            ]
            sampled_api_called = len(sampled_api_events) > 0
            sampled_api_exec_success = (
                1.0 if any(ev["success"] for ev in sampled_api_events) else 0.0
            )
            biz_exec_success = (
                sum(1 for ev in executed_summaries
                    if not ev["is_supervisor"] and ev["success"])
                / max(1, len(biz_called))
                if biz_called else 0.0
            )

            block_logs.append(
                BlockLogEntry(
                    task_id=task_id,
                    block_id=block_id,
                    pre_history=pre_history,
                    top8_apis=top8_apis,
                    top8_scores=top8_scores,
                    prev_docs_visible=prev_docs_visible,
                    generated_code=code,
                    executed_events=executed_summaries,
                    post_state_summary={
                        "num_raw_calls": len(executed_summaries),
                        "num_biz_calls": len(biz_called),
                        "unique_biz_apis": uniq_biz_called,
                        "block_tool_coverage": cov,
                        "block_first_api_hit": first_hit,
                        "task_completed": task_done,
                        "exec_output_preview": _truncate(exec_output, 400),
                        # RL extras
                        "sampled_api_called": sampled_api_called,
                        "sampled_api_exec_success": sampled_api_exec_success,
                        "slot8_replaced": slot8_replaced,
                        "biz_exec_success": biz_exec_success,
                    },
                    terminal_success=None,  # filled after evaluate()
                    pool_8_to_32=pool_8_to_32,
                    sampled_slot8_api=sampled_api,
                    sampled_log_prob=None,  # live tensor stays in retriever.trajectory
                    reward=None,            # filled below
                )
            )

            if task_done:
                break
            messages.append({
                "role": "user",
                "content": f"Execution Output (Block {block_id}):\n{_truncate(exec_output, 1500)}",
            })

        eval_res = world.evaluate()
        eval_dict = eval_res.to_dict() if hasattr(eval_res, "to_dict") else {}
        terminal_success = bool(getattr(eval_res, "success", eval_dict.get("success", False)))
        pass_count = int(getattr(eval_res, "pass_count", eval_dict.get("pass_count", 0)))
        total_count = int(getattr(eval_res, "total_count", eval_dict.get("total_count", 1)))

    # Assign per-block rewards
    n_blocks = len(block_logs)
    for bid, entry in enumerate(block_logs):
        entry.terminal_success = terminal_success
        ps = entry.post_state_summary

        if reward_type == "tiered":
            api_name_match = 1.0 if ps.get("sampled_api_called", False) else 0.0
            sampled_exec_ok = float(ps.get("sampled_api_exec_success", 0.0))
            discount = reward_gamma ** (n_blocks - 1 - bid)
            terminal_bonus = (1.0 if terminal_success else 0.0) * discount
            entry.reward = (
                0.5 * api_name_match
                + 0.5 * sampled_exec_ok
                + reward_alpha * terminal_bonus
            )
        else:
            # binary and rloo both use 0/1 terminal success
            entry.reward = 1.0 if terminal_success else 0.0

    cov_vals = [
        b.post_state_summary["block_tool_coverage"] for b in block_logs
        if b.post_state_summary.get("block_tool_coverage") is not None
    ]
    first_vals = [
        1.0 if b.post_state_summary["block_first_api_hit"] else 0.0
        for b in block_logs
        if b.post_state_summary.get("block_first_api_hit") is not None
    ]
    task_summary = {
        "task_id": task_id,
        "scenario_id": task_id.split("_")[0],
        "terminal_success": terminal_success,
        "unit_pass_count": pass_count,
        "unit_total_count": total_count,
        "num_blocks": n_blocks,
        "slot8_called_blocks": sum(
            1 for b in block_logs if b.post_state_summary.get("sampled_api_called")
        ),
        "slot8_replaced_blocks": sum(
            1 for b in block_logs if b.post_state_summary.get("slot8_replaced")
        ),
        "total_biz_calls": sum(b.post_state_summary["num_biz_calls"] for b in block_logs),
        "mean_block_tool_coverage": float(sum(cov_vals) / len(cov_vals)) if cov_vals else None,
        "mean_block_first_api_hit": float(sum(first_vals) / len(first_vals)) if first_vals else None,
        "prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "seconds": round(time.monotonic() - t_task0, 2),
    }
    return task_summary, block_logs


# ---------------------------------------------------------------------------
# REINFORCE gradient helpers
# ---------------------------------------------------------------------------

def _build_lp_list(
    block_logs: list[Any],
    trajectory: list[dict[str, Any]],
) -> list[torch.Tensor | None]:
    """Align live log_prob tensors with block_logs by block_id."""
    traj_by_block: dict[int, torch.Tensor] = {
        int(e["block_id"]): e["log_prob"]
        for e in trajectory
        if e.get("log_prob") is not None
    }
    return [traj_by_block.get(b.block_id) for b in block_logs]


def recompute_log_probs(
    base_retriever: OnlineStepRetriever,
    slot8_head: Slot8Head,
    decisions: list[dict[str, Any]],
    device: torch.device,
) -> list[dict[str, Any]]:
    """Recompute live log_prob tensors in the main process for worker rollouts."""
    trajectory: list[dict[str, Any]] = []
    if not decisions:
        return trajectory

    api_vecs = base_retriever.all_api_vecs
    emb_dim = api_vecs.size(1)

    for dec in decisions:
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
            [base_retriever.api_id_to_idx[a] for a in dec["candidates"]],
            dtype=torch.long,
            device=device,
        )
        cand_vecs = api_vecs[cand_idxs].unsqueeze(0)
        prior_list = dec.get("prior_scores")
        prior_t = (
            torch.tensor(prior_list, dtype=torch.float32, device=device).unsqueeze(0)
            if prior_list is not None
            else None
        )

        state_vec = base_retriever.model.encode_state(
            task_vec_t, h_api, h_ret, hist_lens
        )
        logits = slot8_head(state_vec, cand_vecs, prior_t).squeeze(0)
        dist = torch.distributions.Categorical(logits=logits)
        chosen_t = torch.tensor(dec["chosen_idx"], dtype=torch.long, device=device)
        lp = dist.log_prob(chosen_t)
        trajectory.append({"block_id": int(dec["block_id"]), "log_prob": lp})

    return trajectory


def compute_reinforce_loss(
    block_logs: list[BlockLogEntry],
    lp_list: list[torch.Tensor | None],
    baseline: float = 0.0,
) -> torch.Tensor | None:
    """Standard REINFORCE: loss = -E[log_pi(a) * (R - b)].

    ``baseline`` is a scalar subtracted from each block's reward to reduce
    variance (defaults to 0).
    """
    terms: list[torch.Tensor] = []
    for entry, lp in zip(block_logs, lp_list):
        if lp is None or entry.reward is None:
            continue
        advantage = entry.reward - baseline
        terms.append(-lp * advantage)
    return torch.stack(terms).mean() if terms else None


def compute_batch_reinforce_loss(
    all_entries: list[list[Any]],
    all_lps: list[list[torch.Tensor | None]],
) -> torch.Tensor | None:
    """Batch-normalized REINFORCE loss using batch mean/std as baseline."""
    pairs: list[tuple[torch.Tensor, float]] = []
    for entries, lps in zip(all_entries, all_lps):
        for entry, lp in zip(entries, lps):
            if lp is None or entry.reward is None:
                continue
            pairs.append((lp, float(entry.reward)))
    if not pairs:
        return None
    rewards_t = torch.tensor([r for _, r in pairs], dtype=torch.float32)
    r_std = float(rewards_t.std(unbiased=False).item())
    if r_std < 1e-6:
        return None
    r_mean = float(rewards_t.mean().item())
    terms = [-lp * ((r - r_mean) / (r_std + 1e-6)) for lp, r in pairs]
    return torch.stack(terms).mean()


def compute_rloo_loss(
    all_logs: list[list[BlockLogEntry]],
    all_lps: list[list[torch.Tensor | None]],
) -> torch.Tensor | None:
    """RLOO loss: advantage_k = sum_R_k - mean(sum_R_j, j != k)."""
    K = len(all_logs)
    if K == 0:
        return None
    if K == 1:
        return compute_reinforce_loss(all_logs[0], all_lps[0])

    # Total reward per rollout
    r_total = np.array(
        [sum(e.reward for e in logs if e.reward is not None) for logs in all_logs],
        dtype=np.float32,
    )
    r_sum = float(r_total.sum())

    terms: list[torch.Tensor] = []
    for k, (logs, lps) in enumerate(zip(all_logs, all_lps)):
        # Leave-one-out baseline
        loo_baseline = (r_sum - float(r_total[k])) / max(1.0, K - 1)
        advantage_k = float(r_total[k]) - loo_baseline
        for lp in lps:
            if lp is not None:
                terms.append(-lp * advantage_k)
    return torch.stack(terms).mean() if terms else None


# ---------------------------------------------------------------------------
# Multiprocessing worker helpers (spawn-safe, no AppWorld in threads)
# ---------------------------------------------------------------------------

_WORKER_CTX: dict[str, Any] = {}


def _init_worker(cfg: dict[str, Any]) -> None:
    """Initialize per-process retriever, slot8 head, and LLM client."""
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
    slot8_head = Slot8Head(
        d_model=base_model.d_model,
        emb_dim=base_model.emb_dim,
        prior_temp=float(cfg.get("prior_temp", 1.0)),
    ).to(device)
    slot8_head.eval()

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
    _WORKER_CTX["slot8_head"] = slot8_head
    _WORKER_CTX["llm"] = llm
    _WORKER_CTX["appworld_root"] = cfg.get("appworld_root")


def _worker_run_task(job: dict[str, Any]) -> dict[str, Any]:
    """Run one rollout in a worker process with no_grad and return rewards/decisions."""
    try:
        set_seed(int(job["seed"]))
        device: torch.device = _WORKER_CTX["device"]
        base_retriever: OnlineStepRetriever = _WORKER_CTX["base_retriever"]
        slot8_head: Slot8Head = _WORKER_CTX["slot8_head"]
        llm: GeminiCodeClient = _WORKER_CTX["llm"]

        slot8_head.load_state_dict(job["slot8_head_state"])
        slot8_head.eval()
        if job.get("base_model_state") is not None:
            base_retriever.model.load_state_dict(job["base_model_state"])
            base_retriever.model.eval()

        rl_ret = RLOnlineRetriever(
            base_retriever,
            slot8_head,
            device,
            train_mode=bool(job["train_mode"]),
            grad_enabled=False,
        )
        t_sum, b_logs = run_rl_task(
            task_id=job["task_id"],
            retriever=rl_ret,
            llm=llm,
            experiment_name=job["experiment_name"],
            reward_type=job["reward_type"],
            reward_alpha=float(job["reward_alpha"]),
            reward_gamma=float(job.get("reward_gamma", 0.95)),
            max_steps=int(job["max_steps"]),
            appworld_root=_WORKER_CTX.get("appworld_root"),
        )
        block_rewards = [
            {"block_id": int(b.block_id), "reward": b.reward}
            for b in b_logs
        ]
        decisions = [
            e["decision"] for e in rl_ret.trajectory if e.get("decision") is not None
        ]
        return {
            "ok": True,
            "task_id": job["task_id"],
            "rollout_idx": int(job.get("rollout_idx", 0)),
            "task_summary": t_sum,
            "block_rewards": block_rewards,
            "decisions": decisions,
        }
    except Exception:
        return {
            "ok": False,
            "task_id": job["task_id"],
            "rollout_idx": int(job.get("rollout_idx", 0)),
            "error": traceback.format_exc(),
        }


# ---------------------------------------------------------------------------
# Evaluation (argmax policy, no gradient)
# ---------------------------------------------------------------------------

def evaluate_on_split(
    *,
    task_ids: list[str],
    base_retriever: OnlineStepRetriever,
    slot8_head: Slot8Head,
    llm: GeminiCodeClient,
    device: torch.device,
    experiment_name: str,
    max_steps: int = 12,
    appworld_root: str | None = None,
    executor: ProcessPoolExecutor | None = None,
    slot8_state_cpu: dict[str, Any] | None = None,
    base_state_cpu: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run sandbox on the given tasks with the argmax slot-8 policy."""
    slot8_head.eval()
    task_summaries: list[dict[str, Any]] = []

    if executor is not None:
        jobs = [
            {
                "task_id": tid,
                "rollout_idx": 0,
                "seed": 42 + idx,
                "train_mode": False,
                "experiment_name": f"{experiment_name}_{tid}",
                "reward_type": "binary",
                "reward_alpha": 1.0,
                "max_steps": max_steps,
                "slot8_head_state": slot8_state_cpu,
                "base_model_state": base_state_cpu,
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
            task_summaries.append(t_sum)
            print(
                f"  [eval {done_cnt}/{len(task_ids)}] {tid} -> "
                f"{'PASS' if t_sum['terminal_success'] else 'FAIL'}",
                flush=True,
            )
    else:
        rl_retriever = RLOnlineRetriever(
            base_retriever, slot8_head, device, train_mode=False
        )
        for idx, tid in enumerate(task_ids, start=1):
            print(f"  [eval {idx}/{len(task_ids)}] {tid} ...", flush=True)
            try:
                t_sum, _ = run_rl_task(
                    task_id=tid,
                    retriever=rl_retriever,
                    llm=llm,
                    experiment_name=f"{experiment_name}_{tid}",
                    reward_type="binary",
                    reward_alpha=1.0,
                    max_steps=max_steps,
                    appworld_root=appworld_root,
                )
            except Exception:
                print(f"  [eval ERROR] {tid}:", flush=True)
                traceback.print_exc()
                continue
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
    tot_blocks = sum(int(t.get("num_blocks", 0)) for t in task_summaries)
    tot_replaced = sum(int(t.get("slot8_replaced_blocks", 0)) for t in task_summaries)
    return {
        "num_tasks": n,
        "TGC": tgc_count / max(1, n),
        "TGC_count": f"{tgc_count}/{n}",
        "SGC": sgc_count / max(1, len(sc_groups)),
        "SGC_count": f"{sgc_count}/{len(sc_groups)}",
        "slot8_replace_rate": tot_replaced / max(1, tot_blocks),
    }


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Phase 2 REINFORCE training for AppWorld v2 slot-8 head."
    )
    p.add_argument(
        "--checkpoint",
        type=str,
        default=str(DEFAULT_CHECKPOINT),
        help="Path to Phase 1 best_model.pt",
    )
    p.add_argument(
        "--cache-path",
        type=str,
        default=str(DEFAULT_CACHE),
        help="Path to Qwen3-emb embeddings.npz",
    )
    p.add_argument(
        "--split-path",
        type=str,
        default=str(DEFAULT_SPLIT),
        help="Path to train90/dev57 split JSON",
    )
    p.add_argument("--run-name", type=str, required=True, help="Output run directory name")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Tasks per gradient update (episode batch)",
    )
    p.add_argument(
        "--reward-type",
        choices=["binary", "tiered", "rloo"],
        default="binary",
    )
    p.add_argument(
        "--reward-alpha",
        type=float,
        default=1.0,
        help="Weight on task_completion in tiered reward",
    )
    p.add_argument(
        "--reward-gamma",
        type=float,
        default=0.95,
        help="Discount factor for terminal reward broadcast in tiered reward",
    )
    p.add_argument(
        "--prior-temp",
        type=float,
        default=1.0,
        help="Temperature divisor on Phase 1 prior logits in Slot8Head",
    )
    p.add_argument(
        "--rloo-k",
        type=int,
        default=4,
        help="Rollouts per task for RLOO (default 4)",
    )
    p.add_argument(
        "--lr", type=float, default=1e-4, help="AdamW LR for slot-8 head"
    )
    p.add_argument(
        "--base-lr-ratio",
        type=float,
        default=0.1,
        help="LR for base model relative to head LR (default 0.1 → 1e-5)",
    )
    p.add_argument(
        "--freeze-base",
        action="store_true",
        default=False,
        help="Freeze Phase 1 base model, train slot-8 head only",
    )
    p.add_argument("--max-steps", type=int, default=12)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--provider", choices=["gemini", "sonnet"], default="sonnet"
    )
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--reasoning-effort", type=str, default=None)
    p.add_argument(
        "--data-store", type=str, default=str(DEFAULT_STORE)
    )
    p.add_argument(
        "--appworld-root", type=str, default=None,
        help="APPWORLD_ROOT for AppWorld sandbox",
    )
    p.add_argument(
        "--workers", type=int, default=1,
        help="Number of spawn worker processes for parallel rollout/eval",
    )
    p.add_argument(
        "--key-indices", type=str, default=None,
        help="Comma-separated API key indices (e.g. '0,1,2')",
    )
    p.add_argument(
        "--max-train-tasks", type=int, default=None,
        help="Optional cap on train tasks (for smoke tests only)",
    )
    p.add_argument(
        "--max-eval-tasks", type=int, default=None,
        help="Optional cap on eval tasks (for smoke tests only)",
    )
    p.add_argument(
        "--resume", action="store_true", default=False,
        help="Resume training from latest_ckpt.pt if present in run_dir",
    )
    return p.parse_args()


def _parse_key_indices(raw: str | None) -> list[int] | None:
    if not raw:
        return None
    out = [int(x.strip()) for x in raw.split(",") if x.strip()]
    return out or None


def _save_atomic(payload: dict[str, Any], target_path: Path) -> None:
    tmp_path = target_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target_path)


def _state_dict_cpu(module: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in module.state_dict().items()}


def main() -> None:  # noqa: C901
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)
    store = Path(args.data_store)
    if args.appworld_root:
        os.environ["APPWORLD_ROOT"] = args.appworld_root
    key_indices = _parse_key_indices(args.key_indices)

    # ---------------------------------------------------------------- Splits
    split_data = json.loads(Path(args.split_path).read_text(encoding="utf-8"))
    train_ids: list[str] = list(split_data["train_task_ids"])
    dev_ids: list[str] = list(split_data["dev_task_ids"])
    if args.max_train_tasks is not None:
        train_ids = train_ids[: args.max_train_tasks]
    if args.max_eval_tasks is not None:
        dev_ids = dev_ids[: args.max_eval_tasks]
    print(
        f"[Phase2] split: train={len(train_ids)} tasks, dev={len(dev_ids)} tasks "
        f"(workers={args.workers}, key_indices={key_indices})",
        flush=True,
    )

    # ---------------------------------------------------------------- Load Phase 1 checkpoint
    ckpt_p = Path(args.checkpoint)
    if not ckpt_p.exists():
        raise FileNotFoundError(f"Phase 1 checkpoint not found: {ckpt_p}")
    ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)
    base_model = FlatStepRetriever(**ckpt["model_config"]).to(device)
    base_model.load_state_dict(ckpt["model_state_dict"])
    base_model.train()
    print(
        f"[Phase2] Phase 1 checkpoint: {ckpt_p}  "
        f"(epoch={ckpt.get('epoch')}, d_model={base_model.d_model}, "
        f"emb_dim={base_model.emb_dim})",
        flush=True,
    )

    # ---------------------------------------------------------------- Slot-8 head
    slot8_head = Slot8Head(
        d_model=base_model.d_model,
        emb_dim=base_model.emb_dim,
        prior_temp=args.prior_temp,
    ).to(device)

    # ---------------------------------------------------------------- Build base OnlineStepRetriever
    # We load the retriever using the checkpoint, then replace its .model
    # reference with our trainable base_model so gradients flow through it.
    base_retriever = OnlineStepRetriever(
        mode="gru_full",
        checkpoint_path=ckpt_p,
        cache_path=Path(args.cache_path),
        data_store=store,
        appworld_data=DEFAULT_APPWORLD_DATA,
        device=args.device,
    )
    base_retriever.model = base_model  # live-replace with trainable copy

    # ---------------------------------------------------------------- Optimizer
    if args.freeze_base:
        for p in base_model.parameters():
            p.requires_grad_(False)
        optimizer = torch.optim.AdamW(slot8_head.parameters(), lr=args.lr)
        print("[Phase2] Base frozen; training slot-8 head only.", flush=True)
    else:
        optimizer = torch.optim.AdamW(
            [
                {"params": slot8_head.parameters(), "lr": args.lr},
                {"params": base_model.parameters(), "lr": args.lr * args.base_lr_ratio},
            ],
            weight_decay=1e-2,
        )
        print(
            f"[Phase2] Head lr={args.lr:.2e}, base lr={args.lr * args.base_lr_ratio:.2e}",
            flush=True,
        )

    # ---------------------------------------------------------------- LLM client
    from appworld_v2.llm_client import load_provider_key_pool  # noqa: PLC0415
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

    # ---------------------------------------------------------------- Output dir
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
                "phase1_epoch": int(ckpt.get("epoch", -1)),
                "train_task_ids": train_ids,
                "dev_task_ids": dev_ids,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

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
        base_model.load_state_dict(resumed["model_state_dict"])
        slot8_head.load_state_dict(resumed["slot8_head_state_dict"])
        optimizer.load_state_dict(resumed["optimizer_state_dict"])
        best_tgc_dev = float(resumed.get("best_tgc_dev", -1.0))
        best_epoch = int(resumed.get("best_epoch", -1))
        if resumed.get("phase") == "epoch_done":
            start_epoch = int(resumed["epoch"]) + 1
            resume_batch_start = 0
        else:
            start_epoch = int(resumed["epoch"])
            resume_batch_start = int(resumed.get("next_batch_start", 0))
            resume_shuffled = list(resumed.get("shuffled_ids", [])) or None
            resume_epoch_total_loss = float(resumed.get("epoch_total_loss", 0.0))
            resume_epoch_num_updates = int(resumed.get("epoch_num_updates", 0))
            resume_epoch_tgc_count = int(resumed.get("epoch_tgc_count", 0))
        print(
            f"[Phase2] Resumed from {latest_ckpt_path}: phase={resumed.get('phase')} "
            f"start_epoch={start_epoch} batch_start={resume_batch_start} best_tgc={best_tgc_dev:.4f}",
            flush=True,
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
            "prior_temp": args.prior_temp,
        }
        executor = ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=mp.get_context("spawn"),
            initializer=_init_worker,
            initargs=(worker_cfg,),
        )
        print(f"[Phase2] Started spawn ProcessPoolExecutor with {args.workers} workers.", flush=True)

    # ================================================================ Epoch loop
    try:
        for epoch in range(start_epoch, args.epochs + 1):
            print(
                f"\n{'='*70}\n[Phase2] Epoch {epoch}/{args.epochs}  "
                f"reward_type={args.reward_type}",
                flush=True,
            )
            base_model.train()
            slot8_head.train()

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
                batch_losses: list[torch.Tensor] = []
                batch_entries: list[list[Any]] = []
                batch_lps: list[list[torch.Tensor | None]] = []

                if executor is not None:
                    slot8_state_cpu = _state_dict_cpu(slot8_head)
                    base_state_cpu = None if args.freeze_base else _state_dict_cpu(base_model)
                    jobs: list[dict[str, Any]] = []
                    for task_i, tid in enumerate(batch_ids):
                        global_i = batch_start + task_i + 1
                        if args.reward_type == "rloo":
                            for k in range(args.rloo_k):
                                jobs.append(
                                    {
                                        "task_id": tid,
                                        "rollout_idx": k,
                                        "global_i": global_i,
                                        "seed": args.seed + epoch * 100000 + global_i * 1000 + k,
                                        "train_mode": True,
                                        "experiment_name": f"v2_p2_{args.run_name}_e{epoch}_{tid}_k{k}",
                                        "reward_type": "rloo",
                                        "reward_alpha": args.reward_alpha,
                                        "reward_gamma": args.reward_gamma,
                                        "max_steps": args.max_steps,
                                        "slot8_head_state": slot8_state_cpu,
                                        "base_model_state": base_state_cpu,
                                    }
                                )
                        else:
                            jobs.append(
                                {
                                    "task_id": tid,
                                    "rollout_idx": 0,
                                    "global_i": global_i,
                                    "seed": args.seed + epoch * 100000 + global_i,
                                    "train_mode": True,
                                    "experiment_name": f"v2_p2_{args.run_name}_e{epoch}_{tid}",
                                    "reward_type": args.reward_type,
                                    "reward_alpha": args.reward_alpha,
                                    "reward_gamma": args.reward_gamma,
                                    "max_steps": args.max_steps,
                                    "slot8_head_state": slot8_state_cpu,
                                    "base_model_state": base_state_cpu,
                                }
                            )

                    futures = [executor.submit(_worker_run_task, j) for j in jobs]
                    raw_results = [f.result() for f in futures]

                    if args.reward_type == "rloo":
                        by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
                        for r in raw_results:
                            by_task[r["task_id"]].append(r)
                        for tid in batch_ids:
                            all_logs_k: list[list[Any]] = []
                            all_lps_k: list[list[torch.Tensor | None]] = []
                            total_success = 0
                            for r in sorted(by_task.get(tid, []), key=lambda x: x["rollout_idx"]):
                                if not r.get("ok"):
                                    print(f"  [ERROR] RLOO k={r.get('rollout_idx')} {tid}:\n{r.get('error')}", flush=True)
                                    continue
                                t_sum_k = r["task_summary"]
                                if t_sum_k.get("terminal_success"):
                                    total_success += 1
                                b_stubs = [
                                    SimpleNamespace(block_id=b["block_id"], reward=b["reward"])
                                    for b in r["block_rewards"]
                                ]
                                traj = recompute_log_probs(
                                    base_retriever, slot8_head, r["decisions"], device
                                )
                                lps_k = _build_lp_list(b_stubs, traj)
                                all_logs_k.append(b_stubs)
                                all_lps_k.append(lps_k)
                            epoch_tgc_count += total_success
                            task_loss = compute_rloo_loss(all_logs_k, all_lps_k)
                            print(
                                f"  [ep{epoch}] task={tid} -> RLOO k={args.rloo_k} "
                                f"success={total_success}/{args.rloo_k}",
                                flush=True,
                            )
                            if task_loss is not None:
                                batch_losses.append(task_loss)
                    else:
                        for r in raw_results:
                            tid = r["task_id"]
                            if not r.get("ok"):
                                print(f"  [ERROR] task {tid}:\n{r.get('error')}", flush=True)
                                continue
                            t_sum = r["task_summary"]
                            if t_sum["terminal_success"]:
                                epoch_tgc_count += 1
                            b_stubs = [
                                SimpleNamespace(block_id=b["block_id"], reward=b["reward"])
                                for b in r["block_rewards"]
                            ]
                            traj = recompute_log_probs(
                                base_retriever, slot8_head, r["decisions"], device
                            )
                            lps = _build_lp_list(b_stubs, traj)
                            batch_entries.append(b_stubs)
                            batch_lps.append(lps)
                            r_sum = sum(b.reward for b in b_stubs if b.reward is not None)
                            tgc_flag = "PASS" if t_sum["terminal_success"] else "FAIL"
                            print(
                                f"  [ep{epoch}] task={tid} -> {tgc_flag} R={r_sum:.2f} "
                                f"blocks={t_sum['num_blocks']} secs={t_sum['seconds']:.1f}",
                                flush=True,
                            )
                            with progress_path.open("a", encoding="utf-8") as fp:
                                fp.write(
                                    json.dumps(
                                        {"epoch": epoch, "reward_sum": r_sum, **t_sum},
                                        ensure_ascii=False,
                                    ) + "\n"
                                )
                else:
                    for task_i, tid in enumerate(batch_ids):
                        global_i = batch_start + task_i + 1
                        print(
                            f"  [ep{epoch}] [{global_i}/{len(shuffled)}] task={tid} ...",
                            flush=True,
                        )

                        if args.reward_type == "rloo":
                            all_logs_k_seq: list[list[BlockLogEntry]] = []
                            all_lps_k_seq: list[list[torch.Tensor | None]] = []
                            total_success = 0

                            for k in range(args.rloo_k):
                                set_seed(args.seed + epoch * 100000 + global_i * 1000 + k)
                                rl_ret = RLOnlineRetriever(
                                    base_retriever, slot8_head, device, train_mode=True
                                )
                                try:
                                    t_sum_k, b_logs_k = run_rl_task(
                                        task_id=tid,
                                        retriever=rl_ret,
                                        llm=llm,
                                        experiment_name=(
                                            f"v2_p2_{args.run_name}_e{epoch}_{tid}_k{k}"
                                        ),
                                        reward_type="rloo",
                                        reward_alpha=args.reward_alpha,
                                        max_steps=args.max_steps,
                                        appworld_root=args.appworld_root,
                                    )
                                except Exception:
                                    print(f"  [ERROR] RLOO k={k} {tid}:", flush=True)
                                    traceback.print_exc()
                                    continue
                                if t_sum_k.get("terminal_success"):
                                    total_success += 1
                                lps_k = _build_lp_list(b_logs_k, rl_ret.trajectory)
                                all_logs_k_seq.append(b_logs_k)
                                all_lps_k_seq.append(lps_k)

                            epoch_tgc_count += total_success
                            task_loss = compute_rloo_loss(all_logs_k_seq, all_lps_k_seq)
                            print(
                                f"    -> RLOO k={args.rloo_k} "
                                f"success={total_success}/{args.rloo_k}",
                                flush=True,
                            )
                            if task_loss is not None:
                                batch_losses.append(task_loss)
                        else:
                            rl_ret = RLOnlineRetriever(
                                base_retriever, slot8_head, device, train_mode=True
                            )
                            try:
                                t_sum, b_logs = run_rl_task(
                                    task_id=tid,
                                    retriever=rl_ret,
                                    llm=llm,
                                    experiment_name=f"v2_p2_{args.run_name}_e{epoch}_{tid}",
                                    reward_type=args.reward_type,
                                    reward_alpha=args.reward_alpha,
                                    reward_gamma=args.reward_gamma,
                                    max_steps=args.max_steps,
                                    appworld_root=args.appworld_root,
                                )
                            except Exception:
                                print(f"  [ERROR] task {tid}:", flush=True)
                                traceback.print_exc()
                                continue

                            if t_sum["terminal_success"]:
                                epoch_tgc_count += 1

                            lps = _build_lp_list(b_logs, rl_ret.trajectory)
                            batch_entries.append(b_logs)
                            batch_lps.append(lps)

                            r_sum = sum(e.reward for e in b_logs if e.reward is not None)
                            tgc_flag = "PASS" if t_sum["terminal_success"] else "FAIL"
                            print(
                                f"    -> {tgc_flag} R={r_sum:.2f} "
                                f"blocks={t_sum['num_blocks']} "
                                f"secs={t_sum['seconds']:.1f}",
                                flush=True,
                            )
                            with progress_path.open("a", encoding="utf-8") as fp:
                                fp.write(
                                    json.dumps(
                                        {"epoch": epoch, "reward_sum": r_sum, **t_sum},
                                        ensure_ascii=False,
                                    ) + "\n"
                                )

                # Gradient step for the batch
                if args.reward_type != "rloo":
                    batch_loss_opt = compute_batch_reinforce_loss(batch_entries, batch_lps)
                    num_batch_tasks = len(batch_entries)
                else:
                    batch_loss_opt = torch.stack(batch_losses).mean() if batch_losses else None
                    num_batch_tasks = len(batch_losses)

                if batch_loss_opt is not None:
                    optimizer.zero_grad()
                    batch_loss = batch_loss_opt
                    if torch.isfinite(batch_loss):
                        batch_loss.backward()
                        torch.nn.utils.clip_grad_norm_(
                            list(slot8_head.parameters()) + list(base_model.parameters()),
                            max_norm=1.0,
                        )
                        optimizer.step()
                        epoch_total_loss += float(batch_loss.item())
                        epoch_num_updates += 1
                        print(
                            f"  [ep{epoch}] batch update "
                            f"loss={batch_loss.item():.4f} "
                            f"({num_batch_tasks} tasks)",
                            flush=True,
                        )
                    else:
                        print(
                            f"  [WARN] non-finite loss={batch_loss.item():.4f}; skip",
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
                        "model_state_dict": base_model.state_dict(),
                        "slot8_head_state_dict": slot8_head.state_dict(),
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
                f"\n[Phase2] Epoch {epoch} train: "
                f"mean_loss={mean_loss:.4f}  "
                f"train_TGC~{train_tgc:.3f}  "
                f"updates={epoch_num_updates}",
                flush=True,
            )

            # ---------------------------------------------------------------- Dev eval
            print(f"\n[Phase2] Dev57 eval (epoch {epoch}) ...", flush=True)
            base_model.eval()
            slot8_head.eval()

            dev_metrics = evaluate_on_split(
                task_ids=dev_ids,
                base_retriever=base_retriever,
                slot8_head=slot8_head,
                llm=llm,
                device=device,
                experiment_name=f"v2_p2_{args.run_name}_eval_e{epoch}",
                max_steps=args.max_steps,
                appworld_root=args.appworld_root,
                executor=executor,
                slot8_state_cpu=_state_dict_cpu(slot8_head) if executor is not None else None,
                base_state_cpu=(
                    None if (executor is None or args.freeze_base) else _state_dict_cpu(base_model)
                ),
            )
            tgc_dev = float(dev_metrics["TGC"])

            print(
                f"[Phase2] Dev57 epoch {epoch}: "
                f"TGC={tgc_dev:.4f} ({dev_metrics['TGC_count']})  "
                f"SGC={dev_metrics['SGC']:.4f}  "
                f"slot8_replace_rate={dev_metrics.get('slot8_replace_rate', 0.0):.3f}",
                flush=True,
            )

            # Log via openscience_track
            ot.log(
                {
                    "TGC_dev57": tgc_dev,
                    "SGC_dev57": float(dev_metrics["SGC"]),
                    "train_mean_loss": mean_loss,
                    "train_tgc_approx": train_tgc,
                },
                step=epoch,
            )

            # Persist eval log
            with eval_log_path.open("a", encoding="utf-8") as ef:
                ef.write(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "dev_metrics": dev_metrics,
                            "mean_train_loss": mean_loss,
                            "train_tgc_approx": train_tgc,
                        },
                        ensure_ascii=False,
                    ) + "\n"
                )

            ckpt_payload = {
                "model_state_dict": base_model.state_dict(),
                "slot8_head_state_dict": slot8_head.state_dict(),
                "model_config": ckpt["model_config"],
                "epoch": epoch,
                "TGC_dev57": tgc_dev,
                "dev_metrics": dev_metrics,
                "args": vars(args),
            }
            epoch_ckpt_path = run_dir / f"epoch_{epoch}.pt"
            torch.save(ckpt_payload, epoch_ckpt_path)

            # Save best checkpoint (gate on TGC)
            if tgc_dev > best_tgc_dev:
                best_tgc_dev = tgc_dev
                best_epoch = epoch
                torch.save(ckpt_payload, best_ckpt_path)
                print(
                    f"[Phase2] *** Best TGC_dev57={tgc_dev:.4f} epoch {epoch} → {best_ckpt_path}",
                    flush=True,
                )

            _save_atomic(
                {
                    "phase": "epoch_done",
                    "epoch": epoch,
                    "next_batch_start": 0,
                    "shuffled_ids": [],
                    "epoch_total_loss": 0.0,
                    "epoch_num_updates": 0,
                    "epoch_tgc_count": 0,
                    "model_state_dict": base_model.state_dict(),
                    "slot8_head_state_dict": slot8_head.state_dict(),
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

    # ---------------------------------------------------------------- Done
    print(
        f"\n[Phase2] Done. Best TGC_dev57={best_tgc_dev:.4f} at epoch {best_epoch}.",
        flush=True,
    )
    print(f"[Phase2] Outputs → {run_dir}", flush=True)


if __name__ == "__main__":
    main()
