#!/Users/a1234/Documents/ChatGPT/ACL2027cheking/external/SAGE/.venv-local/bin/python3
"""AppWorld v2 Phase 2 End-to-End Unified Retrieval + Causal RL.

Unifies Phase 1 (FlatStepRetriever GRU) and Phase 2 (MultiSlotGuidedHead) into
a single full-catalog (451-way) scoring model:

  s1_fused = s1_gru(state, api) + clamp(sem_beta, 0, 20) * cos(q_emb, api_emb)
  logits   = head(state, all_apis, online_feats, prior=s1_fused, seen_mask)

Key features:
1. Removes the Top-32 hard cutoff so long-tail / zero-shot APIs (ranked 33-136)
   can receive direct ranking & RL gradients back into the Phase-1 GRU.
2. Preserves frozen Qwen3-Embedding-0.6B semantic fallback (`sem_beta`) so
   zero-frequency APIs are not suppressed by Phase-1 cross-entropy.
3. Reference-anchored per-task baseline (`r_term - r_term_ref[task_id]`) to
   eliminate cross-task difficulty bias with 1x rollout cost.
4. Four-term joint loss: causal Plackett-Luce RL + KL to initial ref snapshot
   + full-catalog pairwise ranking loss (both `logits` & `s1_fused`)
   + offline train90 SFT cross-entropy anchor (`sft_anchor_loss`).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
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

APPWORLD_SRC = ROOT / "external" / "SAGE" / "appworld" / "src"
if str(APPWORLD_SRC) not in sys.path:
    sys.path.insert(0, str(APPWORLD_SRC))

from appworld_v2.dataset import DynamicStepDataset  # noqa: E402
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
# Unified End-to-End Model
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


class UnifiedE2EModel(nn.Module):
    """Full-catalog (451-way) unified Phase-1 + Phase-2 end-to-end model."""

    def __init__(
        self,
        base_model: FlatStepRetriever,
        init_sem_beta: float = 2.0,
        prior_temp: float = 1.0,
        seen_penalty: float = 5.0,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.sem_beta = nn.Parameter(torch.tensor(float(init_sem_beta), dtype=torch.float32))
        self.head = MultiSlotGuidedHead(
            d_model=base_model.d_model,
            emb_dim=base_model.emb_dim,
            prior_temp=prior_temp,
            seen_penalty=seen_penalty,
        )

    def configure_trainable(self, freeze_base: bool = False) -> None:
        """Freeze api_proj & logit_scale always; optionally freeze all of base_model."""
        for p in self.parameters():
            p.requires_grad_(True)
        # Always freeze Phase-1 API catalog projection & temperature scale
        for p in self.base_model.api_proj.parameters():
            p.requires_grad_(False)
        self.base_model.logit_scale.requires_grad_(False)

        if freeze_base:
            for p in self.base_model.parameters():
                p.requires_grad_(False)

    def score_s1_fused(
        self,
        task_vecs: torch.Tensor,          # [B, emb_dim]
        hist_api_vecs: torch.Tensor,      # [B, L, emb_dim]
        hist_ret_vecs: torch.Tensor,      # [B, L, 71]
        hist_lens: torch.Tensor,          # [B]
        all_api_vecs: torch.Tensor,       # [N_api, emb_dim]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute Phase-1 state, raw s1, and semantic-fallback-fused s1_fused."""
        state_vec = self.base_model.encode_state(
            task_vecs, hist_api_vecs, hist_ret_vecs, hist_lens
        )
        cand_all = F.normalize(self.base_model.api_proj(all_api_vecs), dim=-1)
        scale = self.base_model.logit_scale.exp().clamp(max=100.0)
        s1 = (state_vec @ cand_all.T) * scale           # [B, N_api]
        sem = task_vecs @ all_api_vecs.T                # [B, N_api]
        beta = self.sem_beta.clamp(0.0, 8.0)
        s1_fused = s1 + beta * sem
        return state_vec, s1, s1_fused

    def score_all(
        self,
        task_vecs: torch.Tensor,          # [B, emb_dim]
        hist_api_vecs: torch.Tensor,      # [B, L, emb_dim]
        hist_ret_vecs: torch.Tensor,      # [B, L, 71]
        hist_lens: torch.Tensor,          # [B]
        all_api_vecs: torch.Tensor,       # [N_api, emb_dim]
        feats_5: torch.Tensor,            # [B, N_api, 5]
        seen_mask: torch.Tensor,          # [B, N_api]
    ) -> dict[str, torch.Tensor]:
        state_vec, s1, s1_fused = self.score_s1_fused(
            task_vecs, hist_api_vecs, hist_ret_vecs, hist_lens, all_api_vecs
        )
        sem = task_vecs @ all_api_vecs.T                # [B, N_api]
        # Keep feat[0] = s1 / 20.0 to match warm-started head input distribution
        feat0 = (s1 / 20.0).unsqueeze(-1)
        feats_all = torch.cat([feat0, feats_5], dim=-1)  # [B, N_api, 6]
        cand_exp = all_api_vecs.unsqueeze(0).expand(task_vecs.size(0), -1, -1)
        logits_all, base_logits_all = self.head(
            state_vec, cand_exp, feats_all, s1_fused, seen_mask
        )
        return {
            "state_vec": state_vec,
            "s1": s1,
            "sem": sem,
            "s1_fused": s1_fused,
            "logits_all": logits_all,
            "base_logits_all": base_logits_all,
        }


# ---------------------------------------------------------------------------
# Full-Catalog End-to-End Online Retriever
# ---------------------------------------------------------------------------

class E2EMultiSlotRetriever:
    """Full-catalog (451-way) online retriever with Plackett-Luce exploration."""

    def __init__(
        self,
        base_retriever: OnlineStepRetriever,
        e2e_model: UnifiedE2EModel,
        device: torch.device,
        *,
        anchor_k: int = 4,
        sample_pool_k: int = 64,
        sem_pool_k: int = 16,
        sem_dedicated_slot: bool = False,
        sem_ondemand_slot9: bool = False,
        train_mode: bool = True,
        grad_enabled: bool | None = None,
    ) -> None:
        self.base = base_retriever
        self.model = e2e_model
        self.device = device
        self.anchor_k = int(anchor_k)
        self.sample_pool_k = int(sample_pool_k)
        self.sem_pool_k = int(sem_pool_k)
        self.sem_dedicated_slot = bool(sem_dedicated_slot)
        self.sem_ondemand_slot9 = bool(sem_ondemand_slot9)
        self.train_mode = train_mode
        self.grad_enabled = train_mode if grad_enabled is None else grad_enabled
        self._block_counter = 0
        self.seen_counts: dict[str, int] = {}
        self.called_counts: dict[str, int] = {}
        self.last_failed: dict[str, bool] = {}
        self.last_app: str | None = None
        self.need_sem_fallback: bool = False
        self.slot9_triggers: int = 0
        self.trajectory: list[dict[str, Any]] = []

    def reset(self, task_id: str) -> None:
        self.base.reset(task_id)
        self._block_counter = 0
        self.seen_counts = {}
        self.called_counts = {}
        self.last_failed = {}
        self.last_app = None
        self.need_sem_fallback = False
        self.slot9_triggers = 0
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
            api_id, input_kwargs, response, success=success, error_type=error_type
        )
        if rec is not None:
            self.called_counts[api_id] = self.called_counts.get(api_id, 0) + 1
            self.last_failed[api_id] = not success
            self.last_app = api_id.split(".", 1)[0]
        return rec

    def format_docs(self, api_ids: list[str]) -> str:
        return self.base.format_docs(api_ids)

    def _build_all_online_features(self) -> tuple[np.ndarray, np.ndarray]:
        n_api = len(self.base.api_ids)
        feats_5 = np.zeros((n_api, 5), dtype=np.float32)
        seen_mask = np.zeros((n_api,), dtype=np.float32)
        for i, api in enumerate(self.base.api_ids):
            sc = self.seen_counts.get(api, 0)
            cc = self.called_counts.get(api, 0)
            lf = 1.0 if self.last_failed.get(api, False) else 0.0
            app = api.split(".", 1)[0]
            same_app = 1.0 if (self.last_app is not None and app == self.last_app) else 0.0
            feats_5[i, 0] = min(1.0, float(sc) / 3.0)
            feats_5[i, 1] = 1.0 if sc == 0 else 0.0
            feats_5[i, 2] = min(1.0, float(cc) / 3.0)
            feats_5[i, 3] = lf
            feats_5[i, 4] = same_app
            seen_mask[i] = 1.0 if sc > 0 else 0.0
        return feats_5, seen_mask

    def retrieve(self, top_k: int = 8) -> dict[str, Any]:
        block_id = self._block_counter
        self._block_counter += 1

        task_id = str(self.base.current_task_id)
        t_idx = self.base.task_id_to_idx[task_id]
        task_vec_t = torch.from_numpy(
            self.base.task_vecs_np[t_idx: t_idx + 1]
        ).to(self.device)

        api_vecs = self.base.all_api_vecs
        emb_dim = api_vecs.size(1)
        recent = self.base.history_events[-256:]
        cur_l = len(recent)
        hist_lens = torch.tensor([cur_l], dtype=torch.long, device=self.device)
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

        feats_5_np, seen_np = self._build_all_online_features()
        feats_5_t = torch.from_numpy(feats_5_np).unsqueeze(0).to(self.device)
        seen_t = torch.from_numpy(seen_np).unsqueeze(0).to(self.device)

        with torch.set_grad_enabled(self.grad_enabled):
            out = self.model.score_all(
                task_vec_t, h_api, h_ret, hist_lens, api_vecs, feats_5_t, seen_t
            )
            s1_1d = out["s1"].squeeze(0)               # [451]
            sem_1d = out["sem"].squeeze(0)             # [451]
            logits_1d = out["logits_all"].squeeze(0)   # [451]

            ak = min(self.anchor_k, top_k, logits_1d.size(0))
            # Fix 1: anchor slots strictly follow pure Phase-1 dynamic score s1
            anchor_indices = torch.topk(s1_1d, k=ak).indices.tolist()
            explore_k = top_k - ak

            chosen_global: list[int] = []
            pool_indices: list[int] = []
            chosen_pool_local: list[int] = []

            if explore_k > 0:
                if self.sem_dedicated_slot and (not self.train_mode):
                    # 7+1 zero-pollution dedicated semantic fallback slot:
                    # Keep slots 1..7 strictly identical to single-channel s1+head ranking,
                    # and dedicate slot 8 to the highest-scoring unseen API from Top-K(sem).
                    s1_top = torch.topk(s1_1d, k=min(32, s1_1d.size(0))).indices.tolist()
                    anchor_set = set(anchor_indices)
                    seen_pool: set[int] = set()
                    for gi in s1_top:
                        if gi not in anchor_set and gi not in seen_pool:
                            seen_pool.add(gi)
                            pool_indices.append(gi)
                    if len(pool_indices) < explore_k:
                        for gi in torch.topk(logits_1d, k=logits_1d.size(0)).indices.tolist():
                            if gi not in anchor_set and gi not in seen_pool:
                                seen_pool.add(gi)
                                pool_indices.append(gi)
                                if len(pool_indices) >= explore_k:
                                    break

                    pool_idx_t = torch.tensor(pool_indices, dtype=torch.long, device=self.device)
                    pool_logits = logits_1d[pool_idx_t].clone()
                    top_loc_all = torch.topk(
                        pool_logits, k=min(explore_k, pool_logits.size(0))
                    ).indices.tolist()
                    base_chosen = [int(pool_indices[li]) for li in top_loc_all]

                    if explore_k >= 1 and self.sem_pool_k > 0:
                        prefix = base_chosen[: explore_k - 1]
                        prefix_set = anchor_set | set(prefix)
                        sk = min(max(0, self.sem_pool_k), sem_1d.size(0))
                        sem_top = torch.topk(sem_1d, k=sk).indices.tolist() if sk > 0 else []
                        sem_pick: int | None = None
                        for gi in sem_top:
                            if gi in prefix_set:
                                continue
                            api_id = self.base.api_ids[gi]
                            if self.seen_counts.get(api_id, 0) > 0:
                                continue
                            sem_pick = int(gi)
                            break
                        if sem_pick is not None:
                            chosen_global = prefix + [sem_pick]
                        else:
                            chosen_global = base_chosen
                    else:
                        chosen_global = base_chosen
                elif self.sem_ondemand_slot9 and (not self.train_mode):
                    # On-demand Slot-9 semantic fallback:
                    # Keep slots 1..8 strictly identical to single-channel s1+head ranking,
                    # and append a 9th unseen semantic fallback slot ONLY when error/stall occurs.
                    s1_top = torch.topk(s1_1d, k=min(32, s1_1d.size(0))).indices.tolist()
                    anchor_set = set(anchor_indices)
                    seen_pool: set[int] = set()
                    for gi in s1_top:
                        if gi not in anchor_set and gi not in seen_pool:
                            seen_pool.add(gi)
                            pool_indices.append(gi)
                    if len(pool_indices) < explore_k:
                        for gi in torch.topk(logits_1d, k=logits_1d.size(0)).indices.tolist():
                            if gi not in anchor_set and gi not in seen_pool:
                                seen_pool.add(gi)
                                pool_indices.append(gi)
                                if len(pool_indices) >= explore_k:
                                    break

                    pool_idx_t = torch.tensor(pool_indices, dtype=torch.long, device=self.device)
                    pool_logits = logits_1d[pool_idx_t].clone()
                    top_loc = torch.topk(pool_logits, k=min(explore_k, pool_logits.size(0))).indices.tolist()
                    chosen_global = [int(pool_indices[li]) for li in top_loc]

                    if self.need_sem_fallback and self.sem_pool_k > 0:
                        top8_set = anchor_set | set(chosen_global)
                        sk = min(max(0, self.sem_pool_k), sem_1d.size(0))
                        sem_top = torch.topk(sem_1d, k=sk).indices.tolist() if sk > 0 else []
                        for gi in sem_top:
                            if gi in top8_set:
                                continue
                            api_id = self.base.api_ids[gi]
                            if self.seen_counts.get(api_id, 0) > 0:
                                continue
                            chosen_global.append(int(gi))
                            self.slot9_triggers += 1
                            break
                else:
                    # Fix 2: dual-channel high-purity exploration pool Top-32(s1) U Top-sem_pool_k(sem) \ anchors
                    s1_top = torch.topk(s1_1d, k=min(32, s1_1d.size(0))).indices.tolist()
                    sk = min(max(0, self.sem_pool_k), sem_1d.size(0))
                    sem_top = torch.topk(sem_1d, k=sk).indices.tolist() if sk > 0 else []
                    anchor_set = set(anchor_indices)
                    seen_pool: set[int] = set()
                    for gi in s1_top + sem_top:
                        if gi not in anchor_set and gi not in seen_pool:
                            seen_pool.add(gi)
                            pool_indices.append(gi)
                    if len(pool_indices) < explore_k:
                        for gi in torch.topk(logits_1d, k=logits_1d.size(0)).indices.tolist():
                            if gi not in anchor_set and gi not in seen_pool:
                                seen_pool.add(gi)
                                pool_indices.append(gi)
                                if len(pool_indices) >= explore_k:
                                    break

                    pool_idx_t = torch.tensor(pool_indices, dtype=torch.long, device=self.device)
                    pool_logits = logits_1d[pool_idx_t].clone()
                    if self.train_mode:
                        for _ in range(explore_k):
                            dist = torch.distributions.Categorical(logits=pool_logits)
                            loc_t = dist.sample()
                            loc_i = int(loc_t.item())
                            chosen_pool_local.append(loc_i)
                            chosen_global.append(int(pool_indices[loc_i]))
                            pool_logits[loc_i] = -1e9
                    else:
                        top_loc = torch.topk(pool_logits, k=min(explore_k, pool_logits.size(0))).indices.tolist()
                        chosen_global = [int(pool_indices[li]) for li in top_loc]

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
                    "feats_5": feats_5_np,
                    "seen_mask": seen_np,
                    "anchor_indices": anchor_indices,
                    "pool_indices": pool_indices,
                    "chosen_pool_local_indices": chosen_pool_local,
                    "chosen_global_indices": chosen_global,
                    "chosen_apis": [self.base.api_ids[gi] for gi in chosen_global],
                }
            )

        anchor_apis = [self.base.api_ids[gi] for gi in anchor_indices]
        explored_apis = [self.base.api_ids[gi] for gi in chosen_global]
        top8 = anchor_apis + explored_apis
        for api in top8:
            self.seen_counts[api] = self.seen_counts.get(api, 0) + 1

        return {
            "top_k_apis": top8,
            "anchor_apis": anchor_apis,
            "explored_apis": explored_apis,
        }


# ---------------------------------------------------------------------------
# Sandbox runner + Reference-Anchored Causal Attribution
# ---------------------------------------------------------------------------

def _extract_python_code(text: str) -> str:
    matches = CODE_BLOCK_RE.findall(text or "")
    return matches[0].strip() if matches else (text or "").strip()


def run_e2e_task(
    *,
    task_id: str,
    retriever: E2EMultiSlotRetriever,
    llm: GeminiCodeClient,
    experiment_name: str,
    r_term_ref: float = 0.0,
    reward_gamma: float = 0.95,
    max_steps: int = 12,
    appworld_root: str | None = None,
) -> dict[str, Any]:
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
        prev_called_biz: set[str] = set()

        for block_id in range(max_steps):
            ret = retriever.retrieve(top_k=8)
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
            any_err = (
                any(not ev["success"] for ev in executed_summaries)
                or ("Traceback" in exec_output)
                or ("Error:" in exec_output)
            )
            stalled = (len(uniq_biz_called) == 0) or all(a in prev_called_biz for a in uniq_biz_called)
            had_miss = len(miss_apis) > 0
            retriever.need_sem_fallback = bool(any_err or stalled or had_miss)
            prev_called_biz.update(uniq_biz_called)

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

    n_blocks = len(block_records)
    r_term = (1.0 if terminal_success else 0.0) + 0.5 * (pass_count / max(1, total_count))
    delta_r_term = r_term - float(r_term_ref)

    last_ok_block: dict[str, int] = {}
    last_err_block: dict[str, int] = {}
    for bid, br in enumerate(block_records):
        for api in br["ok_apis"]:
            last_ok_block[api] = bid
        for api in br["err_apis"]:
            last_err_block[api] = bid

    api_to_idx = retriever.base.api_id_to_idx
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
                r_slot = 1.0 * used_ok + 0.2 * used_err + miss_pen + disc * 1.0 * delta_r_term
            else:
                r_slot = miss_pen + disc * 0.15 * delta_r_term
            slot_rewards.append(float(r_slot))

        anchor_set = set(dec["anchor_indices"])
        pos_global_indices = [
            api_to_idx[api]
            for api, ok_bid in last_ok_block.items()
            if ok_bid >= bid and api in api_to_idx and api_to_idx[api] not in anchor_set
        ]
        # All ok APIs (including anchors) for Phase-1 s1_fused full-catalog supervision
        pos_s1_global_indices = [
            api_to_idx[api]
            for api, ok_bid in last_ok_block.items()
            if ok_bid >= bid and api in api_to_idx
        ]
        dec_copy = dict(dec)
        dec_copy["slot_rewards"] = slot_rewards
        dec_copy["pos_global_indices"] = pos_global_indices
        dec_copy["pos_s1_global_indices"] = pos_s1_global_indices
        decisions_out.append(dec_copy)

    cov_vals = [b["cov"] for b in block_records if b["cov"] is not None]
    first_vals = [1.0 if b["first_hit"] else 0.0 for b in block_records if b["first_hit"] is not None]
    task_summary = {
        "task_id": task_id,
        "scenario_id": task_id.split("_")[0],
        "terminal_success": terminal_success,
        "unit_pass_count": pass_count,
        "unit_total_count": total_count,
        "r_term": r_term,
        "r_term_ref": float(r_term_ref),
        "num_blocks": n_blocks,
        "total_biz_calls": sum(b["num_biz_calls"] for b in block_records),
        "explored_used_cnt": explored_used_cnt,
        "explored_total_cnt": explored_total_cnt,
        "slot9_triggers": int(getattr(retriever, "slot9_triggers", 0)),
        "mean_block_tool_coverage": float(sum(cov_vals) / len(cov_vals)) if cov_vals else None,
        "mean_block_first_api_hit": float(sum(first_vals) / len(first_vals)) if first_vals else None,
        "prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "seconds": round(time.monotonic() - t_task0, 2),
    }
    return {"task_summary": task_summary, "decisions": decisions_out}


# ---------------------------------------------------------------------------
# End-to-End 4-Term Joint Loss
# ---------------------------------------------------------------------------

def _sample_sft_anchor_loss(
    e2e_model: UnifiedE2EModel,
    base_retriever: OnlineStepRetriever,
    sft_samples: list[dict[str, Any]],
    sft_batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Offline train90 cross-entropy anchor on s1_fused to prevent forgetting."""
    if not sft_samples or sft_batch_size <= 0:
        return torch.tensor(0.0, device=device)

    chosen = random.sample(sft_samples, min(sft_batch_size, len(sft_samples)))
    api_vecs = base_retriever.all_api_vecs
    emb_dim = api_vecs.size(1)

    t_vecs = torch.from_numpy(
        np.stack([base_retriever.task_vecs_np[base_retriever.task_id_to_idx[s["task_id"]]] for s in chosen], axis=0)
    ).to(device)
    labels = torch.tensor(
        [base_retriever.api_id_to_idx[s["label"]] for s in chosen],
        dtype=torch.long,
        device=device,
    )

    lens = [min(256, len(s["history"])) for s in chosen]
    max_l = max(lens) if lens else 0
    hist_lens = torch.tensor(lens, dtype=torch.long, device=device)
    bsz = len(chosen)
    if max_l == 0:
        h_api = torch.zeros((bsz, 0, emb_dim), dtype=torch.float32, device=device)
        h_ret = torch.zeros((bsz, 0, 71), dtype=torch.float32, device=device)
    else:
        h_api = torch.zeros((bsz, max_l, emb_dim), dtype=torch.float32, device=device)
        h_ret = torch.zeros((bsz, max_l, 71), dtype=torch.float32, device=device)
        for bi, s in enumerate(chosen):
            hist = s["history"][-256:]
            if not hist:
                continue
            idxs_t = torch.tensor(
                [base_retriever.api_id_to_idx[ev["api_id"]] for ev in hist],
                dtype=torch.long,
                device=device,
            )
            h_api[bi, : len(hist)] = api_vecs[idxs_t]
            ret_np = np.stack(
                [encode_return_features_vec(ev.get("return_features")) for ev in hist],
                axis=0,
            )
            h_ret[bi, : len(hist)] = torch.from_numpy(ret_np).to(device)

    _, s1, _ = e2e_model.score_s1_fused(t_vecs, h_api, h_ret, hist_lens, api_vecs)
    return F.cross_entropy(s1, labels)


def compute_e2e_batch_loss(
    base_retriever: OnlineStepRetriever,
    e2e_model: UnifiedE2EModel,
    ref_model: UnifiedE2EModel,
    all_decisions: list[dict[str, Any]],
    sft_samples: list[dict[str, Any]],
    device: torch.device,
    *,
    kl_coef: float = 0.15,
    entropy_coef: float = 0.01,
    aux_rank_coef: float = 0.4,
    sft_coef: float = 0.2,
    sft_batch_size: int = 64,
) -> tuple[torch.Tensor | None, dict[str, float]]:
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

        feats_5_t = torch.from_numpy(np.asarray(dec["feats_5"], dtype=np.float32)).unsqueeze(0).to(device)
        seen_t = torch.from_numpy(np.asarray(dec["seen_mask"], dtype=np.float32)).unsqueeze(0).to(device)

        out = e2e_model.score_all(task_vec_t, h_api, h_ret, hist_lens, api_vecs, feats_5_t, seen_t)
        logits_all = out["logits_all"].squeeze(0)   # [451]
        s1 = out["s1"].squeeze(0)                   # [451]

        with torch.no_grad():
            ref_out = ref_model.score_all(task_vec_t, h_api, h_ret, hist_lens, api_vecs, feats_5_t, seen_t)
            ref_logits_all = ref_out["logits_all"].squeeze(0)

        pool_idx_t = torch.tensor(dec["pool_indices"], dtype=torch.long, device=device)
        pool_logits = logits_all[pool_idx_t]
        ref_pool_logits = ref_logits_all[pool_idx_t]

        valid_mask = torch.ones(pool_logits.size(0), dtype=torch.bool, device=device)
        for chosen_loc, r_slot in zip(dec["chosen_pool_local_indices"], dec["slot_rewards"]):
            masked_logits = pool_logits.masked_fill(~valid_mask, -1e9)
            masked_ref = ref_pool_logits.masked_fill(~valid_mask, -1e9)

            log_p = F.log_softmax(masked_logits, dim=-1)
            log_q = F.log_softmax(masked_ref, dim=-1)
            p = torch.exp(log_p)

            adv = (float(r_slot) - r_mean) / (r_std + 1e-6) if r_std >= 1e-6 else 0.0
            rl_terms.append(-log_p[int(chosen_loc)] * adv)

            ent_step = -(torch.where(valid_mask, p * log_p, torch.zeros_like(p))).sum()
            kl_step = (torch.where(valid_mask, p * (log_p - log_q), torch.zeros_like(p))).sum()
            ent_terms.append(ent_step)
            kl_terms.append(kl_step)

            valid_mask = valid_mask.clone()
            valid_mask[int(chosen_loc)] = False

        # Full-catalog pairwise ranking loss on both logits_all and pure s1
        if aux_rank_coef > 0:
            pos_g = dec.get("pos_global_indices") or []
            if pos_g:
                pos_set = set(pos_g)
                # Top-32 hard negatives from logits_all
                top_all = torch.topk(logits_all, k=min(40, logits_all.size(0))).indices.tolist()
                neg_g = [gi for gi in top_all if gi not in pos_set][:32]
                if neg_g:
                    p_sc = logits_all[torch.tensor(pos_g, dtype=torch.long, device=device)]
                    n_sc = logits_all[torch.tensor(neg_g, dtype=torch.long, device=device)]
                    aux_terms.append(F.softplus(n_sc.unsqueeze(0) - p_sc.unsqueeze(1) + 1.0).mean())

            pos_s1 = dec.get("pos_s1_global_indices") or []
            if pos_s1 and s1.requires_grad:
                pos_s1_set = set(pos_s1)
                top_s1 = torch.topk(s1, k=min(40, s1.size(0))).indices.tolist()
                neg_s1 = [gi for gi in top_s1 if gi not in pos_s1_set][:32]
                if neg_s1:
                    p_s1 = s1[torch.tensor(pos_s1, dtype=torch.long, device=device)]
                    n_s1 = s1[torch.tensor(neg_s1, dtype=torch.long, device=device)]
                    aux_terms.append(F.softplus(n_s1.unsqueeze(0) - p_s1.unsqueeze(1) + 1.0).mean())

    rl_loss = torch.stack(rl_terms).mean()
    kl_loss = torch.stack(kl_terms).mean()
    ent_loss = torch.stack(ent_terms).mean()
    aux_loss = torch.stack(aux_terms).mean() if aux_terms else torch.tensor(0.0, device=device)
    sft_loss = (
        _sample_sft_anchor_loss(e2e_model, base_retriever, sft_samples, sft_batch_size, device)
        if sft_coef > 0
        else torch.tensor(0.0, device=device)
    )

    total_loss = (
        rl_loss
        + kl_coef * kl_loss
        - entropy_coef * ent_loss
        + aux_rank_coef * aux_loss
        + sft_coef * sft_loss
    )
    stats = {
        "rl_loss": float(rl_loss.item()),
        "kl_loss": float(kl_loss.item()),
        "entropy": float(ent_loss.item()),
        "aux_rank_loss": float(aux_loss.item()),
        "sft_loss": float(sft_loss.item()),
        "mean_slot_reward": r_mean,
        "sem_beta": float(e2e_model.sem_beta.clamp(0.0, 8.0).item()),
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

    e2e_model = UnifiedE2EModel(
        base_model=base_model,
        init_sem_beta=float(cfg["init_sem_beta"]),
        prior_temp=float(cfg["prior_temp"]),
        seen_penalty=float(cfg["seen_penalty"]),
    ).to(device)
    e2e_model.eval()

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
    _WORKER_CTX["e2e_model"] = e2e_model
    _WORKER_CTX["llm"] = llm
    _WORKER_CTX["anchor_k"] = int(cfg["anchor_k"])
    _WORKER_CTX["sample_pool_k"] = int(cfg["sample_pool_k"])
    _WORKER_CTX["sem_pool_k"] = int(cfg["sem_pool_k"])
    _WORKER_CTX["sem_dedicated_slot"] = bool(cfg.get("sem_dedicated_slot", False))
    _WORKER_CTX["sem_ondemand_slot9"] = bool(cfg.get("sem_ondemand_slot9", False))
    _WORKER_CTX["appworld_root"] = cfg.get("appworld_root")


def _worker_run_task(job: dict[str, Any]) -> dict[str, Any]:
    try:
        set_seed(int(job["seed"]))
        device: torch.device = _WORKER_CTX["device"]
        base_retriever: OnlineStepRetriever = _WORKER_CTX["base_retriever"]
        e2e_model: UnifiedE2EModel = _WORKER_CTX["e2e_model"]
        llm: GeminiCodeClient = _WORKER_CTX["llm"]

        e2e_model.load_state_dict(job["e2e_state"])
        e2e_model.eval()

        ret = E2EMultiSlotRetriever(
            base_retriever,
            e2e_model,
            device,
            anchor_k=_WORKER_CTX["anchor_k"],
            sample_pool_k=_WORKER_CTX["sample_pool_k"],
            sem_pool_k=_WORKER_CTX["sem_pool_k"],
            sem_dedicated_slot=_WORKER_CTX["sem_dedicated_slot"],
            sem_ondemand_slot9=_WORKER_CTX["sem_ondemand_slot9"],
            train_mode=bool(job["train_mode"]),
            grad_enabled=False,
        )
        out = run_e2e_task(
            task_id=job["task_id"],
            retriever=ret,
            llm=llm,
            experiment_name=job["experiment_name"],
            r_term_ref=float(job.get("r_term_ref", 0.0)),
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

def evaluate_on_split(
    *,
    task_ids: list[str],
    base_retriever: OnlineStepRetriever,
    e2e_model: UnifiedE2EModel,
    llm: GeminiCodeClient,
    device: torch.device,
    experiment_name: str,
    anchor_k: int = 4,
    sample_pool_k: int = 64,
    sem_pool_k: int = 16,
    sem_dedicated_slot: bool = False,
    sem_ondemand_slot9: bool = False,
    max_steps: int = 12,
    appworld_root: str | None = None,
    executor: ProcessPoolExecutor | None = None,
    e2e_state_cpu: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    e2e_model.eval()
    task_summaries: list[dict[str, Any]] = []

    if executor is not None:
        jobs = [
            {
                "task_id": tid,
                "seed": 42 + idx,
                "train_mode": False,
                "experiment_name": f"{experiment_name}_{tid}",
                "r_term_ref": 0.0,
                "reward_gamma": 0.95,
                "max_steps": max_steps,
                "e2e_state": e2e_state_cpu,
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
                f"{'PASS' if t_sum['terminal_success'] else 'FAIL'} "
                f"(unit={t_sum['unit_pass_count']}/{t_sum['unit_total_count']}, "
                f"blks={t_sum['num_blocks']}, cov={t_sum['mean_block_tool_coverage']})",
                flush=True,
            )
    else:
        ret = E2EMultiSlotRetriever(
            base_retriever, e2e_model, device,
            anchor_k=anchor_k, sample_pool_k=sample_pool_k, sem_pool_k=sem_pool_k,
            sem_dedicated_slot=sem_dedicated_slot, sem_ondemand_slot9=sem_ondemand_slot9, train_mode=False,
        )
        for idx, tid in enumerate(task_ids, start=1):
            print(f"  [eval {idx}/{len(task_ids)}] {tid} ...", flush=True)
            try:
                out = run_e2e_task(
                    task_id=tid, retriever=ret, llm=llm,
                    experiment_name=f"{experiment_name}_{tid}",
                    r_term_ref=0.0, reward_gamma=0.95,
                    max_steps=max_steps, appworld_root=appworld_root,
                )
            except Exception:
                print(f"  [eval ERROR] {tid}:", flush=True)
                traceback.print_exc()
                continue
            t_sum = out["task_summary"]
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
        description="Phase 2 End-to-End Unified Retrieval + Causal RL for AppWorld v2."
    )
    p.add_argument("--checkpoint", type=str, default=str(DEFAULT_CHECKPOINT))
    p.add_argument("--cache-path", type=str, default=str(DEFAULT_CACHE))
    p.add_argument("--split-path", type=str, default=str(DEFAULT_SPLIT))
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--anchor-k", type=int, default=4)
    p.add_argument("--sample-pool-k", type=int, default=64)
    p.add_argument("--sem-pool-k", type=int, default=16)
    p.add_argument("--sem-dedicated-slot", action="store_true", default=False)
    p.add_argument("--sem-ondemand-slot9", action="store_true", default=False)
    p.add_argument("--init-sem-beta", type=float, default=2.0)
    p.add_argument("--prior-temp", type=float, default=1.0)
    p.add_argument("--seen-penalty", type=float, default=5.0)
    p.add_argument("--reward-gamma", type=float, default=0.95)
    p.add_argument("--kl-coef", type=float, default=0.15)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--aux-rank-coef", type=float, default=0.4)
    p.add_argument("--sft-coef", type=float, default=0.2)
    p.add_argument("--sft-batch-size", type=int, default=64)
    p.add_argument("--head-lr", type=float, default=2e-4)
    p.add_argument("--base-lr", type=float, default=3e-5)
    p.add_argument("--beta-lr", type=float, default=1e-2)
    p.add_argument("--freeze-base", action="store_true", default=False)
    p.add_argument("--max-steps", type=int, default=12)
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
    p.add_argument("--ref-baseline-path", type=str, default=None)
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
        f"[E2E-RL] train={len(train_ids)}, dev={len(dev_ids)}, anchor_k={args.anchor_k}, "
        f"pool_k={args.sample_pool_k}, sem_pool_k={args.sem_pool_k}, init_beta={args.init_sem_beta}, freeze_base={args.freeze_base}, "
        f"workers={args.workers}, eval_only={args.eval_only}",
        flush=True,
    )

    ckpt_p = Path(args.checkpoint)
    ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)
    base_model = FlatStepRetriever(**ckpt["model_config"]).to(device)
    base_model.load_state_dict(ckpt["model_state_dict"])

    e2e_model = UnifiedE2EModel(
        base_model=base_model,
        init_sem_beta=args.init_sem_beta,
        prior_temp=args.prior_temp,
        seen_penalty=args.seen_penalty,
    ).to(device)

    if args.init_head_ckpt:
        init_ck = torch.load(Path(args.init_head_ckpt), map_location=device, weights_only=False)
        if "head_state_dict" in init_ck:
            e2e_model.head.load_state_dict(init_ck["head_state_dict"])
            print(f"[E2E-RL] Warm-started head from {args.init_head_ckpt}", flush=True)
        elif "e2e_state_dict" in init_ck:
            e2e_model.load_state_dict(init_ck["e2e_state_dict"])
            print(f"[E2E-RL] Warm-started full E2E model from {args.init_head_ckpt}", flush=True)

    e2e_model.configure_trainable(freeze_base=args.freeze_base)

    # Frozen reference snapshot for KL regularization
    ref_model = copy.deepcopy(e2e_model).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    base_retriever = OnlineStepRetriever(
        mode="gru_full",
        checkpoint_path=ckpt_p,
        cache_path=Path(args.cache_path),
        data_store=store,
        appworld_data=DEFAULT_APPWORLD_DATA,
        device=args.device,
    )
    base_retriever.model = e2e_model.base_model

    param_groups: list[dict[str, Any]] = [
        {"params": list(e2e_model.head.parameters()), "lr": args.head_lr},
        {"params": [e2e_model.sem_beta], "lr": args.beta_lr},
    ]
    if not args.freeze_base:
        base_trainable = [p for p in e2e_model.base_model.parameters() if p.requires_grad]
        param_groups.append({"params": base_trainable, "lr": args.base_lr})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    total_updates = max(1, args.epochs * math.ceil(len(train_ids) / max(1, args.batch_size)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_updates)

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
            "sample_pool_k": args.sample_pool_k,
            "sem_pool_k": args.sem_pool_k,
            "sem_dedicated_slot": args.sem_dedicated_slot,
            "sem_ondemand_slot9": args.sem_ondemand_slot9,
            "init_sem_beta": args.init_sem_beta,
            "prior_temp": args.prior_temp,
            "seen_penalty": args.seen_penalty,
        }
        executor = ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=mp.get_context("spawn"),
            initializer=_init_worker,
            initargs=(worker_cfg,),
        )
        print(f"[E2E-RL] Started spawn ProcessPoolExecutor ({args.workers} workers)", flush=True)

    try:
        if args.eval_only:
            metrics, task_sums = evaluate_on_split(
                task_ids=dev_ids,
                base_retriever=base_retriever,
                e2e_model=e2e_model,
                llm=llm,
                device=device,
                experiment_name=f"v2_e2e_{args.run_name}_eval",
                anchor_k=args.anchor_k,
                sample_pool_k=args.sample_pool_k,
                sem_pool_k=args.sem_pool_k,
                sem_dedicated_slot=args.sem_dedicated_slot,
                sem_ondemand_slot9=args.sem_ondemand_slot9,
                max_steps=args.max_steps,
                appworld_root=args.appworld_root,
                executor=executor,
                e2e_state_cpu=_state_dict_cpu(e2e_model) if executor is not None else None,
            )
            (run_dir / "eval_summary.json").write_text(
                json.dumps({"metrics": metrics, "tasks": task_sums}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            with (run_dir / "eval_tasks.jsonl").open("w", encoding="utf-8") as fp:
                for ts in task_sums:
                    fp.write(json.dumps(ts, ensure_ascii=False) + "\n")
            print(f"[E2E-RL] Eval-Only Done: {json.dumps(metrics, ensure_ascii=False)}", flush=True)
            return

        # Preload train90 offline SFT anchor samples
        sft_samples: list[dict[str, Any]] = []
        if args.sft_coef > 0:
            ds_tr = DynamicStepDataset(
                tasks_path=store / "1_canonical" / "tasks.jsonl",
                traces_path=store / "1_canonical" / "traces.jsonl",
                split_path=Path(args.split_path),
                split_name="train",
                mode="full",
            )
            sft_samples = [ds_tr[i] for i in range(len(ds_tr))]
            print(f"[E2E-RL] Loaded {len(sft_samples)} offline train90 SFT anchor steps", flush=True)

        # Reference-Anchored baseline on train90
        ref_path = Path(args.ref_baseline_path) if args.ref_baseline_path else (run_dir / "ref_train90_baseline.json")
        if ref_path.exists():
            ref_baseline: dict[str, float] = json.loads(ref_path.read_text(encoding="utf-8"))
            print(f"[E2E-RL] Loaded reference baseline ({len(ref_baseline)} tasks) from {ref_path}", flush=True)
        else:
            print(f"[E2E-RL] Computing deterministic reference baseline on {len(train_ids)} train tasks ...", flush=True)
            ref_metrics, ref_tasks = evaluate_on_split(
                task_ids=train_ids,
                base_retriever=base_retriever,
                e2e_model=e2e_model,
                llm=llm,
                device=device,
                experiment_name=f"v2_e2e_{args.run_name}_ref",
                anchor_k=args.anchor_k,
                sample_pool_k=args.sample_pool_k,
                sem_pool_k=args.sem_pool_k,
                sem_dedicated_slot=args.sem_dedicated_slot,
                sem_ondemand_slot9=args.sem_ondemand_slot9,
                max_steps=args.max_steps,
                appworld_root=args.appworld_root,
                executor=executor,
                e2e_state_cpu=_state_dict_cpu(e2e_model) if executor is not None else None,
            )
            ref_baseline = {t["task_id"]: float(t["r_term"]) for t in ref_tasks}
            ref_path.write_text(json.dumps(ref_baseline, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[E2E-RL] Saved reference baseline: {ref_metrics}", flush=True)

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
            e2e_model.load_state_dict(resumed["e2e_state_dict"])
            optimizer.load_state_dict(resumed["optimizer_state_dict"])
            if "scheduler_state_dict" in resumed:
                scheduler.load_state_dict(resumed["scheduler_state_dict"])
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
                f"[E2E-RL] Resumed from {latest_ckpt_path}: epoch={start_epoch} batch_start={resume_batch_start}",
                flush=True,
            )

        for epoch in range(start_epoch, args.epochs + 1):
            print(f"\n{'='*70}\n[E2E-RL] Epoch {epoch}/{args.epochs}", flush=True)
            e2e_model.train()
            if args.freeze_base:
                e2e_model.base_model.eval()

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
                    e2e_state_cpu = _state_dict_cpu(e2e_model)
                    jobs = [
                        {
                            "task_id": tid,
                            "seed": args.seed + epoch * 100000 + batch_start + i + 1,
                            "train_mode": True,
                            "experiment_name": f"v2_e2e_{args.run_name}_e{epoch}_{tid}",
                            "r_term_ref": ref_baseline.get(tid, 0.0),
                            "reward_gamma": args.reward_gamma,
                            "max_steps": args.max_steps,
                            "e2e_state": e2e_state_cpu,
                        }
                        for i, tid in enumerate(batch_ids)
                    ]
                    futures = [executor.submit(_worker_run_task, j) for j in jobs]
                    raw_results = [f.result() for f in futures]
                else:
                    raw_results = []
                    for i, tid in enumerate(batch_ids):
                        set_seed(args.seed + epoch * 100000 + batch_start + i + 1)
                        ret = E2EMultiSlotRetriever(
                            base_retriever, e2e_model, device,
                            anchor_k=args.anchor_k, sample_pool_k=args.sample_pool_k, sem_pool_k=args.sem_pool_k,
                            train_mode=True, grad_enabled=False,
                        )
                        try:
                            out = run_e2e_task(
                                task_id=tid, retriever=ret, llm=llm,
                                experiment_name=f"v2_e2e_{args.run_name}_e{epoch}_{tid}",
                                r_term_ref=ref_baseline.get(tid, 0.0),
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
                        f"dR={t_sum['r_term'] - t_sum['r_term_ref']:+.2f} "
                        f"used={t_sum['explored_used_cnt']}/{t_sum['explored_total_cnt']} ({used_rate:.1%}) "
                        f"secs={t_sum['seconds']:.1f}",
                        flush=True,
                    )
                    with progress_path.open("a", encoding="utf-8") as fp:
                        fp.write(json.dumps({"epoch": epoch, **t_sum}, ensure_ascii=False) + "\n")

                loss, stats = compute_e2e_batch_loss(
                    base_retriever,
                    e2e_model,
                    ref_model,
                    batch_decisions,
                    sft_samples,
                    device,
                    kl_coef=args.kl_coef,
                    entropy_coef=args.entropy_coef,
                    aux_rank_coef=args.aux_rank_coef,
                    sft_coef=args.sft_coef,
                    sft_batch_size=args.sft_batch_size,
                )
                if loss is not None and torch.isfinite(loss):
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in e2e_model.parameters() if p.requires_grad],
                        max_norm=1.0,
                    )
                    optimizer.step()
                    scheduler.step()
                    epoch_total_loss += float(loss.item())
                    epoch_num_updates += 1
                    print(
                        f"  [ep{epoch}] batch update loss={loss.item():.4f} "
                        f"(rl={stats['rl_loss']:.4f}, aux={stats['aux_rank_loss']:.4f}, "
                        f"sft={stats['sft_loss']:.4f}, kl={stats['kl_loss']:.4f}, "
                        f"beta={stats['sem_beta']:.2f})",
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
                        "e2e_state_dict": e2e_model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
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
                f"\n[E2E-RL] Epoch {epoch} train: mean_loss={mean_loss:.4f}, train_TGC={train_tgc:.3f}, "
                f"sem_beta={e2e_model.sem_beta.clamp(0.0, 8.0).item():.2f}",
                flush=True,
            )

            dev_metrics, task_sums = evaluate_on_split(
                task_ids=dev_ids,
                base_retriever=base_retriever,
                e2e_model=e2e_model,
                llm=llm,
                device=device,
                experiment_name=f"v2_e2e_{args.run_name}_eval_e{epoch}",
                anchor_k=args.anchor_k,
                sample_pool_k=args.sample_pool_k,
                sem_pool_k=args.sem_pool_k,
                sem_dedicated_slot=args.sem_dedicated_slot,
                sem_ondemand_slot9=args.sem_ondemand_slot9,
                max_steps=args.max_steps,
                appworld_root=args.appworld_root,
                executor=executor,
                e2e_state_cpu=_state_dict_cpu(e2e_model) if executor is not None else None,
            )
            tgc_dev = float(dev_metrics["TGC"])
            print(
                f"[E2E-RL] Dev57 epoch {epoch}: TGC={tgc_dev:.4f} ({dev_metrics['TGC_count']}) "
                f"SGC={dev_metrics['SGC']:.4f} ({dev_metrics['SGC_count']}) "
                f"cov={dev_metrics['mean_block_tool_coverage']}",
                flush=True,
            )

            with eval_log_path.open("a", encoding="utf-8") as ef:
                ef.write(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "dev_metrics": dev_metrics,
                            "mean_train_loss": mean_loss,
                            "train_tgc": train_tgc,
                            "sem_beta": float(e2e_model.sem_beta.clamp(0.0, 8.0).item()),
                        },
                        ensure_ascii=False,
                    ) + "\n"
                )
            (run_dir / f"eval_tasks_e{epoch}.json").write_text(
                json.dumps(task_sums, indent=2, ensure_ascii=False), encoding="utf-8"
            )

            ckpt_payload = {
                "model_state_dict": e2e_model.base_model.state_dict(),
                "head_state_dict": e2e_model.head.state_dict(),
                "e2e_state_dict": e2e_model.state_dict(),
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
                print(f"[E2E-RL] *** Best TGC_dev57={tgc_dev:.4f} epoch {epoch}", flush=True)

            _save_atomic(
                {
                    "phase": "epoch_done",
                    "epoch": epoch,
                    "next_batch_start": 0,
                    "shuffled_ids": [],
                    "epoch_total_loss": 0.0,
                    "epoch_num_updates": 0,
                    "epoch_tgc_count": 0,
                    "e2e_state_dict": e2e_model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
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
