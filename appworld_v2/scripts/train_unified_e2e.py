#!/usr/bin/env python3
"""[Gemini] AppWorld v2 端到端单模型动态 API 检索训练脚本 (UnifiedDynamicRetriever + Causal RL).

核心设计：
1. 单模型统一骨干 (FlatStepRetriever / logit_adj_0.5_best.pt) 与在线残差头 (res_mlp)。
2. 冻结语义锚点 (api_proj, logit_scale)，仅微调状态编码器 (GRU/proj/state_fuse, lr=3e-5)
   与在线残差头 (res_mlp, lr=5e-4)。
3. 451-way KL 正则 (kl451_coef=0.5) 对齐冻结的 Phase 1 参考底座，防止协同漂移；
   局部 Plackett-Luce RL + 局部 base_logits.detach() KL + 熵正则 + 因果成对排序损失。
4. 严格遵循交接文档第 5 节 trajectory 字段契约，支持 --workers 8 (spawn)、--resume、--eval-only。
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
from appworld_v2.models import encode_return_features_vec  # noqa: E402
from appworld_v2.retriever_runtime import OnlineStepRetriever  # noqa: E402
from appworld_v2.scripts.train_phase2_guided import run_guided_task  # noqa: E402
from appworld_v2.unified_e2e_model import (  # noqa: E402
    UnifiedDynamicRetriever,
    UnifiedGuidedE2ERetriever,
)

DEFAULT_STORE = ROOT / "appworld_v2" / "data_store"
DEFAULT_CHECKPOINT = (
    DEFAULT_STORE / "4_runs" / "phase1_longtail_ablation" / "logit_adj_0.5_best.pt"
)
DEFAULT_CACHE = DEFAULT_STORE / "3_caches" / "qwen3_emb_0.6b" / "embeddings.npz"
DEFAULT_SPLIT = DEFAULT_STORE / "2_splits" / "appworld_official_train90_dev57.json"
DEFAULT_APPWORLD_ROOT = ROOT / "external" / "SAGE" / "appworld"
DEFAULT_APPWORLD_DATA = DEFAULT_APPWORLD_ROOT / "data"
DEFAULT_RUNS_DIR = DEFAULT_STORE / "4_runs"

ONLINE_FEAT_DIM = 6


# ---------------------------------------------------------------------------
# Unified online retriever (implements GuidedMultiSlotRetriever contract)
# ---------------------------------------------------------------------------

class UnifiedOnlineRetriever:
    """将 UnifiedDynamicRetriever 接入 AppWorld 沙盒与因果轨迹记录。"""

    def __init__(
        self,
        base_retriever: OnlineStepRetriever,
        model: UnifiedDynamicRetriever,
        device: torch.device,
        *,
        anchor_k: int = 4,
        pool_k: int = 32,
        train_mode: bool = True,
        grad_enabled: bool = False,
    ) -> None:
        self.base = base_retriever
        self.model = model
        self.device = device
        self.anchor_k = int(anchor_k)
        self.pool_k = int(pool_k)
        self.train_mode = train_mode
        self.grad_enabled = grad_enabled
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

    def _encode_history_tensors(
        self, task_id: str, recent: list[dict[str, Any]]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        api_vecs = self.base.all_api_vecs
        emb_dim = api_vecs.size(1)
        t_idx = self.base.task_id_to_idx[task_id]
        task_vec_t = torch.from_numpy(
            self.base.task_vecs_np[t_idx: t_idx + 1]
        ).to(self.device)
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
        return task_vec_t, h_api, h_ret, hist_lens

    def retrieve(self, top_k: int = 8, pool_k: int | None = None) -> dict[str, Any]:
        if self.base.current_task_id is None:
            raise RuntimeError("Call reset(task_id) before retrieve()")

        eff_pool_k = int(pool_k or self.pool_k)
        block_id = self._block_counter
        self._block_counter += 1

        task_id = str(self.base.current_task_id)
        recent = self.base.history_events[-256:]
        task_vec_t, h_api, h_ret, hist_lens = self._encode_history_tensors(task_id, recent)
        api_vecs = self.base.all_api_vecs

        with torch.set_grad_enabled(self.grad_enabled):
            state = self.model.encode_state(task_vec_t, h_api, h_ret, hist_lens)
            s_sem, all_api_h = self.model.score_all_apis(state, api_vecs)

            k_pool = min(eff_pool_k, s_sem.size(-1))
            top_vals, top_idx = torch.topk(s_sem, k=k_pool, dim=-1)
            pool_idx_list = top_idx[0].tolist()
            pool_score_list = [float(x) for x in top_vals[0].tolist()]

            pool_apis = [self.base.api_ids[i] for i in pool_idx_list]
            ak = min(self.anchor_k, top_k, len(pool_apis))
            anchor_apis = pool_apis[:ak]
            anchor_scores = pool_score_list[:ak]
            rem_apis = pool_apis[ak:]
            rem_priors = pool_score_list[ak:]
            explore_k = min(top_k - ak, len(rem_apis))

            chosen_local: list[int] = []
            if explore_k > 0:
                cand_idx = top_idx[:, ak:]  # [1, C]
                cand_s_sem = top_vals[:, ak:]  # [1, C]

                feats_np, seen_np = self._build_online_features(rem_apis, rem_priors)
                feats_t = torch.from_numpy(feats_np).unsqueeze(0).to(self.device)
                seen_t = torch.from_numpy(seen_np).unsqueeze(0).to(self.device)

                final_logits, _ = self.model.score_candidates(
                    state, all_api_h, api_vecs, cand_idx, cand_s_sem, feats_t, seen_t
                )
                logits_1d = final_logits.squeeze(0)

                if self.train_mode:
                    work_logits = logits_1d.clone()
                    for _ in range(explore_k):
                        dist = torch.distributions.Categorical(logits=work_logits)
                        idx_i = int(dist.sample().item())
                        chosen_local.append(idx_i)
                        work_logits[idx_i] = -1e9
                else:
                    chosen_local = torch.topk(logits_1d, k=explore_k).indices.tolist()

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

        return {
            "top_k_apis": top8,
            "top_k_scores": top8_scores,
            "pool_apis": pool_apis,
            "pool_scores": pool_score_list,
            "anchor_apis": anchor_apis,
            "explored_apis": [rem_apis[idx] for idx in chosen_local],
        }


# ---------------------------------------------------------------------------
# Main-process end-to-end joint loss recomputation
# ---------------------------------------------------------------------------

def compute_unified_batch_loss(
    base_retriever: OnlineStepRetriever,
    model: UnifiedDynamicRetriever,
    ref_model: UnifiedDynamicRetriever,
    all_decisions: list[dict[str, Any]],
    device: torch.device,
    *,
    kl_coef: float = 0.05,
    entropy_coef: float = 0.01,
    aux_rank_coef: float = 0.5,
    kl451_coef: float = 0.5,
) -> tuple[torch.Tensor | None, dict[str, float]]:
    """端到端联合重算 Plackett-Luce RL + 局部 KL + 熵 + 因果排序 + 451-way KL 损失。"""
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
    kl451_terms: list[torch.Tensor] = []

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
        feats_t = torch.tensor(dec["rem_feats"], dtype=torch.float32, device=device).unsqueeze(0)
        seen_t = torch.tensor(dec["rem_seen_mask"], dtype=torch.float32, device=device).unsqueeze(0)

        # 当前策略骨干前向（带梯度）
        state = model.encode_state(task_vec_t, h_api, h_ret, hist_lens)
        s_sem, all_api_h = model.score_all_apis(state, api_vecs)

        # 451-way KL 与候选池局部 KL 均锚定冻结参考模型，防止 Warm-Start 残差被拉回零点
        with torch.no_grad():
            ref_state = ref_model.encode_state(task_vec_t, h_api, h_ret, hist_lens)
            ref_s_sem, ref_all_api_h = ref_model.score_all_apis(ref_state, api_vecs)
            ref_cand_s_sem = ref_s_sem[:, cand_idxs]
            ref_final_logits, _ = ref_model.score_candidates(
                ref_state, ref_all_api_h, api_vecs, cand_idxs, ref_cand_s_sem, feats_t, seen_t
            )
        kl451_step = F.kl_div(
            F.log_softmax(s_sem, dim=-1),
            F.softmax(ref_s_sem, dim=-1),
            reduction="batchmean",
        )
        kl451_terms.append(kl451_step)

        # 候选池 [C] 语义打分 + 在线残差头
        cand_s_sem = s_sem[:, cand_idxs]  # [1, C]
        final_logits, _ = model.score_candidates(
            state, all_api_h, api_vecs, cand_idxs, cand_s_sem, feats_t, seen_t
        )

        logits_1d = final_logits.squeeze(0)
        ref_logits_1d = ref_final_logits.squeeze(0).detach()

        # Plackett-Luce 无放回轨迹似然与局部 KL
        valid_mask = torch.ones(logits_1d.size(0), dtype=torch.bool, device=device)
        for chosen_i, r_slot in zip(dec["chosen_local_indices"], dec["slot_rewards"]):
            masked_logits = logits_1d.masked_fill(~valid_mask, -1e9)
            masked_ref = ref_logits_1d.masked_fill(~valid_mask, -1e9)

            log_p = F.log_softmax(masked_logits, dim=-1)
            log_q = F.log_softmax(masked_ref, dim=-1)
            p = torch.exp(log_p)

            adv = (float(r_slot) - r_mean) / (r_std + 1e-6) if r_std >= 1e-6 else 0.0
            rl_terms.append(-log_p[int(chosen_i)] * adv)

            ent_step = -(torch.where(valid_mask, p * log_p, torch.zeros_like(p))).sum()
            kl_step = (torch.where(valid_mask, p * (log_p - log_q), torch.zeros_like(p))).sum()
            ent_terms.append(ent_step)
            kl_terms.append(kl_step)

            valid_mask = valid_mask.clone()
            valid_mask[int(chosen_i)] = False

        # 因果成功 API 的辅助成对排序损失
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
    kl451_loss = torch.stack(kl451_terms).mean()

    total_loss = (
        rl_loss
        + kl_coef * kl_loss
        - entropy_coef * ent_loss
        + aux_rank_coef * aux_loss
        + kl451_coef * kl451_loss
    )
    stats = {
        "rl_loss": float(rl_loss.item()),
        "kl_loss": float(kl_loss.item()),
        "kl451_loss": float(kl451_loss.item()),
        "entropy": float(ent_loss.item()),
        "aux_rank_loss": float(aux_loss.item()),
        "mean_slot_reward": r_mean,
    }
    return total_loss, stats


# ---------------------------------------------------------------------------
# Multiprocessing worker helpers (spawn-safe)
# ---------------------------------------------------------------------------

_WORKER_CTX: dict[str, Any] = {}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _init_worker(cfg: dict[str, Any]) -> None:
    if cfg.get("appworld_root"):
        os.environ["APPWORLD_ROOT"] = str(cfg["appworld_root"])

    device = torch.device(cfg["device"])
    base_retriever = OnlineStepRetriever(
        mode="frozen_static",
        checkpoint_path=None,
        cache_path=Path(cfg["cache_path"]),
        data_store=Path(cfg["data_store"]),
        appworld_data=DEFAULT_APPWORLD_DATA,
        device=cfg["device"],
    )

    model = _build_unified_model(
        head_type=str(cfg.get("head_type", "legacy")),
        anchor_k=int(cfg["anchor_k"]),
        pool_k=int(cfg["pool_k"]),
        prior_temp=float(cfg.get("prior_temp", 1.0)),
        seen_penalty=float(cfg["seen_penalty"]),
    ).to(device)
    model.eval()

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
    _WORKER_CTX["model"] = model
    _WORKER_CTX["llm"] = llm
    _WORKER_CTX["anchor_k"] = int(cfg["anchor_k"])
    _WORKER_CTX["pool_k"] = int(cfg["pool_k"])
    _WORKER_CTX["appworld_root"] = cfg.get("appworld_root")


def _worker_run_task(job: dict[str, Any]) -> dict[str, Any]:
    try:
        set_seed(int(job["seed"]))
        device: torch.device = _WORKER_CTX["device"]
        base_retriever: OnlineStepRetriever = _WORKER_CTX["base_retriever"]
        model: UnifiedDynamicRetriever = _WORKER_CTX["model"]
        llm: GeminiCodeClient = _WORKER_CTX["llm"]

        model.load_state_dict(job["model_state"])
        model.eval()

        ret = UnifiedOnlineRetriever(
            base_retriever,
            model,
            device,
            anchor_k=_WORKER_CTX["anchor_k"],
            pool_k=_WORKER_CTX["pool_k"],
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

def resolve_task_success(t_sum: dict[str, Any]) -> bool:
    """任务成功仅依据 AppWorld 官方终局评测结果，不以检索覆盖率替代。"""
    return bool(t_sum.get("terminal_success", False))


def evaluate_on_split(
    *,
    task_ids: list[str],
    base_retriever: OnlineStepRetriever,
    model: UnifiedDynamicRetriever,
    llm: GeminiCodeClient,
    device: torch.device,
    experiment_name: str,
    anchor_k: int = 4,
    pool_k: int = 32,
    max_steps: int = 12,
    appworld_root: str | None = None,
    executor: ProcessPoolExecutor | None = None,
    model_state_cpu: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    model.eval()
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
                "model_state": model_state_cpu,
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
            t_sum["terminal_success"] = resolve_task_success(t_sum)
            task_summaries.append(t_sum)
            print(
                f"  [eval {done_cnt}/{len(task_ids)}] {tid} -> "
                f"{'PASS' if t_sum['terminal_success'] else 'FAIL'} "
                f"(unit={t_sum['unit_pass_count']}/{t_sum['unit_total_count']}, "
                f"blks={t_sum['num_blocks']}, cov={t_sum['mean_block_tool_coverage']})",
                flush=True,
            )
    else:
        ret = UnifiedOnlineRetriever(
            base_retriever,
            model,
            device,
            anchor_k=anchor_k,
            pool_k=pool_k,
            train_mode=False,
            grad_enabled=False,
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
            t_sum["terminal_success"] = resolve_task_success(t_sum)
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
# Helpers & CLI
# ---------------------------------------------------------------------------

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


def _build_unified_model(
    *, head_type: str, anchor_k: int, pool_k: int, prior_temp: float, seen_penalty: float
) -> nn.Module:
    if head_type == "guided":
        return UnifiedGuidedE2ERetriever(
            anchor_k=anchor_k,
            pool_k=pool_k,
            prior_temp=prior_temp,
            seen_penalty=seen_penalty,
        )
    return UnifiedDynamicRetriever(
        anchor_k=anchor_k,
        pool_k=pool_k,
        seen_penalty=seen_penalty,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="[Gemini] End-to-End Unified E2E Retriever + Causal RL for AppWorld v2."
    )
    p.add_argument("--checkpoint", type=str, default=str(DEFAULT_CHECKPOINT))
    p.add_argument("--init-phase2-ckpt", type=str, default=None,
                   help="Warm-start from phase2_logitadj_guided_rl/best_model.pt (forces --head-type guided)")
    p.add_argument("--init-unified-ckpt", type=str, default=None)
    p.add_argument("--head-type", choices=["guided", "legacy"], default="guided")
    p.add_argument("--prior-temp", type=float, default=1.0)
    p.add_argument("--cache-path", type=str, default=str(DEFAULT_CACHE))
    p.add_argument("--split-path", type=str, default=str(DEFAULT_SPLIT))
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--anchor-k", type=int, default=4)
    p.add_argument("--pool-k", type=int, default=32)
    p.add_argument("--seen-penalty", type=float, default=5.0)
    p.add_argument("--reward-gamma", type=float, default=0.95)
    p.add_argument("--kl-coef", type=float, default=0.05)
    p.add_argument("--kl451-coef", type=float, default=0.5)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--aux-rank-coef", type=float, default=0.5)
    p.add_argument("--lr-gru", type=float, default=3e-5)
    p.add_argument("--lr-head", type=float, default=5e-4)
    p.add_argument("--max-steps", type=int, default=12)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--provider", choices=["gemini", "sonnet", "vllm"], default="sonnet")
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--reasoning-effort", type=str, default=None)
    p.add_argument("--data-store", type=str, default=str(DEFAULT_STORE))
    p.add_argument("--runs-dir", type=str, default=str(DEFAULT_RUNS_DIR))
    p.add_argument("--appworld-root", type=str, default=str(DEFAULT_APPWORLD_ROOT))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--key-indices", type=str, default=None)
    p.add_argument("--max-train-tasks", type=int, default=None)
    p.add_argument("--max-eval-tasks", type=int, default=None)
    p.add_argument("--eval-only", action="store_true", default=False)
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
        f"[UnifiedE2E] train={len(train_ids)}, dev={len(dev_ids)}, "
        f"anchor_k={args.anchor_k}, pool_k={args.pool_k}, seen_penalty={args.seen_penalty}, "
        f"lr_gru={args.lr_gru}, lr_head={args.lr_head}, kl451={args.kl451_coef}, "
        f"max_steps={args.max_steps}, workers={args.workers}, eval_only={args.eval_only}",
        flush=True,
    )

    if args.init_phase2_ckpt:
        args.head_type = "guided"

    ckpt_p = Path(args.checkpoint)
    model = _build_unified_model(
        head_type=args.head_type,
        anchor_k=args.anchor_k,
        pool_k=args.pool_k,
        prior_temp=args.prior_temp,
        seen_penalty=args.seen_penalty,
    ).to(device)
    if args.init_phase2_ckpt:
        p2_ck = model.load_from_phase2_ckpt(args.init_phase2_ckpt, device=args.device)
        print(
            f"[UnifiedE2E] Warm-started UnifiedGuidedE2ERetriever (backbone + MultiSlotGuidedHead) "
            f"from {args.init_phase2_ckpt} (TGC_dev57={p2_ck.get('TGC_dev57')})",
            flush=True,
        )
    else:
        missing, unexpected, _ = model.load_from_phase1_ckpt(str(ckpt_p), device=args.device)
        if unexpected:
            raise RuntimeError(f"Unexpected keys loading Phase1 ckpt: {unexpected}")
        print(f"[UnifiedE2E] Loaded Phase1 backbone ({args.head_type}) from {ckpt_p} (missing={missing})", flush=True)

    # 冻结参考底座，用于 451-way KL 防协同漂移
    ref_model = _build_unified_model(
        head_type=args.head_type,
        anchor_k=args.anchor_k,
        pool_k=args.pool_k,
        prior_temp=args.prior_temp,
        seen_penalty=args.seen_penalty,
    ).to(device)
    if args.init_phase2_ckpt:
        ref_model.load_from_phase2_ckpt(args.init_phase2_ckpt, device=args.device)
    else:
        ref_model.load_from_phase1_ckpt(str(ckpt_p), device=args.device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    if args.init_unified_ckpt:
        u_ck = torch.load(Path(args.init_unified_ckpt), map_location=device, weights_only=False)
        u_sd = u_ck.get("model_state_dict", u_ck)
        model.load_state_dict(u_sd, strict=True)
        print(f"[UnifiedE2E] Loaded full unified model from {args.init_unified_ckpt}", flush=True)

    param_groups = model.param_groups(
        lr_gru=args.lr_gru,
        lr_head=args.lr_head,
        weight_decay=1e-4,
    )
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(param_groups)

    base_retriever = OnlineStepRetriever(
        mode="frozen_static",
        checkpoint_path=None,
        cache_path=Path(args.cache_path),
        data_store=store,
        appworld_data=DEFAULT_APPWORLD_DATA,
        device=args.device,
    )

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

    run_dir = Path(args.runs_dir) / args.run_name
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
            "cache_path": str(args.cache_path),
            "data_store": str(store),
            "device": args.device,
            "provider": args.provider,
            "target_model": target_model,
            "max_tokens": args.max_tokens,
            "reasoning_effort": args.reasoning_effort,
            "key_indices": key_indices,
            "appworld_root": args.appworld_root,
            "head_type": args.head_type,
            "anchor_k": args.anchor_k,
            "pool_k": args.pool_k,
            "prior_temp": args.prior_temp,
            "seen_penalty": args.seen_penalty,
        }
        executor = ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=mp.get_context("spawn"),
            initializer=_init_worker,
            initargs=(worker_cfg,),
        )
        print(f"[UnifiedE2E] Started spawn ProcessPoolExecutor ({args.workers} workers)", flush=True)

    try:
        if args.eval_only:
            metrics, task_sums = evaluate_on_split(
                task_ids=dev_ids,
                base_retriever=base_retriever,
                model=model,
                llm=llm,
                device=device,
                experiment_name=f"v2_ue2e_{args.run_name}_eval",
                anchor_k=args.anchor_k,
                pool_k=args.pool_k,
                max_steps=args.max_steps,
                appworld_root=args.appworld_root,
                executor=executor,
                model_state_cpu=_state_dict_cpu(model) if executor is not None else None,
            )
            (run_dir / "eval_summary.json").write_text(
                json.dumps({"metrics": metrics, "tasks": task_sums}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            with (run_dir / "eval_tasks.jsonl").open("w", encoding="utf-8") as fp:
                for ts in task_sums:
                    fp.write(json.dumps(ts, ensure_ascii=False) + "\n")
            print(f"[UnifiedE2E] Eval-Only Done: {json.dumps(metrics, ensure_ascii=False)}", flush=True)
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
            model.load_state_dict(resumed["model_state_dict"])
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
                f"[UnifiedE2E] Resumed from {latest_ckpt_path}: epoch={start_epoch} batch_start={resume_batch_start}",
                flush=True,
            )

        for epoch in range(start_epoch, args.epochs + 1):
            print(f"\n{'='*70}\n[UnifiedE2E] Epoch {epoch}/{args.epochs}", flush=True)
            model.train()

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
                    model_state_cpu = _state_dict_cpu(model)
                    jobs = [
                        {
                            "task_id": tid,
                            "seed": args.seed + epoch * 100000 + batch_start + i + 1,
                            "train_mode": True,
                            "experiment_name": f"v2_ue2e_{args.run_name}_e{epoch}_{tid}",
                            "reward_gamma": args.reward_gamma,
                            "max_steps": args.max_steps,
                            "model_state": model_state_cpu,
                        }
                        for i, tid in enumerate(batch_ids)
                    ]
                    futures = [executor.submit(_worker_run_task, j) for j in jobs]
                    raw_results = [f.result() for f in futures]
                else:
                    raw_results = []
                    for i, tid in enumerate(batch_ids):
                        set_seed(args.seed + epoch * 100000 + batch_start + i + 1)
                        ret = UnifiedOnlineRetriever(
                            base_retriever,
                            model,
                            device,
                            anchor_k=args.anchor_k,
                            pool_k=args.pool_k,
                            train_mode=True,
                            grad_enabled=False,
                        )
                        try:
                            out = run_guided_task(
                                task_id=tid,
                                retriever=ret,
                                llm=llm,
                                experiment_name=f"v2_ue2e_{args.run_name}_e{epoch}_{tid}",
                                reward_gamma=args.reward_gamma,
                                max_steps=args.max_steps,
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

                model.train()
                loss, stats = compute_unified_batch_loss(
                    base_retriever,
                    model,
                    ref_model,
                    batch_decisions,
                    device,
                    kl_coef=args.kl_coef,
                    entropy_coef=args.entropy_coef,
                    aux_rank_coef=args.aux_rank_coef,
                    kl451_coef=args.kl451_coef,
                )
                if loss is not None and torch.isfinite(loss):
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                    optimizer.step()
                    epoch_total_loss += float(loss.item())
                    epoch_num_updates += 1
                    print(
                        f"  [ep{epoch}] batch update loss={loss.item():.4f} "
                        f"(rl={stats['rl_loss']:.4f}, aux={stats['aux_rank_loss']:.4f}, "
                        f"kl={stats['kl_loss']:.4f}, kl451={stats['kl451_loss']:.4f}, "
                        f"R={stats['mean_slot_reward']:.3f})",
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
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "best_tgc_dev": best_tgc_dev,
                        "best_epoch": best_epoch,
                        "args": vars(args),
                    },
                    latest_ckpt_path,
                )

            mean_loss = epoch_total_loss / max(1, epoch_num_updates)
            train_tgc = epoch_tgc_count / max(1, len(shuffled))
            print(
                f"\n[UnifiedE2E] Epoch {epoch} train: mean_loss={mean_loss:.4f}, train_TGC={train_tgc:.3f}",
                flush=True,
            )

            dev_metrics, task_sums = evaluate_on_split(
                task_ids=dev_ids,
                base_retriever=base_retriever,
                model=model,
                llm=llm,
                device=device,
                experiment_name=f"v2_ue2e_{args.run_name}_eval_e{epoch}",
                anchor_k=args.anchor_k,
                pool_k=args.pool_k,
                max_steps=args.max_steps,
                appworld_root=args.appworld_root,
                executor=executor,
                model_state_cpu=_state_dict_cpu(model) if executor is not None else None,
            )
            tgc_dev = float(dev_metrics["TGC"])
            print(
                f"[UnifiedE2E] Dev57 epoch {epoch}: TGC={tgc_dev:.4f} ({dev_metrics['TGC_count']}) "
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
                "model_state_dict": model.state_dict(),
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
                print(f"[UnifiedE2E] *** Best TGC_dev57={tgc_dev:.4f} epoch {epoch}", flush=True)

            _save_atomic(
                {
                    "phase": "epoch_done",
                    "epoch": epoch,
                    "next_batch_start": 0,
                    "shuffled_ids": [],
                    "epoch_total_loss": 0.0,
                    "epoch_num_updates": 0,
                    "epoch_tgc_count": 0,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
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
