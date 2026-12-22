#!/usr/bin/env python3
"""Pure-offline ablation for Phase 1 long-tail API de-suppression on train90 -> dev57."""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from appworld_v2.dataset import DynamicStepDataset  # noqa: E402
from appworld_v2.models import FlatStepRetriever, encode_return_features_vec  # noqa: E402
from appworld_v2.schema import ApiCatalogItem, read_jsonl  # noqa: E402

STORE = ROOT / "appworld_v2" / "data_store"
CACHE_PATH = STORE / "3_caches" / "qwen3_emb_0.6b" / "embeddings.npz"
SPLIT_PATH = STORE / "2_splits" / "appworld_official_train90_dev57.json"
OUT_DIR = STORE / "4_runs" / "phase1_longtail_ablation"

NINE_DEAD_TASKS = [
    "396c5a2_2", "396c5a2_3", "6c2c621_3", "d4e9306_3",
    "3ab5b8b_1", "3ab5b8b_3", "b119b1f_3", "37a8675_2", "57c3486_2",
]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class StepDataset(Dataset):
    def __init__(self, samples: list[dict[str, Any]], api_to_idx: dict[str, int], task_to_idx: dict[str, int]) -> None:
        self.items: list[dict[str, Any]] = []
        for s in samples:
            hist = s["history"][-256:]
            hist_apis = [ev["api_id"] for ev in hist]
            is_novel = (s["label"] not in set(hist_apis)) and (len(hist) > 0)
            if not hist:
                h_api: list[int] = []
                h_ret = np.zeros((0, 71), dtype=np.float32)
            else:
                h_api = [api_to_idx[ev["api_id"]] for ev in hist]
                h_ret = np.stack(
                    [encode_return_features_vec(ev.get("return_features")) for ev in hist],
                    axis=0,
                ).astype(np.float32)
            self.items.append({
                "task_id": s["task_id"],
                "task_idx": task_to_idx[s["task_id"]],
                "h_api": h_api,
                "h_ret": h_ret,
                "label_idx": api_to_idx[s["label"]],
                "step_idx": int(s["biz_step_idx"]),
                "is_novel": bool(is_novel),
            })

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.items[idx]


def make_collate(all_api_vecs: torch.Tensor, all_task_vecs: torch.Tensor):
    emb_dim = all_api_vecs.size(1)

    def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        bsz = len(batch)
        t_idx = torch.tensor([b["task_idx"] for b in batch], dtype=torch.long)
        task_vecs = all_task_vecs[t_idx]
        labels = torch.tensor([b["label_idx"] for b in batch], dtype=torch.long)
        steps = torch.tensor([b["step_idx"] for b in batch], dtype=torch.long)
        is_novel = torch.tensor([b["is_novel"] for b in batch], dtype=torch.bool)
        lens = torch.tensor([len(b["h_api"]) for b in batch], dtype=torch.long)
        max_l = int(lens.max().item())
        if max_l == 0:
            h_api = torch.zeros((bsz, 0, emb_dim), dtype=torch.float32)
            h_ret = torch.zeros((bsz, 0, 71), dtype=torch.float32)
        else:
            h_api = torch.zeros((bsz, max_l, emb_dim), dtype=torch.float32)
            h_ret = torch.zeros((bsz, max_l, 71), dtype=torch.float32)
            for i, b in enumerate(batch):
                cl = len(b["h_api"])
                if cl > 0:
                    h_api[i, :cl] = all_api_vecs[torch.tensor(b["h_api"], dtype=torch.long)]
                    h_ret[i, :cl] = torch.from_numpy(b["h_ret"])
        return {
            "task_ids": [b["task_id"] for b in batch],
            "task_vecs": task_vecs,
            "h_api": h_api,
            "h_ret": h_ret,
            "lens": lens,
            "labels": labels,
            "steps": steps,
            "is_novel": is_novel,
        }

    return collate


@torch.no_grad()
def evaluate_dev(
    model: FlatStepRetriever,
    sem_alpha: torch.Tensor | None,
    dev_loader: DataLoader,
    all_api_vecs: torch.Tensor,
) -> dict[str, Any]:
    model.eval()
    all_scores: list[np.ndarray] = []
    all_labels: list[int] = []
    all_steps: list[int] = []
    all_novel: list[bool] = []
    all_tids: list[str] = []

    alpha_val = float(sem_alpha.clamp(0.0, 10.0).item()) if sem_alpha is not None else 0.0
    for b in dev_loader:
        logits = model(b["task_vecs"], b["h_api"], b["h_ret"], b["lens"], all_api_vecs)
        if sem_alpha is not None:
            logits = logits + alpha_val * (b["task_vecs"] @ all_api_vecs.T)
        all_scores.append(logits.numpy())
        all_labels.extend(b["labels"].tolist())
        all_steps.extend(b["steps"].tolist())
        all_novel.extend(b["is_novel"].tolist())
        all_tids.extend(b["task_ids"])

    scores = np.concatenate(all_scores, axis=0)
    labels = np.asarray(all_labels)
    steps = np.asarray(all_steps)
    novel = np.asarray(all_novel)

    # Compute exact ranks (descending)
    top32 = np.argsort(-scores, axis=1, kind="stable")[:, :32]
    hit1 = np.array([labels[i] == top32[i, 0] for i in range(len(labels))])
    hit8 = np.array([labels[i] in top32[i, :8] for i in range(len(labels))])
    hit32 = np.array([labels[i] in top32[i, :32] for i in range(len(labels))])

    s0_mask = steps == 0
    task_all8: dict[str, bool] = {}
    task_all32: dict[str, bool] = {}
    for i, tid in enumerate(all_tids):
        task_all8[tid] = task_all8.get(tid, True) and bool(hit8[i])
        task_all32[tid] = task_all32.get(tid, True) and bool(hit32[i])

    dead_rescued = [tid for tid in NINE_DEAD_TASKS if task_all32.get(tid, False)]
    return {
        "all_h1": float(hit1.mean()),
        "all_h8": float(hit8.mean()),
        "all_h32": float(hit32.mean()),
        "step0_h8": float(hit8[s0_mask].mean()),
        "novel_h8": float(hit8[novel].mean()),
        "novel_h32": float(hit32[novel].mean()),
        "task_all8": sum(1 for v in task_all8.values() if v),
        "task_all32": sum(1 for v in task_all32.values() if v),
        "dead_rescued": len(dead_rescued),
        "dead_rescued_ids": dead_rescued,
        "sem_alpha": alpha_val,
    }


def run_variant(
    name: str,
    cfg: dict[str, Any],
    tr_loader: DataLoader,
    dev_loader: DataLoader,
    all_api_vecs: torch.Tensor,
    seen_mask: torch.Tensor,
    log_prior: torch.Tensor,
) -> dict[str, Any]:
    set_seed(42)
    model_cfg = {
        "emb_dim": int(all_api_vecs.size(1)),
        "d_model": 256,
        "ret_feat_dim": 71,
        "encoder_type": "gru",
        "dropout": 0.1,
        "max_history_len": 256,
    }
    model = FlatStepRetriever(**model_cfg)
    sem_alpha = nn.Parameter(torch.tensor(2.0, dtype=torch.float32)) if cfg.get("sem_res") else None

    params = list(model.parameters()) + ([sem_alpha] if sem_alpha is not None else [])
    optimizer = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15)

    best_score = (-1.0, -1.0)
    best_metrics: dict[str, Any] = {}
    best_epoch = -1
    best_state: dict[str, Any] | None = None

    t0 = time.monotonic()
    for ep in range(1, 16):
        model.train()
        for b in tr_loader:
            optimizer.zero_grad()
            logits = model(b["task_vecs"], b["h_api"], b["h_ret"], b["lens"], all_api_vecs)
            if sem_alpha is not None:
                logits = logits + sem_alpha.clamp(0.0, 10.0) * (b["task_vecs"] @ all_api_vecs.T)

            train_logits = logits
            if cfg.get("unseen_mask"):
                train_logits = train_logits.masked_fill(~seen_mask.unsqueeze(0), -1e9)
            tau = float(cfg.get("logit_adj_tau", 0.0))
            if tau > 0.0:
                train_logits = train_logits + tau * log_prior.unsqueeze(0)

            ce = F.cross_entropy(train_logits, b["labels"], reduction="none")
            if cfg.get("novel_weight", 1.0) != 1.0:
                w = torch.where(b["is_novel"], float(cfg["novel_weight"]), 1.0)
                loss = (ce * w).mean()
            else:
                loss = ce.mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
        scheduler.step()

        m = evaluate_dev(model, sem_alpha, dev_loader, all_api_vecs)
        cur_key = (m["novel_h8"], m["all_h8"]) if cfg.get("select_by_novel") else (m["all_h8"], m["novel_h8"])
        if cur_key > best_score:
            best_score = cur_key
            best_metrics = m
            best_epoch = ep
            best_state = {
                "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "model_config": model_cfg,
                "sem_alpha": float(sem_alpha.clamp(0.0, 10.0).item()) if sem_alpha is not None else 0.0,
                "epoch": ep,
                "metrics": m,
            }

    best_metrics["best_epoch"] = best_epoch
    best_metrics["seconds"] = round(time.monotonic() - t0, 1)
    if best_state is not None:
        torch.save(best_state, OUT_DIR / f"{name}_best.pt")
    return best_metrics


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    catalog: list[ApiCatalogItem] = read_jsonl(STORE / "1_canonical" / "catalog.jsonl", ApiCatalogItem)
    catalog_ids = [c.api_id for c in catalog]

    npz = np.load(CACHE_PATH)
    cache_ids = [str(x) for x in npz["api_ids"].tolist()]
    assert cache_ids == catalog_ids
    task_ids = [str(x) for x in npz["task_ids"].tolist()]
    all_api_vecs = torch.from_numpy(npz["api_vecs"].astype(np.float32))
    all_task_vecs = torch.from_numpy(npz["task_vecs"].astype(np.float32))
    api_to_idx = {a: i for i, a in enumerate(cache_ids)}
    task_to_idx = {t: i for i, t in enumerate(task_ids)}

    ds_tr = DynamicStepDataset(STORE / "1_canonical" / "tasks.jsonl", STORE / "1_canonical" / "traces.jsonl", SPLIT_PATH, "train", mode="full")
    ds_dev = DynamicStepDataset(STORE / "1_canonical" / "tasks.jsonl", STORE / "1_canonical" / "traces.jsonl", SPLIT_PATH, "dev", mode="full")
    tr_samples = [ds_tr[i] for i in range(len(ds_tr))]
    dev_samples = [ds_dev[i] for i in range(len(ds_dev))]

    counts = np.zeros((len(cache_ids),), dtype=np.float32)
    for s in tr_samples:
        counts[api_to_idx[s["label"]]] += 1.0
    seen_mask = torch.from_numpy(counts > 0)
    probs = (counts + 1.0) / (counts.sum() + len(counts))
    log_prior = torch.from_numpy(np.log(probs).astype(np.float32))
    print(f"[Setup] train={len(tr_samples)}, dev={len(dev_samples)}, seen_apis={int(seen_mask.sum())}/{len(cache_ids)}")

    tr_ds = StepDataset(tr_samples, api_to_idx, task_to_idx)
    dev_ds = StepDataset(dev_samples, api_to_idx, task_to_idx)
    collate = make_collate(all_api_vecs, all_task_vecs)
    tr_loader = DataLoader(tr_ds, batch_size=64, shuffle=True, collate_fn=collate)
    dev_loader = DataLoader(dev_ds, batch_size=64, shuffle=False, collate_fn=collate)

    variants = [
        ("baseline_ce", {"unseen_mask": False, "logit_adj_tau": 0.0, "novel_weight": 1.0, "sem_res": False, "select_by_novel": False}),
        ("unseen_mask", {"unseen_mask": True, "logit_adj_tau": 0.0, "novel_weight": 1.0, "sem_res": False, "select_by_novel": True}),
        ("logit_adj_0.5", {"unseen_mask": False, "logit_adj_tau": 0.5, "novel_weight": 1.0, "sem_res": False, "select_by_novel": True}),
        ("logit_adj_1.0", {"unseen_mask": False, "logit_adj_tau": 1.0, "novel_weight": 1.0, "sem_res": False, "select_by_novel": True}),
        ("unseen_mask_novel3x", {"unseen_mask": True, "logit_adj_tau": 0.0, "novel_weight": 3.0, "sem_res": False, "select_by_novel": True}),
        ("unseen_mask_sem_res", {"unseen_mask": True, "logit_adj_tau": 0.0, "novel_weight": 3.0, "sem_res": True, "select_by_novel": True}),
    ]

    results: dict[str, Any] = {}
    print(f"\n{'Variant':20s} | {'Ep':>2} | {'H@1':>6} | {'H@8':>6} | {'H@32':>6} | {'S0@8':>6} | {'Nov@8':>6} | {'Nov@32':>6} | {'TA@8':>5} | {'TA@32':>5} | {'9Dead':>5} | {'alpha':>5}")
    print("-" * 110)
    for name, cfg in variants:
        m = run_variant(name, cfg, tr_loader, dev_loader, all_api_vecs, seen_mask, log_prior)
        results[name] = m
        print(
            f"{name:20s} | {m['best_epoch']:2d} | {m['all_h1']:5.2%} | {m['all_h8']:5.2%} | {m['all_h32']:5.2%} | "
            f"{m['step0_h8']:5.2%} | {m['novel_h8']:5.2%} | {m['novel_h32']:5.2%} | {m['task_all8']:2d}/57 | "
            f"{m['task_all32']:2d}/57 | {m['dead_rescued']:2d}/9  | {m['sem_alpha']:5.2f}",
            flush=True,
        )

    (OUT_DIR / "summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
