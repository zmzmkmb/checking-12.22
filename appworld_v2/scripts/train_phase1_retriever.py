#!/usr/bin/env python3
"""AppWorld v2 Phase 1 平坦分类检索器训练与评测脚本。"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from appworld_v2.dataset import DynamicStepDataset  # noqa: E402
from appworld_v2.metrics import compute_ranking_metrics, save_predictions_jsonl  # noqa: E402
from appworld_v2.models import FlatStepRetriever, encode_return_features_vec  # noqa: E402
from appworld_v2.schema import ApiCatalogItem, read_jsonl  # noqa: E402

DEFAULT_STORE = ROOT / "appworld_v2" / "data_store"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cpu")
    return torch.device(device_arg)


class EncodedStepDataset(Dataset):
    """将 DynamicStepDataset 样本转为索引与预编码返回特征（不落盘）。"""

    def __init__(
        self,
        samples: list[dict[str, Any]],
        api_id_to_idx: dict[str, int],
        task_id_to_idx: dict[str, int],
        mode: str,
    ) -> None:
        self.samples = samples
        self.api_id_to_idx = api_id_to_idx
        self.task_id_to_idx = task_id_to_idx
        self.mode = mode

        self.encoded: list[dict[str, Any]] = []
        for s in samples:
            t_idx = task_id_to_idx[s["task_id"]]
            l_idx = api_id_to_idx[s["label"]]
            if mode == "instruction_only" or not s["history"]:
                h_api_idxs: list[int] = []
                h_ret_vecs = np.zeros((0, 71), dtype=np.float32)
            else:
                h_api_idxs = [api_id_to_idx[ev["api_id"]] for ev in s["history"]]
                if mode == "full":
                    h_ret_vecs = np.stack(
                        [encode_return_features_vec(ev.get("return_features")) for ev in s["history"]],
                        axis=0,
                    ).astype(np.float32)
                else:
                    h_ret_vecs = np.zeros((len(h_api_idxs), 71), dtype=np.float32)

            self.encoded.append(
                {
                    "task_idx": t_idx,
                    "hist_api_idxs": h_api_idxs,
                    "hist_ret_vecs": h_ret_vecs,
                    "label_idx": l_idx,
                    "biz_step_idx": int(s["biz_step_idx"]),
                }
            )

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.encoded[idx]


def make_collate_fn(all_api_vecs: torch.Tensor, all_task_vecs: torch.Tensor):
    emb_dim = all_api_vecs.size(1)

    def collate_fn(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        bsz = len(batch)
        task_idxs = torch.tensor([b["task_idx"] for b in batch], dtype=torch.long)
        task_vecs = all_task_vecs[task_idxs]
        labels = torch.tensor([b["label_idx"] for b in batch], dtype=torch.long)
        biz_steps = torch.tensor([b["biz_step_idx"] for b in batch], dtype=torch.long)
        hist_lens = torch.tensor([len(b["hist_api_idxs"]) for b in batch], dtype=torch.long)

        max_len = int(hist_lens.max().item())
        if max_len == 0:
            hist_api_vecs = torch.zeros((bsz, 0, emb_dim), dtype=torch.float32)
            hist_ret_vecs = torch.zeros((bsz, 0, 71), dtype=torch.float32)
        else:
            hist_api_vecs = torch.zeros((bsz, max_len, emb_dim), dtype=torch.float32)
            hist_ret_vecs = torch.zeros((bsz, max_len, 71), dtype=torch.float32)
            for i, b in enumerate(batch):
                cur_l = len(b["hist_api_idxs"])
                if cur_l > 0:
                    idx_t = torch.tensor(b["hist_api_idxs"], dtype=torch.long)
                    hist_api_vecs[i, :cur_l] = all_api_vecs[idx_t]
                    hist_ret_vecs[i, :cur_l] = torch.from_numpy(b["hist_ret_vecs"])

        return {
            "task_vecs": task_vecs,
            "hist_api_vecs": hist_api_vecs,
            "hist_ret_vecs": hist_ret_vecs,
            "hist_lens": hist_lens,
            "labels": labels,
            "biz_step_indices": biz_steps,
        }

    return collate_fn


@torch.no_grad()
def evaluate_model(
    model: FlatStepRetriever,
    loader: DataLoader,
    all_api_vecs: torch.Tensor,
    device: torch.device,
) -> tuple[dict[str, dict[str, float | int]], np.ndarray]:
    model.eval()
    all_scores: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_steps: list[np.ndarray] = []
    api_vecs_dev = all_api_vecs.to(device)

    for batch in loader:
        logits = model(
            batch["task_vecs"].to(device),
            batch["hist_api_vecs"].to(device),
            batch["hist_ret_vecs"].to(device),
            batch["hist_lens"].to(device),
            api_vecs_dev,
        )
        all_scores.append(logits.cpu().numpy())
        all_labels.append(batch["labels"].numpy())
        all_steps.append(batch["biz_step_indices"].numpy())

    scores_np = np.concatenate(all_scores, axis=0)
    labels_np = np.concatenate(all_labels, axis=0)
    steps_np = np.concatenate(all_steps, axis=0)
    metrics = compute_ranking_metrics(scores_np, labels_np, steps_np)
    return metrics, scores_np


def load_samples_for_run(
    store: Path, split_path: Path, fold: str | None, mode: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """加载 train / val / test 样本；若为 LOO 无独立 dev 则从 train 按 scenario 划分 15% 作 val。"""
    tasks_path = store / "1_canonical" / "tasks.jsonl"
    traces_path = store / "1_canonical" / "traces.jsonl"
    split_payload = json.loads(split_path.read_text(encoding="utf-8"))

    if fold is None:
        ds_tr = DynamicStepDataset(tasks_path, traces_path, split_path, "train", mode=mode)
        ds_dev = DynamicStepDataset(tasks_path, traces_path, split_path, "dev", mode=mode)
        ds_te = DynamicStepDataset(tasks_path, traces_path, split_path, "test", mode=mode)
        return (
            [ds_tr[i] for i in range(len(ds_tr))],
            [ds_dev[i] for i in range(len(ds_dev))],
            [ds_te[i] for i in range(len(ds_te))],
        )

    ds_tr_all = DynamicStepDataset(tasks_path, traces_path, split_path, "train", fold=fold, mode=mode)
    ds_te = DynamicStepDataset(tasks_path, traces_path, split_path, "test", fold=fold, mode=mode)

    all_tr_samples = [ds_tr_all[i] for i in range(len(ds_tr_all))]
    sc_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in all_tr_samples:
        sc_groups[s["scenario_id"]].append(s)

    scenarios = sorted(sc_groups.keys())
    n_val_sc = max(2, int(round(0.15 * len(scenarios))))
    val_scenarios = set(scenarios[-n_val_sc:])
    train_samples = [s for s in all_tr_samples if s["scenario_id"] not in val_scenarios]
    val_samples = [s for s in all_tr_samples if s["scenario_id"] in val_scenarios]
    test_samples = [ds_te[i] for i in range(len(ds_te))]
    return train_samples, val_samples, test_samples


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    set_seed(args.seed)
    device = resolve_device(args.device)
    store = Path(args.data_store)
    split_path = Path(args.split_path)

    # 加载 L1 catalog 与 L3 显式 ID 缓存
    catalog: list[ApiCatalogItem] = read_jsonl(store / "1_canonical" / "catalog.jsonl", ApiCatalogItem)
    catalog_api_ids = [c.api_id for c in catalog]

    cache_npz = np.load(Path(args.cache_path))
    cache_api_ids = [str(x) for x in cache_npz["api_ids"].tolist()]
    cache_task_ids = [str(x) for x in cache_npz["task_ids"].tolist()]
    assert cache_api_ids == catalog_api_ids, "L3 cache api_ids order mismatch with L1 catalog"

    all_api_vecs = torch.from_numpy(cache_npz["api_vecs"].astype(np.float32))
    all_task_vecs = torch.from_numpy(cache_npz["task_vecs"].astype(np.float32))
    api_id_to_idx = {aid: i for i, aid in enumerate(cache_api_ids)}
    task_id_to_idx = {tid: i for i, tid in enumerate(cache_task_ids)}

    train_samples, val_samples, test_samples = load_samples_for_run(
        store, split_path, args.fold, args.mode
    )

    tr_ds = EncodedStepDataset(train_samples, api_id_to_idx, task_id_to_idx, args.mode)
    val_ds = EncodedStepDataset(val_samples, api_id_to_idx, task_id_to_idx, args.mode)
    te_ds = EncodedStepDataset(test_samples, api_id_to_idx, task_id_to_idx, args.mode)

    collate_fn = make_collate_fn(all_api_vecs, all_task_vecs)
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    te_loader = DataLoader(te_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    model_cfg = {
        "emb_dim": int(all_api_vecs.size(1)),
        "d_model": args.d_model,
        "ret_feat_dim": 71,
        "encoder_type": args.encoder,
        "dropout": args.dropout,
        "max_history_len": 256,
    }
    model = FlatStepRetriever(**model_cfg).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()

    run_dir = store / "4_runs" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "best_model.pt"

    best_val_h8 = -1.0
    best_val_mrr = -1.0
    best_epoch = -1
    api_vecs_dev = all_api_vecs.to(device)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_n = 0
        for batch in tr_loader:
            optimizer.zero_grad()
            logits = model(
                batch["task_vecs"].to(device),
                batch["hist_api_vecs"].to(device),
                batch["hist_ret_vecs"].to(device),
                batch["hist_lens"].to(device),
                api_vecs_dev,
            )
            loss = criterion(logits, batch["labels"].to(device))
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}: {loss.item()}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            bs = batch["labels"].size(0)
            total_loss += float(loss.item()) * bs
            total_n += bs
        scheduler.step()

        val_metrics, _ = evaluate_model(model, val_loader, all_api_vecs, device)
        val_h8 = float(val_metrics["overall"]["H@8"])
        val_mrr = float(val_metrics["overall"]["MRR"])

        if (val_h8 > best_val_h8) or (val_h8 == best_val_h8 and val_mrr > best_val_mrr):
            best_val_h8 = val_h8
            best_val_mrr = val_mrr
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model_cfg,
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                },
                ckpt_path,
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(
                f"[{args.run_name}] epoch {epoch:02d}/{args.epochs} "
                f"loss={total_loss/max(1,total_n):.4f} "
                f"val_H@1={val_metrics['overall']['H@1']:.4f} "
                f"val_H@8={val_h8:.4f} val_MRR={val_mrr:.4f}"
            )

    # 保存终末 epoch checkpoint 并评测（完全不依赖 dev 选模，避免泄露）
    final_ckpt_path = run_dir / "final_model.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": model_cfg,
            "epoch": args.epochs,
        },
        final_ckpt_path,
    )
    final_test_metrics, _ = evaluate_model(model, te_loader, all_api_vecs, device)

    # 加载最优 dev H@8 checkpoint 做评测
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    val_metrics, _ = evaluate_model(model, val_loader, all_api_vecs, device)
    test_metrics, test_scores = evaluate_model(model, te_loader, all_api_vecs, device)

    pred_path = run_dir / "test_predictions.jsonl"
    save_predictions_jsonl(pred_path, test_samples, test_scores, catalog_api_ids, top_k=32)

    # 复现性自检：重新加载 checkpoint 对前 16 条 test 样本推理并核对 Top-8
    check_model = FlatStepRetriever(**ckpt["model_config"]).to(device)
    check_model.load_state_dict(ckpt["model_state_dict"])
    check_ds = EncodedStepDataset(test_samples[:16], api_id_to_idx, task_id_to_idx, args.mode)
    check_loader = DataLoader(check_ds, batch_size=16, shuffle=False, collate_fn=collate_fn)
    _, check_scores = evaluate_model(check_model, check_loader, all_api_vecs, device)
    saved_lines = [json.loads(l) for l in pred_path.read_text(encoding="utf-8").splitlines()[:16]]
    for i, row in enumerate(saved_lines):
        top8_re = [catalog_api_ids[int(j)] for j in np.argsort(-check_scores[i], kind="stable")[:8]]
        assert row["ranked_api_ids"][:8] == top8_re, f"Reproducibility mismatch at test sample {i}"

    config_out = vars(args).copy()
    config_out["best_epoch"] = best_epoch
    config_out["num_train_samples"] = len(train_samples)
    config_out["num_val_samples"] = len(val_samples)
    config_out["num_test_samples"] = len(test_samples)
    (run_dir / "config.json").write_text(json.dumps(config_out, indent=2, ensure_ascii=False), encoding="utf-8")

    metrics_out = {
        "run_name": args.run_name,
        "best_epoch": best_epoch,
        "final_epoch": args.epochs,
        "val": val_metrics,
        "test": test_metrics,
        "test_final_epoch": final_test_metrics,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"==> [{args.run_name}] DONE | "
        f"Final(ep{args.epochs}) H@8={final_test_metrics['overall']['H@8']:.4f}, MRR={final_test_metrics['overall']['MRR']:.4f} | "
        f"Best(ep{best_epoch}) H@1={test_metrics['overall']['H@1']:.4f}, H@8={test_metrics['overall']['H@8']:.4f}, "
        f"H@10={test_metrics['overall']['H@10']:.4f}, MRR={test_metrics['overall']['MRR']:.4f}"
    )
    return metrics_out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-store", type=str, default=str(DEFAULT_STORE))
    p.add_argument(
        "--cache-path",
        type=str,
        default=str(DEFAULT_STORE / "3_caches" / "qwen35_2b_base" / "embeddings.npz"),
    )
    p.add_argument(
        "--split-path",
        type=str,
        default=str(DEFAULT_STORE / "2_splits" / "appworld_scenario_70_15_15.json"),
    )
    p.add_argument("--fold", type=str, default=None)
    p.add_argument("--mode", choices=["instruction_only", "instruction+history", "full"], default="full")
    p.add_argument("--encoder", choices=["gru", "transformer"], default="gru")
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--run-name", type=str, required=True)
    return p.parse_args()


if __name__ == "__main__":
    run_training(parse_args())
