#!/usr/bin/env python3
"""在完整官方 train90（4,271 业务步，不切分）上全量训练，并在官方 dev57（3,021 业务步）上评测。"""

from __future__ import annotations

import json
import sys
from argparse import Namespace
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from appworld_v2.metrics import compute_ranking_metrics, save_predictions_jsonl  # noqa: E402
from appworld_v2.schema import ApiCatalogItem, read_jsonl  # noqa: E402
from appworld_v2.scripts.train_phase1_retriever import (  # noqa: E402
    DEFAULT_STORE,
    load_samples_for_run,
    run_training,
)

CACHE_PATH = DEFAULT_STORE / "3_caches" / "qwen3_emb_0.6b" / "embeddings.npz"
OFFICIAL_SPLIT = DEFAULT_STORE / "2_splits" / "appworld_official_train90_dev57.json"


def eval_frozen_static(run_name: str) -> dict[str, Any]:
    catalog: list[ApiCatalogItem] = read_jsonl(
        DEFAULT_STORE / "1_canonical" / "catalog.jsonl", ApiCatalogItem
    )
    catalog_api_ids = [c.api_id for c in catalog]

    npz = np.load(CACHE_PATH)
    cache_api_ids = [str(x) for x in npz["api_ids"].tolist()]
    cache_task_ids = [str(x) for x in npz["task_ids"].tolist()]
    assert cache_api_ids == catalog_api_ids

    api_vecs = npz["api_vecs"].astype(np.float32)
    task_vecs = npz["task_vecs"].astype(np.float32)
    api_id_to_idx = {aid: i for i, aid in enumerate(cache_api_ids)}
    task_id_to_idx = {tid: i for i, tid in enumerate(cache_task_ids)}

    _, _, test_samples = load_samples_for_run(
        DEFAULT_STORE, OFFICIAL_SPLIT, None, "instruction_only"
    )
    t_idxs = np.array([task_id_to_idx[s["task_id"]] for s in test_samples], dtype=np.int64)
    labels = np.array([api_id_to_idx[s["label"]] for s in test_samples], dtype=np.int64)
    steps = np.array([int(s["biz_step_idx"]) for s in test_samples], dtype=np.int64)

    scores = task_vecs[t_idxs] @ api_vecs.T
    test_metrics = compute_ranking_metrics(scores, labels, steps)

    run_dir = DEFAULT_STORE / "4_runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    save_predictions_jsonl(
        run_dir / "test_predictions.jsonl", test_samples, scores, catalog_api_ids, top_k=32
    )
    out = {
        "run_name": run_name,
        "best_epoch": 0,
        "final_epoch": 0,
        "test": test_metrics,
        "test_final_epoch": test_metrics,
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"==> [{run_name}] (frozen cosine) | "
        f"dev57 H@1={test_metrics['overall']['H@1']:.4f}, "
        f"H@8={test_metrics['overall']['H@8']:.4f}, "
        f"H@10={test_metrics['overall']['H@10']:.4f}, "
        f"MRR={test_metrics['overall']['MRR']:.4f}"
    )
    return out


def make_args(run_name: str, mode: str, encoder: str) -> Namespace:
    return Namespace(
        data_store=str(DEFAULT_STORE),
        cache_path=str(CACHE_PATH),
        split_path=str(OFFICIAL_SPLIT),
        fold=None,
        mode=mode,
        encoder=encoder,
        d_model=256,
        dropout=0.1,
        epochs=15,
        batch_size=64,
        lr=1e-3,
        weight_decay=1e-2,
        seed=42,
        device="cpu",
        run_name=run_name,
    )


def fmt_row(label: str, m: dict[str, dict[str, float | int]]) -> str:
    ov = m["overall"]
    s0 = m["step0"]
    ns = m["non_step0"]
    return (
        f"| {label} | {ov['H@1']:.4f} | **{ov['H@8']:.4f}** | {ov['H@10']:.4f} | {ov['MRR']:.4f} "
        f"| {s0['H@8']:.4f} | {ns['H@8']:.4f} |"
    )


def main() -> None:
    print("=== 官方 train90 (4,271 步, 不切分) 全量训练 -> 官方 dev57 (3,021 步) 评测 ===")
    results: list[tuple[str, dict[str, Any]]] = []
    results.append(
        ("`frozen_static` (`Qwen3-Emb-0.6B`)", eval_frozen_static("official_qwen3emb_frozen_static"))
    )

    for run_name, label, mode, enc in [
        ("official_qwen3emb_gru_instruction_only", "① `GRU (instruction_only)`", "instruction_only", "gru"),
        ("official_qwen3emb_gru_instruction_history", "② `GRU (instruction+history)`", "instruction+history", "gru"),
        ("official_qwen3emb_gru_full", "③ `GRU (full: +实际返回)`", "full", "gru"),
        ("official_qwen3emb_transformer_full", "④ `Transformer (full: +实际返回)`", "full", "transformer"),
    ]:
        res = run_training(make_args(run_name, mode, enc))
        results.append((label, res))

    lines = [
        "# AppWorld v2 官方划分全量训练评测报告 (`train90 -> dev57`)",
        "",
        "- **训练集**：官方 `train` 全部 **90** 条任务 / **4,271** 业务步（不切分，零样本浪费）",
        "- **评测集**：官方 `dev` 全部 **57** 条任务 / **3,021** 业务步（19 个全新场景，与 `train` 30 场景零重叠）",
        "- **冻结编码器**：`Qwen/Qwen3-Embedding-0.6B`（`1024d` L2 归一化向量）",
        "",
        "## 1. 终末固定 Epoch（`final_model.pt`, epoch=15，无 dev 选模泄露）",
        "",
        "| 模型 / 输入模式 | Overall H@1 | **Overall H@8** | Overall H@10 | Overall MRR | 首步 H@8 (`step=0`) | 非首步 H@8 (`step>0`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, res in results:
        lines.append(fmt_row(label, res["test_final_epoch"]))

    lines.extend(
        [
            "",
            "## 2. 最佳 Dev H@8 Checkpoint（`best_model.pt`，仅作上界参考）",
            "",
            "| 模型 / 输入模式 | Best Ep | Overall H@1 | **Overall H@8** | Overall H@10 | Overall MRR | 首步 H@8 (`step=0`) | 非首步 H@8 (`step>0`) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for label, res in results:
        m = res["test"]
        ov, s0, ns = m["overall"], m["step0"], m["non_step0"]
        lines.append(
            f"| {label} | {res['best_epoch']} | {ov['H@1']:.4f} | **{ov['H@8']:.4f}** | {ov['H@10']:.4f} | {ov['MRR']:.4f} "
            f"| {s0['H@8']:.4f} | {ns['H@8']:.4f} |"
        )
    lines.append("")

    summary_path = DEFAULT_STORE / "4_runs" / "phase1_official_train90_dev57_summary.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n官方划分全量训练汇总报告已保存至: {summary_path}")


if __name__ == "__main__":
    main()
