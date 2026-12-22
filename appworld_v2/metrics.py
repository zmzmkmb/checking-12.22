"""AppWorld v2 Phase 1 排序评测指标与 L4 预测输出工具。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def _subset_metrics(ranks: np.ndarray) -> dict[str, float | int]:
    """根据 1-based rank 数组计算 H@1, H@8, H@10, MRR。"""
    n = int(len(ranks))
    if n == 0:
        return {"count": 0, "H@1": 0.0, "H@8": 0.0, "H@10": 0.0, "MRR": 0.0}
    return {
        "count": n,
        "H@1": float(np.mean(ranks <= 1)),
        "H@8": float(np.mean(ranks <= 8)),
        "H@10": float(np.mean(ranks <= 10)),
        "MRR": float(np.mean(1.0 / ranks)),
    }


def compute_ranking_metrics(
    scores: np.ndarray,
    label_indices: np.ndarray,
    biz_step_indices: np.ndarray,
) -> dict[str, dict[str, float | int]]:
    """计算 overall、step0 和 non_step0 的 H@1, H@8, H@10, MRR。

    Args:
        scores: [N, num_apis] 预测分数矩阵
        label_indices: [N] 真实目标 API 索引
        biz_step_indices: [N] 当前样本的业务步序号（0 为首步）
    """
    n = scores.shape[0]
    order = np.argsort(-scores, axis=1, kind="stable")
    # 找每个样本 label_indices[i] 在 order[i] 中的位置（1-based）
    ranks = np.empty(n, dtype=np.int64)
    for i in range(n):
        pos = np.where(order[i] == label_indices[i])[0]
        if len(pos) == 0:
            raise ValueError(f"Label index {label_indices[i]} not found in row {i}")
        ranks[i] = int(pos[0]) + 1

    step0_mask = biz_step_indices == 0
    non_step0_mask = biz_step_indices > 0

    return {
        "overall": _subset_metrics(ranks),
        "step0": _subset_metrics(ranks[step0_mask]),
        "non_step0": _subset_metrics(ranks[non_step0_mask]),
    }


def save_predictions_jsonl(
    path: Path | str,
    samples: list[dict[str, Any]],
    scores: np.ndarray,
    catalog_api_ids: list[str],
    top_k: int = 32,
) -> None:
    """按 L4 标准格式写入 predictions.jsonl（每条保存 Top-K API 与分数）。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    order = np.argsort(-scores, axis=1, kind="stable")[:, :top_k]
    with p.open("w", encoding="utf-8") as f:
        for i, sample in enumerate(samples):
            top_indices = order[i]
            row = {
                "task_id": sample["task_id"],
                "biz_step_idx": int(sample["biz_step_idx"]),
                "label": sample["label"],
                "ranked_api_ids": [catalog_api_ids[int(j)] for j in top_indices],
                "scores": [float(scores[i, int(j)]) for j in top_indices],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
