#!/usr/bin/env python3
"""只读导出旧向量缓存到 L3 显式 ID 缓存层，并校验与 L1 catalog/tasks 完全对齐。"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from appworld_v2.schema import ApiCatalogItem, TaskRecord, read_jsonl  # noqa: E402

SRC_NPZ = ROOT / "gemini_experiments" / "state_tail" / "cache_qwen35_2b" / "base_embeddings.npz"
CATALOG_PATH = ROOT / "appworld_v2" / "data_store" / "1_canonical" / "catalog.jsonl"
TASKS_PATH = ROOT / "appworld_v2" / "data_store" / "1_canonical" / "tasks.jsonl"
OUT_DIR = ROOT / "appworld_v2" / "data_store" / "3_caches" / "qwen35_2b_base"


def l2_normalize(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-8, None)
    return (vecs / norms).astype(np.float32)


def main() -> None:
    if not SRC_NPZ.exists():
        raise FileNotFoundError(f"Legacy cache not found: {SRC_NPZ}")

    catalog: list[ApiCatalogItem] = read_jsonl(CATALOG_PATH, ApiCatalogItem)
    tasks: list[TaskRecord] = read_jsonl(TASKS_PATH, TaskRecord)
    train_task_ids = [t.task_id for t in tasks if t.official_split == "train"]
    catalog_api_ids = [c.api_id for c in catalog]

    npz = np.load(SRC_NPZ)
    api_names = [str(x) for x in npz["api_names"].tolist()]
    task_ids = [str(x) for x in npz["task_ids"].tolist()]
    api_vecs_raw = npz["api_base_vecs"].astype(np.float32)
    task_vecs_raw = npz["task_base_vecs"].astype(np.float32)

    assert len(api_names) == api_vecs_raw.shape[0], "api_names length mismatch"
    assert len(task_ids) == task_vecs_raw.shape[0], "task_ids length mismatch"
    assert set(api_names) == set(catalog_api_ids), (
        f"API set mismatch: diff={set(api_names) ^ set(catalog_api_ids)}"
    )
    assert set(task_ids) == set(train_task_ids), (
        f"Task set mismatch: diff={set(task_ids) ^ set(train_task_ids)}"
    )

    # 检查 L2 范数情况并统一做 L2 归一化保存
    api_norms = np.linalg.norm(api_vecs_raw, axis=1)
    task_norms = np.linalg.norm(task_vecs_raw, axis=1)
    api_vecs = l2_normalize(api_vecs_raw)
    task_vecs = l2_normalize(task_vecs_raw)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_npz = OUT_DIR / "embeddings.npz"
    np.savez(
        out_npz,
        api_ids=np.array(api_names),
        api_vecs=api_vecs,
        task_ids=np.array(task_ids),
        task_vecs=task_vecs,
    )

    meta = {
        "backbone": "Qwen3.5-2B",
        "source_path": str(SRC_NPZ.relative_to(ROOT)),
        "num_apis": len(api_names),
        "num_tasks": len(task_ids),
        "dim": int(api_vecs.shape[1]),
        "dtype": "float32",
        "l2_normalized": True,
        "raw_api_norm_range": [float(api_norms.min()), float(api_norms.max())],
        "raw_task_norm_range": [float(task_norms.min()), float(task_norms.max())],
        "order_matches_l1_catalog": api_names == catalog_api_ids,
        "order_matches_l1_train_tasks": task_ids == train_task_ids,
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (OUT_DIR / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"已导出带显式 ID 的缓存到 {out_npz}")
    print(
        f"校验通过: apis={len(api_names)} (dim={api_vecs.shape[1]}), "
        f"tasks={len(task_ids)}, order_match=({meta['order_matches_l1_catalog']}, {meta['order_matches_l1_train_tasks']})"
    )


if __name__ == "__main__":
    main()
