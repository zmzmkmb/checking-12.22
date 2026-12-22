#!/usr/bin/env python3
"""运行 Phase 1 第 3 步完整消融实验（Scenario 三组输入 + Transformer + 5-App LOO）并生成汇总表。"""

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

CACHE_PATH = DEFAULT_STORE / "3_caches" / "qwen35_2b_base" / "embeddings.npz"
SCENARIO_SPLIT = DEFAULT_STORE / "2_splits" / "appworld_scenario_70_15_15.json"
LOO_SPLIT = DEFAULT_STORE / "2_splits" / "appworld_loo_5app_strict.json"


def eval_frozen_cosine_static(
    split_path: Path, fold: str | None, run_name: str
) -> dict[str, Any]:
    """零训练冻结余弦静态基线：直接使用 task_vec @ api_vec.T。"""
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
        DEFAULT_STORE, split_path, fold, "instruction_only"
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
        "test": test_metrics,
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"==> [{run_name}] (frozen cosine) | "
        f"Test H@1={test_metrics['overall']['H@1']:.4f}, "
        f"H@8={test_metrics['overall']['H@8']:.4f}, "
        f"H@10={test_metrics['overall']['H@10']:.4f}, "
        f"MRR={test_metrics['overall']['MRR']:.4f}"
    )
    return out


def make_args(
    run_name: str,
    split_path: Path,
    mode: str,
    encoder: str = "gru",
    fold: str | None = None,
) -> Namespace:
    return Namespace(
        data_store=str(DEFAULT_STORE),
        cache_path=str(CACHE_PATH),
        split_path=str(split_path),
        fold=fold,
        mode=mode,
        encoder=encoder,
        d_model=256,
        dropout=0.1,
        epochs=25,
        batch_size=64,
        lr=1e-3,
        weight_decay=1e-2,
        seed=42,
        device="cpu",
        run_name=run_name,
    )


def fmt_row(name: str, m: dict[str, dict[str, float | int]]) -> str:
    ov = m["overall"]
    s0 = m["step0"]
    ns = m["non_step0"]
    return (
        f"| {name} | {ov['H@1']:.4f} | **{ov['H@8']:.4f}** | {ov['H@10']:.4f} | {ov['MRR']:.4f} "
        f"| {s0['H@8']:.4f} | {ns['H@8']:.4f} |"
    )


def main() -> None:
    print("=== 1. Scenario 70/15/15 切分：三组输入消融与架构对照 ===")
    sc_results: list[tuple[str, dict[str, Any]]] = []

    sc_results.append(
        (
            "`frozen_cosine_static` (零训练基线)",
            eval_frozen_cosine_static(SCENARIO_SPLIT, None, "sc_frozen_cosine_static"),
        )
    )
    for run_name, label, mode, enc in [
        ("sc_gru_instruction_only", "① `GRU (instruction_only)`", "instruction_only", "gru"),
        ("sc_gru_instruction_history", "② `GRU (instruction+history)`", "instruction+history", "gru"),
        ("sc_gru_full", "③ `GRU (full: +实际返回)`", "full", "gru"),
        ("sc_transformer_full", "④ `Transformer (full: +实际返回)`", "full", "transformer"),
    ]:
        res = run_training(make_args(run_name, SCENARIO_SPLIT, mode, enc, fold=None))
        sc_results.append((label, res))

    print("\n=== 2. 严格 5-App LOO 切分：未见 App 泛化评测 ===")
    loo_payload = json.loads(LOO_SPLIT.read_text(encoding="utf-8"))
    heldout_apps: list[str] = loo_payload["heldout_apps"]

    loo_static: dict[str, dict[str, Any]] = {}
    loo_gru_full: dict[str, dict[str, Any]] = {}
    for app in heldout_apps:
        loo_static[app] = eval_frozen_cosine_static(
            LOO_SPLIT, app, f"loo_{app}_frozen_cosine"
        )
        loo_gru_full[app] = run_training(
            make_args(f"loo_{app}_gru_full", LOO_SPLIT, "full", "gru", fold=app)
        )

    # 生成 Markdown 汇总报告
    lines = [
        "# AppWorld v2 Phase 1 平坦分类检索器消融汇总",
        "",
        "> 冻结文本编码器：`Qwen3.5-2B`（`2048d` L2 归一化向量，与 API 投影共享打分，全库 451 路 softmax 交叉熵，无已执行 API 屏蔽）。",
        "",
        "## 1. Scenario 70/15/15 切分测试集结果（`test` = 5 场景 / 15 任务 / 476 业务步）",
        "",
        "| 模型 / 输入模式 | Overall H@1 | **Overall H@8** | Overall H@10 | Overall MRR | 首步 H@8 (`step=0`) | 非首步 H@8 (`step>0`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, res in sc_results:
        lines.append(fmt_row(label, res["test"]))

    lines.extend(
        [
            "",
            "## 2. 严格 5-App LOO 测试集结果（训练折已剔除所有涉及留出 App 的跨 App 任务）",
            "",
            "| 留出 App | 测试步数 | Static H@1 | **Static H@8** | Static MRR | `GRU (full)` H@1 | **`GRU (full)` H@8** | `GRU (full)` H@10 | `GRU (full)` MRR |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    macro_static = {"H@1": [], "H@8": [], "MRR": []}
    macro_gru = {"H@1": [], "H@8": [], "H@10": [], "MRR": []}

    for app in heldout_apps:
        st = loo_static[app]["test"]["overall"]
        gr = loo_gru_full[app]["test"]["overall"]
        macro_static["H@1"].append(st["H@1"])
        macro_static["H@8"].append(st["H@8"])
        macro_static["MRR"].append(st["MRR"])
        macro_gru["H@1"].append(gr["H@1"])
        macro_gru["H@8"].append(gr["H@8"])
        macro_gru["H@10"].append(gr["H@10"])
        macro_gru["MRR"].append(gr["MRR"])
        lines.append(
            f"| `{app}` | {gr['count']} | {st['H@1']:.4f} | **{st['H@8']:.4f}** | {st['MRR']:.4f} "
            f"| {gr['H@1']:.4f} | **{gr['H@8']:.4f}** | {gr['H@10']:.4f} | {gr['MRR']:.4f} |"
        )

    lines.append(
        f"| **5-App 宏平均** | - | {np.mean(macro_static['H@1']):.4f} | **{np.mean(macro_static['H@8']):.4f}** | {np.mean(macro_static['MRR']):.4f} "
        f"| {np.mean(macro_gru['H@1']):.4f} | **{np.mean(macro_gru['H@8']):.4f}** | {np.mean(macro_gru['H@10']):.4f} | {np.mean(macro_gru['MRR']):.4f} |"
    )
    lines.append("")

    summary_path = DEFAULT_STORE / "4_runs" / "phase1_ablation_summary.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n汇总报告已保存至: {summary_path}")


if __name__ == "__main__":
    main()
