#!/usr/bin/env python3
"""构建 AppWorld v2 的 L1 标准事实层、L2 纯 ID 切分层及 447 vs 4271 口径审计报告。"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from appworld_v2.schema import (  # noqa: E402
    ApiCatalogItem,
    TaskRecord,
    TaskTrace,
    TraceEvent,
    extract_doc_return_fields,
    extract_return_features,
    write_jsonl,
)

APPWORLD_DATA = ROOT / "external" / "SAGE" / "appworld" / "data"
V3_TRACE_PATH = ROOT / "appworld_v2" / "data_store" / "1_canonical" / "raw_train90_runtime.json"
DEV57_TRACE_PATH = ROOT / "appworld_v2" / "data_store" / "1_canonical" / "raw_dev57_runtime.json"
OUT_ROOT = ROOT / "appworld_v2" / "data_store"

HELDOUT_APPS = ["spotify", "phone", "venmo", "file_system", "simple_note"]


def build_catalog() -> list[ApiCatalogItem]:
    """读取 AppWorld 标准 API 文档（排除 supervisor），构建 catalog。"""
    catalog: list[ApiCatalogItem] = []
    api_docs_dir = APPWORLD_DATA / "api_docs" / "standard"
    for path in sorted(api_docs_dir.glob("*.json")):
        app = path.stem
        if app == "supervisor":
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        for api_name, item in payload.items():
            api_id = f"{app}.{api_name}"
            description = str(item.get("description", ""))
            params = item.get("parameters", [])
            doc_input_fields = sorted(
                {str(p.get("name", "")) for p in params if p.get("name")}
            )
            resp_schemas = item.get("response_schemas", {})
            success_schema = resp_schemas.get("success") if isinstance(resp_schemas, dict) else None
            doc_return_fields = extract_doc_return_fields(success_schema)

            param_str = " ".join(
                f"{p.get('name', '')} {p.get('description', '')}" for p in params
            )
            raw_doc_text = f"{api_id} {description} {param_str}".strip()

            catalog.append(
                ApiCatalogItem(
                    api_id=api_id,
                    app=app,
                    name=api_name,
                    method=str(item.get("method", "")).upper(),
                    path=str(item.get("path", "")),
                    description=description,
                    doc_input_fields=doc_input_fields,
                    doc_return_fields=doc_return_fields,
                    raw_doc_text=raw_doc_text,
                )
            )
    return catalog


def build_traces(v3_data: dict[str, Any]) -> list[TaskTrace]:
    """从 v3_train90.json 构建保留完整原始事件流的 TaskTrace 列表。"""
    traces: list[TaskTrace] = []
    for task_obj in v3_data["tasks"]:
        task_id = task_obj["task_id"]
        eval_success = bool(task_obj.get("evaluation_success", True))
        raw_events = task_obj["events"]

        trace_events: list[TraceEvent] = []
        biz_idx = 0
        seen_biz_apis: set[str] = set()

        for raw_i, ev in enumerate(raw_events):
            api_id = ev["api"]
            is_sup = api_id.startswith("supervisor.")
            if is_sup:
                cur_biz_idx = None
            else:
                cur_biz_idx = biz_idx
                biz_idx += 1
                seen_biz_apis.add(api_id)

            ret_feat = extract_return_features(
                ev.get("input_shape"),
                ev.get("output_shape"),
                ev.get("output_leaves"),
                success=True,
                error_type=None,
            )
            trace_events.append(
                TraceEvent(
                    raw_index=raw_i,
                    biz_step_idx=cur_biz_idx,
                    api_id=api_id,
                    is_supervisor=is_sup,
                    return_features=ret_feat,
                )
            )

        traces.append(
            TaskTrace(
                task_id=task_id,
                evaluation_success=eval_success,
                num_raw_events=len(trace_events),
                num_biz_events=biz_idx,
                num_unique_biz_apis=len(seen_biz_apis),
                events=trace_events,
            )
        )
    return traces


def build_tasks(traces_by_id: dict[str, TaskTrace]) -> list[TaskRecord]:
    """构建 train (90) + dev (57) 的 TaskRecord，强制读取真实 instruction。"""
    tasks: list[TaskRecord] = []
    for split_name in ("train", "dev"):
        split_file = APPWORLD_DATA / "datasets" / f"{split_name}.txt"
        task_ids = [line.strip() for line in split_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        for tid in task_ids:
            spec_path = APPWORLD_DATA / "tasks" / tid / "specs.json"
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            instruction = str(spec.get("instruction", "")).strip()
            if not instruction:
                raise ValueError(f"Empty instruction for task {tid}")
            scenario_id = tid.split("_")[0]

            if tid in traces_by_id:
                biz_apis = [
                    ev.api_id for ev in traces_by_id[tid].events if not ev.is_supervisor
                ]
                involved_apps = sorted({api.split(".")[0] for api in biz_apis})
                gold_unique_apis = sorted(set(biz_apis))
            else:
                req_apps_path = APPWORLD_DATA / "tasks" / tid / "ground_truth" / "required_apps.json"
                if req_apps_path.exists():
                    req_apps = json.loads(req_apps_path.read_text(encoding="utf-8"))
                    involved_apps = sorted({str(a) for a in req_apps if str(a) != "supervisor"})
                else:
                    involved_apps = []
                gold_unique_apis = []

            tasks.append(
                TaskRecord(
                    task_id=tid,
                    scenario_id=scenario_id,
                    official_split=split_name,
                    instruction=instruction,
                    involved_apps=involved_apps,
                    gold_unique_apis=gold_unique_apis,
                )
            )
    return tasks


def build_splits(
    train_tasks: list[TaskRecord], traces_by_id: dict[str, TaskTrace]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """生成 scenario_70_15_15 与 loo_5app_strict 两套纯 ID 划分清单。"""
    # 1. Scenario 70/15/15 split
    scenario_groups: dict[str, list[str]] = defaultdict(list)
    for t in train_tasks:
        scenario_groups[t.scenario_id].append(t.task_id)

    scenarios = sorted(scenario_groups.keys())
    n_sc = len(scenarios)
    n_train = int(0.70 * n_sc)
    n_dev = int(0.85 * n_sc) - n_train

    train_scenarios = scenarios[:n_train]
    dev_scenarios = scenarios[n_train : n_train + n_dev]
    test_scenarios = scenarios[n_train + n_dev :]

    assert not (set(train_scenarios) & set(dev_scenarios))
    assert not (set(train_scenarios) & set(test_scenarios))
    assert not (set(dev_scenarios) & set(test_scenarios))

    scenario_split = {
        "name": "appworld_scenario_70_15_15",
        "source_official_split": "train",
        "num_scenarios": n_sc,
        "train_scenarios": train_scenarios,
        "dev_scenarios": dev_scenarios,
        "test_scenarios": test_scenarios,
        "train_task_ids": [tid for sc in train_scenarios for tid in sorted(scenario_groups[sc])],
        "dev_task_ids": [tid for sc in dev_scenarios for tid in sorted(scenario_groups[sc])],
        "test_task_ids": [tid for sc in test_scenarios for tid in sorted(scenario_groups[sc])],
    }

    # 2. Strict 5-app Leave-One-Out split
    loo_folds: dict[str, Any] = {}
    for heldout_app in HELDOUT_APPS:
        train_ids: list[str] = []
        test_ids: list[str] = []
        for t in train_tasks:
            if heldout_app in t.involved_apps:
                test_ids.append(t.task_id)
            else:
                train_ids.append(t.task_id)

        # 严格断言：训练折中没有任何任务涉及 heldout_app（含跨 App 任务）
        for tid in train_ids:
            tr = traces_by_id[tid]
            for ev in tr.events:
                if not ev.is_supervisor:
                    assert not ev.api_id.startswith(f"{heldout_app}."), (
                        f"Leakage detected: {tid} uses {ev.api_id} in fold {heldout_app}"
                    )

        loo_folds[heldout_app] = {
            "heldout_app": heldout_app,
            "train_task_ids": sorted(train_ids),
            "test_task_ids": sorted(test_ids),
        }

    loo_split = {
        "name": "appworld_loo_5app_strict",
        "source_official_split": "train",
        "heldout_apps": HELDOUT_APPS,
        "folds": loo_folds,
    }
    return scenario_split, loo_split


def generate_audit_report(
    catalog: list[ApiCatalogItem],
    tasks: list[TaskRecord],
    all_traces: list[TaskTrace],
    scenario_split: dict[str, Any],
    loo_split: dict[str, Any],
    official_split: dict[str, Any],
) -> str:
    """生成 447 步 vs 4,271 步口径审计与切分统计报告。"""
    tasks_by_id = {t.task_id: t for t in tasks}
    traces_by_id = {tr.task_id: tr for tr in all_traces}
    traces = [tr for tr in all_traces if tasks_by_id[tr.task_id].official_split == "train"]
    dev_traces = [tr for tr in all_traces if tasks_by_id[tr.task_id].official_split == "dev"]

    total_raw = sum(tr.num_raw_events for tr in traces)
    total_biz = sum(tr.num_biz_events for tr in traces)
    total_uniq_biz = sum(tr.num_unique_biz_apis for tr in traces)

    tasks_with_repeat = [tr for tr in traces if tr.num_biz_events > tr.num_unique_biz_apis]

    repeat_api_counter: Counter[str] = Counter()
    for tr in traces:
        counts = Counter(ev.api_id for ev in tr.events if not ev.is_supervisor)
        for api, c in counts.items():
            if c > 1:
                repeat_api_counter[api] += c - 1

    # 挑选 2 条带循环/高频重复的代表性任务做详尽抽查
    sorted_rep = sorted(
        tasks_with_repeat,
        key=lambda tr: (tr.num_biz_events - tr.num_unique_biz_apis, tr.num_biz_events),
        reverse=True,
    )
    sample_traces = sorted_rep[:2]

    lines: list[str] = [
        "# AppWorld 447 步 vs 4,271 步口径审计报告",
        "",
        "## 1. 三种统计口径汇总（基于 90 条 `train` 参考轨迹）",
        "",
        "| 统计口径 | 总步数 | 含重复任务数 | 说明 |",
        "| :--- | :---: | :---: | :--- |",
        f"| 全部原始事件（含 `supervisor.*`） | **{total_raw:,}** | - | `v3_train90.json` 原始执行事件流总长度 |",
        f"| **业务 API 原始调用（新路线口径，允许重复）** | **{total_biz:,}** | **{len(tasks_with_repeat)} / {len(traces)}** | 剔除 `supervisor.*`，每次实际业务 API 调用均计一步 |",
        f"| 任务内去重首次业务 API（v5 口径） | **{total_uniq_biz}** | 0 / {len(traces)} | 每个任务内仅计每个业务 API 首次出现（`sum(unique_biz_apis)`） |",
        "",
        f"> **结论确认**：v5 报告的 `447` 步即为“按任务去重后的唯一业务 API 总数”；而真实执行轨迹中 `78 / 90` 个任务存在循环或多次调用同一 API，按新路线保留全部业务调用可得到 **{total_biz:,} 条**有效步骤样本（约 9.5 倍于 447）。",
        "",
        "## 2. 高频重复调用 API Top-5（按额外重复次数排序）",
        "",
        "| 排名 | API ID | 额外重复调用次数 |",
        "| :---: | :--- | :---: |",
    ]
    for rank, (api, cnt) in enumerate(repeat_api_counter.most_common(5), start=1):
        lines.append(f"| {rank} | `{api}` | {cnt} |")

    lines.extend(["", "## 3. 带循环参考任务抽查（2 条代表性样本）", ""])
    for idx, tr in enumerate(sample_traces, start=1):
        task_rec = tasks_by_id[tr.task_id]
        biz_seq = [ev.api_id for ev in tr.events if not ev.is_supervisor]
        api_counts = Counter(biz_seq)
        top_rep_api, top_rep_cnt = api_counts.most_common(1)[0]
        # 找出连续重复片段示例
        snippet_indices = [i for i, a in enumerate(biz_seq) if a == top_rep_api][:6]
        lines.extend(
            [
                f"### 样本 {idx}：`{tr.task_id}`（场景 `{task_rec.scenario_id}`）",
                f"- **用户指令**：{task_rec.instruction}",
                f"- **口径对比**：原始事件 `{tr.num_raw_events}` 步 ｜ 业务 API 总调用 `{tr.num_biz_events}` 步 ｜ 去重唯一业务 API `{tr.num_unique_biz_apis}` 个",
                f"- **高频重复 API**：`{top_rep_api}` 在本任务中被调用了 **{top_rep_cnt} 次**（业务步位置示例：`{snippet_indices}`）。",
                "",
            ]
        )

    lines.extend(
        [
            "## 4. `v3_train90.json` 当前字段完备性与后续补充说明",
            "",
            "- **已直接提取字段**：`api_id`、`biz_step_idx`、`return_type`、`is_empty`、`item_count`、`has_pagination`、`actual_return_fields`（已排除类型描述符占位符 `'type'`）。",
            "- **当前缺失需后续补充的状态**：`v3_train90.json` 全部 90 条均为参考程序成功轨迹（`evaluation_success=True`），未记录历史失败调用的真实 HTTP error / 异常状态码与错误信息。第一阶段端到端接入沙盒执行后，线上 `block_logs.jsonl` 将自动补充真实的 `success=False` 与 `error_type` 分布。",
            "",
            "## 5. 两套切分清单统计（L2 `2_splits/`）",
            "",
            "### 5.1 Scenario 70/15/15 切分（`appworld_scenario_70_15_15.json`）",
            "",
            "| Split | Scenario 数 | 任务数 | 业务步样本数（允许重复） |",
            "| :--- | :---: | :---: | :---: |",
        ]
    )

    for split_key, sc_key in [
        ("train", "train_scenarios"),
        ("dev", "dev_scenarios"),
        ("test", "test_scenarios"),
    ]:
        tids = scenario_split[f"{split_key}_task_ids"]
        steps = sum(traces_by_id[tid].num_biz_events for tid in tids)
        lines.append(f"| `{split_key}` | {len(scenario_split[sc_key])} | {len(tids)} | {steps} |")

    lines.extend(
        [
            "",
            "### 5.2 严格 5-App LOO 切分（`appworld_loo_5app_strict.json`，训练折剔除所有跨 App 涉及留出 App 的任务）",
            "",
            "| 留出 App | Train 任务数 | Train 业务步数 | Test 任务数 | Test 业务步数 |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for app in loo_split["heldout_apps"]:
        fd = loo_split["folds"][app]
        tr_steps = sum(traces_by_id[tid].num_biz_events for tid in fd["train_task_ids"])
        te_steps = sum(traces_by_id[tid].num_biz_events for tid in fd["test_task_ids"])
        lines.append(
            f"| `{app}` | {len(fd['train_task_ids'])} | {tr_steps} | {len(fd['test_task_ids'])} | {te_steps} |"
        )

    if dev_traces:
        dev_raw = sum(tr.num_raw_events for tr in dev_traces)
        dev_biz = sum(tr.num_biz_events for tr in dev_traces)
        dev_uniq = sum(tr.num_unique_biz_apis for tr in dev_traces)
        lines.extend(
            [
                "",
                "### 5.3 官方标准 `train90 -> dev57` 划分（`appworld_official_train90_dev57.json`）",
                "",
                "| Split | 场景数 | 任务数 | 原始事件数 | 业务步数（允许重复） | 去重业务 API 数 |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
                f"| `train` (全量) | {len(official_split['train_scenarios'])} | {len(official_split['train_task_ids'])} | {total_raw:,} | {total_biz:,} | {total_uniq_biz} |",
                f"| `dev` (官方评测) | {len(official_split['dev_scenarios'])} | {len(official_split['dev_task_ids'])} | {dev_raw:,} | {dev_biz:,} | {dev_uniq} |",
            ]
        )

    lines.append("")
    return "\n".join(lines)


def build_official_split(tasks: list[TaskRecord]) -> dict[str, Any]:
    """构建官方 train90 -> dev57 不切分标准划分清单，并断言零场景重叠。"""
    train_tasks = [t for t in tasks if t.official_split == "train"]
    dev_tasks = [t for t in tasks if t.official_split == "dev"]
    train_scenarios = sorted({t.scenario_id for t in train_tasks})
    dev_scenarios = sorted({t.scenario_id for t in dev_tasks})
    assert not (set(train_scenarios) & set(dev_scenarios)), "Scenario leakage between train and dev!"
    dev_ids = [t.task_id for t in dev_tasks]
    return {
        "name": "appworld_official_train90_dev57",
        "note": "Use full official train90 without internal splitting; evaluate on official dev57.",
        "train_scenarios": train_scenarios,
        "dev_scenarios": dev_scenarios,
        "train_task_ids": [t.task_id for t in train_tasks],
        "dev_task_ids": dev_ids,
        "test_task_ids": dev_ids,
    }


def main() -> None:
    print("[1/5] 构建 catalog.jsonl ...")
    catalog = build_catalog()
    write_jsonl(OUT_ROOT / "1_canonical" / "catalog.jsonl", catalog)
    print(f"      -> {len(catalog)} 个业务 API")

    print("[2/5] 构建 traces.jsonl ...")
    v3_data = json.loads(V3_TRACE_PATH.read_text(encoding="utf-8"))
    traces = build_traces(v3_data)
    if DEV57_TRACE_PATH.exists():
        dev57_data = json.loads(DEV57_TRACE_PATH.read_text(encoding="utf-8"))
        dev_traces = build_traces(dev57_data)
        traces.extend(dev_traces)
        print(f"      -> 已合并 dev57 运行时轨迹（+{len(dev_traces)} 条，业务步 +{sum(t.num_biz_events for t in dev_traces)}）")
    traces_by_id = {tr.task_id: tr for tr in traces}
    write_jsonl(OUT_ROOT / "1_canonical" / "traces.jsonl", traces)
    print(f"      -> 共 {len(traces)} 条轨迹，业务步总数 {sum(t.num_biz_events for t in traces)}")

    print("[3/5] 构建 tasks.jsonl ...")
    tasks = build_tasks(traces_by_id)
    write_jsonl(OUT_ROOT / "1_canonical" / "tasks.jsonl", tasks)
    print(f"      -> {len(tasks)} 条任务（train={sum(1 for t in tasks if t.official_split=='train')}, dev={sum(1 for t in tasks if t.official_split=='dev')}）")

    print("[4/5] 构建 2_splits/ ...")
    train_tasks = [t for t in tasks if t.official_split == "train"]
    scenario_split, loo_split = build_splits(train_tasks, traces_by_id)
    official_split = build_official_split(tasks)
    splits_dir = OUT_ROOT / "2_splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    (splits_dir / "appworld_scenario_70_15_15.json").write_text(
        json.dumps(scenario_split, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (splits_dir / "appworld_loo_5app_strict.json").write_text(
        json.dumps(loo_split, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (splits_dir / "appworld_official_train90_dev57.json").write_text(
        json.dumps(official_split, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("      -> 已生成 appworld_scenario_70_15_15.json, appworld_loo_5app_strict.json 与 appworld_official_train90_dev57.json")

    print("[5/5] 生成 audit_447_vs_runtime_report.md ...")
    report_md = generate_audit_report(catalog, tasks, traces, scenario_split, loo_split, official_split)
    (OUT_ROOT / "audit_447_vs_runtime_report.md").write_text(report_md, encoding="utf-8")
    print("完成！")


if __name__ == "__main__":
    main()
