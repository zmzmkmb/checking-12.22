#!/usr/bin/env python3
"""Phase 1 -> Phase 2 前置诊断：固定前 7 份文档与块前状态，仅替换第 8 份文档观察执行结果变化。"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 先导入 sandbox_runner 以继承其 freezegun 忽略配置与统一 prompt/提取逻辑
from appworld_v2.sandbox_runner import (  # noqa: E402
    SYSTEM_PROMPT,
    _truncate,
    extract_python_code,
)
from appworld_v2.llm_client import GeminiCodeClient  # noqa: E402
from appworld_v2.retriever_runtime import DEFAULT_STORE, OnlineStepRetriever  # noqa: E402

DEFAULT_DIAG_CASES = [
    ("fac291d_2", 0, "splitwise.login", "spotify.show_playlist_library"),
    ("396c5a2_1", 0, "todoist.login", "spotify.search_artists"),
    ("23cf851_1", 2, "venmo.show_sent_payment_requests", "venmo.login"),
    ("4fab96f_3", 2, "file_system.show_directory", "venmo.login"),
    ("d4e9306_3", 3, "spotify.show_album_library", "spotify.follow_artist"),
]


def compute_pool_coverage(source_run_dir: Path) -> dict[str, Any]:
    tasks_path = DEFAULT_STORE / "1_canonical" / "tasks.jsonl"
    tasks_map = {
        json.loads(l)["task_id"]: json.loads(l)
        for l in tasks_path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    summary = json.loads((source_run_dir / "summary.json").read_text(encoding="utf-8"))
    blocks_by_tid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for l in (source_run_dir / "block_logs.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            b = json.loads(l)
            blocks_by_tid[b["task_id"]].append(b)

    top8_covs, top32_covs = [], []
    for t in summary["tasks"]:
        tid = t["task_id"]
        gold = set(tasks_map[tid]["gold_unique_apis"])
        if not gold:
            continue
        seen8, seen32 = set(), set()
        for b in blocks_by_tid[tid]:
            t8 = b["top8_apis"]
            seen8.update(t8)
            seen32.update(t8 + (b.get("pool_8_to_32") or []))
        top8_covs.append(len(gold & seen8) / len(gold))
        top32_covs.append(len(gold & seen32) / len(gold))

    return {
        "num_tasks": len(top8_covs),
        "top8_gold_coverage": sum(top8_covs) / max(1, len(top8_covs)),
        "top32_gold_coverage": sum(top32_covs) / max(1, len(top32_covs)),
    }


def _build_user_msg(block_id: int, instruction: str, docs_text: str) -> str:
    if block_id == 0:
        return (
            f"Task Instruction:\n{instruction}\n\n"
            f"Retrieved Top-8 API Docs (Step {block_id}):\n{docs_text}\n\n"
            "Write your first Python code block:"
        )
    return (
        f"Refreshed Top-8 API Docs (Step {block_id}):\n{docs_text}\n\n"
        "Based on the previous execution output and the refreshed docs above, "
        "write the next Python code block:"
    )


def run_from_fork(
    *,
    task_id: str,
    fork_block_id: int,
    slot8_api: str,
    orig_blocks: list[dict[str, Any]],
    retriever: OnlineStepRetriever,
    llm: GeminiCodeClient,
    experiment_name: str,
    max_steps: int = 12,
) -> dict[str, Any]:
    """精确重放 0..fork_block_id-1 块，然后在 fork_block_id 处注入指定第 8 位 API 续跑。"""
    from appworld.environment import AppWorld

    retriever.reset(task_id)
    t0 = time.monotonic()

    fork_code = ""
    fork_biz_calls: list[str] = []
    all_biz_calls: list[str] = []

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

        # 1. 精确重放前 fork_block_id 个块
        for b_idx in range(fork_block_id):
            ob = orig_blocks[b_idx]
            docs_text = retriever.format_docs(ob["top8_apis"])
            messages.append(
                {"role": "user", "content": _build_user_msg(b_idx, instruction, docs_text)}
            )
            code = ob["generated_code"]
            messages.append({"role": "assistant", "content": f"```python\n{code}\n```"})
            block_raw_events.clear()
            exec_output = str(world.execute(code))
            for raw_ev in block_raw_events:
                retriever.record_event(
                    raw_ev["api_id"],
                    raw_ev["input_kwargs"],
                    raw_ev["response"],
                    success=raw_ev["success"],
                    error_type=raw_ev["error_type"],
                )
                if not raw_ev["api_id"].startswith("supervisor."):
                    all_biz_calls.append(raw_ev["api_id"])
            messages.append(
                {
                    "role": "user",
                    "content": f"Execution Output (Block {b_idx}):\n{_truncate(exec_output, 1500)}",
                }
            )

        # 2. 从 fork_block_id 起在线生成并执行至结束
        for b_idx in range(fork_block_id, max_steps):
            if b_idx == fork_block_id:
                orig_top8 = orig_blocks[b_idx]["top8_apis"]
                top8_apis = list(orig_top8[:7]) + [slot8_api]
            else:
                ret = retriever.retrieve(top_k=8, pool_k=32)
                top8_apis = ret["top_k_apis"]

            docs_text = retriever.format_docs(top8_apis)
            messages.append(
                {"role": "user", "content": _build_user_msg(b_idx, instruction, docs_text)}
            )

            llm_res = llm.generate(messages)
            code = extract_python_code(llm_res["text"])
            messages.append({"role": "assistant", "content": f"```python\n{code}\n```"})

            block_raw_events.clear()
            exec_output = str(world.execute(code))
            cur_biz: list[str] = []
            for raw_ev in block_raw_events:
                retriever.record_event(
                    raw_ev["api_id"],
                    raw_ev["input_kwargs"],
                    raw_ev["response"],
                    success=raw_ev["success"],
                    error_type=raw_ev["error_type"],
                )
                if not raw_ev["api_id"].startswith("supervisor."):
                    cur_biz.append(raw_ev["api_id"])
                    all_biz_calls.append(raw_ev["api_id"])

            if b_idx == fork_block_id:
                fork_code = code
                fork_biz_calls = cur_biz

            if world.task_completed():
                break
            messages.append(
                {
                    "role": "user",
                    "content": f"Execution Output (Block {b_idx}):\n{_truncate(exec_output, 1500)}",
                }
            )

        eval_res = world.evaluate()
        eval_dict = eval_res.to_dict() if hasattr(eval_res, "to_dict") else {}
        terminal_success = bool(getattr(eval_res, "success", eval_dict.get("success", False)))
        pass_count = int(getattr(eval_res, "pass_count", eval_dict.get("pass_count", 0)))
        total_count = int(getattr(eval_res, "total_count", eval_dict.get("total_count", 1)))

    return {
        "slot8_api": slot8_api,
        "terminal_success": terminal_success,
        "unit_pass_count": pass_count,
        "unit_total_count": total_count,
        "fork_code": fork_code,
        "fork_biz_calls": fork_biz_calls,
        "all_biz_calls": all_biz_calls,
        "seconds": round(time.monotonic() - t0, 2),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source-run", type=str, default="sandbox_dev57_gru_full_sonnet55")
    p.add_argument("--provider", choices=["gemini", "sonnet"], default="sonnet")
    p.add_argument("--model", type=str, default="claude-sonnet-5-5")
    p.add_argument("--key-indices", type=str, default="1,2")
    p.add_argument("--max-steps", type=int, default=12)
    p.add_argument(
        "--out-dir",
        type=str,
        default=str(DEFAULT_STORE / "4_runs" / "diag_slot8_replacement_sonnet55"),
    )
    args = p.parse_args()

    source_dir = DEFAULT_STORE / "4_runs" / args.source_run
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cov_stats = compute_pool_coverage(source_dir)
    print(
        f"[PoolCoverage] dev57 Top-8={cov_stats['top8_gold_coverage']:.4f}, "
        f"Top-32={cov_stats['top32_gold_coverage']:.4f}",
        flush=True,
    )

    blocks_by_tid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for l in (source_dir / "block_logs.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            b = json.loads(l)
            blocks_by_tid[b["task_id"]].append(b)
    for tid in blocks_by_tid:
        blocks_by_tid[tid].sort(key=lambda x: x["block_id"])

    allowed_indices = [int(x.strip()) for x in args.key_indices.split(",") if x.strip()]
    retriever = OnlineStepRetriever(mode="gru_full")
    llm = GeminiCodeClient(
        model=args.model,
        provider=args.provider,
        temperature=0.0,
        max_tokens=4096,
        allowed_key_indices=allowed_indices,
    )

    case_results: list[dict[str, Any]] = []
    for tid, fork_b, orig_s8, swap_s8 in DEFAULT_DIAG_CASES:
        orig_blocks = blocks_by_tid[tid]
        assert orig_blocks[fork_b]["top8_apis"][7] == orig_s8
        assert swap_s8 in (orig_blocks[fork_b].get("pool_8_to_32") or [])

        print(f"\n[Diag] {tid} @ block {fork_b}: {orig_s8} -> {swap_s8}", flush=True)
        res_a = run_from_fork(
            task_id=tid,
            fork_block_id=fork_b,
            slot8_api=orig_s8,
            orig_blocks=orig_blocks,
            retriever=retriever,
            llm=llm,
            experiment_name=f"v2_diag_{tid}_orig",
            max_steps=args.max_steps,
        )
        res_b = run_from_fork(
            task_id=tid,
            fork_block_id=fork_b,
            slot8_api=swap_s8,
            orig_blocks=orig_blocks,
            retriever=retriever,
            llm=llm,
            experiment_name=f"v2_diag_{tid}_swap",
            max_steps=args.max_steps,
        )

        code_changed = res_a["fork_code"].strip() != res_b["fork_code"].strip()
        called_at_fork = swap_s8 in res_b["fork_biz_calls"]
        called_any = swap_s8 in res_b["all_biz_calls"]
        row = {
            "task_id": tid,
            "fork_block_id": fork_b,
            "orig_slot8": orig_s8,
            "swap_slot8": swap_s8,
            "fork_code_changed": code_changed,
            "swapped_api_called_at_fork": called_at_fork,
            "swapped_api_called_any": called_any,
            "branch_orig": {
                "tgc": res_a["terminal_success"],
                "unit": f"{res_a['unit_pass_count']}/{res_a['unit_total_count']}",
                "unit_pass": res_a["unit_pass_count"],
                "unit_total": res_a["unit_total_count"],
                "seconds": res_a["seconds"],
            },
            "branch_swap": {
                "tgc": res_b["terminal_success"],
                "unit": f"{res_b['unit_pass_count']}/{res_b['unit_total_count']}",
                "unit_pass": res_b["unit_pass_count"],
                "unit_total": res_b["unit_total_count"],
                "seconds": res_b["seconds"],
            },
        }
        case_results.append(row)
        print(
            f"  -> code_changed={code_changed}, called_at_fork={called_at_fork}, "
            f"orig={row['branch_orig']['unit']} (PASS={row['branch_orig']['tgc']}), "
            f"swap={row['branch_swap']['unit']} (PASS={row['branch_swap']['tgc']})",
            flush=True,
        )

    payload = {"pool_coverage": cov_stats, "cases": case_results}
    (out_dir / "diagnosis.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    n_changed = sum(1 for c in case_results if c["fork_code_changed"])
    n_called = sum(1 for c in case_results if c["swapped_api_called_any"])
    n_improved = sum(
        1
        for c in case_results
        if (c["branch_swap"]["tgc"] and not c["branch_orig"]["tgc"])
        or (c["branch_swap"]["unit_pass"] > c["branch_orig"]["unit_pass"])
    )
    lines = [
        "# Phase 1 -> Phase 2 第 8 位替换诊断报告",
        "",
        f"- **基准运行**：`{args.source_run}`（`{args.model}`）",
        f"- **候选池 Gold API 覆盖率（`dev57`）**：Top-8 = **{cov_stats['top8_gold_coverage']:.1%}** ｜ **Top-32 = {cov_stats['top32_gold_coverage']:.1%}**",
        f"- **诊断汇总（5 题配对）**：代码发生变化 **{n_changed}/5** ｜ 成功调用新第 8 位 API **{n_called}/5** ｜ 断言/成败提升 **{n_improved}/5**",
        "",
        "| Task ID | Block | 原第 8 位 -> 替换第 8 位 | 代码变化 | 调用新 API | 原分支 (Unit/TGC) | 替换分支 (Unit/TGC) |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: |",
    ]
    for c in case_results:
        oa, ob = c["branch_orig"], c["branch_swap"]
        lines.append(
            f"| `{c['task_id']}` | {c['fork_block_id']} | `{c['orig_slot8']}` -> `{c['swap_slot8']}` "
            f"| {'YES' if c['fork_code_changed'] else 'NO'} "
            f"| {'YES' if c['swapped_api_called_any'] else 'NO'} "
            f"| {oa['unit']} ({'PASS' if oa['tgc'] else 'FAIL'}) "
            f"| {ob['unit']} ({'PASS' if ob['tgc'] else 'FAIL'}) |"
        )
    lines.append("")
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n诊断报告已保存至: {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
