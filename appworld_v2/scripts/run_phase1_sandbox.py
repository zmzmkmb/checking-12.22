#!/usr/bin/env python3
"""Phase 1 第 4 步：在 AppWorld 沙盒上运行端到端闭环评测并保存 block_logs.jsonl。"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from appworld_v2.llm_client import GeminiCodeClient  # noqa: E402
from appworld_v2.retriever_runtime import DEFAULT_STORE, OnlineStepRetriever  # noqa: E402
from appworld_v2.sandbox_runner import run_task_in_sandbox  # noqa: E402
from appworld_v2.schema import BlockLogEntry, write_jsonl  # noqa: E402

PILOT5_IDS = ["23cf851_1", "6bdbc26_1", "396c5a2_1", "68ee2c9_1", "df61dc5_1"]

_WORKER_STATE: dict[str, Any] = {}


def _init_worker(
    worker_queue: Any,
    provider: str,
    retriever_mode: str,
    checkpoint_path: str | None,
    model: str,
    max_tokens: int,
    reasoning_effort: str | None,
    run_name: str,
    max_steps: int,
    healthy_indices: list[int],
) -> None:
    import torch

    torch.set_num_threads(1)
    worker_id = int(worker_queue.get())
    retriever = OnlineStepRetriever(
        mode=retriever_mode,
        checkpoint_path=checkpoint_path if retriever_mode == "gru_full" else None,
    )
    llm = GeminiCodeClient(
        model=model,
        provider=provider,
        temperature=0.0,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        key_offset=worker_id,
        allowed_key_indices=healthy_indices,
    )
    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        {
            "worker_id": worker_id,
            "retriever": retriever,
            "llm": llm,
            "run_name": run_name,
            "max_steps": max_steps,
        }
    )
    print(
        f"[Worker w{worker_id}] initialized (key_offset={worker_id}, active_keys={len(llm.keys)})",
        flush=True,
    )
    if worker_id > 0:
        time.sleep(worker_id * 1.5)


def _run_one_task_worker(
    task_id: str,
) -> tuple[int, str, dict[str, Any] | None, list[dict[str, Any]] | None, str | None]:
    w_id = _WORKER_STATE["worker_id"]
    print(f"[w{w_id}] Starting {task_id} ...", flush=True)
    try:
        t_sum, b_logs = run_task_in_sandbox(
            task_id=task_id,
            retriever=_WORKER_STATE["retriever"],
            llm=_WORKER_STATE["llm"],
            experiment_name=f"v2_{_WORKER_STATE['run_name']}_w{w_id}",
            max_steps=_WORKER_STATE["max_steps"],
        )
        return w_id, task_id, t_sum, [b.to_dict() for b in b_logs], None
    except Exception:
        return w_id, task_id, None, None, traceback.format_exc()


def aggregate_metrics(task_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(task_summaries)
    tgc_count = sum(1 for t in task_summaries if t["terminal_success"])

    # SGC: 同一 scenario 下所有变体全部通过
    sc_groups: dict[str, list[bool]] = defaultdict(list)
    for t in task_summaries:
        sc_groups[t["scenario_id"]].append(bool(t["terminal_success"]))
    sgc_count = sum(1 for vals in sc_groups.values() if all(vals))

    cov_vals = [
        t["mean_block_tool_coverage"]
        for t in task_summaries
        if t["mean_block_tool_coverage"] is not None
    ]
    first_vals = [
        t["mean_block_first_api_hit"]
        for t in task_summaries
        if t["mean_block_first_api_hit"] is not None
    ]

    return {
        "num_tasks": n,
        "num_scenarios": len(sc_groups),
        "TGC": tgc_count / max(1, n),
        "TGC_count": f"{tgc_count}/{n}",
        "SGC": sgc_count / max(1, len(sc_groups)),
        "SGC_count": f"{sgc_count}/{len(sc_groups)}",
        "mean_block_tool_coverage": sum(cov_vals) / len(cov_vals) if cov_vals else 0.0,
        "mean_block_first_api_hit": sum(first_vals) / len(first_vals) if first_vals else 0.0,
        "avg_blocks": sum(t["num_blocks"] for t in task_summaries) / max(1, n),
        "total_prompt_tokens": sum(t["prompt_tokens"] for t in task_summaries),
        "total_completion_tokens": sum(t["completion_tokens"] for t in task_summaries),
        "avg_seconds_per_task": sum(t["seconds"] for t in task_summaries) / max(1, n),
    }


def format_markdown_report(
    args: argparse.Namespace, agg: dict[str, Any], task_summaries: list[dict[str, Any]]
) -> str:
    lines = [
        f"# Phase 1 端到端沙盒闭环评测报告 (`{args.run_name}`)",
        "",
        f"- **检索器模式**：`{args.retriever_mode}`",
        f"- **固定代码 LLM**：`{args.model}`",
        f"- **任务集**：`{args.task_set}`（{agg['num_tasks']} 任务 / {agg['num_scenarios']} 场景，max_steps={args.max_steps}）",
        "",
        "## 1. 汇总指标",
        "",
        f"- **TGC**：**{agg['TGC']:.1%}** ({agg['TGC_count']})",
        f"- **SGC**：**{agg['SGC']:.1%}** ({agg['SGC_count']})",
        f"- **块级工具覆盖 (`block_tool_coverage`)**：{agg['mean_block_tool_coverage']:.4f}",
        f"- **块内首个业务 API 命中率 (`block_first_api_hit`)**：{agg['mean_block_first_api_hit']:.4f}",
        f"- **平均代码块轮数**：{agg['avg_blocks']:.2f}",
        f"- **Token 消耗**：prompt={agg['total_prompt_tokens']:,}, completion={agg['total_completion_tokens']:,}",
        "",
        "## 2. 逐任务明细",
        "",
        "| Task ID | TGC | UnitPass | Blocks | BizCalls | BlockCov | FirstAPIHit | Tokens (P/C) | Time(s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for t in task_summaries:
        cov_s = f"{t['mean_block_tool_coverage']:.3f}" if t["mean_block_tool_coverage"] is not None else "-"
        fh_s = f"{t['mean_block_first_api_hit']:.3f}" if t["mean_block_first_api_hit"] is not None else "-"
        lines.append(
            f"| `{t['task_id']}` | {'PASS' if t['terminal_success'] else 'FAIL'} "
            f"| {t['unit_pass_count']}/{t['unit_total_count']} | {t['num_blocks']} | {t['total_biz_calls']} "
            f"| {cov_s} | {fh_s} | {t['prompt_tokens']}/{t['completion_tokens']} | {t['seconds']:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--provider", choices=["gemini", "sonnet"], default="gemini")
    p.add_argument("--retriever-mode", choices=["gru_full", "frozen_static"], default="gru_full")
    p.add_argument(
        "--checkpoint",
        type=str,
        default=str(DEFAULT_STORE / "4_runs" / "official_qwen3emb_gru_full" / "final_model.pt"),
    )
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--reasoning-effort", type=str, default=None)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--task-set", choices=["pilot5", "dev57"], default="pilot5")
    p.add_argument("--max-steps", type=int, default=12)
    p.add_argument("--workers", type=int, default=1, help="并发 worker 进程数（1=单进程，>1=多进程按 task 并行）")
    p.add_argument("--key-indices", type=str, default=None, help="指定使用的 Key 下标，逗号分隔（如 '2' 或 '0,2'）")
    p.add_argument("--resume", action="store_true", help="从 tasks_progress.jsonl 断点续跑")
    p.add_argument("--run-name", type=str, required=True)
    args = p.parse_args()

    allowed_indices: list[int] | None = None
    if args.key_indices is not None:
        allowed_indices = [int(x.strip()) for x in args.key_indices.split(",") if x.strip()]

    if args.task_set == "pilot5":
        task_ids = list(PILOT5_IDS)
    else:
        split_data = json.loads(
            (DEFAULT_STORE / "2_splits" / "appworld_official_train90_dev57.json").read_text(
                encoding="utf-8"
            )
        )
        task_ids = list(split_data["dev_task_ids"])

    out_dir = DEFAULT_STORE / "4_runs" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = out_dir / "tasks_progress.jsonl"
    block_logs_path = out_dir / "block_logs.jsonl"

    done_summaries: dict[str, dict[str, Any]] = {}
    if args.resume and progress_path.exists():
        for line in progress_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done_summaries[row["task_id"]] = row
    elif not args.resume:
        progress_path.unlink(missing_ok=True)
        block_logs_path.unlink(missing_ok=True)

    from appworld_v2.llm_client import load_provider_key_pool

    keys, _, default_model = load_provider_key_pool(args.provider)
    target_model = args.model or default_model
    pending_ids = [tid for tid in task_ids if tid not in done_summaries]
    print(
        f"[Sandbox] provider={args.provider}, mode={args.retriever_mode}, model={target_model}, "
        f"key_pool_size={len(keys)}, workers={args.workers}, "
        f"tasks={len(task_ids)}, resumed={len(done_summaries)}, pending={len(pending_ids)}",
        flush=True,
    )

    if args.workers <= 1:
        retriever = OnlineStepRetriever(
            mode=args.retriever_mode,
            checkpoint_path=args.checkpoint if args.retriever_mode == "gru_full" else None,
        )
        llm = GeminiCodeClient(
            model=target_model,
            provider=args.provider,
            temperature=0.0,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
            allowed_key_indices=allowed_indices,
        )
        print(f"[Sandbox] active_keys={len(llm.keys)}, allowed_indices={allowed_indices}", flush=True)
        for idx, tid in enumerate(task_ids, start=1):
            if tid in done_summaries:
                continue
            print(f"[{idx}/{len(task_ids)}] Running {tid} ...", flush=True)
            try:
                t_sum, b_logs = run_task_in_sandbox(
                    task_id=tid,
                    retriever=retriever,
                    llm=llm,
                    experiment_name=f"v2_{args.run_name}",
                    max_steps=args.max_steps,
                )
            except Exception:
                print(f"[ERROR] Task {tid} failed with exception:", flush=True)
                traceback.print_exc()
                continue
            done_summaries[tid] = t_sum
            with progress_path.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps(t_sum, ensure_ascii=False) + "\n")
                fp.flush()
            with block_logs_path.open("a", encoding="utf-8") as fb:
                for b in b_logs:
                    fb.write(json.dumps(b.to_dict(), ensure_ascii=False) + "\n")
                fb.flush()

            pass_so_far = sum(1 for v in done_summaries.values() if v["terminal_success"])
            print(
                f"    -> {'PASS' if t_sum['terminal_success'] else 'FAIL'} "
                f"(blocks={t_sum['num_blocks']}, biz_calls={t_sum['total_biz_calls']}, "
                f"cov={t_sum['mean_block_tool_coverage']}) | "
                f"累计 TGC={pass_so_far}/{len(done_summaries)}",
                flush=True,
            )
    elif pending_ids:
        from appworld_v2.llm_client import probe_healthy_key_indices

        if allowed_indices is not None:
            healthy_indices = allowed_indices
            print(f"[KeyProbe] Using user-specified key indices={healthy_indices}", flush=True)
        else:
            healthy_indices = probe_healthy_key_indices(
                target_model, reasoning_effort=args.reasoning_effort, provider=args.provider
            )
        if not healthy_indices:
            raise RuntimeError(f"All {args.provider} API keys failed health probe; aborting.")
        print(f"[KeyProbe] Active key indices={healthy_indices}", flush=True)

        mp_ctx = mp.get_context("spawn")
        with mp_ctx.Manager() as manager:
            worker_queue = manager.Queue()
            for wid in range(args.workers):
                worker_queue.put(wid)
            with ProcessPoolExecutor(
                max_workers=args.workers,
                mp_context=mp_ctx,
                initializer=_init_worker,
                initargs=(
                    worker_queue,
                    args.provider,
                    args.retriever_mode,
                    args.checkpoint if args.retriever_mode == "gru_full" else None,
                    target_model,
                    args.max_tokens,
                    args.reasoning_effort,
                    args.run_name,
                    args.max_steps,
                    healthy_indices,
                ),
            ) as executor:
                future_to_tid = {
                    executor.submit(_run_one_task_worker, tid): tid for tid in pending_ids
                }
                for fut in as_completed(future_to_tid):
                    tid = future_to_tid[fut]
                    try:
                        w_id, _, t_sum, b_log_dicts, err_tb = fut.result()
                    except Exception:
                        print(f"[ERROR] Task {tid} future failed with exception:", flush=True)
                        traceback.print_exc()
                        continue
                    if err_tb is not None or t_sum is None or b_log_dicts is None:
                        print(f"[ERROR] (w{w_id}) Task {tid} failed:\n{err_tb}", flush=True)
                        continue

                    done_summaries[tid] = t_sum
                    with progress_path.open("a", encoding="utf-8") as fp:
                        fp.write(json.dumps(t_sum, ensure_ascii=False) + "\n")
                        fp.flush()
                    with block_logs_path.open("a", encoding="utf-8") as fb:
                        for b_dict in b_log_dicts:
                            fb.write(json.dumps(b_dict, ensure_ascii=False) + "\n")
                        fb.flush()

                    pass_so_far = sum(1 for v in done_summaries.values() if v["terminal_success"])
                    print(
                        f"[{len(done_summaries)}/{len(task_ids)}] (w{w_id}) {tid} -> "
                        f"{'PASS' if t_sum['terminal_success'] else 'FAIL'} "
                        f"(blocks={t_sum['num_blocks']}, biz_calls={t_sum['total_biz_calls']}, "
                        f"cov={t_sum['mean_block_tool_coverage']}, {t_sum['seconds']}s) | "
                        f"累计 TGC={pass_so_far}/{len(done_summaries)}",
                        flush=True,
                    )

    task_summaries = [done_summaries[tid] for tid in task_ids if tid in done_summaries]
    agg = aggregate_metrics(task_summaries)
    summary_payload = {
        "run_name": args.run_name,
        "provider": args.provider,
        "retriever_mode": args.retriever_mode,
        "model": target_model,
        "reasoning_effort": args.reasoning_effort,
        "max_tokens": args.max_tokens,
        "workers": args.workers,
        "task_set": args.task_set,
        "max_steps": args.max_steps,
        "aggregate": agg,
        "tasks": task_summaries,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "report.md").write_text(
        format_markdown_report(args, agg, task_summaries), encoding="utf-8"
    )
    print(
        f"\n==> [{args.run_name}] TGC={agg['TGC']:.1%} ({agg['TGC_count']}), "
        f"BlockCov={agg['mean_block_tool_coverage']:.4f}, "
        f"FirstAPIHit={agg['mean_block_first_api_hit']:.4f}"
    )


if __name__ == "__main__":
    main()
