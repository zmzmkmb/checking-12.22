"""AppWorld v2 Phase 1 端到端沙盒闭环执行器（检索 Top-8 -> 生成代码 -> 沙盒执行 -> 更新历史 -> 再检索）。"""

from __future__ import annotations

import copy
import re
import sys
import time
from pathlib import Path
from typing import Any

import freezegun

# 必须在导入 appworld 前配置 freezegun 忽略列表，防止外部 HTTPS/PyTorch/NumPy 被时间冻结干扰
freezegun.configure(
    extend_ignore_list=[
        "torch",
        "numpy",
        "transformers",
        "huggingface_hub",
        "tokenizers",
        "openai",
        "httpx",
        "httpcore",
        "anyio",
        "h11",
        "h2",
        "ssl",
        "urllib3",
        "certifi",
        "requests",
        "idna",
        "sniffio",
        "selectors",
        "select",
        "socket",
        "asyncio",
        "threading",
    ]
)

ROOT = Path(__file__).resolve().parents[1]
APPWORLD_SRC = ROOT / "external" / "SAGE" / "appworld" / "src"
if str(APPWORLD_SRC) not in sys.path:
    sys.path.insert(0, str(APPWORLD_SRC))

from .llm_client import GeminiCodeClient  # noqa: E402
from .retriever_runtime import OnlineStepRetriever  # noqa: E402
from .schema import BlockLogEntry  # noqa: E402

SYSTEM_PROMPT = """You are an autonomous Python coding agent operating inside the AppWorld sandbox.
You solve user tasks by calling app APIs through the pre-defined `apis` object and printing/inspecting outputs.

Rules:
1. Respond with ONLY ONE executable ```python ... ``` code block per turn. Do not include any prose outside the code block.
2. Always call `print(apis.supervisor.show_profile())` and `print(apis.supervisor.show_account_passwords())` when you need the user's identity or app login credentials.
3. Prefer the Top-8 retrieved API docs provided in the current turn. Use exact parameter names and types.
4. Once the task is finished, you MUST call `apis.supervisor.complete_task(answer=...)` (pass `answer=None` if no explicit return value is requested).
5. This is NOT a Jupyter notebook: bare expressions produce NO output. ALWAYS wrap API calls or variables in `print(...)` to inspect results (e.g., `print(apis.supervisor.show_profile())`)."""

CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_code(text: str) -> str:
    """从 LLM 输出中提取单个 Python 代码块。"""
    matches = CODE_BLOCK_RE.findall(text or "")
    if matches:
        return matches[0].strip()
    return (text or "").strip()


def _truncate(text: str, max_chars: int = 1500) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 15] + "\n...[truncated]"


def run_task_in_sandbox(
    *,
    task_id: str,
    retriever: OnlineStepRetriever,
    llm: GeminiCodeClient,
    experiment_name: str,
    max_steps: int = 12,
) -> tuple[dict[str, Any], list[BlockLogEntry]]:
    """在 AppWorld 沙盒中运行单个任务的完整闭环，返回任务指标摘要与 BlockLogEntry 列表。"""
    from appworld.environment import AppWorld

    retriever.reset(task_id)
    block_logs: list[BlockLogEntry] = []
    seen_docs_in_dialog: set[str] = set()
    total_prompt_tokens = 0
    total_completion_tokens = 0
    t_task0 = time.monotonic()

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

        for block_id in range(max_steps):
            ret = retriever.retrieve(top_k=8, pool_k=32)
            top8_apis: list[str] = ret["top_k_apis"]
            top8_scores: list[float] = ret["top_k_scores"]
            pool_8_to_32: list[str] = ret["pool_apis"][8:32]
            pre_history = retriever.get_history_snapshot()
            prev_docs_visible = sorted(seen_docs_in_dialog)

            docs_text = retriever.format_docs(top8_apis)
            if block_id == 0:
                user_msg = (
                    f"Task Instruction:\n{instruction}\n\n"
                    f"Retrieved Top-8 API Docs (Step {block_id}):\n{docs_text}\n\n"
                    "Write your first Python code block:"
                )
            else:
                user_msg = (
                    f"Refreshed Top-8 API Docs (Step {block_id}):\n{docs_text}\n\n"
                    "Based on the previous execution output and the refreshed docs above, "
                    "write the next Python code block:"
                )
            messages.append({"role": "user", "content": user_msg})
            seen_docs_in_dialog.update(top8_apis)

            llm_res = llm.generate(messages)
            total_prompt_tokens += llm_res["prompt_tokens"]
            total_completion_tokens += llm_res["completion_tokens"]
            code = extract_python_code(llm_res["text"])
            messages.append({"role": "assistant", "content": f"```python\n{code}\n```"})

            block_raw_events.clear()
            exec_output = str(world.execute(code))

            executed_summaries: list[dict[str, Any]] = []
            for raw_ev in block_raw_events:
                rec = retriever.record_event(
                    raw_ev["api_id"],
                    raw_ev["input_kwargs"],
                    raw_ev["response"],
                    success=raw_ev["success"],
                    error_type=raw_ev["error_type"],
                )
                executed_summaries.append(
                    {
                        "api_id": raw_ev["api_id"],
                        "success": raw_ev["success"],
                        "error_type": raw_ev["error_type"],
                        "is_supervisor": raw_ev["api_id"].startswith("supervisor."),
                        "return_features": rec["return_features"] if rec else None,
                    }
                )

            # 统计本块的业务 API 覆盖与首个业务 API 命中
            biz_called = [
                ev["api_id"] for ev in executed_summaries if not ev["is_supervisor"]
            ]
            uniq_biz_called = list(dict.fromkeys(biz_called))
            top8_set = set(top8_apis)
            cov = (
                sum(1 for a in uniq_biz_called if a in top8_set) / len(uniq_biz_called)
                if uniq_biz_called
                else None
            )
            first_hit = (biz_called[0] in top8_set) if biz_called else None

            post_state_summary = {
                "num_raw_calls": len(executed_summaries),
                "num_biz_calls": len(biz_called),
                "unique_biz_apis": uniq_biz_called,
                "block_tool_coverage": cov,
                "block_first_api_hit": first_hit,
                "task_completed": bool(world.task_completed()),
                "exec_output_preview": _truncate(exec_output, 400),
            }

            block_logs.append(
                BlockLogEntry(
                    task_id=task_id,
                    block_id=block_id,
                    pre_history=pre_history,
                    top8_apis=top8_apis,
                    top8_scores=top8_scores,
                    prev_docs_visible=prev_docs_visible,
                    generated_code=code,
                    executed_events=executed_summaries,
                    post_state_summary=post_state_summary,
                    terminal_success=None,
                    pool_8_to_32=pool_8_to_32,
                )
            )

            if world.task_completed():
                break
            messages.append(
                {
                    "role": "user",
                    "content": f"Execution Output (Block {block_id}):\n{_truncate(exec_output, 1500)}",
                }
            )

        eval_res = world.evaluate()
        eval_dict = eval_res.to_dict() if hasattr(eval_res, "to_dict") else {}
        terminal_success = bool(getattr(eval_res, "success", eval_dict.get("success", False)))
        pass_count = int(getattr(eval_res, "pass_count", eval_dict.get("pass_count", 0)))
        total_count = int(getattr(eval_res, "total_count", eval_dict.get("total_count", 1)))

    for entry in block_logs:
        entry.terminal_success = terminal_success

    cov_vals = [
        b.post_state_summary["block_tool_coverage"]
        for b in block_logs
        if b.post_state_summary.get("block_tool_coverage") is not None
    ]
    first_vals = [
        1.0 if b.post_state_summary["block_first_api_hit"] else 0.0
        for b in block_logs
        if b.post_state_summary.get("block_first_api_hit") is not None
    ]

    task_summary = {
        "task_id": task_id,
        "scenario_id": task_id.split("_")[0],
        "terminal_success": terminal_success,
        "unit_pass_count": pass_count,
        "unit_total_count": total_count,
        "num_blocks": len(block_logs),
        "total_biz_calls": sum(b.post_state_summary["num_biz_calls"] for b in block_logs),
        "mean_block_tool_coverage": float(sum(cov_vals) / len(cov_vals)) if cov_vals else None,
        "mean_block_first_api_hit": float(sum(first_vals) / len(first_vals)) if first_vals else None,
        "prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "seconds": round(time.monotonic() - t_task0, 2),
    }
    return task_summary, block_logs
