#!/usr/bin/env python3
"""Extract runtime API value-flow transitions from AppWorld solutions.

The old supervision used source-order adjacency. This script executes the
official compiled solution in a fresh AppWorld and records only structural
evidence about values flowing from one API response into a later API input.
Raw credentials and response values are never written to disk.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
SAGE_ROOT = ROOT / "external" / "SAGE"
sys.path.insert(0, str(SAGE_ROOT / "appworld" / "src"))


def digest(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=True, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def is_matchable(value: Any) -> bool:
    if value is None or isinstance(value, bool):
        return False
    if isinstance(value, str):
        return len(value) >= 4
    if isinstance(value, (int, float)):
        return value not in {0, 1, -1}
    return False


def leaves(value: Any, path: list[str] | None = None) -> list[tuple[list[str], Any]]:
    path = path or []
    if isinstance(value, dict):
        result: list[tuple[list[str], Any]] = []
        for key, child in value.items():
            result.extend(leaves(child, path + [str(key)]))
        return result
    if isinstance(value, list):
        result = []
        for index, child in enumerate(value):
            result.extend(leaves(child, path + [str(index)]))
        return result
    return [(path, value)]


def safe_shape(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): safe_shape(child) for key, child in value.items()}
    if isinstance(value, list):
        return [safe_shape(child) for child in value[:20]]
    return {"type": type(value).__name__}


def api_name(app_name: str, api_name_: str) -> str:
    return f"{app_name}.{api_name_}"


def run_task(task_id: str, experiment_name: str) -> dict[str, Any]:
    from appworld.environment import AppWorld

    events: list[dict[str, Any]] = []
    with AppWorld(
        task_id=task_id,
        experiment_name=experiment_name,
        ground_truth_mode="full",
        raise_on_failure=False,
        show_api_response_schemas=False,
    ) as world:
        original_request = world.requester.request

        def traced_request(
            _app_name: str,
            _api_name: str,
            *args: Any,
            **kwargs: Any,
        ) -> dict:
            # Copy before the requester mutates/normalizes request data.
            request_data = copy.deepcopy(kwargs)
            response = original_request(_app_name, _api_name, *args, **kwargs)
            events.append(
                {
                    "index": len(events),
                    "api": api_name(_app_name, _api_name),
                    "input_shape": safe_shape(request_data),
                    "input_leaves": [
                        {"path": path, "value": value}
                        for path, value in leaves(request_data)
                        if is_matchable(value)
                    ],
                    "output_shape": safe_shape(response),
                    "output_leaves": [
                        {"path": path, "value": value}
                        for path, value in leaves(response)
                        if is_matchable(value)
                    ],
                }
            )
            return response

        world.requester.request = traced_request
        code = world.task.ground_truth.compiled_solution_code
        output = world.execute(code + "\nsolution(apis, requester)")
        evaluation = world.evaluate()

    transitions: list[dict[str, Any]] = []
    for target in events:
        for target_leaf in target["input_leaves"]:
            value_digest = digest(target_leaf["value"])
            for source in reversed(events[: target["index"]]):
                source_paths = [
                    item["path"]
                    for item in source["output_leaves"]
                    if digest(item["value"]) == value_digest
                ]
                if not source_paths:
                    continue
                # Attribute the value to its latest unambiguous prior producer,
                # avoiding one edge for every earlier echo of the same value.
                if len(source_paths) == 1:
                    transitions.append(
                        {
                            "task_id": task_id,
                            "source_api": source["api"],
                            "target_api": target["api"],
                            "source_output_path": source_paths[0],
                            "target_input_path": target_leaf["path"],
                            "source_call_index": source["index"],
                            "target_call_index": target["index"],
                            "evidence_type": "runtime_value_flow",
                            "confidence": 1.0,
                        }
                    )
                break

    # Deduplicate repeated page calls and repeated use of the same value.
    unique = {}
    for row in transitions:
        key = tuple(
            json.dumps(row[field], ensure_ascii=True, sort_keys=True)
            if isinstance(row[field], list)
            else row[field]
            for field in (
                "source_api",
                "target_api",
                "source_output_path",
                "target_input_path",
            )
        )
        unique[key] = row
    transitions = list(unique.values())
    return {
        "task_id": task_id,
        "execution_output_type": type(output).__name__,
        "execution_output_digest": digest(output),
        "evaluation_success": bool(evaluation.success),
        "num_api_events": len(events),
        "events": [
            {
                "index": event["index"],
                "api": event["api"],
                "input_shape": event["input_shape"],
                "input_leaves": [
                    {"path": leaf["path"], "type": type(leaf["value"]).__name__}
                    for leaf in event["input_leaves"]
                ],
                "output_shape": event["output_shape"],
                "output_leaves": [
                    {"path": leaf["path"], "type": type(leaf["value"]).__name__}
                    for leaf in event["output_leaves"]
                ],
            }
            for event in events
        ],
        "runtime_value_transitions": transitions,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train", choices=("train", "dev", "test_normal", "test_challenge"))
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--experiment-name", default="runtime_transition_extraction_v1")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reproduction" / "results" / "appworld_api_transition_runtime_v1.json",
    )
    args = parser.parse_args()

    from appworld.task import load_task_ids

    task_ids = load_task_ids(args.split)[: args.limit]
    rows = []
    failures = []
    for index, task_id in enumerate(task_ids, start=1):
        print(f"[{index}/{len(task_ids)}] {task_id}", flush=True)
        try:
            rows.append(run_task(task_id, args.experiment_name))
        except Exception as exc:  # keep the batch auditable
            failures.append(
                {
                    "task_id": task_id,
                    "error_type": type(exc).__name__,
                }
            )
            print(f"  failed: {type(exc).__name__}", flush=True)

    transitions = [
        transition
        for row in rows
        for transition in row["runtime_value_transitions"]
    ]
    pair_counts = Counter(
        (row["source_api"], row["target_api"]) for row in transitions
    )
    payload = {
        "experiment": "appworld_runtime_value_transition_v1",
        "purpose": "Replace source-order adjacency with executed response-to-input evidence.",
        "split": args.split,
        "requested_task_count": len(task_ids),
        "completed_task_count": len(rows),
        "failed_task_count": len(failures),
        "tasks": rows,
        "failures": failures,
        "transition_statistics": {
            "runtime_transition_count": len(transitions),
            "unique_api_pair_count": len(pair_counts),
            "top_api_pairs": [
                {"source_api": source, "target_api": target, "count": count}
                for (source, target), count in pair_counts.most_common(30)
            ],
            "evaluation_success_count": sum(
                1 for row in rows if row["evaluation_success"]
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(payload["transition_statistics"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
