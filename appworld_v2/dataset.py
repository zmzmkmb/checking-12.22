"""AppWorld v2 动态步骤级数据集（按轨迹内存动态切片，不落盘展开）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from .schema import TaskRecord, TaskTrace, read_jsonl

InputMode = Literal["instruction_only", "instruction+history", "full"]


class DynamicStepDataset:
    """按 (task_id, biz_step_idx) 动态切片构造监督样本的数据集。

    严格保证无未来泄漏：样本 (task_id, t) 仅可见 biz_step_idx < t 的业务事件。
    """

    def __init__(
        self,
        tasks_path: Path | str,
        traces_path: Path | str,
        split_path: Path | str,
        split_name: str = "train",
        *,
        fold: str | None = None,
        mode: InputMode = "full",
    ) -> None:
        if mode not in ("instruction_only", "instruction+history", "full"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.mode: InputMode = mode
        self.split_name = split_name
        self.fold = fold

        tasks: list[TaskRecord] = read_jsonl(tasks_path, TaskRecord)
        self.tasks_by_id: dict[str, TaskRecord] = {t.task_id: t for t in tasks}

        traces: list[TaskTrace] = read_jsonl(traces_path, TaskTrace)
        self.traces_by_id: dict[str, TaskTrace] = {tr.task_id: tr for tr in traces}

        split_payload = json.loads(Path(split_path).read_text(encoding="utf-8"))
        if fold is not None:
            fold_data = split_payload["folds"][fold]
            target_task_ids: list[str] = fold_data[f"{split_name}_task_ids"]
        else:
            target_task_ids = split_payload[f"{split_name}_task_ids"]

        self.task_ids: list[str] = list(target_task_ids)
        # 预建立 (task_id, biz_events_list, target_pos_in_biz_events) 索引，不展开历史前缀
        self._biz_events_by_task: dict[str, list[Any]] = {}
        self._samples_index: list[tuple[str, int]] = []

        for tid in self.task_ids:
            if tid not in self.traces_by_id:
                raise KeyError(f"Task {tid} missing in traces: {traces_path}")
            trace = self.traces_by_id[tid]
            biz_events = [ev for ev in trace.events if not ev.is_supervisor]
            # 校验 biz_step_idx 严格递增 0..N-1
            for expected_idx, ev in enumerate(biz_events):
                if ev.biz_step_idx != expected_idx:
                    raise ValueError(
                        f"Task {tid} biz_step_idx mismatch: expected {expected_idx}, got {ev.biz_step_idx}"
                    )
            self._biz_events_by_task[tid] = biz_events
            for step_idx in range(len(biz_events)):
                self._samples_index.append((tid, step_idx))

    def __len__(self) -> int:
        return len(self._samples_index)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        tid, step_idx = self._samples_index[idx]
        task = self.tasks_by_id[tid]
        biz_events = self._biz_events_by_task[tid]
        target_ev = biz_events[step_idx]

        if self.mode == "instruction_only":
            history: list[dict[str, Any]] = []
        else:
            history = []
            for prev_ev in biz_events[:step_idx]:
                entry: dict[str, Any] = {
                    "biz_step_idx": prev_ev.biz_step_idx,
                    "api_id": prev_ev.api_id,
                }
                if self.mode == "full":
                    entry["return_features"] = prev_ev.return_features.to_dict()
                history.append(entry)

        return {
            "task_id": tid,
            "scenario_id": task.scenario_id,
            "biz_step_idx": step_idx,
            "instruction": task.instruction,
            "history": history,
            "label": target_ev.api_id,
            "mode": self.mode,
        }
