"""AppWorld v2 标准数据 Schema 与统一返回特征提取器。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, TypeVar

T = TypeVar("T")

PAGINATION_INPUT_KEYS = {"page_index", "page_limit", "cursor", "offset"}
PAGINATION_OUTPUT_KEYS = {"next_page", "has_more", "next_cursor", "total_pages"}


def _is_type_descriptor_dict(obj: Any) -> bool:
    """判断字典是否为 v3_train90 中的标量类型描述符，如 {'type': 'str'}。"""
    return isinstance(obj, dict) and set(obj.keys()) == {"type"} and isinstance(obj.get("type"), str)


def _collect_field_names(node: Any, out: set[str], *, skip_type_descriptor: bool = True) -> None:
    """递归收集嵌套 dict/list 结构中的业务字段名。"""
    if isinstance(node, dict):
        if skip_type_descriptor and _is_type_descriptor_dict(node):
            return
        for k, v in node.items():
            out.add(str(k))
            _collect_field_names(v, out, skip_type_descriptor=skip_type_descriptor)
    elif isinstance(node, list):
        for item in node:
            _collect_field_names(item, out, skip_type_descriptor=skip_type_descriptor)


def extract_doc_return_fields(response_success_schema: Any) -> list[str]:
    """从 API 文档的 response_schemas['success'] 递归提取声明的返回字段名。"""
    fields: set[str] = set()
    _collect_field_names(response_success_schema, fields, skip_type_descriptor=False)
    return sorted(fields)


def extract_return_features(
    input_shape: Any,
    output_shape: Any,
    output_leaves: list[dict[str, Any]] | None = None,
    *,
    success: bool = True,
    error_type: str | None = None,
) -> "ReturnFeatures":
    """统一提取单次 API 调用的返回结构化特征。

    同时兼容 v3_train90.json 的 *_shape 结构与未来线上沙盒的真实 Python 返回值。
    """
    if not success:
        return ReturnFeatures(
            success=False,
            error_type=error_type or "execution_error",
            return_type="none",
            is_empty=True,
            item_count=0,
            has_pagination=False,
            actual_return_fields=[],
        )

    if output_shape is None:
        return_type = "none"
        is_empty = True
        item_count = 0
    elif isinstance(output_shape, list):
        return_type = "list"
        is_empty = len(output_shape) == 0
        item_count = len(output_shape)
    elif isinstance(output_shape, dict):
        if _is_type_descriptor_dict(output_shape):
            # v3_train90 中根返回值若为标量（如 NoneType/str/int），会编码为 {'type': '...'}
            scalar_type = output_shape["type"]
            if scalar_type == "NoneType":
                return_type = "none"
                is_empty = True
                item_count = 0
            else:
                return_type = "scalar"
                is_empty = False
                item_count = 1
        else:
            return_type = "dict"
            is_empty = len(output_shape) == 0
            item_count = 0 if is_empty else 1
    else:
        return_type = "scalar"
        is_empty = output_shape == ""
        item_count = 0 if is_empty else 1

    fields_set: set[str] = set()
    _collect_field_names(output_shape, fields_set, skip_type_descriptor=True)
    if not fields_set and output_leaves:
        for leaf in output_leaves:
            if isinstance(leaf, dict):
                path = leaf.get("path")
                if isinstance(path, list):
                    for seg in path:
                        if isinstance(seg, str):
                            fields_set.add(seg)

    input_keys: set[str] = set()
    _collect_field_names(input_shape, input_keys, skip_type_descriptor=True)
    has_pagination = bool(
        (input_keys & PAGINATION_INPUT_KEYS) or (fields_set & PAGINATION_OUTPUT_KEYS)
    )

    return ReturnFeatures(
        success=True,
        error_type=error_type,
        return_type=return_type,
        is_empty=is_empty,
        item_count=item_count,
        has_pagination=has_pagination,
        actual_return_fields=sorted(fields_set),
    )


@dataclass
class ApiCatalogItem:
    api_id: str
    app: str
    name: str
    method: str
    path: str
    description: str
    doc_input_fields: list[str]
    doc_return_fields: list[str]
    raw_doc_text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ApiCatalogItem":
        return cls(**data)


@dataclass
class TaskRecord:
    task_id: str
    scenario_id: str
    official_split: str
    instruction: str
    involved_apps: list[str]
    gold_unique_apis: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaskRecord":
        return cls(**data)


@dataclass
class ReturnFeatures:
    success: bool
    error_type: str | None
    return_type: str
    is_empty: bool
    item_count: int
    has_pagination: bool
    actual_return_fields: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReturnFeatures":
        return cls(**data)


@dataclass
class TraceEvent:
    raw_index: int
    biz_step_idx: int | None
    api_id: str
    is_supervisor: bool
    return_features: ReturnFeatures

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TraceEvent":
        return cls(
            raw_index=data["raw_index"],
            biz_step_idx=data["biz_step_idx"],
            api_id=data["api_id"],
            is_supervisor=data["is_supervisor"],
            return_features=ReturnFeatures.from_dict(data["return_features"]),
        )


@dataclass
class TaskTrace:
    task_id: str
    evaluation_success: bool
    num_raw_events: int
    num_biz_events: int
    num_unique_biz_apis: int
    events: list[TraceEvent]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "evaluation_success": self.evaluation_success,
            "num_raw_events": self.num_raw_events,
            "num_biz_events": self.num_biz_events,
            "num_unique_biz_apis": self.num_unique_biz_apis,
            "events": [ev.to_dict() for ev in self.events],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaskTrace":
        return cls(
            task_id=data["task_id"],
            evaluation_success=data["evaluation_success"],
            num_raw_events=data["num_raw_events"],
            num_biz_events=data["num_biz_events"],
            num_unique_biz_apis=data["num_unique_biz_apis"],
            events=[TraceEvent.from_dict(ev) for ev in data["events"]],
        )


@dataclass
class BlockLogEntry:
    """Phase 1 & Phase 2 共用的端到端块级日志 Schema。"""

    task_id: str
    block_id: int
    pre_history: list[dict[str, Any]]
    top8_apis: list[str]
    top8_scores: list[float]
    prev_docs_visible: list[str]
    generated_code: str
    executed_events: list[dict[str, Any]]
    post_state_summary: dict[str, Any]
    terminal_success: bool | None
    # Phase 2 RL 预留可空字段
    pool_8_to_32: list[str] | None = None
    sampled_slot8_api: str | None = None
    sampled_log_prob: float | None = None
    reward: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BlockLogEntry":
        return cls(**data)


def write_jsonl(path: Path | str, items: Iterable[Any]) -> None:
    """将 dataclass 或 dict 序列写入 JSONL 文件。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for item in items:
            obj = item.to_dict() if hasattr(item, "to_dict") else item
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def read_jsonl(path: Path | str, cls: type[T] | None = None) -> list[Any]:
    """从 JSONL 文件读取对象列表，可选反序列化为指定 dataclass。"""
    p = Path(path)
    results: list[Any] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            if cls is not None and hasattr(cls, "from_dict"):
                results.append(cls.from_dict(raw))
            else:
                results.append(raw)
    return results
