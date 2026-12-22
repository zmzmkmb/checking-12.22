"""AppWorld v2 在线动态 API 检索运行时（支持 gru_full 与 frozen_static）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from .models import FlatStepRetriever, encode_return_features_vec
from .schema import ApiCatalogItem, ReturnFeatures, extract_return_features, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STORE = ROOT / "appworld_v2" / "data_store"
DEFAULT_APPWORLD_DATA = ROOT / "external" / "SAGE" / "appworld" / "data"


def _schema_preview(obj: Any, max_chars: int = 160) -> str:
    txt = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    if len(txt) <= max_chars:
        return txt
    return txt[: max_chars - 3] + "..."


def build_compact_api_docs(appworld_data: Path, api_ids: list[str]) -> dict[str, str]:
    """从 AppWorld api_docs/standard/*.json 构建精简可读的 API 文档文本。"""
    raw_by_api: dict[str, dict[str, Any]] = {}
    for path in sorted((appworld_data / "api_docs" / "standard").glob("*.json")):
        app = path.stem
        payload = json.loads(path.read_text(encoding="utf-8"))
        for name, item in payload.items():
            raw_by_api[f"{app}.{name}"] = item

    docs: dict[str, str] = {}
    for full_api in api_ids:
        item = raw_by_api[full_api]
        app, name = full_api.split(".", 1)
        param_strs: list[str] = []
        for p in item.get("parameters", []):
            pname = p["name"]
            ptype = str(p.get("type", "any"))
            if p.get("required"):
                param_strs.append(f"{pname}*: {ptype}")
            else:
                param_strs.append(f"{pname}: {ptype}={p.get('default')!r}")
        params_joined = ", ".join(param_strs)
        desc = " ".join(str(item.get("description", "")).split())[:140]
        ret = _schema_preview(item.get("response_schemas", {}).get("success", {}))
        docs[full_api] = (
            f"- apis.{app}.{name}({params_joined}) -- {desc}\n"
            f"  Returns: {ret}"
        )
    return docs


class OnlineStepRetriever:
    """在沙盒每个代码块开始前刷新 Top-8（及候选池 Top-32）的在线检索器。"""

    def __init__(
        self,
        mode: Literal["gru_full", "frozen_static"] = "gru_full",
        *,
        checkpoint_path: Path | str | None = None,
        cache_path: Path | str | None = None,
        data_store: Path | str = DEFAULT_STORE,
        appworld_data: Path | str = DEFAULT_APPWORLD_DATA,
        device: str = "cpu",
    ) -> None:
        if mode not in ("gru_full", "frozen_static"):
            raise ValueError(f"Unsupported retriever mode: {mode}")
        self.mode = mode
        self.device = torch.device(device)
        store = Path(data_store)

        catalog: list[ApiCatalogItem] = read_jsonl(
            store / "1_canonical" / "catalog.jsonl", ApiCatalogItem
        )
        self.api_ids = [c.api_id for c in catalog]
        self.api_id_to_idx = {aid: i for i, aid in enumerate(self.api_ids)}
        self.compact_docs = build_compact_api_docs(Path(appworld_data), self.api_ids)

        c_path = (
            Path(cache_path)
            if cache_path is not None
            else store / "3_caches" / "qwen3_emb_0.6b" / "embeddings.npz"
        )
        npz = np.load(c_path)
        cache_api_ids = [str(x) for x in npz["api_ids"].tolist()]
        cache_task_ids = [str(x) for x in npz["task_ids"].tolist()]
        assert cache_api_ids == self.api_ids, "L3 cache api_ids mismatch with L1 catalog"

        self.api_vecs_np = npz["api_vecs"].astype(np.float32)
        self.task_vecs_np = npz["task_vecs"].astype(np.float32)
        self.task_id_to_idx = {tid: i for i, tid in enumerate(cache_task_ids)}

        self.all_api_vecs = torch.from_numpy(self.api_vecs_np).to(self.device)
        self.model: FlatStepRetriever | None = None

        if mode == "gru_full":
            ckpt_p = (
                Path(checkpoint_path)
                if checkpoint_path is not None
                else store / "4_runs" / "official_qwen3emb_gru_full" / "final_model.pt"
            )
            ckpt = torch.load(ckpt_p, map_location=self.device, weights_only=False)
            self.model = FlatStepRetriever(**ckpt["model_config"]).to(self.device)
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.model.eval()

        self.current_task_id: str | None = None
        self.history_events: list[dict[str, Any]] = []

    def reset(self, task_id: str) -> None:
        if task_id not in self.task_id_to_idx:
            raise KeyError(f"Task {task_id} not found in L3 vector cache")
        self.current_task_id = task_id
        self.history_events = []

    def record_event(
        self,
        api_id: str,
        input_kwargs: Any,
        response: Any,
        *,
        success: bool = True,
        error_type: str | None = None,
    ) -> dict[str, Any] | None:
        """过滤 supervisor.* 并提取结构化返回特征，按真实发生顺序追加到历史。"""
        if api_id.startswith("supervisor.") or api_id not in self.api_id_to_idx:
            return None

        rf: ReturnFeatures = extract_return_features(
            input_kwargs,
            response,
            success=success,
            error_type=error_type,
        )
        entry = {
            "biz_step_idx": len(self.history_events),
            "api_id": api_id,
            "return_features": rf.to_dict(),
        }
        self.history_events.append(entry)
        return entry

    def get_history_snapshot(self) -> list[dict[str, Any]]:
        """返回当前块前历史快照（浅拷贝列表，供写入 block_logs.jsonl）。"""
        return [dict(ev) for ev in self.history_events]

    @torch.no_grad()
    def retrieve(self, top_k: int = 8, pool_k: int = 32) -> dict[str, Any]:
        """根据当前任务指令与实际历史返回全库排序，输出 Top-K 与 Top-pool_k。"""
        if self.current_task_id is None:
            raise RuntimeError("Call reset(task_id) before retrieve()")
        t_idx = self.task_id_to_idx[self.current_task_id]

        if self.mode == "frozen_static" or self.model is None:
            scores = self.task_vecs_np[t_idx] @ self.api_vecs_np.T
        else:
            task_vec_t = torch.from_numpy(self.task_vecs_np[t_idx : t_idx + 1]).to(self.device)
            recent_events = self.history_events[-256:]
            cur_l = len(recent_events)
            hist_lens = torch.tensor([cur_l], dtype=torch.long, device=self.device)
            if cur_l == 0:
                emb_dim = self.all_api_vecs.size(1)
                hist_api_vecs = torch.zeros((1, 0, emb_dim), dtype=torch.float32, device=self.device)
                hist_ret_vecs = torch.zeros((1, 0, 71), dtype=torch.float32, device=self.device)
            else:
                api_idxs = torch.tensor(
                    [self.api_id_to_idx[ev["api_id"]] for ev in recent_events],
                    dtype=torch.long,
                    device=self.device,
                )
                hist_api_vecs = self.all_api_vecs[api_idxs].unsqueeze(0)
                ret_np = np.stack(
                    [encode_return_features_vec(ev["return_features"]) for ev in recent_events],
                    axis=0,
                )
                hist_ret_vecs = torch.from_numpy(ret_np).unsqueeze(0).to(self.device)

            logits = self.model(
                task_vec_t, hist_api_vecs, hist_ret_vecs, hist_lens, self.all_api_vecs
            )
            scores = logits.squeeze(0).cpu().numpy()

        order = np.argsort(-scores, kind="stable")
        top_idxs = order[:top_k]
        pool_idxs = order[:pool_k]
        return {
            "top_k_apis": [self.api_ids[int(i)] for i in top_idxs],
            "top_k_scores": [float(scores[int(i)]) for i in top_idxs],
            "pool_apis": [self.api_ids[int(i)] for i in pool_idxs],
            "pool_scores": [float(scores[int(i)]) for i in pool_idxs],
        }

    def format_docs(self, api_ids: list[str]) -> str:
        return "\n".join(self.compact_docs[aid] for aid in api_ids if aid in self.compact_docs)
