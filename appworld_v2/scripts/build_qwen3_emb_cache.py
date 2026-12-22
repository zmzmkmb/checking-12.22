#!/usr/bin/env python3
"""使用本地离线 Qwen/Qwen3-Embedding-0.6B 为 catalog (451) + tasks (147) 构建 L3 向量缓存。"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from appworld_v2.schema import ApiCatalogItem, TaskRecord, read_jsonl  # noqa: E402

MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
TASK_PROMPT_TEMPLATE = (
    "Instruct: Given a user task instruction, retrieve relevant executable APIs\nQuery: {instruction}"
)
STORE = ROOT / "appworld_v2" / "data_store"
OUT_DIR = STORE / "3_caches" / "qwen3_emb_0.6b"


def last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Qwen3-Embedding 标准 last-token pooling。"""
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[
        torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths
    ]


@torch.no_grad()
def encode_texts(
    model: AutoModel,
    tokenizer: AutoTokenizer,
    texts: list[str],
    device: torch.device,
    batch_size: int = 32,
    max_length: int = 512,
) -> np.ndarray:
    all_vecs: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start : start + batch_size]
        enc = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        out = model(**enc)
        pooled = last_token_pool(out.last_hidden_state, enc["attention_mask"])
        pooled = F.normalize(pooled.float(), p=2, dim=1)
        all_vecs.append(pooled.cpu().numpy().astype(np.float32))
    return np.concatenate(all_vecs, axis=0)


def main() -> None:
    catalog: list[ApiCatalogItem] = read_jsonl(STORE / "1_canonical" / "catalog.jsonl", ApiCatalogItem)
    tasks: list[TaskRecord] = read_jsonl(STORE / "1_canonical" / "tasks.jsonl", TaskRecord)

    api_ids = [c.api_id for c in catalog]
    api_texts = [c.raw_doc_text for c in catalog]
    task_ids = [t.task_id for t in tasks]
    task_texts = [TASK_PROMPT_TEMPLATE.format(instruction=t.instruction) for t in tasks]

    print(f"加载本地离线模型 {MODEL_ID} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True, padding_side="left")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    try:
        model = AutoModel.from_pretrained(MODEL_ID, local_files_only=True).to(device)
        model.eval()
        # 轻量前向验证 mps 兼容性
        _ = encode_texts(model, tokenizer, ["ping"], device, batch_size=1, max_length=16)
    except Exception as exc:
        print(f"MPS 不可用或异常 ({exc})，自动回退至 CPU ...")
        device = torch.device("cpu")
        model = AutoModel.from_pretrained(MODEL_ID, local_files_only=True).to(device)
        model.eval()

    print(f"使用设备 {device} 编码 {len(api_texts)} 条 API 文档与 {len(task_texts)} 条任务指令 ...")
    api_vecs = encode_texts(model, tokenizer, api_texts, device, batch_size=32, max_length=512)
    task_vecs = encode_texts(model, tokenizer, task_texts, device, batch_size=32, max_length=512)

    assert api_vecs.shape[0] == 451
    assert task_vecs.shape[0] == 147
    assert np.all(np.isfinite(api_vecs)) and np.all(np.isfinite(task_vecs))

    api_norms = np.linalg.norm(api_vecs, axis=1)
    task_norms = np.linalg.norm(task_vecs, axis=1)
    assert np.allclose(api_norms, 1.0, atol=1e-4)
    assert np.allclose(task_norms, 1.0, atol=1e-4)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_npz = OUT_DIR / "embeddings.npz"
    np.savez(
        out_npz,
        api_ids=np.array(api_ids),
        api_vecs=api_vecs,
        task_ids=np.array(task_ids),
        task_vecs=task_vecs,
    )

    meta = {
        "backbone": MODEL_ID,
        "pooling": "last_token",
        "task_prompt_template": TASK_PROMPT_TEMPLATE,
        "num_apis": len(api_ids),
        "num_tasks": len(task_ids),
        "dim": int(api_vecs.shape[1]),
        "dtype": "float32",
        "l2_normalized": True,
        "device": str(device),
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"已保存至 {out_npz} (dim={api_vecs.shape[1]}, apis={len(api_ids)}, tasks={len(task_ids)})")


if __name__ == "__main__":
    main()
