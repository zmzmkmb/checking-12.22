"""AppWorld v2 Phase 1 平坦分类检索器（单层 GRU / Transformer + 共享 API 文档打分）。"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RETURN_TYPES = ("none", "list", "dict", "scalar")


def encode_return_features_vec(
    rf_dict: dict[str, Any] | None, hash_dim: int = 64
) -> np.ndarray:
    """将单次 API 返回的结构化特征编码为固定长度 float32 向量（默认 71 维）。

    训练与线上部署共用同一确定性编码，避免 OOV 问题。
    """
    vec = np.zeros(7 + hash_dim, dtype=np.float32)
    if not rf_dict:
        return vec

    vec[0] = 1.0 if rf_dict.get("success", True) else 0.0
    vec[1] = 1.0 if rf_dict.get("is_empty", False) else 0.0
    vec[2] = 1.0 if rf_dict.get("has_pagination", False) else 0.0
    vec[3] = float(math.log1p(max(0, int(rf_dict.get("item_count", 0)))))

    rtype = rf_dict.get("return_type", "none")
    if rtype in RETURN_TYPES:
        vec[4 + RETURN_TYPES.index(rtype)] = 1.0

    fields = rf_dict.get("actual_return_fields") or []
    if fields:
        field_hist = np.zeros(hash_dim, dtype=np.float32)
        for name in fields:
            digest = hashlib.md5(str(name).encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "little") % hash_dim
            field_hist[bucket] += 1.0
        norm = float(np.linalg.norm(field_hist))
        if norm > 0:
            field_hist /= norm
        vec[7:] = field_hist

    return vec


class FlatStepRetriever(nn.Module):
    """冻结文本编码 + 序列历史编码 + 共享 API 文档打分的平坦分类检索器。"""

    def __init__(
        self,
        emb_dim: int = 2048,
        d_model: int = 256,
        ret_feat_dim: int = 71,
        encoder_type: Literal["gru", "transformer"] = "gru",
        dropout: float = 0.1,
        max_history_len: int = 256,
    ) -> None:
        super().__init__()
        if encoder_type not in ("gru", "transformer"):
            raise ValueError(f"Unsupported encoder_type: {encoder_type}")
        self.emb_dim = emb_dim
        self.d_model = d_model
        self.ret_feat_dim = ret_feat_dim
        self.encoder_type = encoder_type
        self.max_history_len = max_history_len

        self.task_proj = nn.Sequential(
            nn.Linear(emb_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.api_proj = nn.Sequential(
            nn.Linear(emb_dim, d_model),
            nn.LayerNorm(d_model),
        )
        self.ret_proj = nn.Sequential(
            nn.Linear(ret_feat_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.event_proj = nn.Sequential(
            nn.Linear(d_model + 64, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.init_hist_state = nn.Parameter(torch.zeros(1, d_model))

        if encoder_type == "gru":
            self.seq_encoder = nn.GRU(
                input_size=d_model,
                hidden_size=d_model,
                num_layers=1,
                batch_first=True,
            )
            self.pos_emb = None
        else:
            self.seq_encoder = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=4,
                dim_feedforward=d_model * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
            )
            self.pos_emb = nn.Parameter(
                torch.randn(1, max_history_len, d_model) * 0.02
            )

        self.state_fuse = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))

    def encode_state(
        self,
        task_vecs: torch.Tensor,
        hist_api_vecs: torch.Tensor,
        hist_ret_vecs: torch.Tensor,
        hist_lens: torch.Tensor,
    ) -> torch.Tensor:
        """编码当前步状态向量 [B, d_model]（L2 归一化）。

        Args:
            task_vecs: [B, emb_dim]
            hist_api_vecs: [B, L, emb_dim]
            hist_ret_vecs: [B, L, ret_feat_dim]
            hist_lens: [B] 每个样本的真实有效历史长度（0 表示无历史）
        """
        batch_size = task_vecs.size(0)
        task_h = self.task_proj(task_vecs)  # [B, d_model]

        max_len = hist_api_vecs.size(1)
        if max_len == 0 or int(hist_lens.max().item()) == 0:
            hist_h = self.init_hist_state.expand(batch_size, -1)
        else:
            ev_api_h = self.api_proj(hist_api_vecs)  # [B, L, d_model]
            ev_ret_h = self.ret_proj(hist_ret_vecs)  # [B, L, 64]
            events_h = self.event_proj(torch.cat([ev_api_h, ev_ret_h], dim=-1))

            if self.encoder_type == "gru":
                gru_out, _ = self.seq_encoder(events_h)  # [B, L, d_model]
                hist_h = self.init_hist_state.expand(batch_size, -1).clone()
                non_empty = hist_lens > 0
                if non_empty.any():
                    idx = (hist_lens[non_empty] - 1).long()
                    hist_h[non_empty] = gru_out[non_empty, idx]
            else:
                # Transformer 输入: [task_h, ev_0, ..., ev_{L-1}]，截断保留最近 max_history_len - 1 步
                keep = self.max_history_len - 1
                if max_len > keep:
                    events_h = events_h[:, -keep:, :]
                    eff_lens = torch.clamp(hist_lens, max=keep)
                else:
                    eff_lens = hist_lens
                cur_l = events_h.size(1)
                seq_in = torch.cat([task_h.unsqueeze(1), events_h], dim=1)  # [B, 1+cur_l, D]
                seq_in = seq_in + self.pos_emb[:, : 1 + cur_l, :]

                # True 表示 padding 位置被 mask
                pos_idx = torch.arange(cur_l, device=task_vecs.device).unsqueeze(0)
                ev_pad = pos_idx >= eff_lens.unsqueeze(1)  # [B, cur_l]
                cls_not_pad = torch.zeros(
                    (batch_size, 1), dtype=torch.bool, device=task_vecs.device
                )
                pad_mask = torch.cat([cls_not_pad, ev_pad], dim=1)
                enc_out = self.seq_encoder(seq_in, src_key_padding_mask=pad_mask)
                hist_h = enc_out[:, 0, :]

        fused = task_h + self.state_fuse(torch.cat([task_h, hist_h], dim=-1))
        return F.normalize(fused, dim=-1)

    def forward(
        self,
        task_vecs: torch.Tensor,
        hist_api_vecs: torch.Tensor,
        hist_ret_vecs: torch.Tensor,
        hist_lens: torch.Tensor,
        all_api_vecs: torch.Tensor,
    ) -> torch.Tensor:
        """返回全库所有候选 API 的 logits [B, num_apis]。"""
        state = self.encode_state(task_vecs, hist_api_vecs, hist_ret_vecs, hist_lens)
        cand = F.normalize(self.api_proj(all_api_vecs), dim=-1)
        scale = self.logit_scale.exp().clamp(max=100.0)
        return (state @ cand.T) * scale
