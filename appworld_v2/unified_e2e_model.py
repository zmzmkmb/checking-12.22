import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class GuidedResidualHead(nn.Module):
    """与 appworld_v2/scripts/train_phase2_guided.py 中的 MultiSlotGuidedHead 权重键名 100% 对齐。"""

    def __init__(
        self,
        d_model: int = 256,
        emb_dim: int = 1024,
        exec_feat_dim: int = 6,
        prior_temp: float = 1.0,
        seen_penalty: float = 5.0,
    ):
        super().__init__()
        self.prior_temp = float(prior_temp)
        self.seen_penalty = float(seen_penalty)
        self.cand_proj = nn.Linear(emb_dim, d_model, bias=False)
        nn.init.xavier_uniform_(self.cand_proj.weight)
        self.feat_proj = nn.Sequential(
            nn.Linear(exec_feat_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )
        self.delta_net = nn.Sequential(
            nn.Linear(d_model * 3 + 32, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        nn.init.zeros_(self.delta_net[-1].weight)
        nn.init.zeros_(self.delta_net[-1].bias)

    def forward(
        self,
        state_vec: torch.Tensor,
        cand_vecs: torch.Tensor,
        online_feats: torch.Tensor,
        prior_scores: torch.Tensor,
        seen_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cand_h = F.normalize(self.cand_proj(cand_vecs), dim=-1)
        feat_h = self.feat_proj(online_feats)
        state_exp = state_vec.unsqueeze(1).expand(-1, cand_h.size(1), -1)
        delta = self.delta_net(
            torch.cat([state_exp, cand_h, state_exp * cand_h, feat_h], dim=-1)
        ).squeeze(-1)
        base_logits = (prior_scores / self.prior_temp) - self.seen_penalty * seen_mask
        logits = base_logits + delta
        return logits, base_logits


class UnifiedDynamicRetriever(nn.Module):
    """
    方案 A（Legacy）：单模型端到端动态 API 检索器 (UnifiedDynamicRetriever)
    - 保留以兼容早期 unified_e2e_logitadj05_kl451_0.5 checkpoint
    """

    def __init__(
        self,
        emb_dim: int = 1024,
        hidden_dim: int = 256,
        ret_raw_dim: int = 71,
        ret_proj_dim: int = 64,
        exec_feat_dim: int = 6,
        anchor_k: int = 4,
        pool_k: int = 32,
        seen_penalty: float = 5.0,
    ):
        super().__init__()
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.anchor_k = anchor_k
        self.pool_k = pool_k
        self.seen_penalty = seen_penalty

        # --- 1. 共享骨干 (严格对齐 FlatStepRetriever 权重键名) ---
        self.task_proj = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.api_proj = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.ret_proj = nn.Sequential(
            nn.Linear(ret_raw_dim, ret_proj_dim),
            nn.LayerNorm(ret_proj_dim),
            nn.GELU(),
        )
        self.event_proj = nn.Sequential(
            nn.Linear(hidden_dim + ret_proj_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.seq_encoder = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
        self.init_hist_state = nn.Parameter(torch.zeros(1, hidden_dim))
        self.state_fuse = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))

        # --- 2. 内置状态残差分支 (末层全零初始化，保证起点零扰动) ---
        res_in_dim = hidden_dim * 3 + exec_feat_dim
        self.res_mlp = nn.Sequential(
            nn.Linear(res_in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        nn.init.zeros_(self.res_mlp[-1].weight)
        nn.init.zeros_(self.res_mlp[-1].bias)

    def encode_state(self, task_emb, hist_api_embs=None, hist_ret_feats=None, hist_lens=None):
        B = task_emb.size(0)
        task_h = self.task_proj(task_emb)

        if hist_api_embs is None or hist_api_embs.size(1) == 0:
            hist_h = self.init_hist_state.expand(B, -1)
        else:
            api_h = self.api_proj(hist_api_embs)
            ret_h = self.ret_proj(hist_ret_feats)
            ev = self.event_proj(torch.cat([api_h, ret_h], dim=-1))
            out, _ = self.seq_encoder(ev)
            if hist_lens is None:
                hist_h = out[:, -1, :]
            else:
                idx = (hist_lens.clamp(min=1) - 1).view(B, 1, 1).expand(B, 1, self.hidden_dim)
                hist_h = out.gather(1, idx).squeeze(1)
                zero_mask = (hist_lens == 0).unsqueeze(-1)
                hist_h = torch.where(zero_mask, self.init_hist_state.expand(B, -1), hist_h)

        fused = task_h + self.state_fuse(torch.cat([task_h, hist_h], dim=-1))
        return F.normalize(fused, p=2, dim=-1)

    def score_all_apis(self, state, all_api_embs):
        all_api_h = F.normalize(self.api_proj(all_api_embs), p=2, dim=-1)
        scale = self.logit_scale.exp().clamp(max=100.0)
        s_sem = scale * (state @ all_api_h.T)
        return s_sem, all_api_h

    def score_candidates(
        self,
        state: torch.Tensor,
        all_api_h: torch.Tensor,
        all_api_embs: torch.Tensor,
        cand_idx: torch.Tensor,
        cand_s_sem: torch.Tensor,
        exec_feat: torch.Tensor,
        seen_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cand_h = all_api_h[cand_idx]
        if cand_h.dim() == 2:
            cand_h = cand_h.unsqueeze(0)
        state_exp = state.unsqueeze(1).expand_as(cand_h)
        res_in = torch.cat([state_exp, cand_h, state_exp * cand_h, exec_feat], dim=-1)
        delta = self.res_mlp(res_in).squeeze(-1)
        base_logits = cand_s_sem - self.seen_penalty * seen_mask
        final_logits = base_logits + delta
        return final_logits, base_logits

    def freeze_semantic_anchors(self):
        for p in self.api_proj.parameters():
            p.requires_grad = False
        self.logit_scale.requires_grad = False

    def param_groups(self, lr_gru: float = 3e-5, lr_head: float = 5e-4, weight_decay: float = 1e-4):
        self.freeze_semantic_anchors()
        head_params = list(self.res_mlp.parameters())
        head_ids = {id(p) for p in head_params}
        backbone_params = [
            p for p in self.parameters()
            if p.requires_grad and id(p) not in head_ids
        ]
        return [
            {"params": backbone_params, "lr": lr_gru, "weight_decay": weight_decay},
            {"params": head_params, "lr": lr_head, "weight_decay": weight_decay},
        ]

    def load_from_phase1_ckpt(self, ckpt_path: str, device: str = "cpu"):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        sd = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
        missing, unexpected = self.load_state_dict(sd, strict=False)
        return missing, unexpected, list(sd.keys())


class UnifiedGuidedE2ERetriever(nn.Module):
    """
    方案 A+（Warm-Start）：统一端到端单模型，残差分支与 MultiSlotGuidedHead 100% 权重对齐。
    - 可直接无损热加载 phase2_logitadj_guided_rl/best_model.pt（model_state_dict + head_state_dict）
    - 起点即等价于 75.4% SOTA，再在冻结 api_proj/logit_scale + 451-way KL 下端到端联合微调
    """

    def __init__(
        self,
        emb_dim: int = 1024,
        hidden_dim: int = 256,
        ret_raw_dim: int = 71,
        ret_proj_dim: int = 64,
        exec_feat_dim: int = 6,
        anchor_k: int = 4,
        pool_k: int = 32,
        prior_temp: float = 1.0,
        seen_penalty: float = 5.0,
    ):
        super().__init__()
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.anchor_k = anchor_k
        self.pool_k = pool_k
        self.prior_temp = float(prior_temp)
        self.seen_penalty = float(seen_penalty)

        # --- 1. 共享骨干 (严格对齐 FlatStepRetriever 权重键名) ---
        self.task_proj = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.api_proj = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.ret_proj = nn.Sequential(
            nn.Linear(ret_raw_dim, ret_proj_dim),
            nn.LayerNorm(ret_proj_dim),
            nn.GELU(),
        )
        self.event_proj = nn.Sequential(
            nn.Linear(hidden_dim + ret_proj_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.seq_encoder = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
        self.init_hist_state = nn.Parameter(torch.zeros(1, hidden_dim))
        self.state_fuse = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))

        # --- 2. 对齐 MultiSlotGuidedHead 的状态残差头 ---
        self.guided_head = GuidedResidualHead(
            d_model=hidden_dim,
            emb_dim=emb_dim,
            exec_feat_dim=exec_feat_dim,
            prior_temp=prior_temp,
            seen_penalty=seen_penalty,
        )

    def encode_state(self, task_emb, hist_api_embs=None, hist_ret_feats=None, hist_lens=None):
        B = task_emb.size(0)
        task_h = self.task_proj(task_emb)

        if hist_api_embs is None or hist_api_embs.size(1) == 0:
            hist_h = self.init_hist_state.expand(B, -1)
        else:
            api_h = self.api_proj(hist_api_embs)
            ret_h = self.ret_proj(hist_ret_feats)
            ev = self.event_proj(torch.cat([api_h, ret_h], dim=-1))
            out, _ = self.seq_encoder(ev)
            if hist_lens is None:
                hist_h = out[:, -1, :]
            else:
                idx = (hist_lens.clamp(min=1) - 1).view(B, 1, 1).expand(B, 1, self.hidden_dim)
                hist_h = out.gather(1, idx).squeeze(1)
                zero_mask = (hist_lens == 0).unsqueeze(-1)
                hist_h = torch.where(zero_mask, self.init_hist_state.expand(B, -1), hist_h)

        fused = task_h + self.state_fuse(torch.cat([task_h, hist_h], dim=-1))
        return F.normalize(fused, p=2, dim=-1)

    def score_all_apis(self, state, all_api_embs):
        all_api_h = F.normalize(self.api_proj(all_api_embs), p=2, dim=-1)
        scale = self.logit_scale.exp().clamp(max=100.0)
        s_sem = scale * (state @ all_api_h.T)
        return s_sem, all_api_h

    def score_candidates(
        self,
        state: torch.Tensor,
        all_api_h: torch.Tensor,
        all_api_embs: torch.Tensor,
        cand_idx: torch.Tensor,
        cand_s_sem: torch.Tensor,
        exec_feat: torch.Tensor,
        seen_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cand_vecs = all_api_embs[cand_idx]
        if cand_vecs.dim() == 2:
            cand_vecs = cand_vecs.unsqueeze(0)
        return self.guided_head(state, cand_vecs, exec_feat, cand_s_sem, seen_mask)

    def freeze_semantic_anchors(self):
        for p in self.api_proj.parameters():
            p.requires_grad = False
        self.logit_scale.requires_grad = False

    def param_groups(self, lr_gru: float = 1e-5, lr_head: float = 1e-4, weight_decay: float = 1e-4):
        self.freeze_semantic_anchors()
        head_params = list(self.guided_head.parameters())
        head_ids = {id(p) for p in head_params}
        backbone_params = [
            p for p in self.parameters()
            if p.requires_grad and id(p) not in head_ids
        ]
        return [
            {"params": backbone_params, "lr": lr_gru, "weight_decay": weight_decay},
            {"params": head_params, "lr": lr_head, "weight_decay": weight_decay},
        ]

    def load_from_phase1_ckpt(self, ckpt_path: str, device: str = "cpu"):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        sd = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
        missing, unexpected = self.load_state_dict(sd, strict=False)
        return missing, unexpected, list(sd.keys())

    def load_from_phase2_ckpt(self, ckpt_path: str, device: str = "cpu"):
        """从 phase2_logitadj_guided_rl/best_model.pt 无损加载底座与 MultiSlotGuidedHead。"""
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        if "model_state_dict" not in ckpt or "head_state_dict" not in ckpt:
            raise KeyError(
                f"{ckpt_path} 缺少 model_state_dict 或 head_state_dict（现有键: {list(ckpt.keys())}）"
            )
        missing, unexpected = self.load_state_dict(ckpt["model_state_dict"], strict=False)
        self.guided_head.load_state_dict(ckpt["head_state_dict"], strict=True)
        # 确认 missing 中仅含 guided_head.*
        non_head_missing = [k for k in missing if not k.startswith("guided_head.")]
        if non_head_missing or unexpected:
            raise RuntimeError(
                f"Phase2 Warm-Start 键名未完全对齐: non_head_missing={non_head_missing}, unexpected={unexpected}"
            )
        return ckpt
