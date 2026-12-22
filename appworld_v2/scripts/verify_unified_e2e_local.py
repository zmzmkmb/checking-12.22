#!/usr/bin/env python3
"""离线单测：审计 UnifiedDynamicRetriever 与 UnifiedGuidedE2ERetriever 的权重对齐、零初始化等价性与端到端梯度流。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

_env_root = os.environ.get("PROJECT_ROOT")
ROOT = Path(_env_root).resolve() if _env_root else Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from appworld_v2.models import FlatStepRetriever  # noqa: E402
from appworld_v2.scripts.train_phase2_guided import MultiSlotGuidedHead  # noqa: E402
from appworld_v2.unified_e2e_model import (  # noqa: E402
    UnifiedDynamicRetriever,
    UnifiedGuidedE2ERetriever,
)


def find_logitadj_ckpt() -> Path | None:
    candidate = ROOT / "appworld_v2" / "data_store" / "4_runs" / "phase1_longtail_ablation" / "logit_adj_0.5_best.pt"
    if candidate.exists():
        return candidate
    hits = sorted((ROOT / "appworld_v2").rglob("logit_adj_0.5_best.pt"))
    return hits[0] if hits else None


def audit_model(name: str, model: torch.nn.Module, ckpt_path: Path | None, head_attr: str) -> None:
    print(f"\n=== 审计 {name} ===")
    if ckpt_path is not None and ckpt_path.exists():
        missing, unexpected, _ = model.load_from_phase1_ckpt(str(ckpt_path))
        print(f"[1] 加载 Phase 1 底座: {ckpt_path.name}")
        print(f"    -> 缺失键 (仅应含 {head_attr}.*): {missing}")
        print(f"    -> 多余键 (必须为空): {unexpected}")
        assert len(unexpected) == 0, f"Unexpected keys found: {unexpected}"
        assert all(k.startswith(f"{head_attr}.") for k in missing), f"Non-head missing keys: {missing}"
    else:
        print("[1] 未找到 logit_adj_0.5_best.pt，使用随机初始化执行结构与梯度流审计")

    model.freeze_semantic_anchors()

    torch.manual_seed(42)
    B, L, N_API = 4, 6, 451
    task_emb = F.normalize(torch.randn(B, 1024), dim=-1)
    all_api_embs = F.normalize(torch.randn(N_API, 1024), dim=-1)
    hist_api_embs = F.normalize(torch.randn(B, L, 1024), dim=-1)
    hist_ret_feats = torch.randn(B, L, 71)
    hist_lens = torch.tensor([0, 2, 4, 6])

    state = model.encode_state(task_emb, hist_api_embs, hist_ret_feats, hist_lens)
    s_sem, all_api_h = model.score_all_apis(state, all_api_embs)
    top32 = s_sem.topk(32, dim=-1)
    cand_idx = top32.indices[:, 4:32]
    cand_s_sem = top32.values[:, 4:32]
    exec_feat = torch.randn(B, 28, 6)
    seen_mask = (torch.rand(B, 28) > 0.7).float()

    final_logits, base_logits = model.score_candidates(
        state, all_api_h, all_api_embs, cand_idx, cand_s_sem, exec_feat, seen_mask
    )
    max_delta = (final_logits - base_logits).abs().max().item()
    print(f"[2] 零初始化起点检查: max|final_logits - base_logits| = {max_delta:.8f}")
    assert max_delta < 1e-6, f"Zero-init check failed: max_delta={max_delta}"

    ref_s_sem = s_sem.detach().clone()
    log_probs = F.log_softmax(final_logits, dim=-1)
    loss_rl = -log_probs[:, 0].mean()
    loss_kl451 = F.kl_div(
        F.log_softmax(s_sem, dim=-1),
        F.softmax(ref_s_sem, dim=-1),
        reduction="batchmean",
    )
    fake_targets = torch.randint(0, N_API, (B,))
    loss_la = F.cross_entropy(s_sem, fake_targets)

    total_loss = loss_rl + 0.5 * loss_kl451 + 0.3 * loss_la
    model.zero_grad()
    total_loss.backward()

    print("[3] 1-Step 端到端梯度流审计:")
    frozen_groups = {
        "api_proj": list(model.api_proj.parameters()),
        "logit_scale": [model.logit_scale],
    }
    for gname, params in frozen_groups.items():
        grads = [p.grad.norm().item() for p in params if p.grad is not None]
        print(f"    - {gname:20s}: {'FROZEN' if not grads else f'UNEXPECTED GRAD {sum(grads):.6f}'}")
        assert len(grads) == 0, f"{gname} should be frozen!"

    active_groups = {
        "seq_encoder": list(model.seq_encoder.parameters()),
        "state_fuse": list(model.state_fuse.parameters()),
        "task_proj": list(model.task_proj.parameters()),
        "event_proj": list(model.event_proj.parameters()),
        "ret_proj": list(model.ret_proj.parameters()),
        head_attr: list(getattr(model, head_attr).parameters()),
    }
    for gname, params in active_groups.items():
        grad_sum = sum(p.grad.norm().item() for p in params if p.grad is not None)
        print(f"    - {gname:20s}: grad_norm_sum = {grad_sum:.6f}")
        assert grad_sum > 0.0, f"{gname} received zero gradient!"

    # [4] 与 FlatStepRetriever 骨干前向数值等价性审计
    if ckpt_path is not None and ckpt_path.exists():
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        flat = FlatStepRetriever(**ckpt["model_config"])
        flat.load_state_dict(ckpt["model_state_dict"])
    else:
        flat = FlatStepRetriever(emb_dim=1024, d_model=256, ret_feat_dim=71, encoder_type="gru")
        backbone_sd = {k: v for k, v in model.state_dict().items() if not k.startswith(f"{head_attr}.")}
        flat.load_state_dict(backbone_sd, strict=True)

    model.eval()
    flat.eval()
    with torch.no_grad():
        st_u = model.encode_state(task_emb, hist_api_embs, hist_ret_feats, hist_lens)
        s_sem_u, _ = model.score_all_apis(st_u, all_api_embs)
        s_sem_f = flat(task_emb, hist_api_embs, hist_ret_feats, hist_lens, all_api_embs)
        backbone_diff = (s_sem_u - s_sem_f).abs().max().item()
    print(f"[4] 与 FlatStepRetriever 骨干数值等价性: max|s_sem_u - s_sem_f| = {backbone_diff:.8f}")
    assert backbone_diff < 1e-5, f"Backbone equivalence failed: max_diff={backbone_diff}"


def audit_phase2_warmstart() -> None:
    p2_ckpt = ROOT / "appworld_v2" / "data_store" / "4_runs" / "phase2_logitadj_guided_rl" / "best_model.pt"
    if not p2_ckpt.exists():
        print("\n=== 跳过 [5] Phase 2 SOTA 热加载等价性审计 (未找到 phase2_logitadj_guided_rl/best_model.pt) ===")
        return

    print("\n=== 审计 UnifiedGuidedE2ERetriever 热加载 Phase 2 SOTA 等价性 ===")
    ckpt = torch.load(str(p2_ckpt), map_location="cpu", weights_only=False)
    flat = FlatStepRetriever(**ckpt["model_config"])
    flat.load_state_dict(ckpt["model_state_dict"])
    head = MultiSlotGuidedHead(d_model=flat.d_model, emb_dim=flat.emb_dim)
    head.load_state_dict(ckpt["head_state_dict"])

    unified = UnifiedGuidedE2ERetriever()
    unified.load_from_phase2_ckpt(str(p2_ckpt))

    flat.eval()
    head.eval()
    unified.eval()

    torch.manual_seed(123)
    B, L, N_API = 4, 6, 451
    task_emb = F.normalize(torch.randn(B, 1024), dim=-1)
    all_api_embs = F.normalize(torch.randn(N_API, 1024), dim=-1)
    hist_api_embs = F.normalize(torch.randn(B, L, 1024), dim=-1)
    hist_ret_feats = torch.randn(B, L, 71)
    hist_lens = torch.tensor([0, 2, 4, 6])
    exec_feat = torch.randn(B, 28, 6)
    seen_mask = (torch.rand(B, 28) > 0.7).float()

    with torch.no_grad():
        s_sem_f = flat(task_emb, hist_api_embs, hist_ret_feats, hist_lens, all_api_embs)
        state_f = flat.encode_state(task_emb, hist_api_embs, hist_ret_feats, hist_lens)
        top32_f = s_sem_f.topk(32, dim=-1)
        cand_idx_f = top32_f.indices[:, 4:32]
        cand_prior_f = top32_f.values[:, 4:32]
        cand_vecs_f = all_api_embs[cand_idx_f]
        final_f, base_f = head(state_f, cand_vecs_f, exec_feat, cand_prior_f, seen_mask)

        state_u = unified.encode_state(task_emb, hist_api_embs, hist_ret_feats, hist_lens)
        s_sem_u, all_api_h_u = unified.score_all_apis(state_u, all_api_embs)
        top32_u = s_sem_u.topk(32, dim=-1)
        cand_idx_u = top32_u.indices[:, 4:32]
        cand_prior_u = top32_u.values[:, 4:32]
        final_u, base_u = unified.score_candidates(
            state_u, all_api_h_u, all_api_embs, cand_idx_u, cand_prior_u, exec_feat, seen_mask
        )

        diff_sem = (s_sem_u - s_sem_f).abs().max().item()
        diff_base = (base_u - base_f).abs().max().item()
        diff_final = (final_u - final_f).abs().max().item()

    print(
        f"[5] Phase 2 SOTA 热加载等价性: "
        f"max|s_sem|={diff_sem:.8f}, max|base_logits|={diff_base:.8f}, max|final_logits|={diff_final:.8f}"
    )
    assert diff_sem < 1e-5, f"s_sem mismatch: {diff_sem}"
    assert diff_base < 1e-5, f"base_logits mismatch: {diff_base}"
    assert diff_final < 1e-5, f"final_logits mismatch: {diff_final}"


def main() -> None:
    ckpt_path = find_logitadj_ckpt()
    audit_model("UnifiedDynamicRetriever", UnifiedDynamicRetriever(), ckpt_path, head_attr="res_mlp")
    audit_model("UnifiedGuidedE2ERetriever", UnifiedGuidedE2ERetriever(), ckpt_path, head_attr="guided_head")
    audit_phase2_warmstart()
    print("\nALL_UNIFIED_E2E_LOCAL_AUDITS_PASSED")


if __name__ == "__main__":
    main()
