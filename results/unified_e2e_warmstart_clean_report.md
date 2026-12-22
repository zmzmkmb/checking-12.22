# Unified E2E (`WarmE2E`) `dev57` 实测实验报告

本报告基于修复 `train_unified_e2e.py` 局部 KL 锚点后的全量 `dev57` AppWorld 沙盒实测结果自动汇总生成。

## 1. 实验配置与口径说明

- **模型架构**：`UnifiedGuidedE2ERetriever`（`head_type=guided`），热加载 Phase 2 最优权重 `appworld_v2/data_store/4_runs/phase2_logitadj_guided_rl/best_model.pt`
- **检索预算**：严格每轮 `Top-8` APIs（`anchor_k=4`, `pool_k=32`, `seen_penalty=5.0`）
- **代码生成模型**：`sonnet`（`claude-sonnet-5-5`, `max_tokens=4096`, `max_steps=12`）
- **优化与正则**：冻结 `api_proj` 与 `logit_scale`；`lr_gru=3e-05`, `lr_head=0.0005`, `kl451_coef=0.5`, `kl_coef=0.05`, `entropy_coef=0.01`, `aux_rank_coef=0.5`
- **局部 KL 锚点修复**：候选池局部 `kl_loss` 锚定到冻结 `ref_model.score_candidates(...)` 的完整候选 logits（而非仅语义 `base_logits`），避免 Warm-Start 残差被拉回零点。
- **训练集表现（Epoch 1）**：`train_TGC = 0.5333` (`48/90`), `mean_train_loss = 0.7402`

## 2. 同日同 API 环境核心指标对比（`dev57`）

| 运行 | TGC (`dev57`) | SGC (`dev57`) | UnitPass (`/291`) | `mean_block_tool_coverage` | `mean_block_first_api_hit` | AvgBlocks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Step 1 热加载起点** (`unified_e2e_warmstart_init_eval`) | 47.37% (`27/57`) | 31.58% (`6/19`) | 77.66% (`226/291`) | 68.09% | 67.71% | 9.39 |
| **Step 2 WarmE2E Ep1** (`unified_e2e_warmstart_clean`) | **78.95%** (`45/57`) | **68.42%** (`13/19`) | **89.00%** (`259/291`) | **69.80%** | **70.13%** | **9.00** |
| **相对同日起点净变化** | **+31.58%** (`+18`) | +36.84% (`+7`) | **+11.34%** (`+33`) | **+1.71%** | **+2.42%** | **-0.39** |

## 3. 逐场景（19 个未见场景）通过情况

| Scenario ID | 起点通过 | Ep1 通过 | 变化 |
| :--- | :---: | :---: | :---: |
| `0d8a4ee` | 1/3 | 1/3 | +0 |
| `23cf851` | 3/3 | 2/3 | -1 |
| `37a8675` | 0/3 | 2/3 | +2 |
| `383cbac` | 3/3 | 3/3 | +0 |
| `396c5a2` | 1/3 | 3/3 | +2 |
| `3ab5b8b` | 0/3 | 3/3 | +3 |
| `4ec8de5` | 3/3 | 3/3 | +0 |
| `4fab96f` | 1/3 | 0/3 | -1 |
| `50e1ac9` | 1/3 | 3/3 | +2 |
| `530b157` | 2/3 | 3/3 | +1 |
| `57c3486` | 0/3 | 3/3 | +3 |
| `6171bbc` | 0/3 | 1/3 | +1 |
| `68ee2c9` | 3/3 | 3/3 | +0 |
| `6bdbc26` | 3/3 | 3/3 | +0 |
| `6c2c621` | 1/3 | 0/3 | -1 |
| `b119b1f` | 0/3 | 3/3 | +3 |
| `d4e9306` | 3/3 | 3/3 | +0 |
| `df61dc5` | 1/3 | 3/3 | +2 |
| `fac291d` | 1/3 | 3/3 | +2 |

## 4. 任务级胜负变化分析（57 任务）

- **共同通过**：`24` 个任务
- **Ep1 新赢任务（起点失败 → Ep1 通过）**：`21` 个任务
- `37a8675_1`: 起点 `4/6` (cov=0.61) → Ep1 `6/6` (cov=0.69)
- `37a8675_3`: 起点 `5/6` (cov=0.30) → Ep1 `6/6` (cov=0.50)
- `396c5a2_1`: 起点 `5/6` (cov=0.50) → Ep1 `6/6` (cov=0.92)
- `396c5a2_3`: 起点 `5/6` (cov=0.78) → Ep1 `6/6` (cov=0.62)
- `3ab5b8b_1`: 起点 `2/6` (cov=0.71) → Ep1 `6/6` (cov=0.62)
- `3ab5b8b_2`: 起点 `3/6` (cov=0.86) → Ep1 `6/6` (cov=1.00)
- `3ab5b8b_3`: 起点 `2/6` (cov=0.83) → Ep1 `6/6` (cov=0.90)
- `50e1ac9_1`: 起点 `1/2` (cov=0.75) → Ep1 `2/2` (cov=0.77)
- `50e1ac9_2`: 起点 `1/2` (cov=0.50) → Ep1 `2/2` (cov=0.85)
- `530b157_2`: 起点 `9/10` (cov=0.44) → Ep1 `10/10` (cov=0.33)
- `57c3486_1`: 起点 `1/5` (cov=0.67) → Ep1 `5/5` (cov=0.81)
- `57c3486_2`: 起点 `1/5` (cov=0.70) → Ep1 `5/5` (cov=0.70)
- `57c3486_3`: 起点 `4/5` (cov=0.50) → Ep1 `5/5` (cov=0.71)
- `6171bbc_1`: 起点 `3/7` (cov=0.55) → Ep1 `7/7` (cov=0.41)
- `b119b1f_1`: 起点 `5/6` (cov=0.58) → Ep1 `6/6` (cov=1.00)
- `b119b1f_2`: 起点 `5/6` (cov=0.43) → Ep1 `6/6` (cov=1.00)
- `b119b1f_3`: 起点 `5/6` (cov=0.60) → Ep1 `6/6` (cov=0.60)
- `df61dc5_1`: 起点 `2/7` (cov=0.82) → Ep1 `7/7` (cov=1.00)
- `df61dc5_2`: 起点 `5/7` (cov=0.83) → Ep1 `7/7` (cov=0.73)
- `fac291d_2`: 起点 `1/2` (cov=1.00) → Ep1 `2/2` (cov=0.67)
- `fac291d_3`: 起点 `1/2` (cov=1.00) → Ep1 `2/2` (cov=0.91)

- **Ep1 丢掉任务（起点通过 → Ep1 失败）**：`3` 个任务
- `23cf851_3`: 起点 `2/2` (cov=0.67) → Ep1 `1/2` (cov=0.75)
- `4fab96f_1`: 起点 `8/8` (cov=0.49) → Ep1 `7/8` (cov=0.22)
- `6c2c621_1`: 起点 `8/8` (cov=0.54) → Ep1 `7/8` (cov=0.50)

- **共同未通过**：`9` 个任务

## 5. 轻量化结果文件索引

- `results/unified_e2e_warmstart_clean_config.json`
- `results/unified_e2e_warmstart_clean_eval_log.jsonl`
- `results/unified_e2e_warmstart_clean_eval_tasks_e1.json`
- `results/unified_e2e_warmstart_init_eval_summary.json`
- `results/unified_e2e_warmstart_clean_report.md`
