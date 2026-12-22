# AppWorld 动态 API 检索器（Phase 1 LogitAdj → Phase 2 Guided RL → Unified E2E）

本项目面向 **AppWorld 多轮工具调用场景下的动态 API 检索**，在严格限制每轮仅提供 **Top-8 API 文档**、固定代码生成模型（`claude-sonnet-5-5`）与预算（`max_steps=12`）的闭环沙盒下，围绕“**检索 Top-8 → 生成 Python 代码 → AppWorld 沙盒执行 → 更新历史与返回特征 → 再检索**”推进了三代递进式主线方案：

1. **第 1 代（Phase 1 底座，`FlatStepRetriever` + Logit Adjustment $\tau=0.5$）**：在完整官方参考轨迹（`train90` 4,271 业务步）上以冻结 `Qwen/Qwen3-Embedding-0.6B`（1024d）+ 单层 GRU + 71 维确定性返回特征训练 451 路分类检索器，并通过 Logit Adjustment 缓解零频/低频长尾 API 反压。
2. **第 3 代（Phase 2 两阶段因果 RL，`MultiSlotGuidedHead`）**：冻结 Phase 1 底座，保护前 4 锚点槽位（`anchor_k=4`），对后 4 个探索槽位从 `pool[4:32]` 引入上下文去重惩罚、6 维在线执行状态特征与跨步因果槽位信用分配（Plackett-Luce 采样 + 4 项联合损失），将 `dev57` TGC 推升至 **75.4%（43/57）**。
3. **第 4 代（端到端统一单模型，`UnifiedDynamicRetriever` / `UnifiedGuidedE2ERetriever`）**：将状态骨干与在线残差头统一为单模型，冻结语义锚点（`api_proj`、`logit_scale`）并引入 **451-way KL 正则（`kl451_coef=0.5`）** 抑制协同漂移；目前模型架构与训练管线已实现并通过离线单测（[verify_unified_e2e_local.py](appworld_v2/scripts/verify_unified_e2e_local.py)），端到端沙盒实盘评测待统一复跑。

---

## 1. 核心目录结构

```text
.
├── AGENTS.md                         # AI Agent 运行与规范说明
├── README.md                         # 本文件
├── .env.example                      # API Key 环境变量模板
├── appworld_v2/                      # 唯一活跃主线代码目录
│   ├── __init__.py
│   ├── schema.py                     # L1/L4 标准 dataclass 与 71 维返回特征提取器
│   ├── dataset.py                    # 内存动态切片 Dataset（防未来信息泄漏）
│   ├── models.py                     # Phase 1 平坦分类检索器（单层 GRU / Transformer）
│   ├── unified_e2e_model.py          # 第 4 代端到端单模型（ColdE2E / WarmE2E）
│   ├── metrics.py                    # 离线排序指标 (H@1/H@8/H@10/MRR) 与预测输出
│   ├── retriever_runtime.py          # 沙盒在线检索运行时（Top-8 + pool_8_to_32）
│   ├── sandbox_runner.py             # AppWorld 沙盒闭环执行与钩子追踪
│   ├── llm_client.py                 # 多 Provider / 多 Key 自动轮换客户端
│   ├── data_store/
│   │   └── 2_splits/
│   │       └── appworld_official_train90_dev57.json  # 官方零场景重叠划分
│   └── scripts/
│       ├── build_canonical_data.py                   # 构建 L1/L2 标准数据
│       ├── extract_appworld_runtime_transitions.py   # 提取官方轨迹运行时转移步
│       ├── build_qwen3_emb_cache.py                  # 生成 Qwen3-Embedding-0.6B 缓存
│       ├── train_phase1_retriever.py                 # Phase 1 离线训练
│       ├── run_phase1_official_train90_dev57.py      # Phase 1 官方划分训练与评测
│       ├── ablate_phase1_longtail.py                 # Phase 1 LogitAdj 长尾消融
│       ├── run_phase1_sandbox.py                     # Phase 1 端到端沙盒评测
│       ├── train_phase2_guided.py                    # 第 3 代：多槽位因果 RL
│       ├── train_unified_e2e.py                      # 第 4 代：端到端统一单模型训练/评测
│       └── verify_unified_e2e_local.py               # Unified E2E 离线单测（零初始化与梯度审计）
└── results/                          # 核心实验轻量摘要报告与运行日志
    ├── phase1_official_train90_dev57_summary.md
    ├── phase1_longtail_ablation_summary.json
    ├── sandbox_dev57_frozen_static_report.md
    ├── sandbox_dev57_gru_full_report.md
    ├── phase2_logitadj_zeroshot_eval_summary.json
    ├── phase2_logitadj_guided_rl_eval_log.jsonl
    ├── phase2_logitadj_guided_rl_eval_tasks_e1.json
    ├── unified_e2e_warmstart_init_eval_summary.json
    ├── unified_e2e_warmstart_clean_config.json
    ├── unified_e2e_warmstart_clean_eval_log.jsonl
    ├── unified_e2e_warmstart_clean_eval_tasks_e1.json
    └── unified_e2e_warmstart_clean_report.md
```

---

## 2. 实验设置与 `dev57` 全线结果总览

- **数据集与官方零场景重叠划分**：全库 **451** 个 API；`train90`（90 任务 / 30 场景 / 4,271 业务步）训练；`dev57`（57 任务 / 19 未见场景 / 3,021 业务步 / 291 单元断言）评测。
- **固定环境**：冻结文本编码器 `Qwen/Qwen3-Embedding-0.6B`（`1024d`），固定代码模型 `claude-sonnet-5-5`（`--provider sonnet --max-tokens 4096 --max-steps 12`），严格每轮 `Top-8` APIs。

| 演进代际 / 方案 | TGC (`dev57`) | SGC (`dev57`) | UnitPass (`/291`) | 备注与摘要文件 |
| :--- | :---: | :---: | :---: | :--- |
| `frozen_static`（静态基线） | 29.8% (`17/57`) | 15.8% (`3/19`) | 56.0% (`163/291`) | [sandbox_dev57_frozen_static_report.md](results/sandbox_dev57_frozen_static_report.md) |
| **第 1 代**：Phase 1 `GRU (full, CE)` | 36.8% (`21/57`) | 21.1% (`4/19`) | 70.8% (`206/291`) | 离线 H@8 = 93.71%（[summary](results/phase1_official_train90_dev57_summary.md)），[sandbox_dev57_gru_full_report.md](results/sandbox_dev57_gru_full_report.md) |
| **第 1 代（长尾改进）**：Phase 1 `GRU (LogitAdj τ=0.5)` 零样本 | 54.4% (`31/57`) | 5.3% (`1/19`) | 79.7% (`232/291`) | 缓解 451 路交叉熵长尾反压（[longtail](results/phase1_longtail_ablation_summary.json)，[zeroshot](results/phase2_logitadj_zeroshot_eval_summary.json)） |
| **第 3 代**：Phase 2 `Multi-Slot Guided RL` (`phase2_logitadj_guided_rl` Ep1) | **75.4%** (`43/57`) | **42.1%** (`8/19`) | **92.1%** (`268/291`) | 4 锚点保护 + 4 槽位因果 RL（[eval_log](results/phase2_logitadj_guided_rl_eval_log.jsonl)，[eval_tasks_e1](results/phase2_logitadj_guided_rl_eval_tasks_e1.json)） |
| **第 4 代**：Unified E2E `WarmE2E` (`unified_e2e_warmstart_clean` Ep1) | **78.95%** (`45/57`) | **68.42%** (`13/19`) | **89.00%** (`259/291`) | 冻结 `api_proj`/`logit_scale` + 451-way KL + 局部 KL 锚点修复（[report](results/unified_e2e_warmstart_clean_report.md)，[eval_tasks_e1](results/unified_e2e_warmstart_clean_eval_tasks_e1.json)） |

---

## 3. 环境配置与复现命令

### 3.1 环境准备

1. 复制 `.env.example` 为 `.env` 并填入对应模型服务商 API Key。
2. 确保 `external/SAGE` 与 `APPWORLD_ROOT=external/SAGE/appworld` 已就绪，使用项目虚拟环境 `external/SAGE/.venv-local/bin/python` 运行。

### 3.2 分阶段运行命令

```bash
# 0. 离线单测：验证 Unified E2E 模型的零初始化等价性与梯度流（无需 API Key）
external/SAGE/.venv-local/bin/python appworld_v2/scripts/verify_unified_e2e_local.py

# 1. 重建 L1/L2 标准数据与 Qwen3-Embedding-0.6B 缓存
external/SAGE/.venv-local/bin/python appworld_v2/scripts/build_canonical_data.py
external/SAGE/.venv-local/bin/python appworld_v2/scripts/build_qwen3_emb_cache.py

# 2. Phase 1 训练与 Logit Adjustment 长尾消融（生成 logit_adj_0.5_best.pt）
external/SAGE/.venv-local/bin/python appworld_v2/scripts/run_phase1_official_train90_dev57.py
external/SAGE/.venv-local/bin/python appworld_v2/scripts/ablate_phase1_longtail.py

# 3. 第 3 代：Phase 2 多槽位因果 RL 训练与 dev57 评测
APPWORLD_ROOT=external/SAGE/appworld \
  external/SAGE/.venv-local/bin/python -u appworld_v2/scripts/train_phase2_guided.py \
  --checkpoint appworld_v2/data_store/4_runs/phase1_longtail_ablation/logit_adj_0.5_best.pt \
  --provider sonnet --max-tokens 4096 --max-steps 12 --workers 8 --resume \
  --run-name phase2_logitadj_guided_rl

# 4. 第 4 代：Unified E2E 训练 / 评测（WarmE2E / ColdE2E）
APPWORLD_ROOT=external/SAGE/appworld \
  external/SAGE/.venv-local/bin/python -u appworld_v2/scripts/train_unified_e2e.py \
  --checkpoint appworld_v2/data_store/4_runs/phase1_longtail_ablation/logit_adj_0.5_best.pt \
  --head-type guided --kl451-coef 0.5 --lr-gru 3e-5 --lr-head 5e-4 \
  --provider sonnet --max-tokens 4096 --max-steps 12 --workers 8 --resume \
  --run-name unified_e2e_warmstart
```
