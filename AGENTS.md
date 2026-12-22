# Agent Operating Rules (AppWorld v2)

1. **唯一活跃主线目录**：所有核心代码开发、数据读取与实验产物均位于 `appworld_v2/`。请勿重新引入早期的 v1 旧方案（Cycle-DPO、E6 32d、贝叶斯路由、447 去重步）。
2. **唯一推荐运行环境**：
   - Python 解释器：`external/SAGE/.venv-local/bin/python`
   - AppWorld 环境变量：`APPWORLD_ROOT=external/SAGE/appworld`
   - 严禁修改、删除或移动 `external/SAGE/` 与 `.env`。
3. **数据集与划分规范**：
   - 统一使用 `appworld_v2/data_store/2_splits/appworld_official_train90_dev57.json`（完整官方 `train` 90 任务 / **4,271** 业务步训练，官方 `dev` 57 任务 / **3,021** 业务步评测）。
   - **禁止**在 `train` 90 条内部做二次切分，也不要按去重 API 构造 447 步训练样本。
   - L3 冻结文本向量缓存使用 `appworld_v2/data_store/3_caches/qwen3_emb_0.6b/embeddings.npz`（`Qwen/Qwen3-Embedding-0.6B`, `1024d`）。
4. **固定代码 LLM 与多 Key 并行规范**：
   - 沙盒与 RL 统一使用 `claude-sonnet-5-5`（`--provider sonnet --max-tokens 4096 --max-steps 12`），`appworld_v2/llm_client.py` 已自动处理 Claude 5 不支持自定义 `temperature` 的限制。
   - 运行沙盒与在线 RL 脚本时支持 `--workers N --key-indices ... --resume` 多进程安全并行（严禁在多线程中混用 `AppWorld`）。
5. **当前所处阶段**：
   - **Phase 1（第 1 代底座）已完成**：离线监督训练消融 + Logit Adjustment（$\tau=0.5$）长尾消融 + `dev57` 全量 57/57 端到端沙盒对照（`gru_full` 36.8% vs `frozen_static` 29.8%）均已通过。
   - **Phase 2（第 3 代 Guided RL）已完成**：`phase2_logitadj_guided_rl` 在 `dev57` 取得 **75.4% TGC（43/57）**、**42.1% SGC（8/19）**、**92.1% UnitPass（268/291）**。
   - **Unified E2E（第 4 代端到端统一单模型）代码已就绪**：`UnifiedDynamicRetriever`（Cold-Start）与 `UnifiedGuidedE2ERetriever`（Warm-Start）已收编至 `appworld_v2/unified_e2e_model.py` 与 `appworld_v2/scripts/train_unified_e2e.py`，并通过离线单测 `appworld_v2/scripts/verify_unified_e2e_local.py`（端到端沙盒实盘评测待统一复跑）。
