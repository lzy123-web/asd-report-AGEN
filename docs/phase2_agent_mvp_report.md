# Phase 2 多 Agent 协作报告生成 MVP 与本科生交接包总结

> **运行脚本**：`src/agents/run_phase2.py`（本科生交接包导出：`src/agents/export_undergrad_handoff.py`）  
> **测试验收**：`pytest -v` 全部 9 项单元与集成测试通过（`9 passed in 1.59s`）

---

## 一、核心模块交付清单

1. **统一 OpenAI-Compatible 客户端**（`src/agents/llm_client.py`）：
   - 默认通过 `.env`（已纳入 `.gitignore`）对接 DeepSeek API，支持 `disable_thinking=True` 提速降本与结构化 Pydantic v2 自动校验重试；后期切换实验室本地 vLLM / Ollama 仅需更改 `base_url` 与 `model`。
2. **冻结的跨阶段契约 Schema**（`src/agents/schemas.py`）：
   - 固化 `QCScopeBrief`、`MultimodalAnalysisBrief`、`RetrievedKnowledgePack`、`DraftReport`（工作点一输出）及 `VerificationResult`（工作点二输入/输出契约，供本科生并行开发无缝对接）。
3. **本地高纯度 ASD-EEG PubMed RAG 知识库**（`src/knowledge_base/pubmed_rag.py`）：
   - 复用并过滤课题组既有知识图谱中的 `paper.csv` 与 `paper_processed_unit.csv`，得到 **1,135 篇高纯度 `EEG_ASD` 真实 PubMed 结构化知识单元**（带真实 PMID、期刊、年份、DOI）+ **6 张温和去标签化的中文家庭康复指引卡片**（`Ref-HOME_01`–`Ref-HOME_06`），全本地毫秒级检索、零外泄、免部署图数据库。
4. **4-Agent 协作生成管线与双视图渲染器**（`src/agents/pipeline.py`, `src/agents/report_renderer.py`）：
   - `Agent 1: QC & Scope Agent`（确定性门控，锁定坏导/低质置信上限与未采集维度边界）
   - `Agent 2: Analysis Agent`（双模态特征归因 + 跨模态一致性初检 + 生成个性化英文 PubMed 查询词）
   - `Agent 3: Clinical RAG Agent`（本地混合检索真实 PubMed 文献与家庭指引）
   - `Agent 4: Dual-View Writer Agent`（生成带 `[E-xx]` 与 `[Ref-xx]` 的专业视图 + 家长通俗视图，预留 `critique_feedback` 接口供 Phase 3 闭环修订）

---

## 二、3 例未见过样本的真实 DeepSeek 生成实测

| 匿名案例 | 信号可靠度 | 专业维度章节 | 绑定 `[E-xx]` 证据数（伪造数） | 绑定真实文献/指引数 | 生成耗时（2 次 LLM） | 总 Token 消耗 |
|---|---|---:|---:|---:|---:|---:|
| `DEMO_HOLDOUT_TD_01`（优化前，含思维链） | `high` (99.4) | 4 | **37 (0 伪造)** | 3 PubMed + 3 Home | 348.8 s | 54,974 |
| `DEMO_HOLDOUT_ASD_01`（优化后） | `high` (95.8) | 4 | **37 (0 伪造)** | 4 PubMed + 4 Home | **89.4 s** | **31,184** |
| `DEMO_NOISY_STRESS_01`（优化后，真实高噪） | `low` (88.2, 5 坏导) | 4 | **29 (0 伪造)** | 3 PubMed + 3 Home（含 `Ref-HOME_06` 复测指引） | **80.6 s** | **29,255** |

### 实测发现的真实可信痛点（直接证明工作点二 Verifier 的必要性！）
在人工审阅真实生成的草稿时，尽管整体数值与安全合规质量极高，但仍可观察到极具价值的真实大模型细微瑕疵（正好作为 Phase 3 / 工作点二的靶向优化对象）：
1. **细粒度文献语义错配**：例如在 `DEMO_NOISY_STRESS_01` 中，Writer 引用了一篇关于 ADHD 睡眠纺锤波的真实 PubMed 论文（`Ref-PMID_31204192`）去支撑“反应时变异性”讨论——这说明“引用 ID 存在 ≠ 语义支持成立”，凸显了 Phase 3 **原子声明级语义核验**的必要性；
2. **临床安全否定语境识别**：免责声明中出现“严禁据此作出‘确诊 ASD’等诊断表述”，说明 Phase 3 的安全核查不能只做机械关键词黑名单，需要结合语境判断。

---

## 三、已导出的本科生零隐私泄漏交接包

路径：`outputs/undergrad_handoff_pack/`（不含任何原始 `.edf`、被试真实信息、`.env` 或测试集划分表，可直接打包发送）：
- `README_TASK_BRIEF.md`（精简任务目标、7 类可信风险、冻结接口契约与验收标准，无每周时间表约束）
- `schemas.py`（冻结的 Pydantic v2 接口定义）
- `samples/`（3 组完整的 `Evidence JSON` + 真实 DeepSeek `DraftReport JSON` + 可读 Markdown 报告）
