# ASD 儿童游戏脑电实时评估与可信多 Agent 报告生成系统

面向孤独症谱系障碍（ASD）儿童互动游戏脑电（EEG）与行为同步评估的**实时双速信号分析、混合 RAG 文献检索与五 Agent 双视角可信报告生成系统**。系统支持**任意未见过的儿童**及**任意游戏子集组合（`Rest / R1 / R2 / R3` 共 15 种有效组合）**，输出结构化证据包、临床专业版与家长可读版双视角报告，并接入闭环核验（Agent 5）进行事实、数值、溯源与安全边界审计。

## 核心架构与功能

1. **实时双速 EEG + 行为分析引擎** (`src/eeg_engine/`, `src/realtime/`, `src/normative/`)
   - **快路径（Fast-Path）**：300 Hz 250 ms 滑动窗实时滤波、坏导检测、伪迹评估与频段功率计算（实测 P95 = 2.181 ms，仅占 250 ms 预算的 0.87%）。
   - **慢路径（Slow-Path）**：任务自适应事件分段、P300 ERP（有效试次 `<15` 自动弃权门控）、Alpha/Theta ERS、dwPLI 功能连接与行为指标提取，基于严格零泄漏 TD 常模（Robust Z-score）输出证据驱动的四维多模态画像。
2. **混合临床知识库 RAG** (`src/knowledge_base/pubmed_rag.py`)
   - 基于 1,135 篇真实 PubMed 文献 + 8 张家庭康复知识卡，内置临床噪声过滤（剔除睡眠/癫痫/动物等离题文献）、**BM25 稀疏召回 + BGE 稠密召回 → RRF 融合 → Cross-Encoder 精排 → 激活维度多样性配额 Top-6**，支持 `tfidf_only / hybrid_no_rerank / hybrid_rerank` 三档消融开关及按 `ref_id` 的 O(1) 溯源反查。
3. **五 Agent 协同双视角可信报告流水线** (`src/agents/`, `src/verification/`)
   - **Agent 1（Evidence Structurer）**：确定性多任务特征聚合与动态维度激活，生成带唯一编号 `[E-01..E-N]` 的 `EvidenceBundle`。
   - **Agent 2（Clinical Knowledge Retriever）**：依据激活维度与异常线索检索并绑定 `[Ref-xx]` 文献证据。
   - **Agent 3（Clinician Report Writer）**：生成严谨、非诊断性临床报告，所有数值与生理陈述强制锚定 `[E-xx]` / `[Ref-xx]`。
   - **Agent 4（Parent Translator）**：转译为温暖、去术语化、可执行的家庭指导版报告。
   - **Agent 5（Trust Verifier）**：执行 B0 格式规范、B1 确定性规则核验（数值一致性、极性、安全边界、文献溯源）与 B2 语义核查，并支持闭环自修正。
4. **Web 工作台与独立 HTML 报告导出** (`web/app.py`, `src/api/server.py`, `src/agents/html_exporter.py`)
   - 提供实时脑电监控、多任务上传分析、五 Agent 可信双视角报告审阅与离线可交互 HTML 报告导出。

## 目录结构

```text
asd_eeg_agent/
├── configs/             # 硬件通道映射、任务事件码与系统配置
├── docs/                # 阶段性验证文档与系统技术进展报告（PDF/HTML/MD）
├── experiments/         # 论文定量评估与消融实验脚本（Exp1~Exp4b）
├── outputs/
│   ├── phase1/          # 冻结的 R3 TD 群组常模参数（无原始被试隐私数据）
│   └── phase2/          # 公开 PubMed 文献摘要语料（1,135 篇）
├── plan/                # 系统总体设计规划（overall_plan.md）
├── src/
│   ├── agents/          # 多 Agent 流水线、契约 Schema（v1.0.0）与 HTML 导出器
│   ├── api/             # FastAPI 后端与报告导出工具
│   ├── data_io/         # EDF/SET 解析与数据治理
│   ├── eeg_engine/      # 预处理、频谱/ERP/dwPLI 特征与质量控制
│   ├── knowledge_base/  # 混合 RAG 检索引擎与家庭指导知识卡
│   ├── normative/       # TD 常模建模与跨模态特征评分
│   ├── realtime/        # 250ms 实时双速流模拟器与处理器
│   └── verification/    # 报告可信核验模块（B0/B1/B2）
├── tests/               # 单元测试与集成测试（30/30 通过）
├── web/                 # Streamlit 交互式评估工作台
└── work2/               # 核验模块接口契约与配对脱敏样本
```

## 快速启动

1. **配置环境变量**（在项目根目录新建 `.env`，勿提交密钥）：
   ```env
   DEEPSEEK_API_KEY=your_api_key_here
   ```
2. **运行全部单元测试与集成测试**：
   ```powershell
   $env:PYTHONPATH="d:\Profession\AAA_bishe\asd_eeg_agent"
   pytest -v
   ```
3. **启动后端 API 与 Web 工作台**：
   ```powershell
   uvicorn src.api.server:app --reload --port 8000
   streamlit run web/app.py
   ```

## 文档索引

- 总体技术规划：[plan/overall_plan.md](plan/overall_plan.md)
- 系统技术进展与实测结果报告：[docs/system_technical_report.md](docs/system_technical_report.md) / [docs/ASD_EEG_系统技术进展与实测结果报告.pdf](docs/ASD_EEG_系统技术进展与实测结果报告.pdf)
- 核验契约与样本说明：[work2/trust_verification_handoff/README.md](work2/trust_verification_handoff/README.md)
