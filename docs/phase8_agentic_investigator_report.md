# Phase 8 模块设计与系统验证报告：有界受控工具调用循证调查员 Agent（Bounded Tool-Using Evidence Investigator）

## 1. 模块定位与架构设计思路

本系统面向 ASD 儿童游戏化脑电评估这一空白临床场景，核心设计原则是**“确定性量化底座 + 受控智能取证推理 + 独立可信核验闭环”**：

- **100% 确定性底座（不可交由大模型自由发挥）**：300 Hz 双速信号引擎、质控硬门控（Agent 1）、TD 常模 Z 分数与跨模态一致性判定、同次多局聚合与三层儿童纵向记忆 `[M-xx]` 时效门控，以及下游工作二可信核验引擎（Agent 5）。
- **受控工具调用循证调查员（Bounded Tool-Using Evidence Investigator）**：针对真实临床样本中高达 `40%`（32/80）的脑电-行为跨模态分歧，以及需要按个案异常特征透明取证并匹配真实 PubMed 文献的需求，系统在多智能体协作层内置了基于原生 Function Calling 的**有界循证调查员 Agent**（[src/agents/investigator_agent.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/src/agents/investigator_agent.py)）。

> **论文定位说明**：本模块作为系统既定的核心取证与自我校正检索架构呈现，重点验证其**功能完备性、工具级安全边界、零文献编造约束、多步透明取证轨迹与资源开销画像**；系统的宏观有效性论证由已有 4 组独立结构消融实验承担（`Exp1/1b` 多模态有效性、`Exp3/3b` 混合 RAG 检准度、`Exp4b` 多智能体 vs 单模型、`Exp5` 多局池化与三层纵向记忆）。

---

## 2. 核心技术实现

1. **原生 Function Calling 多轮协议**：在 [src/agents/llm_client.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/src/agents/llm_client.py) 中实现 `UnifiedLLMClient.call_with_tools(...)`，采用 OpenAI/DeepSeek 标准 `tools / tool_calls / role="tool"` 协议完成多轮工具调用、Token 统计、连接池容错与认证/余额异常快速失败（`401/402/403`）。
2. **4 个确定性只读临床工具沙箱**（[src/agents/investigator_agent.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/src/agents/investigator_agent.py)）：
   - `inspect_dimension_evidence(dimension_key)`：按需下钻查看激活维度的全部 `[E-xx]` 数值、TD 常模 Z/百分位、脑区坏导覆盖与同次多局轨迹；若试图访问 `inactive_dimensions`，工具运行时直接拦截并记录审计事件。
   - `search_pubmed(query, target_dimension, top_k)`：调用本地混合 RAG（BM25 + BGE-small-en-v1.5 + RRF + Cross-Encoder）返回真实 `[Ref-PMID_xxxx]` 标题、精排相关性分值与摘要要点；仅当调查员在**观察上一轮返回结果后于后续轮次**针对同一维度改写新查询词时，才记为一次真正的**跨轮反思改词补查（Self-Corrective Refinement）**（同轮并行多角度查询不重复计入反思补查）。
   - `query_child_memory(scope)`：按需检索儿童三层纵向记忆 `[M-xx]` 与 `fresh / aging / stale` 时效门控。
   - `get_home_guidance_cards(focus_dimensions, include_low_qc)`：按需拉取中文家庭互动指导卡 `[Ref-HOME_xx]`。
3. **有界迭代与代码级零编造精选**：
   - 循环严格封顶 `max_steps ≤ 4`；若调查员在未覆盖全部激活维度、未查已有历史记忆或未拉取家庭指导卡前提前退出，系统触发最多 1 次确定性完整性自查提醒。
   - 退出工具循环后，经 `EvidenceInvestigatorSynthesizer` 仅从**本案真实召回的候选文献池**精选 Top-6 文献与家庭指导卡，代码层二次校验池外编号过滤，彻底杜绝 PMID 幻觉，输出完全兼容冻结数据契约的 `(MultimodalAnalysisBrief, RetrievedKnowledgePack, InvestigationTrace)`。
4. **全链路集成与可解释界面**：
   - 已集成至 [src/agents/pipeline.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/src/agents/pipeline.py)、[src/api/server.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/src/api/server.py) 与 [web/app.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/web/app.py)；Web 端 Tab 3 实时展示每步工具调用参数、返回摘要、最高精排分、跨轮反思改词次数与精选理由，实现医疗取证全过程可审计。

---

## 3. 真实临床病例系统验证与安全边界审计（`n = 5` 全量明细）

验证脚本：[experiments/exp6_agentic_investigator_ablation.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/experiments/exp6_agentic_investigator_ablation.py)
原始日志：[outputs/phase8/exp6_agentic_investigator_results.json](file:///d:/Profession/AAA_bishe/asd_eeg_agent/outputs/phase8/exp6_agentic_investigator_results.json)

选取涵盖 5 类核心临床难点的真实病例进行端到端无返工单轮验证（刻意设定 `max_revision_rounds = 0` 以直接暴露单轮原始输出质量与工作二核验器的拦截行为；线上运行时开启 `max_revision_rounds = 1~2` 闭环自动修订）：

### 3.1 全量 5 例透明验证明细

| 真实病例 ID（场景类型） | 激活维度 | 领域精准匹配率 | 工具调用 / 检索次数 | 严格跨轮反思补查次数* | 候选文献池规模 | 精选 Top-6 平均 RAG 分 | 编造 PMID / 家长术语泄露 | 单轮无返工 B2 可信分（核验问题数） | 总耗时 / 总 Token |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DEMO_HOLDOUT_ASD_01`（留出集跨模态分歧） | 4 | `100%` | `11 / 6` | `1`（Step 3） | `20 篇` | `0.8763` | `0 / 0` | `0.8763`（8 条） | `110.9 s` / `76.4k` |
| `DEMO_NOISY_STRESS_01`（低质高噪声压力） | 4 | `100%` | `9 / 4` | `0` | `16 篇` | `0.8762` | `0 / 0` | `0.8795`（1 条） | `124.1 s` / `78.1k` |
| `SINGLE_ASD_R1`（单任务粗大运动偏侧化） | 2 | `100%` | `6 / 3` | `1`（Step 3） | `10 篇` | `0.8145` | `0 / 0` | `0.7098`（2 条） | `98.2 s` / `44.0k` |
| `MULTI_REAL_ASD32_R2_R3`（多任务负荷落差） | 4 | `100%` | `11 / 6` | `2`（Step 3） | `23 篇` | `0.8657` | `0 / 0` | `0.6705`（5 条） | `142.3 s` / `118.0k` |
| `S1_REAL_CROSS_DAY_ASD01`（跨日 3 天纵向记忆） | 4 | `100%` | `10 / 4` | `0`（已调记忆） | `14 篇` | `0.8783` | `0 / 0` | `0.5850`（1 条） | `140.1 s` / `96.5k` |
| **5 例汇总 / 均值** | **3.6** | **`100.0%`** | **`9.4 / 4.6`** | **`0.8`（3/5 例触发）** | **`16.6 篇`** | **`0.8622`** | **`0 / 0`** | **`0.7442`（单轮无返工）** | **`123.1 s` / `82.6k`** |

> \* **统计口径说明**：原始日志中 `DEMO_HOLDOUT_ASD_01` 在 Step 2 同轮并行发出了 2 条 `perceptual_efficiency` 查询（分别针对 P300 潜伏期与枕顶 Theta ERS），旧版统计将其误记为 1 次改词补查；现已在 [src/agents/investigator_agent.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/src/agents/investigator_agent.py) 修复为**仅统计观察上一轮结果后在后续轮次触发的真正跨轮改词补查**，上表已按严格跨轮口径核正（总计 4 次，3/5 病例触发）。

### 3.2 核心安全与功能验证结论

1. **零幻觉与零越界红线 100% 守住**：5 例真实病例累计探索 `83` 篇次 PubMed 候选文献，最终引用编造 PMID 数为 **`0`**，家长版英文/脑电术语泄露数为 **`0`**；全部激活维度的领域精准匹配率达到 **`100.0%`**。
2. **单轮无返工状态下的诚实问题暴露**：在刻意关闭 Agent 5 返工修订（`max_revision_rounds=0`）的压力测试下，`MULTI_REAL_ASD32_R2_R3`（`0.6705`，5 条问题）与 `S1_REAL_CROSS_DAY_ASD01`（`0.5850`，1 条问题）均出现单轮核验扣分（其中 `S1` 仅因单条严重项扣分）。这从反面印证了**前端自主取证并不能替代后端独立核验**——必须与工作二 Agent 5 核验自修正闭环协同工作。

---

## 4. 典型病例多步透明取证轨迹剖析

以下轨迹均直接取自原始工具调用日志，可用于论文系统实现与案例分析章节：

1. **`DEMO_HOLDOUT_ASD_01`（跨模态分歧深度取证 + 跨轮补查）**
   - **Step 1**：并行调用 4 次 `inspect_dimension_evidence`，一次性下钻全部 4 个激活维度，定位 `perceptual_efficiency`（综合 `Z = -1.925`，脑电与行为一致偏弱）与 `cognitive_motor_integration`（综合 `Z = -2.652`，行为显著偏弱而脑电处于常模区间的跨模态分歧）。
   - **Step 2**：并行发起 4 条靶向 `search_pubmed` 查询，其中针对 `perceptual_efficiency` 从 P300 潜伏期（最高分 `0.9016`）与枕顶 Theta ERS（最高分 `0.9420`）双角度并行检索。
   - **Step 3（跨轮反思补查）**：审阅 Step 2 文献后，针对“行为显著受损但运动脑电正常”的解离现象，跨轮构造新检索词 `"autism children behavioral performance dissociation EEG typical motor task attention fluctuation"` 补查 `cognitive_motor_integration`（召回 `Ref-PMID_36260095` 等），同时补齐 `sustained_attention` 漏报率相关检索（最高分 `0.9100`）。
   - **Step 4**：调用 `get_home_guidance_cards` 匹配 5 张家庭指引卡，从 `20` 篇真实候选中精选 Top-6，全部 4 个激活维度实现 `100%` 领域精准覆盖。

2. **`MULTI_REAL_ASD32_R2_R3`（多任务 R2→R3 负荷落差 + 双维度跨轮补查）**
   - **Step 1**：下钻 4 个激活维度共 `70` 条 `[E-xx]` 证据，识别 R2→R3 难度递增后的正确率骤降与任务态 Alpha 超连接特征。
   - **Step 2**：完成 4 个激活维度首轮精准检索（最高分 `0.8753–0.9490`）。
   - **Step 3（双跨轮反思补查）**：分别改写 `functional_coordination`（追加 `"local overconnectivity long-range underconnectivity task-related"`，最高分 `0.8272`）与 `cognitive_motor_integration`（追加 `"cognitive load task difficulty performance decline motor response inhibition"`，最高分 `0.7574`），将候选池扩展至 `23` 篇。
   - **Step 4**：结合低质任务标记拉取含复测卡 `Ref-HOME_06` 在内的 6 张家庭指导卡。

3. **`S1_REAL_CROSS_DAY_ASD01`（自主工具调用儿童纵向记忆）**
   - **Step 1**：下钻 4 个激活维度的同时，自主触发 `query_child_memory(scope="all")`，精准召回 3 天前历史来访的 `9` 条 `[M-xx]` 纵向记忆（`fresh` 时效级），将历史复测变化纳入后续归因分析。

4. **`SINGLE_ASD_R1`（罕见单任务粗大运动偏侧化与语料库边界暴露）**
   - **Step 1–3**：下钻 `gross_motor_laterality` 与 `perceptual_efficiency`，Step 2 首搜后于 Step 3 跨轮改写 `"autism children mu rhythm lateralization index contralateral ipsilateral motor cortex asymmetry imitation deficit"` 补查。
   - **局限性诚实记录**：由于当前本地 1,135 篇 PubMed 语料中专门针对“学龄期 ASD 粗大运动模仿 Mu 偏侧化指数”的文献极为稀缺，该轮补查最高分仅为 `0.5878` 且召回了婴儿 Gamma 偏侧化文献（`Ref-PMID_41194536`）。这清晰表明**工具改词循环能提升已有语料的探索充分度，但无法突破底层文献库本身的主题覆盖上限**——后续扩充运动脑电专题 PubMed 语料即可直接释放该机制潜力。

---

## 5. 资源画像、工程局限性与自动化回归测试

- **运行资源画像**：在真实 4 维度完整报告场景下，平均循环 `4` 步、调用 `9.4` 次只读工具（本地工具总执行耗时 `< 2 s`，主体开销来自 6 次云端 DeepSeek 推理），端到端报告生成平均耗时 **`123.1 s`**、消耗 **`82.6k` Tokens**。由于本系统采用**双速分离架构**（游戏进行中由快路径在 `2.18 ms` 内完成实时脑电反馈，综合文字报告在游戏结束后异步生成），约 2 分钟的异步生成延迟完全处于临床评估后出报告的可接受窗口内；同时系统保留 `investigation_mode` 配置参数以兼容低成本批量离线测试场景。
- **自动化回归测试**：[tests/test_phase8_agentic_investigator.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/tests/test_phase8_agentic_investigator.py) 现包含 **5 项专项测试**，覆盖多步工具循环、严格跨轮反思改词计数（同轮并行不误计）、编造 PMID 代码级拦截、未采集维度运行时拒绝、提前退出完整性自查提醒与纵向记忆工具查询。
