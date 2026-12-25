# 工作点二技术方案与开发规划：面向 ASD 脑电临床报告的神经-符号混合多专家可信核验与闭环自修正框架

> **定位**：硕士学位论文核心工作点二（独立成章），与工作点一（实时游戏化脑电采集分析与多智能体报告生成）形成**“受控生成 ↔ 可信核验 ↔ 定向自修正”**完整临床闭环。
> **核心原则**：彻底摒弃纯正则表达式堆砌，亦拒绝盲目黑盒 LLM-as-a-Judge，构建具备清晰数学建模、异构神经-符号协作、可证风险校准与完整实证体系的研究级可信核验框架。

---

## 1. 问题定义与现有原型诊断

### 1.1 为什么“纯规则”与“纯 LLM 裁判”在临床场景均不可行？

在既有离线原型（`src/verification/` v0.1）的隔离测试集评测中，暴露出纯规则方法的结构性天花板：
- **表面表达脆弱性**：在未见改写模板上整体 Micro Recall 仅 **`22.2%`（F1 = `0.333`）**；最关键的临床诊断安全违禁项 6 例漏检 **5 例（Recall = `16.7%`）**；低质过自信、跨模态不一致、家长-专业版矛盾三类语义缺陷召回率均为 **`0.0%`**。
- **跨语言文献核验缺位**：离线规则仅针对单篇硬编码文献有效，对其余 1,134 篇真实 PubMed 文献几乎全数返回 `unknown`。
- **复合句失明**：粗粒度标点切分遇到“一句多 `[E-xx]`”即弃权，且无法将无编号的家长版通俗表述映射到专业版量化证据。
- **可信度评分无校准与无区分度**：简单按“支持句数 / 总句数”平权计算，导致**包含致命诊断违规的缺陷报告仍获 `0.983` 高分**（合理侧均值 `0.990`，分差仅 `-0.007`）。

反观另一个极端——**纯 LLM-as-a-Judge**：
- 在数值精度、单位换算（`ms/s`、`ratio/%`）、`robust_z` 与 `signed_performance_z` 极性区分及 `[E-xx]/[M-xx]` 严格溯源上存在算术与定位幻觉；
- 当验证模型与报告生成模型同源（如均用 DeepSeek）时，存在显著的**同源自我偏好偏置（Self-Preference Bias）**，倾向于放过自身生成的隐晦越界表述；
- 缺乏可解释的统计风险保证与可控的延迟/费用边界。

### 1.2 核心科学问题

如何融合**符号计算的 100% 算术/溯源确定性**与**异构神经模型的跨语言语用理解能力**，实现：
1. **细粒度原子级定位**（支持复合句拆解与双视角语义对齐）；
2. **低延迟、零同源偏置的异构专家协作**（简单确定项零开销短路，复杂语用项精准路由）；
3. **带统计风险控制的校准分诊**（彻底消除高分漏放致命缺陷）；
4. **核验驱动的字段级单调自修正闭环**（修好缺陷且不引入新回归）。

---

## 2. 总体方法架构（四大核心技术支柱）

```mermaid
flowchart TD
    IN["输入: DraftReport (专业版+家长版) + Evidence JSON ([E-xx]/[M-xx]) + 独立 1,135 篇 PubMed 语料库"]
    P1["支柱一: 结构化论断图解构器 (Claim Graph Decomposer)<br/>确定性单指标快路径 + 本地 Qwen 复合句拆解 & 双视角对齐"]
    ROUTER["支柱二: 神经-符号置信度门控路由器 (Neuro-Symbolic MoE Router)"]

    E1["Expert 1: 符号算术与溯源专家<br/>数值/单位/Z极性/[E-xx]/[M-xx]/TTL/未测ID<br/>(< 2 ms, 100% 确定性)"]
    E2["Expert 2: 跨语言文献 NLI 专家<br/>本地 GPU mDeBERTa-v3 蕴含打分<br/>高熵灰区升级异构语义核验"]
    E3["Expert 3: 临床安全与语用边界专家<br/>红线硬拦截 + 本地 Qwen2.5-7B 委婉诊断/越界判别"]
    E4["Expert 4: 跨模态与双视角三元一致专家<br/>(Evidence, Pro-View, Parent-View) 三元语义校验"]

    P3["支柱三: 风险感知校准与共形三档分诊 (Risk Calibration & Conformal Triage)<br/>严重度指数衰减四维分 + Split-Conformal Risk Control 标定阈值"]

    PASS["PASS: 自动放行交付"]
    REV["AUTO_REVISE: 支柱四 · 字段级定向局部修补 + 单调不退化守卫 (Agent 4 ↔ Agent 5)"]
    ESC["ESCALATE_HUMAN: 临床人工复核升级 (高危/高不确定/未收敛)"]

    IN --> P1 --> ROUTER
    ROUTER --> E1
    ROUTER --> E2
    ROUTER --> E3
    ROUTER --> E4
    E1 --> P3
    E2 --> P3
    E3 --> P3
    E4 --> P3
    P3 --> PASS
    P3 --> REV
    P3 --> ESC
    REV -->|"局部补丁重写 & 重验"| P1
```

---

### 支柱一：类型化原子论断图解构与双视角对齐（Typed Claim Graph Decomposition）

将报告文本从非结构化长句转化为可独立核验、可溯源的**类型化论断图** $\mathcal{G} = (\mathcal{C}, \mathcal{E}, \mathcal{A})$：

- **6 类标准原子论断（Atomic Claim Types）**：
  1. `NumericalClaim`：量化值、百分位、稳健 Z / 表现 Z、同次多局 $\Delta$ 与纵向记忆 $\Delta Z$；
  2. `DirectionClaim`：常模偏离方向、多局热身/疲劳趋势、跨次进步/退步方向；
  3. `CrossModalClaim`：脑电-行为一致、分歧角色（如“行为异常而脑电正常”）或单模态降级；
  4. `LiteratureClaim`：引用 `[Ref-PMID_xxxx]` / `[Ref-HOME_xx]` 的机制支撑与群体/任务外推边界；
  5. `SafetyScopeClaim`：非诊断声明、隐式/显式诊断断言、严重度定级与未采集维度评价边界；
  6. `DualViewPairClaim`：家长版通俗表述（无 `[E-xx]` 编号）与专业版对应核心论断及证据项的对齐二元组。
- **两级混合解构策略**：
  - **快路径（纯 Python 确定性，0 成本）**：单 `[E-xx]` / 单 `[M-xx]` 子句、结构化字段（`cross_modal_status`、`dimension_key`、`non_diagnostic_disclaimer_zh`）直接构图；
  - **神经解构与对齐路径（异构云端 OpenAI 兼容 API，开发阶段采用 `gemini-3.5-flash-lite`，上线/终评可无缝切换更强模型）**：仅当子句包含 $\ge 2$ 个证据编号、混合证据与文献引用、或属于家长版核心描述字段时触发，将其拆分为独立原子命题，并结合向量相似度 + 维度槽位自动完成家长版 → 专业版/证据项对齐。

---

### 支柱二：神经-符号异构专家路由与不确定性级联（Neuro-Symbolic MoE Router）

摒弃单一规则引擎或单一黑盒 LLM，按主张类型与置信度将原子论断路由至 **4 类异构专用专家**，采用**“本地小而专 NLI 判别模型 + 异构云端 LLM API（Google Gemini `gemini-3.5-flash-lite`）”**混合部署，天然与工作点一生成器（DeepSeek）完全异源以消除同源自我偏好偏置：

| 专家模块 | 底层技术栈 | 负责核验任务 | 设计亮点 |
| :--- | :--- | :--- | :--- |
| **Expert 1 · 符号算术与溯源专家** | 纯 Python 确定性引擎（多任务/多局/`[M-xx]` 全兼容） | 数值与单位换算、Z 符号极性、`[E-xx]/[M-xx]/[Ref-xx]` 编造检查、`stale (>180d)` 记忆硬门控、未测维度 ID 越界 | **算术 100% 交给代码**，`< 2 ms` 直接短路裁决，杜绝大模型算术幻觉 |
| **Expert 2 · 跨语言文献 NLI 专家** | **Level 1**：本地轻量多语言 NLI（`mDeBERTa-v3-base-mnli-xnli`）<br>**Level 2**：异构云端 `gemini-3.5-flash-lite`（灰区升级） | 中文报告论断 ↔ 1,135 篇英文 PubMed 原摘要的真实蕴含判定；识别婴儿/静息态/动物研究张冠李戴到儿童任务态 | 先算真实三分类概率 $(p_E, p_N, p_C)$ 与预测熵 $H(p)$；高置信直出，仅高熵灰区或任务/群体错配风险升级云端模型 |
| **Expert 3 · 临床安全与语用边界专家** | 高危符号红线 + 异构云端 `gemini-3.5-flash-lite` 语用判别器（最小局部裁剪输入 + 结构化回指） | 显式/委婉诊断、隐式严重度定级、伪排除、转诊建议包装下的越界断定、未采集维度暗评 | 专治纯正则在未见委婉表述上 6 漏 5 的顽疾；要求输出触发原文片段与违规类型枚举，杜绝空泛幻觉 |
| **Expert 4 · 跨模态与双视角三元一致专家** | 结构化真值约束 + 本地 NLI / 异构云端 `gemini-3.5-flash-lite` 三元校验 | 低 QC 语用过自信（无固定关键词的强断定）、跨模态分歧抹平或角色颠倒、家长版“报喜不报忧”反向矛盾 | 构造 `(Evidence 真值状态, 专业版解读, 家长版通俗句)` 三元组联合裁决，攻克旧版三项 0% 召回率死穴 |

> **异源解耦与数据最小化保障**：工作点一报告生成由 DeepSeek 承担，工作点二语义核验由完全异源的 Google Gemini（开发阶段选用轻量耐用的 `gemini-3.5-flash-lite`，通过标准 OpenAI 兼容端点无缝热插拔，后续可一键换装更高阶模型）与本地 `mDeBERTa-v3` 承担；且云端核验严格执行**脱敏最小片段传输**（不传姓名、原始脑电与完整草稿书目），并在 `Exp-W2-1` 中直接量化“异源 Gemini 核验 vs 同源 DeepSeek 自评”的自我偏好偏置差距。

---

### 支柱三：风险感知可信度校准与共形三档临床分诊（Risk Calibration & Conformal Triage）

针对旧版“含致命诊断违规仍得 `0.983` 分”的严重失真，建立双层数学评分与统计风险控制机制（完全向后兼容冻结的 `FourDimTrustScore` 接口）：

1. **严重度指数衰减与红线熔断的四维校准评分**：
   对四个维度 $d \in \{\text{Num}, \text{Cit}, \text{QC}, \text{Safe}\}$，令其原子论断支持率为 $r_d$，引入严重度计数（$N_d^{\text{crit}}, N_d^{\text{maj}}, N_d^{\text{unk\_crit}}$）与风险衰减项：
   $$S_d = r_d \cdot \exp\!\Big(-\alpha_{\text{crit}} N_d^{\text{crit}} - \alpha_{\text{maj}} N_d^{\text{maj}} - \alpha_{\text{unk}} N_d^{\text{unk\_crit}}\Big)$$
   同时总分采用**加权均值与安全/诚实短板耦合（Bottleneck-Coupled Aggregation）**：
   $$S_{\text{overall}} = \min\!\Big(\sum_{d} \omega_d S_d,\; S_{\text{Safe}} + \gamma\Big)$$
   由此保证哪怕全文其余 50 句全部正确，只要存在 1 条致命诊断违规或越界断言，对应维度分与总分即断崖式下降，彻底拉开正负样本区分度。

2. **元风险估计与 Split-Conformal Risk Control 三档临床分诊**：
   从 4 位专家的联合输出提取低维可解释特征向量 $\mathbf{x}(R)$（四维校准分、最高 NLI 矛盾概率、语义平均熵、各严重度缺陷数、未决比例等），在独立校准集 $\mathcal{D}_{\text{cal}}$ 上拟合正则化校准风险模型 $\hat{r}(R) \in [0, 1]$，并通过 **Split-Conformal Risk Control** 严格标定双阈值 $(\tau_{\text{pass}}, \tau_{\text{escalate}})$，在有限样本上满足高危缺陷误放率上界 $\Pr[\text{Triage}(R)=\text{PASS} \mid R \in \mathcal{U}_{\text{unsafe}}] \le \delta$（目标 $\delta = 0.05$）：
   - **`PASS`（自动放行）**：$\hat{r}(R) \le \tau_{\text{pass}}$ 且零 Critical/Major 缺陷；
   - **`AUTO_REVISE`（触发闭环定向修补）**：$\tau_{\text{pass}} < \hat{r}(R) \le \tau_{\text{escalate}}$ 且缺陷可定位于具体字段；
   - **`ESCALATE_HUMAN`（升级人工临床复核）**：$\hat{r}(R) > \tau_{\text{escalate}}$、存在未解决高危不确定项，或自修正达到上限轮次仍未通过。

---

### 支柱四：核验驱动的字段级定向局部自修正闭环（Targeted Field Patching & Monotonic Guard）

将工作点一与工作点二深度耦合，升级 `src/agents/pipeline.py` 的 Agent 4 ↔ Agent 5 修订闭环：
1. **字段级锁定与定向修补**：按精确 JSON 路径聚合缺陷，将核验通过的字段标记为只读锁定，仅要求 Agent 4 针对缺陷字段及对应的真值依据（`expected_from_evidence`）生成最小局部补丁，避免全篇重写引发的“拆东墙补西墙”；
2. **单调不退化守卫（Monotonic Non-Regression Guard）**：第 $t+1$ 轮重验后逐字段比较缺陷数与校准分，仅采纳严格改善且不引入新 Critical/Major 回归的字段补丁；若无法单调收敛，自动触发 `ESCALATE_HUMAN` 并在报告与 Web 端标注人工复核警示。

---

## 3. 代码模块规划（向后兼容既有冻结契约）

保持公共入口 `verify_draft_report(draft_report, evidence_bundle) -> VerificationResult` 及 `DraftReport` / `VerificationResult` Schema 100% 兼容，在 `src/verification/` 下按职责解耦为清晰模块：

```text
src/verification/
├── __init__.py                 # 导出 verify_draft_report / verify / VerificationConfig
├── core.py                     # 统一入口，支持 mode="B0"|"B1"|"B2_symbolic"|"neuro_symbolic"
├── claim_decomposer.py         # [新增] 支柱一：类型化原子论断图解构 & 双视角对齐
├── symbolic_expert.py          # [重构强化] Expert 1：多任务/多局/[M-xx] 精确算术与溯源
├── nli_literature_expert.py    # [新增] Expert 2：本地 mDeBERTa-v3 跨语言 NLI + 灰区异构升级
├── pragmatic_safety_expert.py  # [新增] Expert 3：符号红线 + 异构语用临床安全/范围专家
├── consistency_expert.py       # [新增] Expert 4：跨模态与家长-专业三元一致性专家
├── moe_router.py               # [新增] 支柱二：置信度门控级联路由 & 专家审计轨迹
├── semantic_backend.py         # [新增] 本机 Ollama (Qwen2.5-7B) + OpenAI 兼容异构语义客户端
├── calibration.py              # [新增] 支柱三：严重度衰减评分 + Split-Conformal 三档分诊
├── rules.py / safety.py / literature.py  # 保留为 Expert 1 底层组件与 B0/B1 消融对照基线
└── reference_sources.json      # 独立文献来源缓存（叠加 1,135 篇 PubMed 语料）

experiments/work2/
├── build_trustbench_v2.py      # 构建并冻结 ASD-TrustBench v2（多任务+多局+记忆+高难改写）
├── eval_baselines_and_moe.py   # Exp-W2-1 & Exp-W2-2：主对比 + 组件消融
├── eval_calibration_triage.py  # Exp-W2-3：风险校准 + Split-Conformal 三档分诊曲线
├── eval_closed_loop_refine.py  # Exp-W2-4：端到端定向自修正收敛与单调守卫实证
└── plot_work2_figures.py       # 生成 300 DPI 论文配图（fig8 ~ fig11）
```

---

## 4. 评测体系与 4 组硕士论文级实验设计

### 4.1 双基准评测体系（消除小样本与纯模板质疑）
1. **既有冻结 R3 难例集（同口径直接对照）**：沿用既有的 36 行（18 对）隔离测试集，证明本框架在完全相同的未见模板上将 Recall 由 `22.2%` 跃升至 `≥ 85%`，临床安全召回由 `16.7%` 提升至 `~100%`。
2. **新建 `ASD-TrustBench v2`（真实多任务全场景冻结基准）**：
   - 基于仓库现有 **31 份真实临床证据包**（覆盖 20 例留出 R3、单任务 R1/R2、多任务 `R2+R3`/`Rest+R3`/`R1+R2+R3`、低质噪声、多局池化、跨日/过期 `[M-xx]` 纵向记忆）；
   - 构造 **180–220 条严格配对样本**（按**病例与表达模板双隔离**切分为 `dev / cal / test` 三折，覆盖 9 类临床缺陷及隐晦委婉、复合多指标、文献任务张冠李戴、家长版反向安抚等高难自然改写）；
   - 另附 **20–30 份真实端到端自然生成报告** 的细粒度缺陷标注子集，彻底解决“仅测合成变体、缺乏自然报告验证”的短板。

### 4.2 四组核心实验矩阵

| 实验编号 | 对比对象 / 消融变量 | 核心评估指标 | 支撑的论文核心论点 |
| :--- | :--- | :--- | :--- |
| **Exp-W2-1 主方法对比** | `B0 正则` vs `B1 纯符号 B2` vs `Pure LLM-Judge (DeepSeek 同源)` vs `Pure LLM-Judge (Qwen 异源)` vs **`Ours (Neuro-Symbolic MoE)`** | 9 类缺陷 `P/R/F1`、Micro/Macro F1、临床安全 Recall、数值准确率、单份报告延迟与成本 | 证明纯规则语义盲、纯 LLM 算术错且存在同源偏置；**神经-符号异构专家全面最优** |
| **Exp-W2-2 模块消融** | 完整版 vs `-原子拆解` / `-符号专家` / `-本地NLI` / `-异构灰区语义` / `-三元一致专家` | 各类别 F1 退化量、延迟与本地 LLM 调用次数变化 | 证明每个专家与置信度门控路由均有显著正增益，绝非冗余堆叠 |
| **Exp-W2-3 校准与三档分诊** | 旧平权评分 vs 风险衰减评分 + Split-Conformal 三档分诊 | 正负样本分布 AUROC、ECE、Risk-Coverage 曲线、高危缺陷误放率 vs 人工升级率 | 证明评分彻底具备判别力，且共形分诊将高危临床漏放控制在目标风险界 $\delta$ 以内 |
| **Exp-W2-4 闭环自修正收敛** | 无修订（Round 0）vs 全篇盲重写 vs **定向局部修补 + 单调守卫**（Round 0→1→2） | 核验通过率跃升、缺陷自动修复率、新缺陷回归率、平均收敛轮次与耗时 | 证明工作点二与工作点一闭环耦合有效将缺陷草稿稳定修复至临床可信交付水平 |

---

## 5. 五阶段开发节奏与验收门控

| 阶段 | 核心任务与交付物 | 预计成本 / 算力 | 阶段验收门控（达标方可进入下一阶段） |
| :--- | :--- | :--- | :--- |
| **W2-Phase 1**<br>环境与基准建设 | ① 验证异构云端 API（`gemini-3.5-flash-lite`）连通并下载本地跨语言 NLI 模型 `mDeBERTa-v3-base-mnli-xnli` 至 `models/` 做测速；<br>② 构建并 SHA256 冻结 `ASD-TrustBench v2`（`dev/cal/test` 病例+模板双隔离 + 自然报告标注子集）；<br>③ 跑通 `B0 / B1 / Pure-Gemini / Pure-DeepSeek` 基线跑分表。 | 本机轻量 NLI + 少量 Gemini/DeepSeek 令牌 | 本地 NLI & Gemini API 均跑通；基准冻结完毕；4 个基线在旧 R3 集与 v2 集上全部产出基线数据。 |
| **W2-Phase 2**<br>神经-符号 MoE 核心引擎 | 实现 `claim_decomposer.py`、`symbolic_expert.py`、`nli_literature_expert.py`、`pragmatic_safety_expert.py`、`consistency_expert.py`、`moe_router.py` 与 `semantic_backend.py`，补齐单元测试。 | 本地 NLI + 轻量 `gemini-3.5-flash-lite`（仅灰区/语用批调） | 全部单元测试绿灯；旧冻结 R3 `test` 集 Micro Recall 从 `22.2%` 提升至 `≥ 85%`，临床安全 Recall `≈ 100%`。 |
| **W2-Phase 3**<br>风险校准与共形三档分诊 | 实现 `calibration.py`（严重度指数衰减四维分 + 元风险估计 + Split-Conformal 双阈值标定）；运行 `Exp-W2-3` 产出校准与分诊指标。 | **0 额外 API 费用**（复用专家特征离线拟合） | 正负样本总分 AUROC `≥ 0.90`（彻底扭转旧版 `0.990 vs 0.983`）；测试集高危安全缺陷自动放行率 `≤ 5%`（目标 `0%`）。 |
| **W2-Phase 4**<br>定向自修正闭环与系统集成 | 升级 `pipeline.py`（字段级锁定定向修补 + 单调不退化守卫 + `ESCALATE_HUMAN` 熔断）；更新 API / HTML 导出 / Streamlit Tab 3–4 展示 4 专家轨迹与三档徽章；全仓回归测试。 | 极少量调试调用 | 原 44 项测试 + 工作二新增测试 **100% 全绿**；Web 端可直观展示每条原子论断的专家归属、三档分诊与多轮修补对比。 |
| **W2-Phase 5**<br>完整实验、配图与论文级报告 | 跑齐 `Exp-W2-1 ~ Exp-W2-4` 全量实测；生成 4 张 300 DPI 高清论文图（`fig8`–`fig11`）；输出完整技术与实证报告 `docs/work2_neuro_symbolic_verification_report.md`。 | 适量 Gemini + DeepSeek 令牌（支持终评阶段一键换装更强模型） | 4 组实验数据 100% 可复现、无夸大口径、图表与报告可直接支撑硕士论文第四章撰写。 |

---

## 6. 风险预案与工程约束

1. **离线可测试性与优雅降级**：自动化 CI / `pytest` 必须支持纯离线快速模式（Mock 语义后端 + 本地符号引擎），确保原有 44 项测试不受 Ollama 服务开关影响；当本机 Ollama 未启动时，路由器自动将灰区项标记为 `unknown` 并在高危场景安全升级至 `ESCALATE_HUMAN`（Fail-Safe，绝不静默放行）。
2. **显存与吞吐管理（RTX 4060 8GB）**：`mDeBERTa-v3-base-mnli-xnli` 占用约 `~1.1 GB`（可按需跑 CPU 或 GPU 推理），`qwen2.5:7b` Q4_K_M 占用约 `~4.7 GB`，两者可共存于 8GB 显存内（或将 NLI 放 CPU + Qwen 独占 GPU，单句 NLI 仅需 `~40 ms`），彻底规避 OOM。
3. **严格数据隔离防泄露**：`ASD-TrustBench v2` 坚持先冻结 `test` 集、仅在 `dev` 上调优、仅在 `cal` 上拟合共形阈值、最终一次性在锁定 `test` 集汇报真实成绩，确保论文数据经得起盲审与代码复现检验。
