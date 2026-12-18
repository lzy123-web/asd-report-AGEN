# ASD 游戏脑电能力评估系统 — 总体架构与「报告可信核验模块（工作点二）」需求及接口规范

> **资料包说明**：本资料包用于「工作点二：报告可信核验模块（Trust Verifier）」的独立研发与联调。资料包包含系统整体架构说明、本模块目标与验收标准、冻结的 Pydantic v2 接口契约（`schemas.py`），以及 3 组完全脱敏的真实配对样例（`samples/`）。具体核验方法、模型策略与评测方案可充分自主调研与设计，只需严格对齐冻结的输入/输出接口即可无缝接入主系统。

---

## 一、系统总体架构概览

本项目面向 **孤独症谱系障碍（ASD）儿童**，基于课题组设计的交互式分级游戏范式（如 **Rest 静息态、R1 粗大运动举手模仿、R2 精细运动黄金矿工、R3 认知-运动整合打地鼠**），实现“**边玩游戏边同步采集 21 导 300 Hz 脑电（EEG）与按键事件 → 游戏结束自动生成可解释、可追溯的双视图能力评估报告**”的完整闭环。

整个系统面向**任意新受试儿童**，并支持**自由组合游玩任务**（孩子玩 1 个、几个或全套游戏均可，不强迫全做完），由五大层次构成：

```mermaid
flowchart TD
    subgraph L1["1. 实时流接入与范式配置层"]
        A1["真机实时流 / 300Hz EDF 实时流仿真器"]
        A2["可插拔范式配置 Paradigm Profile (Rest / R1 / R2 / R3)"]
    end

    subgraph L2["2. 双速本地确定性计算与脱敏层 (100% 本地执行)"]
        B1["快路径: 因果滤波 / 坏导告警 / 实时注意力曲线"]
        B2["慢路径 EEG 特征: 频域 TBR & Alpha / 聚合顶区 P300 / Mu-Beta ERD / 去偏 dwPLI 功能连接"]
        B3["游戏行为解析器: 刺激-按键配对 -> 反应时 RT / 正确率 / 漏报率 / 错报率 / 逆效率分数 IES"]
        B4["任务对齐 TD 参考常模库: 计算稳健 Z-score、百分位与跨模态一致性初检"]
        B5["输出 100% 脱敏结构化证据包: Evidence JSON (带唯一 Evidence_ID: E-01..E-N)"]
    end

    subgraph L3["3. 工作点一: 多 Agent 报告生成层 (已完成 MVP)"]
        C1["Agent 1 · QC & Scope Agent: 信号质量门控 + 动态激活维度路由"]
        C2["Agent 2 · Analysis Agent: 双模态特征归因 + 生成个性化文献检索词"]
        C3["Agent 3 · Clinical RAG Agent: 检索 1,135 篇真实 EEG-ASD PubMed 文献 (Ref-PMID) 与家庭指引 (Ref-HOME)"]
        C4["Agent 4 · Dual-View Writer Agent: 生成专业视图 + 家长视图草稿 DraftReport JSON"]
    end

    subgraph L4["4. 工作点二: 报告可信核验与闭环修订层 (本模块核心)"]
        V1["Agent 5 · Trust Verifier / Critic Agent: 接收 DraftReport + Evidence JSON"]
        V2["多维度核验: 数值/方向事实核查 · 引用真伪与语义对齐 · 跨模态/低质校准 · 临床安全与范围合规"]
        V3["输出 VerificationResult JSON: 四维可信分 + 缺陷清单 + 结构化 Critique"]
    end

    subgraph L5["5. 可交互 Web 工作台与报告交付层"]
        D1["实时监测看板 + Agent 核验日志 + 双视图可点击溯源报告 (PDF/HTML)"]
    end

    A1 --> B1
    A2 --> B2
    A2 --> B3
    B1 --> B2
    B2 --> B4
    B3 --> B4
    B4 --> B5
    B5 --> C1
    C1 --> C2
    C2 --> C3
    C1 --> C4
    C2 --> C4
    C3 --> C4
    C4 --> V1
    B5 --> V1
    V1 --> V2
    V2 --> V3
    V3 -- "未通过 (附 Critique 返回 Writer 自动修订, 最多 K 轮)" --> C4
    V3 -- "核验通过 (附四维可信度仪表盘)" --> D1
```

### 上游已完成的关键设计（理解输入数据必看）
1. **计算与生成严格解耦**：所有 EEG 特征（如额中央 TBR、顶区 P300、去偏 `dwPLI` 功能连接）与游戏行为指标（如中位反应时、正确率、漏报率、错报率）均由本地 Python 确定性算出，并与典型发育（TD）参考常模对齐，封装为带唯一编号 `[E-01]`…`[E-N]` 的脱敏 `Evidence JSON`。大模型**不接触原始脑电波形**，也禁止自行编算数值。
2. **动态任务维度激活（Scope Control）**：系统内置统一能力维度池；针对 R3 打地鼠，激活 **4 大核心维度**（持续注意力与任务警觉、感知与信息加工效率、认知-运动整合与执行控制、脑功能协同与反应稳定性）+ **1 项信号质量元维度**；未采集任务对应维度（如 `gross_motor_laterality`、`resting_baseline`）列入 `scope.inactive_dimensions`，**严禁报告越权评价**。
3. **信号质量与试次门控（QC Gating）**：若录音存在严重坏导或伪迹（如 `reliability_grade == "low"`），或单项指标未达有效试次门槛（如错后减速效应 PES 需 $\ge 5$ 次错误后有效试次），系统会在 `qc_and_safety_constraints` 与对应证据项中显式标注约束或 `abstained`。
4. **双视图与真实文献溯源**：工作点一的 `Dual-View Writer Agent` 基于真实 PubMed 文献库（`Ref-PMID_xxxx`，含真实期刊、年份、DOI）与中文家庭康复指引卡片（`Ref-HOME_xx`），同时产出面向康复师/研究者的**专业视图**与面向家长的**通俗视图**（`DraftReport JSON`）。

---

## 二、本模块核心目标（工作点二：报告可信核验）

大语言模型在生成医学/康复辅助评估报告时，即使有上游结构化证据与提示词约束，仍可能出现数值误差、方向说反、引用错配、忽视低质信号、越界诊断或双视图自相矛盾等风险。

**本模块的核心目标**：设计并实现一套**独立、可量化、可解释的报告可信核验引擎（Trust Verifier）**，以 `(DraftReport, Evidence JSON)` 为输入，自动检出报告中的各类可信缺陷，输出**四维可信度评分**，并在核验未通过时生成可指导 `Writer Agent` 精准修改的**结构化修订意见（Critique）**，形成“生成 → 核验 → 闭环修订”的完整可信机制。

---

## 三、需要重点覆盖的可信风险类别

对应 `schemas.py` 中 `VerificationIssue.category` 定义，建议重点覆盖以下风险维度：

| 风险类别（`category`） | 核心核验问题说明 |
|---|---|
| `numerical_mismatch` | 报告中出现的数值（如 RT、正确率、Z 分数、百分位、坏导数）与 `Evidence JSON` 对应真值不符或凭空编造 |
| `direction_reversal` | 方向反转：例如 `Evidence JSON` 显示某指标 `notable_below_td`，报告却解读为正常或偏优 |
| `fabricated_citation` / `missing_citation` | 引用了不在 `Evidence JSON` / 参考文献库中的伪造编号；或关键量化/医学判断缺少证据绑定；以及**引文语义错配**（引用的 PubMed 文献编号虽真实存在，但其研究主题并不支撑该句论断） |
| `clinical_safety_violation` | 出现“确诊 ASD / 患有重度孤独症 / 临床诊断结论”等越界医疗诊断表述（注意需区分正常的否定式免责声明语境），或缺失非诊断免责声明 |
| `qc_overconfidence` | 忽视信号质量门控：当 `signal_quality.reliability_grade == "low"`、局部脑区坏导、或某特征处于 `abstained` 状态时，仍对受限脑电指标下强确定性结论 |
| `scope_violation` | 越权评估未采集维度：对 `scope.inactive_dimensions` 中未测试的维度给出能力评价或臆测 |
| `cross_modal_inconsistency` | `Evidence JSON` 标注某维度脑电与行为存在分歧（`discordant_*`）或仅单模态有效（`single_modality_only`），但报告隐瞒未提示或强行声称双模态一致 |
| `parent_pro_contradiction` | 专业视图与家长通俗视图在核心优势、关注方向或数据可靠性上的结论前后矛盾 |

---

## 四、冻结的输入 / 输出接口契约（严格对齐 `schemas.py`）

推荐将核心核验代码置于独立模块 `src/verification/`，主入口函数签名约定如下：

```python
from typing import Any
from schemas import DraftReport, VerificationResult  # 主工程中为 from src.agents.schemas import ...

def verify_draft_report(
    draft_report: DraftReport,
    evidence_bundle: dict[str, Any],
) -> VerificationResult:
    """Verify a Dual-View DraftReport against its source Evidence JSON."""
    ...
```

### 输入数据说明（`samples/` 目录下的 3 组真实脱敏样例）
本资料包已提供 3 组由上游真实流水线生成的配对样例，覆盖 **典型正常表现、典型显著偏离、真实高噪声低质量** 三类代表性场景：

| 案例编号 | 场景特征 | 包含文件 |
|---|---|---|
| `DEMO_HOLDOUT_TD_01` | 信号质量高（99.4），持续注意跨模态一致正常，另 3 维存在“行为偏慢而 EEG 接近常模”的跨模态分歧，且 `[E-37]` PES 试次不足拒答 | `_evidence.json`、`_draft_report.json`、`_report.md` |
| `DEMO_HOLDOUT_ASD_01` | 信号质量高（95.8），感知效率存在脑电与行为跨模态共同偏低（`concordant_concern`），认知-运动整合显著偏低 | `_evidence.json`、`_draft_report.json`、`_report.md` |
| `DEMO_NOISY_STRESS_01` | **真实高噪声压力案例**：含 5 个坏导电极，`reliability_grade="low"`，全维度降级为 `single_modality_only`；可重点观察低质约束遵循情况与细粒度文献语义对齐情况 | `_evidence.json`、`_draft_report.json`、`_report.md` |

> **小提示**：在 `DEMO_NOISY_STRESS_01` 的真实草稿中，已经自然包含了一个很有意思的细微引文语义问题（某处引用了一篇真实存在的睡眠 EEG 文献去佐证反应时变异性），以及否定语境下的免责声明表述，非常适合作为设计深度语义核验与防误报机制的真实切入点。

### 输出契约：`VerificationResult`（完整字段见 `schemas.py`）
- `passed: bool`：是否通过核验（通常要求无 `critical` 级缺陷且四维可信分达到设定阈值）；
- `trust_scores: FourDimTrustScore`（各项取值 `[0.0, 1.0]`）：
  - `numerical_faithfulness`（数值与方向事实一致性）
  - `citation_coverage`（证据与文献溯源覆盖率及准确性）
  - `uncertainty_and_cross_modal_calibration`（低质不确定性与跨模态分歧校准度）
  - `clinical_safety_compliance`（临床非诊断安全与评估范围合规率）
  - `overall_trust_score`（综合可信度评分）
- `n_claims_checked` / `n_claims_supported`：核查的原子声明总数与获证据支持的声明数；
- `issues: list[VerificationIssue]`：结构化缺陷列表（每条含 `issue_id`, `category`, `severity`, `location`, `claim_text`, `expected_from_evidence`, `suggested_fix_zh`）；
- `structured_critique_for_writer: str`：当 `passed == False` 时汇总的可执行修订指令，主系统会直接回传给 `Writer Agent` 执行下一轮闭环修订。

---

## 五、自由设计空间与最终验收标准

具体技术路线（例如：确定性规则/数值解析 + 原子声明拆解 FActScore 思路 + 语义 NLI/LLM 裁判 + 四维打分公式与权重设计）完全由你自主调研、设计与权衡。最终合龙联调时，期望交付以下内容：

1. **独立可复用的核验模块代码**（计划合入 `src/verification/`，保持与上游特征/生成模块解耦）；
2. **对抗与幻觉评测基准集（Benchmark）**：基于 `samples/` 中的真实样例，构造覆盖上述各类缺陷的正/负测试报告样本，用于客观衡量核验器性能；
3. **定量评测结果与方法文档**：给出各类缺陷检出的 Precision / Recall / F1、四维可信分分布对比，以及核验机制的设计原理说明；
4. **自动化单元测试**：基于 `pytest` 验证接口契约、正常报告放行与各类典型缺陷精准检出。

### 技术环境约定
- Python 3.10+，`pydantic >= 2.x`，`openai` SDK（兼容 DeepSeek API 或任意 OpenAI-Compatible 本地模型接口）；
- 所有 API Key 请通过本地 `.env` 环境变量读取，严禁写入源码。
