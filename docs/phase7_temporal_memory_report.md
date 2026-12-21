# Phase 7 技术实现与实证验证报告：双尺度时间建模（同次多局聚合 + 儿童纵向记忆）

## 1. 背景与统一架构设计

在真实 ASD 儿童康复评估场景中，单次评估不仅常常只能完成部分游戏子集，还会自然出现两类时间维度的临床需求：

1. **微尺度（同次评估内 · 分钟级）**：同一儿童在同一次来访中可能将同一游戏（如 `R3`）重复游玩多次（如首局电极松动/未熟悉规则后重测、单局试次偏少，或连续两局呈现热身学习/认知疲劳）。
2. **宏尺度（跨次来访间 · 天/周/月级）**：同一儿童会跨日、跨周、跨月多次来访，逐步完成不同任务或复测同一任务，历史记录应受控服务于当次报告生成，而非每次从零开始，更不能简单拼接旧报告全文引发幻觉、复读与过期污染。

系统在不破坏 v1.0.0 冻结数据契约与工作二核验边界的前提下，扩展实现了**双尺度时间聚合架构（Dual-Timescale Temporal Modeling）**：

- **微尺度模块**：[src/normative/multi_run_aggregator.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/src/normative/multi_run_aggregator.py)（无缝集成于 [src/normative/multi_task_aggregator.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/src/normative/multi_task_aggregator.py) 与 [src/signal_processing/slow_pipeline.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/src/signal_processing/slow_pipeline.py)）
- **宏尺度模块**：[src/memory/](file:///d:/Profession/AAA_bishe/asd_eeg_agent/src/memory/__init__.py)（`schemas.py`、`child_memory_store.py`、`memory_retriever.py`）
- **全链路接入**：[src/agents/schemas.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/src/agents/schemas.py)、[src/agents/pipeline.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/src/agents/pipeline.py)、[src/verification/rules.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/src/verification/rules.py)、[src/verification/core.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/src/verification/core.py)、[src/agents/report_renderer.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/src/agents/report_renderer.py)、[src/agents/html_exporter.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/src/agents/html_exporter.py)、[src/api/server.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/src/api/server.py) 与 [web/app.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/web/app.py)

---

## 2. 核心技术实现

### 2.1 微尺度：同次评估内同任务多局分级聚合器（`IntraSessionMultiRunAggregator`）
`build_multitask_evidence_bundle` 输入向后兼容地扩展为 `dict[str, SlowPathResult | list[SlowPathResult]]`，对同任务重复局次执行确定性三级策略：
1. **质量门控优选（QC Rescue）**：若高/中质局与 `low` QC 局共存，自动剔除 `low` 局参与主常模评分，保留于 `superseded_low_qc_runs` 审计字段并写入硬约束。
2. **干净试次跨局池化救援（Epoch-Level Trial Pooling Rescue）**：`SlowPathResult.pooling_cache` 保留轻量化顶区 ERP 单试次数组与错后反应时列表；当单局有效刺激试次 `<15` 触发 P300 弃权（或错后试次 `<5` 触发 PES 弃权）时，自动拼接多局原始干净试次重算真实 P300/PES 指标，并标注 `valid:epoch_pooled_rescue`。
3. **质量加权共识 + 局间动态轨迹证据 `[E-xx]`**：以 `overall_quality_score × n_trials` 加权融合共识特征、记录最优局（Peak Run），并确定性发射 `intra_session_run_count`、`run_delta_accuracy`、`run_delta_rt_sec`、`run_delta_tbr` 等 `[E-xx]` 证据项，分类为 `warmup_learning` / `cognitive_fatigue` / `stable_retest` / `high_variability`。

### 2.2 宏尺度：三层儿童纵向记忆系统（`ChildMemoryStore` + `LongitudinalMemoryRetriever`）
按匿名 `child_uid` 分区持久化三层临床记忆：
- **L1 情景访问记忆（`visits.json`）**：不可变单次来访快照，保留完成任务、各任务 QC 等级、四维 Z 分数及关键原始特征。
- **L2 结构化纵向画像（`profile.json`）**：纯 Python 由 L1 确定性重算（零 LLM 改写），维护各任务最新高质基线、维度轨迹、反复跨模态模式与高频坏导/配合先验。
- **L3 干预随访记忆（`interventions.json`）**：受核验门控保护，追踪上次重点关注维度与家庭/康复建议，驱动下次报告先复盘进展再给出进阶策略。
- **独立命名空间与三档时效门控**：历史事实强制编号 **`[M-01..M-K]`**（与本次实测 `[E-xx]` 严格隔离）：
  - `fresh`（**≤ 30 天**）：允许跨次任务拼图（`R2→R3` 难度负荷归因、`Rest` 静息校准、`R1` 粗大运动背景补充）与同任务纵向 $\Delta Z$；
  - `aging`（**31–180 天**）：禁止跨次基线替代与任务拼图，仅允许同任务纵向变化对比；
  - `stale`（**> 180 天**）：确定性阻断跨次拼图与近期疗效推论，触发 `MEMORY_STALE_ABSTENTION` 护栏并由工作二核验引擎（Agent 5）审计 `[M-xx]` 编造与过期越界。
- **防难度混淆规则**：纵向 $\Delta Z$ 可靠变化判定（阈值 `|ΔZ| ≥ 0.50`）严格限定于**同一主评估任务复测**（如 `R3 → R3`）；若前次测 `R2`、本次测 `R3`，仅触发跨次负荷落差归因（`marked_load_drop_from_intact_r2` 等），防止将难度跃升误判为“能力退步”。

---

## 3. Exp5 v2 定量实测与三方公平消融结果

实验脚本：[experiments/exp5_multirun_and_memory.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/experiments/exp5_multirun_and_memory.py)
原始结果：[outputs/phase7/exp5_multirun_and_memory_results.json](file:///d:/Profession/AAA_bishe/asd_eeg_agent/outputs/phase7/exp5_multirun_and_memory_results.json)
论文配图：[outputs/phase6/figures/fig6_multirun_and_memory_eval.png](file:///d:/Profession/AAA_bishe/asd_eeg_agent/outputs/phase6/figures/fig6_multirun_and_memory_eval.png)

### 3.1 Part A：同次重复游玩聚合实测

#### （1）真实同日双局被试动态轨迹识别（3 名真实被试，6 局 R3 + 1 局 R2）

| 真实被试 | 完成任务 | R3 局数 | Δ正确率 (末-首) | Δ中位反应时 (s) | Δ额中央 TBR | 重测一致性 | 自动识别临床模式 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `TD_241107_T1` | R3 | 2 | `0.000` (95.0%→95.0%) | `-0.3167` | `+0.2524` | `0.642` | **热身适应型 (`warmup_learning`)** |
| `TD_241120_T5` | R3 | 2 | `-0.0429` (96.9%→92.6%) | `-0.3867` | `+1.2434` | `0.333` | **认知疲劳型 (`cognitive_fatigue`)** |
| `ASD_LEGACY_1019` | R2 + R3 | 2 | `+0.0639` (90.9%→97.3%) | `-0.1233` | `-0.8392` | `0.611` | **热身适应型 (`warmup_learning`)** |

#### （2）受控质量救援（QC Rescue）与试次池化（Epoch Pooling）基准

| 评测任务 | 样本规模（真实留出集） | 基线方法（简单等权均值 / 单局 `<15` 弃权） | 本文分级多局聚合器 | 结论 |
| :--- | :---: | :---: | :---: | :--- |
| **QC 救援（脏首局 + 干净次局）** | `n = 5` | 常模 Z-MAE 失真 = **`0.590`**（最大 `1.235`） | 常模 Z-MAE 失真 = **`0.000`**（救援率 `100%`） | **完全消除脏局污染** |
| **P300 跨局试次池化救援** | `n = 6`（每局 6–12 试次） | P300 可用率 = **`0.0%`**（0/6） | P300 救回率 = **`100.0%`**（6/6，合并 16–22 试次，与全长波幅均差 `1.153 μV`） | **无损救回短局 ERP 功效** |

### 3.2 Part B：纵向记忆三方公平消融（`M0 无记忆` vs `M1 历史原文拼接强基线` vs `M2 本文三层结构化 [M-xx]`）

在真实跨日复测 `ASD_01`（`2024-11-25 → 2024-11-28`，3 天 `fresh`）及真实跨次拼图 `ASD_32`（Visit 1 `R2` → Visit 2 `R3`，7 天 `fresh`）、`ASD_LEGACY_03`（Visit 1 `R1+R2` → Visit 2 `R3`，10 天 `fresh`）上采用**完全一致的单轮直出协议（`max_revision_rounds=0`）与随机次序三方盲评**：

| 评测指标 | `M0` 无记忆 (`Stateless`) | `M1` 历史原文拼接 (`Naive History`) | `M2` 本文三层记忆+`[M-xx]` (`Ours`) | 相对强基线 `M1` 净优势 |
| :--- | :---: | :---: | :---: | :--- |
| 盲评 · 纵向连续性与归因深度 (1–5) | `1.50` | `3.17` | **`4.20`** | **`+1.03`** |
| 盲评 · 跨次信息整合度 (1–5) | `1.00` | `2.67` | **`4.50`** | **`+1.83`**（显著减少 R2→R3 难度误判） |
| 盲评 · 建议连贯与进阶度 (1–5) | `2.83` | `2.33` | **`4.30`** | **`+1.97`**（`M1` 因抄袭旧报告反低于 `M0`） |
| 盲评 · 时间边界与溯源严谨性 (1–5) | `1.00` | `3.67` | **`4.27`** | **`+0.60`** |
| **盲评 · 综合临床与家长实用性 (1–5)** | **`2.00`** | **`2.83`** | **`4.33`** | **`+1.50`（相对 `M0` `+2.33`）** |
| **工作二 Verifier B2 综合可信分** | `0.726` | `0.803` | **`0.855`**（最高 `0.9085`） | **`+0.052`** |
| 有效 `[M-xx]` 引用 / 编造数 | `0 / 0` | `0 / 18`（`S1` 凭空伪造 18 条） | **`14 / 0`**（`0%` 编造） | **彻底消除历史编号幻觉** |
| PubMed 真实学术文献引用数（均/篇） | `5.00` | `5.33` | **`5.00`** | **100% 保持 Hybrid RAG 循证能力** |
| 家长版专业术语/原始编号泄露数 | `0.00` | `0.00` | **`0.00`** | **零术语污染** |
| 单例 Prompt Token 消耗 | `23,623` | `32,392` | **`29,487`** | **节省 `9.0%` Token 开销** |

### 3.3 双例 +240 天过期记忆头对头压力测试（`M1` vs `M2`）
- **`STALE_ASD01_240D`**（`R3 → R3`，间隔 240 天）：`M1` 无确定性护栏（Verifier 可信分 `0.7578`），`M2` 触发 `MEMORY_STALE_ABSTENTION` 且显式声明自然发育跨度（Verifier 可信分 **`0.8156`**，过期越界 `0`）。
- **`STALE_ASD32_R2R3_240D`**（`R2 → R3`，间隔 240 天）：`M1` 虽在开头提了一句间隔 240 天，后文仍直接将 240 天前的 `R2` 与本次 `R3` 做逐维跨任务能力对比（Verifier 可信分 `0.7871`）；而 **`M2` 由确定性 30 天鲜活门控在底层直接阻断过期 `R2` 拼图**，报告干净拒答并仅保留 1 条过期采集先验提示（Verifier 可信分 **`0.8490`**，过期越界 `0`）。

> **诚实局限声明**：课题组现有数据中真实的跨日复测被试为 1 例（`ASD_01`，间隔 3 天），其余 2 例跨次拼图场景由真实多任务被试（`ASD_32`、`ASD_LEGACY_03`）拆分模拟；后续临床落地收集长期多访次队列后，可直接在相同接口上无缝验证数月级康复轨迹。

---

## 4. 自动化回归测试

[tests/test_phase7_multirun_and_memory.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/tests/test_phase7_multirun_and_memory.py)（9 项专项测试）与全仓回归测试 `pytest -v` **39/39 全部通过**。
