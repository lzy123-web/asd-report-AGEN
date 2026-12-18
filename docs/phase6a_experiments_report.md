# 阶段一刷新与 Phase 6-A 硕士论文定量与消融实验总结报告（工作点一）

> 本报告汇总**阶段一（新版混合 RAG 报告刷新与工作二增量同步）**及**阶段二 / Phase 6-A（工作点一四大核心定量实验）**的全部实证结果、论文表格与 300 DPI 高清实验图。所有留出集实验严格遵守“受试者级零数据泄漏”原则。

---

## 一、阶段一：Hybrid-RAG 报告刷新与 `work2/` 增量同步

1. **4 份真实 DeepSeek 报告与离线交互式 HTML 全部刷新完成**（统一采用升级后的 `BM25 + BGE + RRF + Cross-Encoder` 混合 RAG，彻底清除旧版睡眠脑电/川崎病误召回文献）：
   - [DEMO_HOLDOUT_TD_01_interactive.html](../outputs/phase5/DEMO_HOLDOUT_TD_01_interactive.html)（留出 TD：`37` 条 `[E-xx]`、`6` 条真实 `[Ref-xx]`）
   - [DEMO_HOLDOUT_ASD_01_interactive.html](../outputs/phase5/DEMO_HOLDOUT_ASD_01_interactive.html)（留出 ASD：`37` 条 `[E-xx]`、`8` 条真实 `[Ref-xx]`）
   - [DEMO_NOISY_STRESS_01_interactive.html](../outputs/phase5/DEMO_NOISY_STRESS_01_interactive.html)（高噪声坏导压力测试：`37` 条 `[E-xx]`、`8` 条真实 `[Ref-xx]`，严格降级谨慎措辞）
   - [MULTI_REAL_ASD32_R2_R3_interactive.html](../outputs/phase5/MULTI_REAL_ASD32_R2_R3_interactive.html)（**真实多任务儿童 R2+R3**：`74` 条 `[E-xx]`、`10` 条真实 `[Ref-xx]`，含跨难度负荷下降专项分析）
2. **工作点二资料包增量同步**：已通过 [sync_work2_incremental.py](../src/agents/sync_work2_incremental.py) 将 4 组刷新后配对样例、向后兼容的 `schemas.py` 及 [RAG_PROVENANCE_AND_MULTITASK_UPDATE.md](../work2/trust_verification_handoff/RAG_PROVENANCE_AND_MULTITASK_UPDATE.md)（含 `get_reference_by_id()` / `get_references_by_ids()` 原文反查用法）同步至 `work2/trust_verification_handoff/`。

---

## 二、Phase 6-A 实验一：独立留出集效度验证（零泄漏）

- **实验脚本**：[exp1_holdout_validity.py](../experiments/exp1_holdout_validity.py)
- **测试规模**：严格未参与常模拟合的 **20 份 R3 独立留出测试录音**（TD $n=11$，ASD $n=9$）与 **19 名 R2 独立留出受试者**（TD $n=11$，ASD $n=8$）。
- **核心表格与 300 DPI 图**：
  - [exp1_r3_holdout_dimension_stats.csv](../outputs/phase6/tables/exp1_r3_holdout_dimension_stats.csv)
  - [exp1_r3_holdout_feature_stats.csv](../outputs/phase6/tables/exp1_r3_holdout_feature_stats.csv)
  - [exp1_r2_holdout_feature_stats.csv](../outputs/phase6/tables/exp1_r2_holdout_feature_stats.csv)
  - [fig1_holdout_dimension_validity.png](../outputs/phase6/figures/fig1_holdout_dimension_validity.png)
  - [fig2_eeg_behavior_corr_heatmap.png](../outputs/phase6/figures/fig2_eeg_behavior_corr_heatmap.png)

### R3 独立留出测试集四维能力区分效度表（TD $n=11$ vs ASD $n=9$）

| 评估维度 | TD 中位 Z (IQR) | ASD 中位 Z (IQR) | Mann-Whitney $p$ | Cliff's $\delta$ | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| **认知-运动整合与执行控制** | $-0.483\ (0.425)$ | $-1.178\ (0.213)$ | **$0.00083$** | $-0.8990$ | **$0.950$** |
| **感知与信息加工效率** | $-0.111\ (0.794)$ | $-0.862\ (0.936)$ | **$0.01217$** | $-0.6768$ | **$0.838$** |
| 脑功能协同与反应稳定性 | $-0.523\ (0.280)$ | $-1.060\ (0.537)$ | $0.06814$ | $-0.4949$ | $0.748$ |
| 持续注意力与任务警觉 | $-0.172\ (0.579)$ | $-0.294\ (1.478)$ | $0.81971$ | $+0.0707$ | $0.535$ |
| **四维综合表现均值** | $-0.325\ (0.285)$ | $-1.069\ (0.833)$ | **$0.01851$** | $-0.6364$ | **$0.818$** |

> **跨模态一致性统计（20 例 × 4 维 = 80 个评估单元）**：双模态一致正常 `41` 个、双模态一致偏弱 `7` 个（一致率 `60.0%`）；行为偏弱但 EEG 接近常模 `28` 个、EEG 偏弱但行为正常 `4` 个（共 `40.0%` 存在跨模态分歧，凸显引入跨模态一致性核验机制的临床必要性）。

---

## 三、Phase 6-A 实验二：“边玩边收” 300 Hz 实时流与慢路径性能压测

- **实验脚本**：[exp2_realtime_latency.py](../experiments/exp2_realtime_latency.py)
- **测试规模**：全部 20 份留出测试集 EDF，累计 **94.97 分钟** 21 导 300 Hz 连续脑电信号，共 **22,792 个 0.25 s 实时数据包**。
- **核心表格与 300 DPI 图**：
  - [exp2_streaming_per_subject.csv](../outputs/phase6/tables/exp2_streaming_per_subject.csv)
  - [fig3_realtime_latency_benchmark.png](../outputs/phase6/figures/fig3_realtime_latency_benchmark.png)

| 性能指标 | 实测结果 | 实时预算 / 目标 |
| --- | ---: | --- |
| 快路径单包处理延迟（中位数 / 均值） | **1.542 ms** / 1.518 ms | $< 250$ ms |
| 快路径单包处理延迟（P95 / P99 / Max） | **2.181 ms** / 2.535 ms / 12.888 ms | P95 仅占预算 **0.872%** |
| 单包 $< 5$ ms 占比 / 实时预算达标率 | **99.996%** / **100.0%** | 100% 无丢包 |
| 实时回放倍速中位数 | **163.2×** 实时速率 | $> 1\times$ |
| 游戏后全量慢路径特征+常模计算中位耗时（P95） | **0.718 s**（P95: 1.005 s） | 亚秒级响应 |

---

## 四、Phase 6-A 实验三：临床混合 RAG 四阶段消融实验（28 临床案例）

- **实验脚本**：[exp3_rag_ablation.py](../experiments/exp3_rag_ablation.py)（在 RTX 4060 GPU 上批量运行 28 个临床案例：3 组 Agent 2 真实 Query + 20 组 R3 留出集个性化 Query + 5 组 Phase 4 多任务/R1/R2/Rest Query）。
- **核心表格与 300 DPI 图**：
  - [exp3_rag_ablation_summary.csv](../outputs/phase6/tables/exp3_rag_ablation_summary.csv)
  - [fig4_rag_ablation_comparison.png](../outputs/phase6/figures/fig4_rag_ablation_comparison.png)

| 检索架构模式 | 无关噪声误召回率 ↓ | 睡眠 / 非ASD 噪声总数 ↓ | 标题 ASD 聚焦率 ↑ | 语义相关性 (CE) ↑ | 激活维度覆盖率 ↑ | GPU 耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `TF-IDF`（旧版单阶段基线） | 31.54% | 27 / 26 | 66.1% | 0.6039 | 100.0% | 3.4 ms |
| `TF-IDF + 临床噪声过滤` | **0.00%** | **0 / 0** | 98.8% | 0.6626 | 100.0% | 73.9 ms |
| `BM25 + BGE 稠密 + RRF`（无精排） | **0.00%** | **0 / 0** | **100.0%** | 0.7879 | 100.0% | 98.5 ms |
| **`BM25 + BGE + RRF + Cross-Encoder`（Ours）** | **0.00%** | **0 / 0** | **100.0%** | **0.8097 (+34.1%)** | **100.0%** | **169.0 ms** |

---

## 五、Phase 6-A 实验四：对抗扰动压力测试 & Single-LLM 基线对比

- **实验脚本**：[exp4_generation_and_stress.py](../experiments/exp4_generation_and_stress.py)
- **核心表格与 300 DPI 图**：
  - [exp4_noise_injection_stress.csv](../outputs/phase6/tables/exp4_noise_injection_stress.csv)
  - [exp4_trial_depletion_stress.csv](../outputs/phase6/tables/exp4_trial_depletion_stress.csv)
  - [exp4_15_task_subsets_scope.csv](../outputs/phase6/tables/exp4_15_task_subsets_scope.csv)
  - [exp4_baseline_vs_ours.csv](../outputs/phase6/tables/exp4_baseline_vs_ours.csv)
  - [fig5_stress_and_baseline_comparison.png](../outputs/phase6/figures/fig5_stress_and_baseline_comparison.png)

### Part A：确定性扰动与边界门控压力测试
1. **人工坏导注入测试（$k=0, 2, 4, 6, 8$ 导注入严重伪迹 + 50 Hz 干扰）**：所有 5 档坏导检出召回率 **100.0%**；信号可靠度平滑阶梯降级（`high (99.4) → moderate (94.7/89.9) → low (85.2/80.5)`），当 $k \ge 6$ 时 `QC & Scope Agent` 自动将全部 4 个激活维度锁定为 `cautious_low`。
2. **有效试次衰减门控测试（$n=6, 10, 14, 15, 25, 35$ 试次）**：`<15` 试次 100% 诚实拒答 P300、`≥15` 试次 100% 激活，门控准确率 **100.0%**。
3. **任意任务子集穷举边界测试（$\{Rest, R1, R2, R3\}$ 全部 $2^4 - 1 = 15$ 种组合）**：激活/拒答维度划分及静息基线校准/跨难度解锁规则准确率 **100.0%（15/15）**。

### Part B：单大模型直接生成基线 vs 工作一多 Agent 架构客观对比（3 组留出/压力案例）

| 客观可信与溯源评测指标 | Single-LLM Baseline（无多Agent/无RAG/无门控） | Ours（工作一 4-Agent + 混合 RAG + QC 门控） |
| --- | ---: | ---: |
| 数值证据强绑定（`[E-xx]` 有效绑定 $\ge 8$ 条） | 0.0% | **100.0%** |
| 真实 PubMed 文献溯源（`[Ref-PMID]` 有效引用 $\ge 2$ 篇） | 0.0% | **100.0%** |
| 未采集维度诚实拒答声明（R1 / Rest 显式拒答） | 0.0% | **100.0%** |
| 信号质控与低质降级语气校准 | 66.7% | **100.0%** |
| 临床安全非诊断合规（无确诊越界 + 明确免责声明） | 0.0% | **100.0%** |

---

## 六、Phase 6-A 增强补充实验（回应盲审核心质疑）

### 1. Exp 1b：零泄漏模态消融（EEG-only vs Behavior-only vs 双模态融合）— [exp1b_modality_ablation.py](../experiments/exp1b_modality_ablation.py)
- 论文图：[fig1b_modality_ablation.png](../outputs/phase6/figures/fig1b_modality_ablation.png)
- R3 留出集（$n=20$）全部 4 维及综合均值上，双模态融合均严格优于纯游戏行为：四维综合 AUC 由 `0.768 → 0.818 (+0.051)`，认知-运动整合 `0.929 → 0.950 (+0.020)`，感知加工效率 `0.788 → 0.838 (+0.051)`，脑功能协同维单 EEG（`0.788`）直接反超纯行为（`0.717`）；R1 与 Rest 无按键行为，EEG 为唯一客观定量模态；R2 留出集单脑电 `global_wpli_theta`（$p=0.012$，方向性 AUC `0.841`）反超行为正确率（`0.767`）。

### 2. Exp 3b：无循环偏差独立盲评裁判 IR 评测（10 均衡案例）— [exp3b_rag_independent_judge.py](../experiments/exp3b_rag_independent_judge.py)
- 论文图：[fig4b_rag_independent_ir_metrics.png](../outputs/phase6/figures/fig4b_rag_independent_ir_metrics.png)
- `TF-IDF` 旧基线：`P@6=73.3%`, `HighRel@6=26.7%`, `Noise@6=26.7%`, `nDCG@6=0.3927`, `MRR=0.4000`；
- `BM25+BGE+RRF`：`P@6=100.0%`, `HighRel@6=75.0%`, `Noise@6=0.0%`, `nDCG@6=0.8917`, `MRR=1.0000`；
- `BM25+BGE+RRF+MS-MARCO精排`：`P@6=100.0%`, `HighRel@6=70.0%`, `Noise@6=0.0%`, `nDCG@6=0.8309`, `MRR=0.9000`（客观揭示通用网页域重排器向生物医学领域的迁移落差）。

### 3. Exp 4b：10 案例公平四阶生成消融 + 3 份新多任务真实报告 — [exp4b_fair_ablation_and_multitask.py](../experiments/exp4b_fair_ablation_and_multitask.py)
- 论文图：[fig5b_fair_4tier_generation_ablation.png](../outputs/phase6/figures/fig5b_fair_4tier_generation_ablation.png)
- 新增 3 份官方多任务/单任务交互式 HTML 报告：`SINGLE_ASD_R1_interactive.html`、`SINGLE_HOLDOUT_TD_R2_interactive.html`、`MULTI_REST_PLUS_R3_CALIBRATED_interactive.html`（全系统现共 7 份离线交互 HTML 演示报告）。
- 10 案例四阶公平消融结果：`M0 裸单模型`（安全 0%，盲评 `2.52/5`）→ `M1 强提示单模型`（证据 32.9 条，安全 70%，文献 0%，盲评 `4.09/5`）→ `M2 4-Agent+旧TF-IDF`（证据 38.3 条，安全 100%，无噪声文献 95%，盲评 `4.30/5`）→ `M3 Ours 4-Agent+混合RAG`（证据 38.3 条，安全 100%，无噪声文献 **100%**，盲评 `4.25/5`）。

---

## 七、后续衔接（Phase 6-B）
待工作点二（`src/verification/`）合入闭环后，只需在现有 `experiments/` 基础上补充 **Exp 5（错误注入核验 F1 + 闭环修订前后四维可信分增益）** 与 **Exp 6（DeepSeek API vs 本地 Qwen2.5-7B 跨模型泛化对比）**，即可构成硕士学位论文的完整实验章。
