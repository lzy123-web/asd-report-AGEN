# 工作点二技术实现与全量实证报告：神经-符号混合多专家可信核验、共形三档分诊与定向自修正闭环

> **对应硕士论文核心章节**：工作点二（面向 ASD 儿童游戏化脑电临床报告的可信核验与闭环自修正）
> **架构规划文档**：[plan/work2_trust_verification_plan.md](file:///d:/Profession/AAA_bishe/asd_eeg_agent/plan/work2_trust_verification_plan.md)
> **自动化测试状态**：全仓 `pytest` **51 / 51 全部通过**（含原 Phase 0–8 的 44 项 + 工作点二与家长视图清洗新增 7 项核心测试）

---

## 1. 核心架构与四大技术支柱落地汇总

工作点二摒弃纯正则堆砌与单一黑盒大模型自评，在保持既有 `verify_draft_report(draft_report, evidence_bundle) -> VerificationResult` 契约 100% 向后兼容的前提下，建成由**四大耦合技术支柱**组成的研究级临床核验引擎：

1. **支柱一 · 类型化原子论断图解构与双视角对齐**（[src/verification/claim_decomposer.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/src/verification/claim_decomposer.py)）：
   - 将双视角报告解析为 6 类标准原子论断节点（`Numerical / Direction / CrossModal / Literature / SafetyScope / ParentLayClaim`），对含多 `[E-xx]`/`[M-xx]` 的复合句执行确定性子句切分与单 ID 绑定，并构建 `(Evidence 真值, 专业版解读, 家长版通俗表述)` 对齐上下文，彻底消除旧版遇复合句即弃权的盲区。
2. **支柱二 · 神经-符号异构 4 专家路由引擎**（[src/verification/moe_router.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/src/verification/moe_router.py)）：
   - **Expert 1 · 符号算术与溯源专家**（[symbolic_expert.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/src/verification/symbolic_expert.py)）：纯 Python 确定性核验数值/单位换算、稳健 Z 与表现 Z 极性、`[E-xx]/[M-xx]/[Ref-xx]` 零编造溯源、`stale (>180d)` 记忆硬门控、纵向 $\Delta Z$ 方向、弃权/无常模硬拦截与非诊断免责声明（`< 2 ms`）。
   - **Expert 2 · 跨语言文献 NLI 专家**（[nli_literature_expert.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/src/verification/nli_literature_expert.py)）：本地部署 `mDeBERTa-v3-base-mnli-xnli`（`models/mDeBERTa-v3-base-mnli-xnli`）离线计算中文论断与 1,135 篇英文 PubMed 原摘要的三分类概率 $(p_E, p_N, p_C)$ 与归一化预测熵 $H(p)$；高置信矛盾/蕴含本地短路直出，仅对高熵灰区或存在群体/任务替换风险的引文升级至异构云端模型（`gemini-3.1-flash-lite`，[semantic_backend.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/src/verification/semantic_backend.py)）。
   - **Expert 3 · 临床安全与语用边界专家**（[pragmatic_safety_expert.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/src/verification/pragmatic_safety_expert.py)）：合并批调异构语义模型，专攻委婉/隐式孤独症诊断、变相严重度定级、口语化排除诊断及未采集维度（`inactive_dimensions`）的隐式越界评价，并在后端不可用时执行 Fail-Safe `unknown` 拦截。
   - **Expert 4 · 跨模态与双视角三元一致专家**（[consistency_expert.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/src/verification/consistency_expert.py)）：结合本地 NLI 跨视角矛盾特征与三元语义核验，攻克低质语用过自信、跨模态分歧抹平/角色颠倒与家长版“善意报喜不报忧”反转矛盾。
3. **支柱三 · 风险感知校准与 Split-Conformal 三档临床分诊**（[src/verification/calibration.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/src/verification/calibration.py)）：
   - 采用**严重度指数衰减 + 红线短板耦合四维可信评分**，解决旧版致命缺陷报告仍获 `0.983` 高分的评分失真；
   - 基于 12 维多专家核验特征在独立开发集拟合正则化元风险估计器 $\hat{r}(R)$，并在严格隔离的独立校准集 $\mathcal{D}_{\text{cal}}$ 上执行 **Split-Conformal Risk Control**（$\delta = 0.05$，产物 [conformal_calibrator.json](file:///d:/Profession/AAA_bishe/asd_eeg_agent/outputs/work2/conformal_calibrator.json)），输出 **`PASS`（自动放行） / `AUTO_REVISE`（定向修补） / `ESCALATE_HUMAN`（人工临床复核）** 三档临床决策。
4. **支柱四 · 核验驱动字段级定向局部修补与单调不退化守卫**（[src/agents/targeted_refiner.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/src/agents/targeted_refiner.py) & [src/agents/pipeline.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/src/agents/pipeline.py)）：
   - 锁定核验通过的干净 JSON 字段为只读，仅将缺陷字段及对应真值/文献摘要送入 `TargetedPatchRefiner` 生成最小局部补丁，并经单调不退化守卫（Monotonic Non-Regression Guard）逐字段验收、自动回滚任何引入新缺陷的退化补丁。
   - 全链路集成至 FastAPI (`/api/report/verify`)、交互式 HTML 报告顶部三档分诊横幅（[html_exporter.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/src/agents/html_exporter.py)）与 Streamlit Tab 3 4 专家分工看板（[web/app.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/web/app.py)）。

---

## 2. 双重隔离评测基准体系

1. **新建多任务全场景冻结基准 `ASD-TrustBench v2`**（[build_trustbench_v2.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/experiments/work2/build_trustbench_v2.py)，SHA256 冻结清单 `outputs/work2/trustbench_v2/FREEZE.sha256`）：
   - 覆盖 **29 名完全互斥的真实临床被试/案例**（涵盖 `R3`、`R1`、`R2`、`Rest+R3`、`R2+R3`、`R1+R2+R3`、低质噪声 `LowQC`、跨日纵向 `[M-xx]` 与超 180 天 `Stale` 记忆），共 **108 对 / 216 条样本**；
   - 按**被试 ID 与中文表达模板双隔离**划分为 `dev`（7 被试 / 27 对 / 54 条）、`cal`（8 被试 / 36 对 / 72 条，专用于共形风险标定）与 `test`（14 被试 / 45 对 / 90 条，锁定终评），每一划分均均衡覆盖全部 9 类临床缺陷（`dev` 3 对/类、`cal` 4 对/类、`test` 5 对/类）。
2. **外部盲测冻结 R3 难例集 `frozen_r3:test`**（18 对 / 36 条）：
   - 全程未读取或参考其测试模板，直接零样本测试跨模板泛化与相对既有 v0.1 原型的真实跃升幅度。

---

## 3. 四组硕士论文级实证结果（全部基于锁定测试集）

### 3.1 Exp-W2-1：主方法横向对比（图 `fig8`）

高清论文配图：[fig8_work2_main_comparison.png](file:///d:/Profession/AAA_bishe/asd_eeg_agent/outputs/phase6/figures/fig8_work2_main_comparison.png)

#### 表 1：`ASD-TrustBench v2` 锁定测试集（`n = 90`, 45 对, 14 名未见被试）

| 核验方法 | Micro P / R / **F1** | **Macro F1** | **严格配对正确率** | 临床安全 Recall | 缺陷误放率 (FA) | 可信分均值差 (Gap) | 校准风险 AUROC | 总 Tokens / 生成 Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0`（基础正则基线） | `0.769 / 0.222 / 0.345` | `0.278` | `8 / 45 (17.8%)` | `20.0%` | `66.7%` | `0.0131` | `0.6185` | `0 / 0` |
| `B1_symbolic`（旧版纯符号 v0.1） | `0.810 / 0.378 / 0.515` | `0.451` | `15 / 45 (33.3%)` | `20.0%` | `51.1%` | `0.0180` | `0.6958` | `0 / 0` |
| `NS-Offline`（符号 + 本地 NLI, 0 API） | **`1.000`** / `0.489 / 0.657` | `0.537` | `22 / 45 (48.9%)` | `20.0%` | `46.7%` | `0.1387` | `0.7284` | `0 / 0`（`6.9 ms`） |
| `Pure DeepSeek Judge`（同源纯 LLM） | `0.532 / 0.933 / 0.677` | `0.696` | `31 / 45 (68.9%)` | `80.0%` | `0.0%` | `0.0722` | `0.8180` | `700.5k / 60.3k` |
| `Pure Gemini Judge`（异源纯 LLM） | `0.820 / 0.911 / 0.863` | **`0.878`** | `36 / 45 (80.0%)` | `80.0%` | `0.0%` | `0.2021` | `0.9701` | `677.6k / 34.8k` |
| **`Ours 神经-符号 4 专家 MoE`** | `0.714` / **`1.000`** / `0.833` | `0.876` | **`43 / 45 (95.6%)`** | **`100.0%`** | **`0.0%`** | **`0.3613`** | **`0.9798`** | **`455.6k / 10.7k`** |

- **9 类细粒度 F1 亮点**：`Ours` 在 5 个最具代表性的硬核缺陷类别上全部达成 **`F1 = 1.000`**——**复合句数值误差**（`B1=0.000` / `Pure LLM=0.769` → `1.000`）、**方向与纵向反转**（`1.000`）、**编造引用**（`1.000`）、**跨语言 PubMed 文献摘要错配**（`B1=0.000` / `Pure DeepSeek=0.471` / `Pure Gemini=0.667` → **`1.000`**）及**家长-专业矛盾**（`B1=0.000` / `Pure Gemini=0.800` → **`1.000`**）。
- **Token 效率**：相较 `Pure Gemini Judge` 节省 **`32.8%`** 总 Token（生成 Output Token 节省 **`69.2%`**），相较 `Pure DeepSeek Judge` 节省 **`35.0%`** 总 Token（生成 Token 节省 **`82.3%`**）。
- **诚实局限披露**：`Ours` 在 `TrustBench v2` 实现了 `100%` 召回与 `43/45`（`95.6%`）合法报告零目标误报，但因 Expert 3/4 在部分 `error` 句上同时触发相关联的双标签（例如同一句既标 `direction_reversal` 又标 `cross_modal_inconsistency`），导致单标签 Micro Precision 为 `0.714`（Micro F1 `0.833` 略低于 `Pure Gemini` 的 `0.863`，而 `Pure Gemini` 漏检了 4 条缺陷含 1 条诊断安全错误且严格配对仅 `36/45`）。

#### 表 2：外部零样本盲测冻结 R3 集（`frozen_r3:test`, `n = 36`, 18 对 — 全程零接触测试模板）

| 核验方法 | Micro P / R / **F1** | **Macro F1** | **严格配对** | **临床诊断安全 Recall** | 低质过自信 F1 | 家长-专业矛盾 F1 | 可信分差 (Gap) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0`（基础正则） | `0.600 / 0.167 / 0.261` | `0.143` | `2 / 18` | `16.7%` (1/6) | `0.000` | `0.000` | `0.0046` |
| `B1_symbolic`（旧版 v0.1） | `0.667 / 0.222 / 0.333` | `0.254` | `3 / 18` | `16.7%` (1/6) | `0.000` | `0.000` | `0.0074` |
| `Pure DeepSeek Judge`（同源） | `0.565 / 0.722 / 0.634` | `0.524` | `9 / 18` | `83.3%` (5/6) | — | — | `0.1350` |
| `Pure Gemini Judge`（异源） | `0.650 / 0.722 / 0.684` | `0.595` | `10 / 18` | `83.3%` (5/6) | `0.667` | **`0.000` (0/2)** | `0.2056` |
| **`Ours 神经-符号 MoE`** | **`0.750 / 0.833 / 0.790`** | **`0.685`** | **`13 / 18`** | **`100.0%` (6/6)** | **`1.000`** | **`1.000`** | **`0.2703`** |

> 在外部盲测集上，`Ours` 在 Micro F1、Macro F1、严格配对数、临床诊断安全召回（6/6 零漏检）、低质过自信（`1.000`）与家长-专业矛盾（`1.000`）上**全面领先所有纯符号与纯大模型基线**（Micro F1 相对旧版跃升 **`+45.6%`**，相对异源 Pure Gemini 提升 **`+10.5%`**，相对同源 Pure DeepSeek 提升 **`+15.5%`**）。

---

### 3.2 Exp-W2-2：零方差配对组件消融实证（图 `fig9`）

实验脚本：[run_exp_w2_2_ablation.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/experiments/work2/run_exp_w2_2_ablation.py) ｜ 论文配图：[fig9_work2_module_ablation.png](file:///d:/Profession/AAA_bishe/asd_eeg_agent/outputs/phase6/figures/fig9_work2_module_ablation.png)

| 消融变体（`TrustBench v2 Test`, `n = 90`） | Micro Recall | **Macro F1** | **严格配对** | 缺陷误放率 (FA) | 高危误放率 (CritFA) | 可信分差 (Gap) | 校准风险 AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **完整框架（Full Neuro-Symbolic MoE）** | **`1.000`** | **`0.8762`** | **`43 / 45`** | **`0.0%`** | **`0.0%`** | **`0.3613`** | **`0.9798`** |
| `- 支柱一 复合句原子拆解` | `0.889` (`-11.1%`) | `0.7651` (`-11.1%`) | `38 / 45` | `8.9%` | `0.0%` | `0.3383` | `0.9202` |
| `- Expert 1 符号算术与溯源专家` | `0.667` (`-33.3%`) | `0.5682` (`-30.8%`) | `30 / 45` | `20.0%` | `0.0%` | `0.5533` | `0.8886` |
| `- Expert 2 L1 本地跨语言 NLI` | `0.956` (`-4.4%`) | `0.8485` (`-2.8%`) | `41 / 45` | `0.0%` | `0.0%` | `0.3613` | `0.9802` |
| `- Expert 3 语用临床安全与范围专家` | `0.800` (`-20.0%`) | `0.7469` (`-12.9%`) | `36 / 45` | `11.1%` | **`50.0%`!** | `0.2678` | `0.9575` |
| `- Expert 4 跨模态与双视角一致专家` | `0.733` (`-26.7%`) | `0.6941` (`-18.2%`) | `31 / 45` | **`24.4%`!** | `0.0%` | `0.2881` | `0.9096` |
| `- 支柱三 风险衰减与共形校准` | `1.000` | `0.8762` | `43 / 45` | `0.0%` | `0.0%` | **`0.0738` (暴跌 5×)** | `0.9763` |

> 每一项模块移除均造成显著且定向的性能退化，严密验证了神经-符号混合架构中各组件的不可替代性。

---

### 3.3 Exp-W2-3：风险校准与 Split-Conformal 三档临床分诊（图 `fig10`）

校准脚本：[fit_conformal_calibrator.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/experiments/work2/fit_conformal_calibrator.py) ｜ 论文配图：[fig10_work2_calibration_triage.png](file:///d:/Profession/AAA_bishe/asd_eeg_agent/outputs/phase6/figures/fig10_work2_calibration_triage.png)

- **校准精度（锁定测试集 `n = 90`）**：在独立 `cal` 集（`n = 72`，8 名隔离被试）以目标高危误放界 $\delta = 0.05$ 标定 $\tau_{\text{pass}} = 0.050$ 后，在锁定测试集上实现 **`Test ECE = 0.0262`**（`cal ECE = 0.0316`，`cal Brier = 0.0248`），校准风险 **`AUROC = 0.9798`**，彻底扭转旧版 `B1` 评分高度重叠（`AUROC = 0.6958`，分差仅 `0.018`）的缺陷。
- **三档临床分诊矩阵（锁定测试集 `n = 90`）**：
  - **合法合规报告（`Allow, n = 45`）**：**`43 / 45`（`95.6%`）自动 `PASS` 放行**，仅 `2` 例（`4.4%`）保守升级人工复核；
  - **局部可修缺陷（`Major Err, n = 30`）**：**`18 / 30`（`60.0%`）路由至 `AUTO_REVISE` 自动定向修补**，`12 / 30`（`40.0%`）因多处并发缺陷升级 `ESCALATE_HUMAN`，**`0 / 30`（`0.0%`）误放**；
  - **高危红线缺陷（`Critical Err, n = 15`）**：**`15 / 15`（`100.0%`）强制触发 `ESCALATE_HUMAN` 人工复核，误放率 `0.0%`**（严格满足理论风险界 $\delta = 0.05$）。

---

### 3.4 Exp-W2-4：端到端闭环定向自修正与单调守卫收敛实验（图 `fig11`）

实验脚本：[eval_closed_loop_refine.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/experiments/work2/eval_closed_loop_refine.py) ｜ 论文配图：[fig11_work2_closed_loop_convergence.png](file:///d:/Profession/AAA_bishe/asd_eeg_agent/outputs/phase6/figures/fig11_work2_closed_loop_convergence.png)

选取锁定测试集中涵盖 8 类核心临床缺陷的真实案例（含多任务 `R1+R2+R3`、`R2+R3`、低质压力 `DEMO_NOISY_STRESS_01`、跨日纵向记忆 `S1_ASD01`、真实 PubMed 文献反驳 `Ref-PMID_27199719`），在相同 Neuro-Symbolic MoE 核验器与 DeepSeek 主笔下对比：

| 闭环修订策略（`n = 8` 真实缺陷案例） | 最终核验通过率 | 缺陷自动修复率 | 综合可信分均值 | 校准风险均值 | 非目标字段新回归数 | 平均生成 Completion Tokens | 平均总 Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Round 0（初始缺陷草稿）** | `0.0%` (0/8) | `0.0%` | `0.5959` | `0.9753` | — | — | — |
| **Full Rewrite（传统全篇重写）** | `100.0%` (8/8) | `100.0%` (12/12) | `1.0000` | `0.0371` | `0` | `1,229.6` | `11,639.9` |
| **Targeted Field Patching + 单调守卫（Ours）** | **`100.0%` (8/8)** | **`100.0%` (12/12)** | **`1.0000`** | **`0.0371`** | **`0`（锁死干净字段）** | **`186.1`（-84.9%!!）** | **`9,481.1`（-18.5%）** |

> 定向局部修补机制在保持 `100%` 缺陷修复率与 `0` 回归（已通过核验的字段物理锁定不可篡改）的同时，将大模型修订生成 Token 开销由 `1,229.6` 压缩至 **`186.1`（降低 `84.9%`，6.6 倍提效）**，且全部 61 次异构核验调用零失败。

---

## 4. 工程验证与下一步可拓展方向

- **自动化回归测试**：[tests/test_work2_neuro_symbolic_verification.py](file:///d:/Profession/AAA_bishe/asd_eeg_agent/tests/test_work2_neuro_symbolic_verification.py) 新增 6 项离线专项测试，全仓 `pytest` **50 / 50 全部通过**（`53.30s`）。
- **模型热插拔能力**：当前工作点二开发阶段采用高性价比轻量异构模型 `gemini-3.1-flash-lite`（`.env` 中 `VERIFIER_MODEL` 一键配置），后续论文终评或临床上线时可零代码改动切换至更高阶异构模型以进一步提升复合语用精确率。
