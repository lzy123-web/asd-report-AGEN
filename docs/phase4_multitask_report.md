# Phase 4 多任务自由组合扩展（Rest / R1 / R2 / R3）与范式插件化报告

> **运行脚本**：`src/normative/run_phase4.py`  
> **核心模块**：`src/data_io/recording_loader.py`（EDF + EEGLAB 连续/分段 `.set` 统一加载）、`src/data_io/paradigm_registry.py`（YAML 驱动可插拔范式注册表）、`src/normative/multi_task_aggregator.py`（任意游戏子集动态聚合器）

---

## 一、R2（精细运动·黄金矿工）无泄漏 TD 参考常模与跨范式复现

扫描 `TD-R2-已完成`（49 份 `.set`）与 `ASD-R2-已完成`（29 份 `.set`），经 MATLAB v7.3 HDF5 分段解析（300 Hz、21 导、`[-0.2, 1.2] s`）与质量过滤，纳入 **62 名合格独立受试者**（37 TD + 25 ASD），按 70/30 受试者级无泄漏划分（`seed=42`）：
- **R2 冻结常模**：严格仅基于 **26 名训练 TD 受试者**拟合，涵盖 **24 项双模态指标**（`outputs/phase4/r2_td_normative_model.json`）。
- **跨范式复现的关键脑电与行为显著差异（R2 训练集）**：

| 指标 | 模态 | TD 中位数 | ASD 中位数 | Mann-Whitney $p$ | 单指标 AUC |
|---|---|---:|---:|---:|---:|
| **`accuracy`**（1.2s 内准确响应率） | 行为 | 73.5% | 12.5% | **$0.00496$** | **0.757** |
| **`frontal_theta_rel`**（额中央 Theta 相对功率） | EEG | 0.2500 | 0.1961 | **$0.00816$** | **0.742** |
| **`p300_peak_amp_uv`**（顶区 P300 峰值波幅） | EEG | **7.52 µV** | **4.59 µV** | **$0.02970$** | **0.744** |
| **`p300_mean_amp_uv`**（顶区 P300 平均波幅） | EEG | **2.02 µV** | **0.05 µV** | **$0.03277$** | **0.739** |
| **`frontoparietal_wpli_theta`**（去偏 dwPLI 额-顶 Theta 连接） | EEG | **0.0740** | **0.1155** | **$0.03807$** | **0.690** |

> **重要科学价值**：去偏 `dwPLI` Theta 功能连接异常升高（ASD > TD）与顶区视觉加工响应减弱在 **R2（黄金矿工，`.set`）** 与 **R3（打地鼠，`.edf`）** 两套独立游戏范式上获得跨任务一致复现，强有力地支撑了系统所选评估维度的科学构念效度。

---

## 二、R1（粗大运动·举手模仿）双侧运动偏侧化实证

- 对 `数据处理（已完成部分ASD）- 标签矫正` 中 29 份 R1 记录执行双侧 `C3 vs C4` 对侧减同侧 Mu/Beta ERD 检验：**20 份满足双侧手有效试次门控**，中位 `motor_laterality_mu_index = -10.89%`（负值符合生理学中对侧感觉运动皮层 Mu 节律去同步更强的预期方向）。
- 因现有数据集暂无独立 TD-R1 对照数据，系统对 R1 严格遵循可信边界原则：输出绝对生理学指标与方向解读，并注入 `TASK_R1_NO_TD_NORM` 约束禁止编造 R1 TD 常模 Z 分数。

---

## 三、任意游戏自由组合的 5 类端到端验证案例

| 验证案例 | 完成任务组合 | 动态激活维度数 | 诚实拒答未测维度 | 自动解锁的跨任务分析 |
|---|---|---:|---|---|
| `MULTI_REAL_ASD32_R2_R3`（真实儿童） | `R2 + R3` | 5 | `gross_motor_laterality`, `resting_baseline` | **跨难度适应性**：R2 正确率 83.3% → R3 骤降至 34.4%（$\Delta=-48.95\%$），自动判定 **`marked_load_drop`** |
| `MULTI_REAL_03_R1_R2_R3`（真实儿童） | `R1 + R2 + R3` | 6 | `resting_baseline` | **跨难度适应性**：R2 84.2% → R3 80.6%（$\Delta=-3.65\%$），自动判定 **`resilient`** |
| `SINGLE_HOLDOUT_TD_R2` | 仅 `R2` | 5 | `gross_motor_laterality`, `resting_baseline` | 严格对照 R2 独立 TD 常模 |
| `SINGLE_ASD_R1` | 仅 `R1` | 3 | `sustained_attention`, `cognitive_motor_integration`, `functional_coordination`, `resting_baseline` | 仅激活粗大运动偏侧化与感知响应，绝不越权评价按键执行 |
| `MULTI_REST_PLUS_R3_CALIBRATED` | `Rest + R3` | 6 | `gross_motor_laterality` | **个体静息基线校准**：自动计算 $\Delta\text{TBR}$、$\Delta\text{Alpha}$、$\Delta\text{wPLI}$ 并分配独立 `[E-xx]` 编号 |
