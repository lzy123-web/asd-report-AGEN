"""Canonical catalog mapping every EEG & behavioral metric to its dimension, unit, direction, and QC region."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FeatureSpec:
    key: str
    name_zh: str
    dimension: str
    modality: str  # "eeg" or "behavior"
    unit: str
    direction: str  # "higher_is_better", "lower_is_better", "neutral_two_sided"
    required_region: str | None = None  # key into qc["region_qc"] for EEG features
    gate_key: str | None = None  # key into slow_result.feature_gates


FEATURE_CATALOG: list[FeatureSpec] = [
    # --- Dimension 1: Sustained Attention & Vigilance ---
    FeatureSpec("frontal_tbr", "额中央 Theta/Beta 比值 (TBR)", "sustained_attention", "eeg", "ratio", "lower_is_better", "frontal_central"),
    FeatureSpec("frontal_theta_rel", "额中央 Theta 相对功率", "sustained_attention", "eeg", "rel_power", "neutral_two_sided", "frontal_central"),
    FeatureSpec("frontal_beta_rel", "额中央 Beta 相对功率", "sustained_attention", "eeg", "rel_power", "higher_is_better", "frontal_central"),
    FeatureSpec("occipital_alpha_rel", "枕顶区任务态 Alpha 相对功率", "sustained_attention", "eeg", "rel_power", "higher_is_better", "occipital_parietal"),
    FeatureSpec("tbr_time_slope", "任务进程 TBR 变化斜率", "sustained_attention", "eeg", "ratio/min", "lower_is_better", "frontal_central"),
    FeatureSpec("omission_rate", "游戏漏报率 (未作答比例)", "sustained_attention", "behavior", "ratio", "lower_is_better"),
    FeatureSpec("rt_cv", "反应时变异系数 (RT CV)", "sustained_attention", "behavior", "ratio", "lower_is_better"),
    FeatureSpec("acc_drift", "前后半段正确率漂移", "sustained_attention", "behavior", "delta_ratio", "higher_is_better"),

    # --- Dimension 2: Perceptual & Information Processing Efficiency ---
    FeatureSpec("p300_mean_amp_uv", "顶区 P300 平均波幅 (250-500ms)", "perceptual_efficiency", "eeg", "uV", "higher_is_better", "parietal", "p300"),
    FeatureSpec("p300_peak_amp_uv", "顶区 P300 峰值波幅", "perceptual_efficiency", "eeg", "uV", "higher_is_better", "parietal", "p300"),
    FeatureSpec("p300_latency_ms", "顶区 P300 半面积潜伏期", "perceptual_efficiency", "eeg", "ms", "lower_is_better", "parietal", "p300"),
    FeatureSpec("occipital_alpha_erd_pct", "枕顶区刺激后 Alpha 瞬态响应 (ERS/ERD)", "perceptual_efficiency", "eeg", "%", "higher_is_better", "occipital_parietal", "time_frequency_erd"),
    FeatureSpec("occipital_theta_ers_pct", "枕顶区刺激后 Theta ERS", "perceptual_efficiency", "eeg", "%", "higher_is_better", "occipital_parietal", "time_frequency_erd"),
    FeatureSpec("rt_median_sec", "中位反应时 (Median RT)", "perceptual_efficiency", "behavior", "s", "lower_is_better"),
    FeatureSpec("directional_rt_std_sec", "四方位反应时离散度", "perceptual_efficiency", "behavior", "s", "lower_is_better"),

    # --- Dimension 3: Cognitive-Motor Integration & Executive Control ---
    FeatureSpec("motor_mu_erd_pct", "运动区 Mu 节律 ERD (C3/C4/Cz)", "cognitive_motor_integration", "eeg", "%", "lower_is_better", "sensorimotor", "time_frequency_erd"),
    FeatureSpec("motor_beta_erd_pct", "运动区 Beta 节律 ERD (C3/C4/Cz)", "cognitive_motor_integration", "eeg", "%", "lower_is_better", "sensorimotor", "time_frequency_erd"),
    FeatureSpec("fmt_fz_rel", "额中线 Theta (FMT, Fz) 相对功率", "cognitive_motor_integration", "eeg", "rel_power", "neutral_two_sided", "frontal_central"),
    FeatureSpec("fmt_event_ers_pct", "额中线 Theta 事件诱发 ERS", "cognitive_motor_integration", "eeg", "%", "higher_is_better", "frontal_central", "time_frequency_erd"),
    FeatureSpec("accuracy", "游戏综合正确率", "cognitive_motor_integration", "behavior", "ratio", "higher_is_better"),
    FeatureSpec("paired_accuracy", "按键配对正确率", "cognitive_motor_integration", "behavior", "ratio", "higher_is_better"),
    FeatureSpec("commission_rate", "错报率 (按错方向比例)", "cognitive_motor_integration", "behavior", "ratio", "lower_is_better"),
    FeatureSpec("ies_sec", "逆效率分数 (IES = RT/Acc)", "cognitive_motor_integration", "behavior", "s", "lower_is_better"),

    # --- Dimension 4: Functional Network Coordination & Stability ---
    FeatureSpec("frontoparietal_wpli_theta", "额-顶 Theta 功能连接 (dwPLI)", "functional_coordination", "eeg", "wPLI", "neutral_two_sided", "parietal"),
    FeatureSpec("frontoparietal_wpli_alpha", "额-顶 Alpha 功能连接 (dwPLI)", "functional_coordination", "eeg", "wPLI", "neutral_two_sided", "parietal"),
    FeatureSpec("frontocentral_wpli_beta", "额-中央 Beta 功能连接 (dwPLI)", "functional_coordination", "eeg", "wPLI", "neutral_two_sided", "sensorimotor"),
    FeatureSpec("interhemispheric_wpli_alpha", "跨半球同源 Alpha 连接 (dwPLI)", "functional_coordination", "eeg", "wPLI", "neutral_two_sided", "frontal_central"),
    FeatureSpec("global_wpli_theta", "全脑平均 Theta 连接 (dwPLI)", "functional_coordination", "eeg", "wPLI", "neutral_two_sided"),
    FeatureSpec("global_wpli_alpha", "全脑平均 Alpha 连接 (dwPLI)", "functional_coordination", "eeg", "wPLI", "neutral_two_sided"),
    FeatureSpec("erp_trial_consistency", "跨试次顶区神经响应一致性", "functional_coordination", "eeg", "corr", "higher_is_better", "parietal", "p300"),
    FeatureSpec("rt_iqr_sec", "反应时四分位距 (RT IQR)", "functional_coordination", "behavior", "s", "lower_is_better"),
    FeatureSpec("max_consecutive_errors", "最大连续失误游程", "functional_coordination", "behavior", "trials", "lower_is_better"),
    FeatureSpec("post_error_slowing_sec", "错后减速效应 (PES, >=5错启用)", "functional_coordination", "behavior", "s", "neutral_two_sided", None, "post_error_slowing"),

    # --- Dimension 5 (R1 Gross Motor): Bilateral Motor Laterality ---
    FeatureSpec("c3_right_hand_mu_erd_pct", "右手模仿对侧 C3 Mu 节律 ERD", "gross_motor_laterality", "eeg", "%", "lower_is_better", "sensorimotor", "r1_laterality"),
    FeatureSpec("c4_left_hand_mu_erd_pct", "左手模仿对侧 C4 Mu 节律 ERD", "gross_motor_laterality", "eeg", "%", "lower_is_better", "sensorimotor", "r1_laterality"),
    FeatureSpec("motor_laterality_mu_index", "双侧运动皮层 Mu 偏侧化指数 (对侧-同侧)", "gross_motor_laterality", "eeg", "%", "lower_is_better", "sensorimotor", "r1_laterality"),
    FeatureSpec("motor_laterality_beta_index", "双侧运动皮层 Beta 偏侧化指数 (对侧-同侧)", "gross_motor_laterality", "eeg", "%", "lower_is_better", "sensorimotor", "r1_laterality"),

    # --- Dimension 6 (Rest): Resting-State Baseline Neurophysiology ---
    FeatureSpec("rest_frontal_tbr", "静息态额中央 TBR 基线", "resting_baseline", "eeg", "ratio", "neutral_two_sided", "frontal_central"),
    FeatureSpec("rest_occipital_alpha_rel", "静息态枕顶 Alpha 相对功率基线", "resting_baseline", "eeg", "rel_power", "higher_is_better", "occipital_parietal"),
    FeatureSpec("rest_frontal_theta_rel", "静息态额中央 Theta 相对功率基线", "resting_baseline", "eeg", "rel_power", "neutral_two_sided", "frontal_central"),
    FeatureSpec("rest_frontal_beta_rel", "静息态额中央 Beta 相对功率基线", "resting_baseline", "eeg", "rel_power", "neutral_two_sided", "frontal_central"),
    FeatureSpec("rest_frontoparietal_wpli_alpha", "静息态额-顶 Alpha 连接基线 (dwPLI)", "resting_baseline", "eeg", "wPLI", "neutral_two_sided", "parietal"),
    FeatureSpec("rest_global_wpli_theta", "静息态全脑平均 Theta 连接基线 (dwPLI)", "resting_baseline", "eeg", "wPLI", "neutral_two_sided"),
]

FEATURE_SPEC_MAP: dict[str, FeatureSpec] = {spec.key: spec for spec in FEATURE_CATALOG}
