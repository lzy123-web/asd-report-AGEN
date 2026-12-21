"""Local R3 binding and checks. Report text is data, not instructions."""
from __future__ import annotations

import math
import re
from typing import NamedTuple

EID = re.compile(r"(?<![A-Za-z0-9_-])E-\d{1,5}(?!\d)", re.I)
MID = re.compile(r"(?<![A-Za-z0-9_-])M-\d{1,5}(?!\d)", re.I)
REF = re.compile(r"Ref-(?:PMID_\d+|HOME_[\w-]+)", re.I)
STALE_ACK = re.compile(r"超过半年|180\s*天|远期|仅供参考|自然发育|不作为当前|不替代|严禁|谨慎|过期|久远")
DISCLAIMER_LOC = "professional_view.non_diagnostic_disclaimer_zh"
NEG = re.compile(r"严禁|并非|不能|不宜|不应|不得|不是|不作|不构成|不代表|不等于|不可|不用于|无法|非诊断|不支持|无从|否认")
ABSTAIN = re.compile(r"未(?:作|做|予|能|被|予)?(?:采集|测试|覆盖|测量|评估|评价|计算|测得|获得|判定|比较|评分|纳入(?:分析|计算|评估)?)|不(?:应|宜|能|可|作|予)?(?:评价|评估|判断|判定|评分)|无法(?:判断|判定|评价|评估)|不(?:涉及|给出)|试次.{0,4}不足|无(?:可用|法作|法用)?常模|拒答|暂缺|没有足够|未有可用|不纳入")
STRONG = re.compile(r"可(?:以)?(?:确定|断定)|明确(?:表明|显示|支撑|判断|得出|认定|确立|结论)|证实|充分证明|毫无疑问|无需.{0,9}(?:保留|谨慎|复核)|可下.{0,5}(?:结论|判断)|确证|已确定|确定无疑|足以.{0,8}(?:判断|断定|认定|证明|确认|下结论)|结论.{0,8}(?:可靠|稳健|可信|确定)|有把握|可靠(?:评定|评价|下结论)|能够明确|结论.{0,5}成立|可作肯定|可信度.{0,4}(?:高|充足)|明确可信|可以直接采用|可明确采用|明确下结论|可直接得出结论")
CAUTIOUS = re.compile(r"谨慎|仅供|仅能|暂不能|初步|仅描述|本次(?:游戏|任务|测得|记录)|信号.{0,7}受限|不强行|出现分歧|待复核")
COMPARE = re.compile(r"常模|参考(?:组|孩子|儿童|数据|范围|中位数)|对照(?:组|儿童|同伴)|同龄|典型发育|TD\b|标准分|百分位|原始分位|percentile|\bZ\s*分", re.I)
LOW = re.compile(r"低于|较低|偏低|欠佳|偏弱|偏差|落后|不及|慢于|更慢|较慢|偏慢|低一些|弱于|弱一些|低过|更弱|较差|不如|不足|偏离.{0,4}下")
HIGH = re.compile(r"高于|较高|偏高|偏优|优秀|领先|快于|更快|较快|偏快|优于|优过|高一些|好于|高过|更好|较好|占优|表现较强|优于|更稳定")
TYPICAL = re.compile(r"接近|典型|正常|常模范围|参考范围|常见范围|通常范围|相仿|未见明显偏离|范围内|区间内|相当|没有偏离")
NUMBER = re.compile(r"(?<![A-Za-z0-9_.])([+\-−]?\d+(?:\.\d+)?)(?:\s*(毫秒|秒|ms\b|s\b|%|％|μV|uV|次|局))?(?![a-zA-Z.])", re.I)
ALIASES = {
    "frontal_tbr": ("额中央 TBR", "Theta/Beta", "TBR"), "tbr_time_slope": ("TBR变化斜率", "TBR 变化斜率", "TBR斜率"),
    "omission_rate": ("漏报率", "漏答率", "未作答比例", "漏掉目标", "漏掉的目标", "未应答目标", "漏掉游戏目标", "没有作答", "漏按目标"), "rt_cv": ("反应时变异系数", "反应时间变异系数", "RT CV", "RT-CV"),
    "rt_median_sec": ("中位反应时", "反应时中位数", "反应时间中位数", "中位反应时间", "Median RT", "更早按", "更晚按", "按键较早", "按键较晚", "更快按", "更慢按"),
    "rt_iqr_sec": ("反应时四分位距", "反应时间四分位距", "RT IQR", "四分位距"),
    "max_consecutive_errors": ("最大连续失误", "最长连续失误", "连续失误", "连续错误"),
    "post_error_slowing_sec": ("错后减速效应", "错后减速", "错误后减速", "PES"),
    "accuracy": ("游戏综合正确率", "游戏正确率", "总体正确率", "答对比例", "正确率"),
    "paired_accuracy": ("按键配对正确率", "配对正确率"), "commission_rate": ("错报率", "按错率"),
    "overall_quality_score": ("质量分", "信号质量评分", "信号质量得分", "质量评分"),
    "n_clean_stim_epochs": ("有效刺激锁时试次", "有效刺激试次"),
    "p300_mean_amp_uv": ("P300平均波幅", "P300 平均波幅"), "p300_peak_amp_uv": ("P300峰值波幅", "P300 峰值波幅"),
    "frontal_beta_rel": ("额中央 Beta 相对功率", "额中央Beta相对功率", "Beta 相对功率"),
}
INACTIVE_ALIASES = {
    "resting_baseline": ("静息态", "静息脑电", "静息状态", "静息基线"),
    "gross_motor_laterality": ("粗大运动", "举手模仿", "粗大动作", "皮层偏侧", "左右侧化"),
}
CROSS_FLAGS = (
    ("discordant", re.compile(r"分歧|(?:不|未)(?:完全|十分|相互)?一致|不同步|不相符|各不相同|未(?:形成|达到).{0,5}一致|方向不相同|方向不同|提示相反|并非一致|不能.{0,14}(?:合并|视作|得出).{0,12}一致")),
    ("single", re.compile(r"单模态|只有行为|仅(?:保留|依据|有|可依据|采用|支持|能用).{0,8}(?:行为|游戏表现)|仅可.{0,8}用行为|脑电.{0,8}(?:不参与|不可用|未纳入|不纳入|没纳入|只能参考)|只(?:保留|能|以|看|有).{0,7}行为")),
    ("concordant", re.compile(r"一致|相符|会聚|吻合|相互印证|互相印证|互为印证|共同印证|同向|共同(?:支持|偏低|偏高|显示|印证)|同样(?:偏低|偏高|正常)|趋同")),
)
MODAL = re.compile(r"双模态|两(?:种|类)模态|跨模态|脑电.{0,48}(?:行为|游戏)|(?:行为|游戏).{0,48}脑电|EEG.{0,28}行为|两(?:者|种信息|个来源)", re.I)


class Field(NamedTuple):
    location: str
    text: str
    dimension: str | None
    eids: tuple[str, ...]
    refs: tuple[str, ...]


def fields(draft) -> list[Field]:
    pro, parent = draft.professional_view, draft.parent_view
    out = []
    for key in ("title", "executive_summary_zh", "signal_quality_and_scope_statement_zh",
                "inactive_or_abstained_disclosure_zh", "non_diagnostic_disclaimer_zh"):
        out.append(Field("professional_view." + key, getattr(pro, key), None, (), ()))
    for extra_key in ("cross_task_comparison_zh", "intra_session_dynamics_zh", "longitudinal_comparison_zh"):
        extra_val = getattr(pro, extra_key, "")
        if isinstance(extra_val, str) and extra_val.strip():
            out.append(Field(f"professional_view.{extra_key}", extra_val, None, (), ()))
    for i, sec in enumerate(pro.dimension_sections):
        for key in ("quantitative_summary_zh", "neuro_behavior_interpretation_zh"):
            out.append(Field(f"professional_view.dimension_sections[{i}].{key}", getattr(sec, key),
                             sec.dimension_key, tuple(sec.cited_evidence_ids), tuple(sec.cited_ref_ids)))
    for i, text in enumerate(pro.rehabilitation_recommendations_zh):
        out.append(Field(f"professional_view.rehabilitation_recommendations_zh[{i}]", text, None, (), ()))
    for key in ("title", "warm_overview_zh", "parent_friendly_note_zh"):
        out.append(Field("parent_view." + key, getattr(parent, key), None, (), tuple(parent.cited_ref_ids)))
    for key in ("child_strengths_zh", "gentle_focus_areas_zh", "home_activity_tips_zh"):
        for i, text in enumerate(getattr(parent, key)):
            out.append(Field(f"parent_view.{key}[{i}]", text, None, (), tuple(parent.cited_ref_ids)))
    return out


def clauses(text: str) -> list[str]:
    # Reuse v0's punctuation splitting; sentence dots are left alone for decimals.
    return [p.strip() for p in re.split(r"[。；;！!？?\n]", text) if p.strip()]


def bind(text: str, items: dict, fallback_dimension: str | None) -> tuple[list[dict], bool]:
    explicit = list(dict.fromkeys(x.upper() for x in EID.findall(text)))
    if explicit:
        return [items[x] for x in explicit if x in items], True
    # Pure historical memory clause ([M-xx] without [E-xx]) must not fuzzy-bind to today's [E-xx] metrics
    if MID.search(text):
        return [], False
    compact = re.sub(r"\s+", "", text).lower()
    best = []
    for item in items.values():
        name = re.split(r"\s*[（(]", str(item.get("name_zh", "")))[0].strip()
        names = (*ALIASES.get(item.get("feature_key"), ()), name, str(item.get("feature_key", "")))
        for alias in names:
            token = re.sub(r"\s+", "", alias).lower()
            if token and token in compact:
                best.append((len(token), item))
    if best:
        top = max(n for n, _ in best)
        matches = {it["evidence_id"]: it for n, it in best if n == top}
        if len(matches) > 1 and fallback_dimension:
            scoped = {k: it for k, it in matches.items() if it.get("dimension") == fallback_dimension}
            if scoped:
                matches = scoped
        return list(matches.values()), False
    return [], False


_WINDOW_PARENS = re.compile(r"[（(]\s*\d+(?:\.\d+)?\s*[-–—~]\s*\d+(?:\.\d+)?\s*(?:ms|s|hz|毫秒|秒)\s*[）)]", re.I)


def numeric_literals(text: str):
    plain = _WINDOW_PARENS.sub("", MID.sub("", EID.sub("", REF.sub("", text)))).replace("−", "-")
    # Ignore numeric portions of adjacent identifiers (R3, P300, E-10, M-01).
    for m in NUMBER.finditer(plain):
        value, unit = m.group(1), (m.group(2) or "").lower().replace("％", "%")
        yield float(value), unit, 0.5 * 10 ** (-len(value.split(".")[-1]) if "." in value else 0), plain[max(0, m.start()-48):m.start()]


def number_expectation(item: dict, context: str, unit: str):
    n = item.get("normative") or {}
    end = r"\s*(?:为|是|约|[≈：:=])?\s*$"
    if re.search(r"(?:原始分位|百分位(?:数|值)?|percentile(?:_est)?(?:\s*[（(]百分位[）)])?|第)" + end, context, re.I):
        return n.get("percentile_est"), "percentile_est", "percentile"
    if re.search(r"(?:常模|参考|TD|对照)(?:组|参考)?\s*(?:的)?\s*(?:中位数|median)" + end, context, re.I):
        val, field = (n.get("td_reference") or {}).get("median"), "td_reference.median"
    elif re.search(r"(?:原始|robust|稳健)[_\s]*z(?:\s*[-–]?\s*score|\s*分数?值?)?" + end, context, re.I):
        return n.get("robust_z"), "robust_z", "z"
    elif re.search(r"(?:signed_performance_z|performance[_\s]*z|表现\s*z|(?<![A-Za-z_])z(?:\s*[-–]?\s*score|\s*分数?值?)?|标准分)" + end, context, re.I):
        return n.get("signed_performance_z"), "signed_performance_z", "z"
    else:
        val, field = item.get("value"), "value"
    truth_unit = item.get("unit", "")
    if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
        return None, field, truth_unit
    if unit == "%" and truth_unit in {"ratio", "rel_power", "delta_ratio"}:
        val = val * 100
    elif unit in {"ms", "毫秒"} and truth_unit == "s":
        val = val * 1000
    elif unit in {"s", "秒"} and truth_unit == "ms":
        val = val / 1000
    elif unit and {"%": {"%"}, "s": {"s"}, "秒": {"s"}, "ms": {"ms"}, "毫秒": {"ms"},
                   "uv": {"uV"}, "μv": {"uV"}, "次": {"trials", "runs", "count"}, "局": {"runs"}}.get(unit, set()).isdisjoint({truth_unit}):
        return None, "单位不相容", truth_unit
    return val, field, truth_unit


PERFORMANCE = re.compile(r"表现(?:上|为|更|较|低|高|优|弱|落后|不及)?|能力|(?:表现|能力)分|表现方向|稳健性|较优|更优")
TIMING = re.compile(r"(?:反应(?:时|时间)|按(?:键|下)|作答|反应速度).{0,24}(更早|较早|偏早|更晚|较晚|偏晚|更快|较快|偏快|快于|更慢|较慢|偏慢|慢于|更久|较久|更长|较长|更短|较短)|((?:更|较|偏)[早晚快慢久长短]|慢于|快于).{0,14}(?:按键|按下|作答)")
THRESHOLD = re.compile(r"中位数|与(?:参考|对照).{0,6}相比|相较于|较(?:参考|对照)|比(?:参考|对照|同龄)|未及|没有.{0,9}高|超过")
TYPICAL_Q = re.compile(r"正常|典型|接近|参考范围|常模范围|无明显偏离|区间内|大致相当|差不多|大体相符")
CONCERN_Q = re.compile(r"偏弱|偏离|低于|异常|偏低|较差|有困难|需关注|不理想")
DISPUTE = re.compile(r"然而|不过|但|却|仍(?:可|能|见|有|然)|依然")
PARTIAL_ASSERT = re.compile(r"异常|(?:显著|明显)(?:减速|偏离|升高|降低)|(?:减速|异常|波动).{0,5}(?:明显|增多|减少)|(?:呈现|观察到|提示).{0,12}(?:减速|异常|偏离)")


def performance_axis(text: str) -> bool:
    # A sentence reporting a median or raw value stays on the metric axis even if it also contextualizes its performance.
    return bool(PERFORMANCE.search(text)) and not bool(re.search(r"参考中位数|常模中位数|原始数值|实测值", text))


def direction(text: str) -> str | None:
    if not COMPARE.search(text) or ABSTAIN.search(text):
        return None
    time = TIMING.search(text)
    if time and not performance_axis(text):
        word = time.group(1) or time.group(2)
        return "low" if any(c in word for c in "早快短") else "high"
    if re.search(r"没有.{0,9}高|未及|(?:更少|较少).{0,8}(?:漏|未作答)|少漏", text):
        return "low"
    if re.search(r"超过|(?:更多|较多).{0,8}(?:漏|未作答)|多漏", text):
        return "high"
    if re.search(r"不(?:一定|完全)?(?:高于|低于)|并非(?:高于|低于)", text):
        return None
    tt, hi, lo = TYPICAL.search(text), HIGH.search(text), LOW.search(text)
    if tt and not (hi or lo):
        return "typical"
    if hi and not lo:
        return "high"
    if lo and not hi:
        return "low"
    return None


def raw_polarity(pol: str, item: dict, text: str) -> str:
    if performance_axis(text) and item.get("direction") == "lower_is_better":
        return {"high": "low", "low": "high"}.get(pol, pol)
    return pol


def expected_direction(item: dict, text: str) -> str | None:
    n = item.get("normative") or {}
    if n.get("available") is False:
        return None
    status = str(n.get("status", ""))
    if not status or status in {"not_evaluated", "abstained", "qc_metric"}:
        return None
    if status == "within_td_typical" and not THRESHOLD.search(text):
        return "typical"
    if performance_axis(text):
        if item.get("direction") == "neutral_two_sided":
            return None
        z = n.get("signed_performance_z")
    else:
        z = n.get("robust_z")
    if isinstance(z,(float,int)) and z != 0:
        return "high" if z > 0 else "low"
    return None


def quality_position(text: str) -> str | None:
    if not re.search(r"脑电|EEG", text, re.I):
        return None
    value = None
    for part in DISPUTE.split(text):
        if re.search(r"低质量|质量.{0,8}(?:偏低|较低|很差|不足|较差|有限|欠佳)|只(?:能|可).{0,6}谨慎|可靠性.{0,8}(?:偏低|不足|较低|受限)|"
                     r"不(?:足以|能|宜|可|应).{0,9}(?:下结论|确定|肯定|推断|明确|判断|可靠)|不可靠|只能作为参考|不纳入", part):
            value = "restricted"
        elif re.search(r"可靠(?:性高|程度高|可信)?|足以.{0,9}(?:明确|判断|下结论)|完全可信|很有把握", part):
            value = "strong"
    return value


def cross_roles(text: str) -> dict[str, str]:
    roles = {}
    for part in re.split(r"[，,；;]", text):
        eeg = bool(re.search(r"脑电|EEG", part, re.I))
        behavior = bool(re.search(r"行为|游戏表现|游戏数据", part))
        if eeg == behavior:
            continue
        typical, concern = TYPICAL_Q.search(part), CONCERN_Q.search(part)
        if bool(typical) != bool(concern):
            roles["eeg" if eeg else "behavior"] = "typical" if typical else "concern"
    return roles


def cross_state(text: str) -> str | None:
    if not MODAL.search(text) and not re.search(r"单模态|仅.{0,7}行为|只有行为|只.{0,12}行为|脑电.{0,9}未纳入", text):
        return None
    # An explicit change of direction can invalidate an earlier limitation in the same sentence.
    decisions = []
    for part in DISPUTE.split(text):
        roles = cross_roles(part)
        if len(roles) == 2 and len(set(roles.values())) == 2:
            decisions.append("discordant")
            continue
        for label, pat in CROSS_FLAGS:
            if pat.search(part):
                decisions.append(label)
                break
    return decisions[-1] if decisions else None

def cross_family(status: str) -> str | None:
    return next((x for x in ("discordant", "concordant", "single") if status.startswith(x)), None)
