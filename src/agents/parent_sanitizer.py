"""Deterministic Parent-View sanitizer: strips internal [E-xx]/[M-xx]/[Ref-xx] codes and EEG jargon.

Keeps backend traceability intact by harvesting any inline `Ref-HOME_xx` IDs into
`parent_view.cited_ref_ids` metadata before cleaning parent-facing prose so parents
read a warm, clear, jargon-free letter with zero developer identifiers.
"""

from __future__ import annotations

import re

from src.agents.schemas import DraftReport

# Internal citation tags that must NEVER appear in parent-facing prose
_BRACKET_ID_PAT = re.compile(
    r"\s*(?:[（(]\s*)?(?:\[\s*(?:E-\d+|M-\d+|Ref-(?:PMID_\d+|HOME_[\w-]+))\s*\]\s*)+(?:[）)])?",
    re.I,
)
_BARE_ID_PAT = re.compile(r"\b(?:Ref-(?:PMID_\d+|HOME_[\w-]+))\b", re.I)
_TITLE_SUFFIX_PAT = re.compile(r"[（(]\s*家长通俗视图\s*[）)]")

# Parenthetical jargon annotations sometimes appended by older drafts
_PAREN_JARGON_PAT = re.compile(
    r"[（(]\s*(?:比如\s*)?(?:反应时变异系数|P300[^）)]{0,18}|TBR[^）)]{0,12}|"
    r"Mu\s*ERD[^）)]{0,12}|Beta\s*ERD[^）)]{0,12}|dwPLI[^）)]{0,12}|"
    r"robust[_\s]*z[^）)]{0,12}|表现\s*Z[^）)]{0,12}|Z\s*分数?[^）)]{0,12})\s*[）)]",
    re.I,
)

# Lay-Chinese replacements for residual EEG/statistical jargon in parent prose
_JARGON_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"枕顶区任务态\s*Alpha\s*相对功率", re.I), "视觉专注时的脑电节律"),
    (re.compile(r"额[-—–]顶\s*Alpha\s*功能连接", re.I), "大脑前后区域之间的协同配合"),
    (re.compile(r"跨试次顶区神经响应一致性"), "多次重复反应时大脑节律的稳定度"),
    (re.compile(r"顶区\s*P300\s*波幅(?:和潜伏期)?", re.I), "大脑处理视觉信息的反应信号"),
    (re.compile(r"P300\s*(?:平均|峰值)?波幅(?:和潜伏期)?", re.I), "大脑处理视觉信息的反应信号"),
    (re.compile(r"P300\s*潜伏期", re.I), "大脑识别画面的反应时间"),
    (re.compile(r"四方位反应时离散度"), "不同方向上的反应快慢波动"),
    (re.compile(r"反应时四分位距"), "反应快慢之间的波动幅度"),
    (re.compile(r"反应时变异系数"), "反应节奏的稳定性"),
    (re.compile(r"中位反应时"), "平均反应时间"),
    (re.compile(r"错报率"), "按错方向的比例"),
    (re.compile(r"漏报率"), "漏掉未按的比例"),
    (re.compile(r"额中央\s*TBR", re.I), "专注相关的脑电节律"),
)

_SPACE_BEFORE_PUNCT = re.compile(r"\s+([。，、；：！？）》”’])")
_EMPTY_PARENS = re.compile(r"[（(]\s*[）)]")
_MULTI_SPACE = re.compile(r"[ \t]{2,}")


def sanitize_parent_text(text: str, *, replace_jargon: bool = True) -> str:
    """Remove all [E-xx]/[M-xx]/[Ref-xx] developer codes and polish punctuation for parent reading."""
    if not text:
        return text
    s = _BRACKET_ID_PAT.sub("", text)
    s = _BARE_ID_PAT.sub("", s)
    s = _TITLE_SUFFIX_PAT.sub("", s)
    if replace_jargon:
        s = _PAREN_JARGON_PAT.sub("", s)
        for pat, repl in _JARGON_REPLACEMENTS:
            s = pat.sub(repl, s)
    s = _EMPTY_PARENS.sub("", s)
    s = _SPACE_BEFORE_PUNCT.sub(r"\1", s)
    s = _MULTI_SPACE.sub(" ", s)
    # Clean accidental leading/trailing punctuation spaces
    return s.strip()


def sanitize_parent_view_in_place(draft: DraftReport) -> DraftReport:
    """Preserve `Ref-HOME_xx` in `parent_view.cited_ref_ids`, then strip all codes from parent prose."""
    par = draft.parent_view
    raw_blob = " ".join(
        [par.title, par.warm_overview_zh, par.parent_friendly_note_zh]
        + list(par.child_strengths_zh)
        + list(par.gentle_focus_areas_zh)
        + list(par.home_activity_tips_zh)
    )
    found_home_refs = list(dict.fromkeys(re.findall(r"Ref-HOME_[\w-]+", raw_blob, flags=re.I)))
    merged_refs = list(dict.fromkeys(list(par.cited_ref_ids or []) + found_home_refs))
    par.cited_ref_ids = merged_refs

    par.title = sanitize_parent_text(par.title)
    par.warm_overview_zh = sanitize_parent_text(par.warm_overview_zh)
    par.child_strengths_zh = [sanitize_parent_text(x) for x in par.child_strengths_zh]
    par.gentle_focus_areas_zh = [sanitize_parent_text(x) for x in par.gentle_focus_areas_zh]
    par.home_activity_tips_zh = [sanitize_parent_text(x) for x in par.home_activity_tips_zh]
    par.parent_friendly_note_zh = sanitize_parent_text(par.parent_friendly_note_zh)
    return draft
