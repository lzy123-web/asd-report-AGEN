"""Reference applicability against independently cached abstracts, not draft bibliographies."""

from functools import lru_cache
import json
from pathlib import Path
import re
from typing import Callable

Decision = tuple[str, str, str]
VERDICTS = frozenset({"supported", "issue", "unknown"})
UNKNOWN: Decision = (
    "unknown", "可用的独立摘要不足以判定该论断。", "补充可定位的原文依据，或改为来源明确支持的表述。"
)


@lru_cache(maxsize=1)
def load_reference_sources() -> dict[str, dict]:
    """Load curated independent reference cache merged with full 1,135-paper PubMed corpus & home cards."""
    merged: dict[str, dict] = {}
    project_root = Path(__file__).resolve().parents[2]

    # 1. Full curated PubMed JSONL corpus (1,135 real PMID papers)
    corpus_path = project_root / "outputs" / "phase2" / "asd_eeg_pubmed_corpus.jsonl"
    if corpus_path.exists():
        try:
            for line in corpus_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                rid = rec.get("ref_id")
                if not rid:
                    continue
                pmid = rec.get("pmid", "")
                merged[rid] = {
                    "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else rid,
                    "title": rec.get("title", ""),
                    "doi": rec.get("doi", ""),
                    "source_scope": "pubmed_corpus",
                    "findings": [rec.get("key_evidence_summary", "")],
                    "task_or_state": ", ".join(rec.get("relevant_dimensions", [])),
                }
        except (OSError, ValueError):
            pass

    # 2. Local Chinese home guidance cards (Ref-HOME_01..08)
    home_path = project_root / "src" / "knowledge_base" / "home_guidance_cards.json"
    if home_path.exists():
        try:
            for card in json.loads(home_path.read_text(encoding="utf-8")):
                rid = card.get("ref_id")
                if rid:
                    merged[rid] = {
                        "url": rid,
                        "title": card.get("title", ""),
                        "source_scope": "home_guidance",
                        "findings": [card.get("key_evidence_summary", "")],
                        "task_or_state": card.get("citation_meta", ""),
                    }
        except (OSError, ValueError):
            pass

    # 3. Hand-curated detailed source records take highest precedence
    curated_path = Path(__file__).resolve().parent / "reference_sources.json"
    if curated_path.exists():
        try:
            payload = json.loads(curated_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and payload.get("schema_version") == "1.0":
                sources = payload.get("sources")
                if isinstance(sources, dict):
                    for ref_id, source in sources.items():
                        if isinstance(source, dict):
                            merged[ref_id] = source
        except (OSError, ValueError):
            pass

    return merged


_ATTRIBUTION = r"(?:研究|文献|论文|作者|原文|该文|引文|证据|发现|显示|表明|报告|证实|证明|支持)"
_ASSERTION = r"(?:证实|证明|验证|确立|说明|支持|表明|显示|发现|报告|观察到|可解释|能解释)"
_R3 = r"(?:\bR3\b|打地鼠|本项目(?:的)?游戏)"
_CHILD = r"(?:本儿童|该儿童|本受试者|本例|本案例|本个案|这个孩子|该孩子|患儿本人)"
_CAUTION = r"(?:不能|未能|尚未|并未|并非|不是|不应|不可|不宜|不足以|无法|不适用|不能据此|只作背景|仅供参考)"
_REACTION_VAR = r"(?:反应时(?:间)?(?:变异|波动|稳定性)|\bRT[ -]?CV\b|\bRT(?:V|变异|波动))"
_CPT = r"(?:\bCPT\b|持续(?:操作|表现|作业|性操作)测验|连续操作(?:任务|测验))"
_ADHD = r"(?:\bADHD\b|注意(?:力)?缺陷(?:多动)?)"


def _has(text: str, pattern: str) -> bool:
    return re.search(pattern, text, re.IGNORECASE) is not None


def _mismatch(reason: str) -> Decision:
    return "issue", reason, "分开陈述文献的群体结果与本案例的 R3 观察，保留准确限定并使用各自的来源。"


def _local_decision(text: str, ref_id: str, source: dict) -> Decision:
    # Do not let a neighboring observation about the child turn a reported study result into extrapolation.
    clauses = re.split(r"[。；;！？\n]|[，,]\s*(?:但|而|同时|另|至于|本案例|本例)", text, flags=re.IGNORECASE)
    suspected: Decision | None = None
    for clause in clauses:
        if _has(clause, _CAUTION):
            continue
        if not _has(str(source.get("task_or_state", "")), _R3) and _has(
            clause, rf"{_ATTRIBUTION}.{{0,14}}(?:在|采用|使用|用|针对)\s*{_R3}|{_ATTRIBUTION}.{{0,10}}{_ASSERTION}.{{0,8}}{_R3}"
        ):
            return _mismatch(f"{ref_id} 的独立摘要未报告 R3 游戏；任务不能替换。")
        if _has(clause, rf"{_ATTRIBUTION}.{{0,14}}{_ASSERTION}.{{0,12}}{_CHILD}"):
            return _mismatch(f"{ref_id} 不提供这个儿童的测量；不能把群体关联当作个体证据。")
        if ref_id != "Ref-PMID_31204192" or not _has(str(source.get("task_or_state", "")), _CPT):
            continue
        if _has(clause, rf"{_ATTRIBUTION}.{{0,20}}(?:仅|只)(?:有|研究|测量|分析|采集|记录).{{0,12}}睡眠"):
            return _mismatch("该研究除二期睡眠 EEG 外，还用清醒 CPT 测量了反应时变异。")
        if _has(clause, rf"{_ATTRIBUTION}.{{0,24}}(?:TBR|Theta/Beta|Beta\s*相对功率|P300|\bP3[ab]\b)"):
            return _mismatch("该摘要报告的是睡眠纺锤与 CPT 反应时变异，不是这项指标。")
        if not (_has(clause, _REACTION_VAR) and _has(clause, _ADHD)):
            continue
        if _has(clause, rf"(?:睡眠|静息)(?:中|时|期间|阶段).{{0,6}}{_REACTION_VAR}"):
            return _mismatch("反应时变异来自清醒 CPT，不是睡眠或静息 EEG 测量。")
        if _has(clause, r"无(?:显著)?差异|没有(?:显著)?差异|并无(?:显著)?差异|不存在(?:显著)?差异"):
            return _mismatch("该摘要报告两个临床亚组的 CPT 反应时变异与典型发育对照有显著差异。")
        if _has(clause, r"增大|变大|增加|降低|减少|更大|更小|更高|更低|高于|低于|上升|下降|预测|导致"):
            continue  # The abstract does not establish direction or causation for the RT difference.
        if _has(clause, r"差异|不同|有别"):
            suspected = (
                "supported", "该摘要报告 ADHD（含合并 ASD）儿童在 CPT 中的反应时变异与典型发育对照有差异。", ""
            )
    return suspected or UNKNOWN


def review_reference(
    text: str,
    ref_id: str,
    source: dict | None,
    semantic: Callable[[str, dict], Decision] | None = None,
) -> Decision:
    """Return support, confirmed mismatch, or unresolved—not a verdict on the report."""
    if not source:
        return "unknown", "无独立来源记录，不能以草稿自己的参考书目证明出处。", "补齐可核验的外部来源。"
    decision = _local_decision(text, ref_id, source)
    if decision[0] != "unknown" or semantic is None:
        return decision
    try:
        returned = semantic(text, source)
        if (isinstance(returned, tuple) and len(returned) == 3
                and all(isinstance(value, str) and len(value) <= 300 for value in returned)
                and returned[0] in VERDICTS and returned[1]):
            return returned
    except Exception:
        pass  # Backend failures remain unresolved, without recording input or credentials.
    return "unknown", "可选语义核验不可用或返回格式无效。", UNKNOWN[2]
