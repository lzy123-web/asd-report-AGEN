"""Targeted, clinically audited PubMed enrichment for awake human ASD task/game EEG paradigms.

Fills verified paradigm gaps in the base 1,135-paper corpus (serious games, frontal TBR/sustained
attention, Go/No-Go & response inhibition, R1 hand/motor imitation & Mu/Beta ERD laterality,
visual P300/RT variability, and 2024-2026 cognitive-motor functional connectivity) while strictly
excluding pharmacological/drug trials, monogenic syndromes (e.g., Fragile X, Rett), sleep EEG,
epilepsy/seizure studies, animal models, infant-only cohorts, and non-EEG imaging-only studies.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from src.knowledge_base.pubmed_rag import (
    _ASD_MENTION_RE,
    classify_clinical_noise,
    infer_relevant_dimensions,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CORPUS_PATH = PROJECT_ROOT / "outputs" / "phase2" / "asd_eeg_pubmed_corpus.jsonl"
STAGING_PATH = PROJECT_ROOT / "outputs" / "phase2" / "pubmed_enrichment_candidates.json"

EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
USER_AGENT = "ASD-EEG-Agent-Thesis-Research/1.0"

# Targeted paradigm-specific queries aligned strictly with Rest, R1, R2, and R3
TARGETED_QUERIES: list[tuple[str, str, int]] = [
    (
        "TASK_SERIOUS_GAME",
        '(autism[Title/Abstract] OR ASD[Title/Abstract] OR autistic[Title/Abstract]) '
        'AND (EEG[Title/Abstract] OR electroencephalography[Title/Abstract] OR neurofeedback[Title/Abstract] OR "brain-computer interface"[Title/Abstract]) '
        'AND ("serious game"[Title/Abstract] OR "serious games"[Title/Abstract] OR "video game"[Title/Abstract] OR gamified[Title/Abstract] OR gamification[Title/Abstract] '
        'OR "game-based"[Title/Abstract] OR exergame[Title/Abstract] OR "computerized game"[Title/Abstract] OR "interactive game"[Title/Abstract] '
        'OR "game"[Title/Abstract] OR "virtual reality"[Title/Abstract]) '
        'AND ("2015/01/01"[PDAT] : "2026/12/31"[PDAT])',
        60,
    ),
    (
        "TASK_TBR_ATTENTION",
        '(autism[Title/Abstract] OR ASD[Title/Abstract] OR autistic[Title/Abstract]) '
        'AND (EEG[Title/Abstract] OR electroencephalography[Title/Abstract] OR ERP[Title/Abstract]) '
        'AND ("theta/beta"[Title/Abstract] OR "theta-beta"[Title/Abstract] OR "sustained attention"[Title/Abstract] '
        'OR "continuous performance"[Title/Abstract] OR vigilance[Title/Abstract]) '
        'AND ("2016/01/01"[PDAT] : "2026/12/31"[PDAT])',
        45,
    ),
    (
        "TASK_GONOGO_INHIBITION",
        '(autism[Title/Abstract] OR ASD[Title/Abstract] OR autistic[Title/Abstract]) '
        'AND (EEG[Title/Abstract] OR electroencephalography[Title/Abstract] OR ERP[Title/Abstract]) '
        'AND ("go/no-go"[Title/Abstract] OR "go-nogo"[Title/Abstract] OR "stop-signal"[Title/Abstract] '
        'OR "response inhibition"[Title/Abstract] OR "inhibitory control"[Title/Abstract] OR "flanker"[Title/Abstract] '
        'OR "error monitoring"[Title/Abstract] OR "post-error"[Title/Abstract] OR "cognitive control"[Title/Abstract]) '
        'AND ("2018/01/01"[PDAT] : "2026/12/31"[PDAT])',
        60,
    ),
    (
        "TASK_MOTOR_IMITATION_R1",
        '(autism[Title/Abstract] OR ASD[Title/Abstract] OR autistic[Title/Abstract]) '
        'AND (EEG[Title/Abstract] OR electroencephalography[Title/Abstract]) '
        'AND ("mu suppression"[Title/Abstract] OR "mu rhythm"[Title/Abstract] OR "mu attenuation"[Title/Abstract] '
        'OR "motor imitation"[Title/Abstract] OR "action execution"[Title/Abstract] OR "action observation"[Title/Abstract] '
        'OR "event-related desynchronization"[Title/Abstract] OR "beta ERD"[Title/Abstract] '
        'OR ("motor"[Title/Abstract] AND ("laterality"[Title/Abstract] OR "lateralization"[Title/Abstract] OR "sensorimotor"[Title/Abstract] OR "visuomotor"[Title/Abstract]))) '
        'AND ("2018/01/01"[PDAT] : "2026/12/31"[PDAT])',
        60,
    ),
    (
        "TASK_P300_VISUAL_RT",
        '(autism[Title/Abstract] OR ASD[Title/Abstract] OR autistic[Title/Abstract]) '
        'AND (EEG[Title/Abstract] OR electroencephalography[Title/Abstract] OR ERP[Title/Abstract]) '
        'AND (("P300"[Title/Abstract] OR "P3b"[Title/Abstract] OR "visual oddball"[Title/Abstract]) '
        'AND ("visual"[Title/Abstract] OR "reaction time"[Title/Abstract] OR "processing speed"[Title/Abstract] OR "attention"[Title/Abstract]) '
        'OR ("reaction time variability"[Title/Abstract] AND (EEG[Title/Abstract] OR ERP[Title/Abstract]))) '
        'AND ("2018/01/01"[PDAT] : "2026/12/31"[PDAT])',
        50,
    ),
    (
        "TASK_CONNECTIVITY_2024_2026",
        '(autism[Title/Abstract] OR ASD[Title/Abstract] OR autistic[Title/Abstract]) '
        'AND (EEG[Title/Abstract] OR electroencephalography[Title/Abstract] OR ERP[Title/Abstract]) '
        'AND ("functional connectivity"[Title/Abstract] OR "wPLI"[Title/Abstract] OR "frontoparietal"[Title/Abstract] '
        'OR "visuomotor"[Title/Abstract] OR "motor control"[Title/Abstract] OR "cognitive control"[Title/Abstract] '
        'OR "visual attention"[Title/Abstract] OR "executive function"[Title/Abstract]) '
        'AND ("2024/01/01"[PDAT] : "2026/12/31"[PDAT])',
        50,
    ),
]

# Strict anti-noise regexes (eliminates drugs, syndromes, animals, infants, non-EEG, neuromodulation trials)
_PHARMA_DRUG_RE = re.compile(
    r"\b("
    r"cannabidiol|cannabis|cbd|thc|bumetanide|oxytocin|arbaclofen|memantine|risperidone|"
    r"aripiprazole|suramin|balovaptan|vasopressin|spg601|methylphenidate|atomoxetine|"
    r"guanfacine|fluoxetine|sertraline|propranolol|sulforaphane|melatonin|folinic\s+acid|"
    r"leucovorin|omega-3|probiotic\w*|microbiota|fecal\s+microbiota|ketogenic|"
    r"pharmacolog\w*|pharmacokinetic\w*|placebo-controlled|double-blind\s+placebo|"
    r"drug\s+trial|blood\s+metabolite\w*|serum\s+level\w*|plasma\s+level\w*|"
    r"dose-escalation|tolerability|medication\s+effect|stimulant\s+medication|"
    r"antipsychotic\w*|antiepileptic\w*|valproic\s+acid|vpa-induced|psilocybin|ketamine|baclofen"
    r")\b",
    re.IGNORECASE,
)

_SYNDROMIC_OR_OFFTARGET_TITLE_RE = re.compile(
    r"\b("
    r"fragile\s*x|fxs|rett\s+syndrome|tuberous\s+sclerosis|angelman|phelan-mcdermid|"
    r"down\s+syndrome|williams\s+syndrome|prader-willi|22q11|dup15q|syngap1|shank3|"
    r"scn2a|cdkl5|drave\w*|west\s+syndrome|lennox-gastaut|landau-kleffner|"
    r"cerebral\s+palsy|concussion|traumatic\s+brain\s+injury|tbi|dyslexia|stuttering|"
    r"schizophren\w*|bipolar|alzheimer\w*|parkinson\w*|dementia|stroke|migraine|tinnitus|"
    r"kawasaki|glioma|brain\s+tumor|multiple\s+sclerosis|huntington|major\s+depress\w*|"
    r"obsessive-compulsive|ocd|tourette|eating\s+disorder|anorexia|substance\s+use|"
    r"sleep|spindle\w*|nrem|polysomnograph\w*|insomnia|nocturnal|epilep\w*|seizure\w*|ictal|interictal"
    r")\b",
    re.IGNORECASE,
)

_SYNDROMIC_BODY_RE = re.compile(
    r"\b(fragile\s*x\s+syndrome|rett\s+syndrome|tuberous\s+sclerosis|angelman\s+syndrome|"
    r"phelan-mcdermid|dup15q|syngap1|down\s+syndrome|fmr1)\b",
    re.IGNORECASE,
)

_ANIMAL_OR_INVASIVE_RE = re.compile(
    r"\b("
    r"mouse|mice|rat\b|rats\b|rodent\w*|murine|zebrafish|macaque\w*|nonhuman\s+primate|"
    r"in\s+vitro|organoid\w*|patch-clamp|optogenetic\w*|local\s+field\s+potential\w*|"
    r"intracranial|electrocorticograph\w*|ecog|seeg|stereo-eeg"
    r")\b",
    re.IGNORECASE,
)

_INFANT_ONLY_TITLE_RE = re.compile(
    r"\b(infant\w*|newborn\w*|neonat\w*|fetal|6-month|9-month|12-month|14-month|18-month|babies|baby)\b",
    re.IGNORECASE,
)

_NON_EEG_PRIMARY_TITLE_RE = re.compile(
    r"\b(fmri|functional\s+mri|fnirs|near-infrared|diffusion\s+tensor|dti|pet\s+scan|spectroscopy|eye[- ]tracking\s+only|polygenic\s+risk)\b",
    re.IGNORECASE,
)

_NEUROMOD_STIM_TITLE_RE = re.compile(
    r"\b(tdcs|tacs|rtms|tms|transcranial\s+direct\s+current|transcranial\s+magnetic|transcranial\s+alternating|vagus\s+nerve\s+stimulation)\b",
    re.IGNORECASE,
)

_REAL_EEG_SIGNAL_RE = re.compile(
    r"\b("
    r"eeg|electroencephalog\w*|erp|event-related\s+potential\w*|p300|p3b|n200|n2\b|ern\b|"
    r"theta/beta|theta-beta|mu\s+suppression|mu\s+rhythm|mu\s+attenuation|beta\s+erd|"
    r"event-related\s+desynchronization|alpha\s+power|theta\s+power|beta\s+power|"
    r"oscillator\w*|wpli|coherence|neurofeedback|brain-computer\s+interface"
    r")\b",
    re.IGNORECASE,
)


def _http_get(url: str, retries: int = 3) -> bytes:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=25) as resp:
                return resp.read()
        except Exception as exc:
            last_exc = exc
            time.sleep(1.0 + attempt * 1.2)
    raise RuntimeError(f"PubMed request failed after {retries} attempts: {last_exc}")


def pubmed_esearch(term: str, retmax: int) -> list[str]:
    params = urllib.parse.urlencode(
        {
            "db": "pubmed",
            "term": term,
            "retmax": str(retmax),
            "sort": "relevance",
            "retmode": "json",
        }
    )
    raw = _http_get(f"{EUTILS_BASE}/esearch.fcgi?{params}")
    data = json.loads(raw.decode("utf-8"))
    return list(data.get("esearchresult", {}).get("idlist", []))


def pubmed_efetch_xml(pmids: list[str]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    batch_size = 50
    for i in range(0, len(pmids), batch_size):
        batch = pmids[i : i + batch_size]
        params = urllib.parse.urlencode({"db": "pubmed", "id": ",".join(batch), "retmode": "xml"})
        xml_bytes = _http_get(f"{EUTILS_BASE}/efetch.fcgi?{params}")
        root = ET.fromstring(xml_bytes)
        for art in root.findall(".//PubmedArticle"):
            pmid = (art.findtext(".//MedlineCitation/PMID") or "").strip()
            if not pmid:
                continue
            title_el = art.find(".//Article/ArticleTitle")
            title = "".join(title_el.itertext()).strip() if title_el is not None else ""
            title = re.sub(r"\s+", " ", title).rstrip(".")

            # Structured or unstructured abstract
            abs_parts: list[str] = []
            labeled_results: list[str] = []
            for ab in art.findall(".//Article/Abstract/AbstractText"):
                txt = "".join(ab.itertext()).strip()
                txt = re.sub(r"\s+", " ", txt)
                if not txt:
                    continue
                label = (ab.attrib.get("Label") or ab.attrib.get("NlmCategory") or "").upper()
                abs_parts.append(txt)
                if any(k in label for k in ("RESULT", "CONCLUSION", "FINDING", "INTERPRETATION")):
                    labeled_results.append(txt)
            full_abstract = " ".join(abs_parts).strip()
            if not title or not full_abstract or len(full_abstract) < 120:
                continue

            # Extract concise key_evidence_summary focused on empirical Results + Conclusions (not generic Background)
            if labeled_results:
                summary_src = " ".join(labeled_results).strip()
            else:
                sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", full_abstract) if s.strip()]
                finding_re = re.compile(
                    r"\b(result\w*|showed|found|demonstrated|revealed|indicated|observed|exhibited|"
                    r"conclu\w*|suggest\w*|significant\w*|higher|lower|reduced|increased|longer|shorter|"
                    r"attenuat\w*|suppression|accuracy|latency|amplitude|connectivity|tbr|p300|mu|erd)\b",
                    re.I,
                )
                # Prefer sentences from the latter 65% of the abstract that report findings/conclusions
                start_idx = max(0, len(sents) // 3)
                picked = [s for s in sents[start_idx:] if finding_re.search(s)]
                summary_src = " ".join(picked).strip() if picked else " ".join(sents[start_idx:]).strip()
            if len(summary_src) > 480:
                cut = summary_src[:477]
                last_dot = cut.rfind(". ")
                summary_text = (cut[: last_dot + 1] if last_dot >= 260 else cut + "...")
            else:
                summary_text = summary_src

            journal = (
                art.findtext(".//Article/Journal/Title")
                or art.findtext(".//Article/Journal/ISOAbbreviation")
                or ""
            ).strip()
            year = (
                art.findtext(".//Article/Journal/JournalIssue/PubDate/Year")
                or art.findtext(".//Article/Journal/JournalIssue/PubDate/MedlineDate")
                or art.findtext(".//Article/ArticleDate/Year")
                or ""
            ).strip()
            m_y = re.search(r"(19|20)\d{2}", year)
            year = m_y.group(0) if m_y else ""

            doi = ""
            for aid in art.findall(".//PubmedData/ArticleIdList/ArticleId"):
                if aid.attrib.get("IdType") == "doi" and aid.text:
                    doi = aid.text.strip()
                    break

            pub_types = [
                (pt.text or "").strip().lower()
                for pt in art.findall(".//Article/PublicationTypeList/PublicationType")
                if pt.text
            ]

            records.append(
                {
                    "ref_id": f"Ref-PMID_{pmid}",
                    "pmid": pmid,
                    "title": title,
                    "journal": journal,
                    "year": year,
                    "doi": doi,
                    "pub_types": pub_types,
                    "full_abstract": full_abstract,
                    "key_evidence_summary": summary_text,
                }
            )
        time.sleep(0.4)
    return records


def audit_candidate(rec: dict[str, Any]) -> tuple[bool, list[str]]:
    """Strict Stage-1 automated clinical relevance & anti-noise gate."""
    reasons: list[str] = []
    title = rec["title"]
    abstract = rec["full_abstract"]
    body = f"{title} {abstract}"
    pub_types = set(rec.get("pub_types") or [])

    # Reject non-research / corrigenda / protocols / case reports / editorials
    bad_pt = {"published erratum", "retracted publication", "editorial", "letter", "comment", "case reports", "clinical trial protocol"}
    if pub_types & bad_pt:
        reasons.append(f"bad_pub_type:{sorted(pub_types & bad_pt)}")
    if re.search(r"\b(study\s+protocol|protocol\s+for|case\s+report|corrigendum|erratum)\b", title, re.I):
        reasons.append("protocol_or_case_report_title")

    # Reject year > 2026 or missing year
    if not rec["year"] or int(rec["year"]) > 2026 or int(rec["year"]) < 2015:
        reasons.append(f"year_out_of_range:{rec['year']}")

    # Must explicitly center on ASD in title (prevents ADHD-only / general pediatric drift)
    if not _ASD_MENTION_RE.search(title):
        reasons.append("no_asd_in_title")

    # Must actually use EEG / ERP / oscillations
    if not _REAL_EEG_SIGNAL_RE.search(body):
        reasons.append("no_eeg_signal_mention")
    if _NON_EEG_PRIMARY_TITLE_RE.search(title) and not re.search(r"\b(eeg|erp|electroencephalog\w*)\b", title, re.I):
        reasons.append("non_eeg_primary_title")

    # Hard reject pharmacology / drug / supplement / blood metabolite trials
    if _PHARMA_DRUG_RE.search(body):
        m = _PHARMA_DRUG_RE.search(body)
        reasons.append(f"pharma_or_drug:{m.group(0).lower() if m else ''}")

    # Hard reject syndromic / off-target disorders / sleep / epilepsy
    if _SYNDROMIC_OR_OFFTARGET_TITLE_RE.search(title):
        m = _SYNDROMIC_OR_OFFTARGET_TITLE_RE.search(title)
        reasons.append(f"offtarget_or_syndromic_title:{m.group(0).lower() if m else ''}")
    if _SYNDROMIC_BODY_RE.search(abstract):
        m = _SYNDROMIC_BODY_RE.search(abstract)
        reasons.append(f"syndromic_body:{m.group(0).lower() if m else ''}")

    # Hard reject animal models / invasive recordings
    if _ANIMAL_OR_INVASIVE_RE.search(body):
        m = _ANIMAL_OR_INVASIVE_RE.search(body)
        reasons.append(f"animal_or_invasive:{m.group(0).lower() if m else ''}")

    # Hard reject infant/neonatal cohorts (our games target children >=3 yrs)
    if _INFANT_ONLY_TITLE_RE.search(title):
        m = _INFANT_ONLY_TITLE_RE.search(title)
        reasons.append(f"infant_cohort_title:{m.group(0).lower() if m else ''}")

    # Hard reject neuromodulation stimulation trials (tDCS/rTMS/tACS)
    if _NEUROMOD_STIM_TITLE_RE.search(title):
        m = _NEUROMOD_STIM_TITLE_RE.search(title)
        reasons.append(f"neuromodulation_title:{m.group(0).lower() if m else ''}")

    # Also enforce existing RAG clinical noise filter (must pass with zero exclusion & zero penalty for sleep/epilepsy/animal)
    is_ex, mult, rag_reasons = classify_clinical_noise(rec, "")
    if is_ex or mult < 0.85:
        reasons.append(f"rag_noise:{rag_reasons}")

    return (len(reasons) == 0), reasons


def fetch_and_stage() -> dict[str, Any]:
    existing = [json.loads(l) for l in CORPUS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    existing_pmids = {str(r["pmid"]) for r in existing}

    pmid_to_tags: dict[str, list[str]] = {}
    query_stats: dict[str, int] = {}

    for tag, term, retmax in TARGETED_QUERIES:
        pmids = pubmed_esearch(term, retmax)
        query_stats[tag] = len(pmids)
        for pid in pmids:
            if pid not in existing_pmids:
                pmid_to_tags.setdefault(pid, [])
                if tag not in pmid_to_tags[pid]:
                    pmid_to_tags[pid].append(tag)
        time.sleep(0.4)

    new_pmids = list(pmid_to_tags.keys())
    fetched = pubmed_efetch_xml(new_pmids)

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for rec in fetched:
        rec["query_tag"] = "+".join(pmid_to_tags.get(rec["pmid"], ["TASK_SUPPLEMENT"]))
        ok, reasons = audit_candidate(rec)
        if ok:
            blob = f"{rec['title']} {rec['full_abstract']}"
            rec["relevant_dimensions"] = infer_relevant_dimensions(blob)
            rec["search_text"] = f"{rec['title']} {rec['full_abstract'][:1200]}"
            accepted.append(rec)
        else:
            rejected.append(
                {
                    "pmid": rec["pmid"],
                    "year": rec["year"],
                    "query_tag": rec["query_tag"],
                    "title": rec["title"],
                    "reject_reasons": reasons,
                }
            )

    # Sort accepted by query priority & newest year first
    accepted.sort(key=lambda r: (r["query_tag"], -int(r["year"] or 0), r["pmid"]))

    payload = {
        "existing_count": len(existing),
        "query_hit_counts": query_stats,
        "new_unique_pmids_fetched": len(fetched),
        "stage1_accepted_count": len(accepted),
        "stage1_rejected_count": len(rejected),
        "accepted": accepted,
        "rejected": rejected,
    }
    STAGING_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def merge_audited_candidates(exclude_pmids: set[str] | None = None) -> dict[str, Any]:
    """Merge audited staging candidates into the local PubMed JSONL corpus (deduplicated)."""
    exclude_pmids = exclude_pmids or set()
    staging = json.loads(STAGING_PATH.read_text(encoding="utf-8"))
    existing = [json.loads(l) for l in CORPUS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    existing_pmids = {str(r["pmid"]) for r in existing}

    to_add: list[dict[str, Any]] = []
    for rec in staging["accepted"]:
        pid = str(rec["pmid"])
        if pid in existing_pmids or pid in exclude_pmids:
            continue
        clean_rec = {
            "ref_id": rec["ref_id"],
            "pmid": pid,
            "title": rec["title"],
            "journal": rec["journal"],
            "year": rec["year"],
            "doi": rec["doi"],
            "query_tag": rec["query_tag"],
            "relevant_dimensions": rec["relevant_dimensions"],
            "key_evidence_summary": rec["key_evidence_summary"],
            "search_text": rec["search_text"],
        }
        to_add.append(clean_rec)
        existing_pmids.add(pid)

    merged = existing + to_add
    with CORPUS_PATH.open("w", encoding="utf-8") as fh:
        for r in merged:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "before_count": len(existing),
        "added_count": len(to_add),
        "after_count": len(merged),
        "excluded_by_manual_audit": sorted(exclude_pmids),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", action="store_true", help="Fetch and run Stage-1 anti-noise audit to staging file.")
    parser.add_argument("--merge", action="store_true", help="Merge audited candidates into corpus JSONL.")
    parser.add_argument("--exclude", type=str, default="", help="Comma-separated PMIDs rejected during manual review.")
    args = parser.parse_args()

    if args.stage:
        res = fetch_and_stage()
        print(
            f"Staged: fetched={res['new_unique_pmids_fetched']}, "
            f"stage1_accepted={res['stage1_accepted_count']}, stage1_rejected={res['stage1_rejected_count']}"
        )
        print("Query hits:", res["query_hit_counts"])
    elif args.merge:
        excl = {x.strip() for x in args.exclude.split(",") if x.strip()}
        res = merge_audited_candidates(excl)
        print("Merged:", json.dumps(res, ensure_ascii=False, indent=2))
