"""Local Hybrid RAG over curated ASD-EEG PubMed knowledge units + home guidance cards.

Architecture (Work Point 1 Clinical RAG):
  1. Domain-aware clinical noise filtering (excludes/penalizes irrelevant sleep-EEG,
     epilepsy-primary, animal-model, and off-target disorder papers unless queried).
  2. Dual-path retrieval:
       - Sparse path: BM25Okapi Top-20 (TF-IDF preserved for `tfidf_only` baseline ablation).
       - Dense path: Local BGE Bi-Encoder (`BAAI/bge-base-en-v1.5`) Top-20 using cached
         `.npy` corpus embeddings (auto-computed on RTX 4060 CUDA GPU when available).
  3. Reciprocal Rank Fusion (RRF, k=60) -> Top-20 unified candidates.
  4. Local Cross-Encoder Reranker (`BAAI/bge-reranker-base`) fine-grained scoring.
  5. Active-dimension diversity quota selection -> Top-K grounded `KnowledgeReference` list.
  6. Exact `ref_id` provenance lookup API (`get_reference_by_id` / `get_references_by_ids`)
     for downstream Work Point 2 verification.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.agents.schemas import KnowledgeReference


SENIOR_PAPER_CSV = Path(r"D:\Profession\Programs\autodl_latest_data\KG\knowledgegraph_rag\entity\paper\paper.csv")
SENIOR_UNIT_CSV = Path(r"D:\Profession\Programs\autodl_latest_data\KG\knowledgegraph_rag\entity\paper\paper_processed_unit.csv")
HOME_CARDS_PATH = Path(__file__).resolve().parent / "home_guidance_cards.json"

DEFAULT_DENSE_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
LOCAL_MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
BGE_EN_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def resolve_local_or_hf_model(model_name: str) -> str:
    """Prefer local offline model folder under `<project>/models/<basename>` when present."""
    p = Path(model_name)
    if p.exists():
        return str(p)
    short = model_name.split("/")[-1]
    local_dir = LOCAL_MODELS_DIR / short
    if local_dir.exists() and (local_dir / "config.json").exists():
        return str(local_dir)
    return model_name

RetrievalMode = Literal["tfidf_only", "hybrid_no_rerank", "hybrid_rerank"]

# Complete 6-dimension keyword dictionary covering Rest, R1, R2, and R3 paradigms
DIMENSION_KEYWORDS: dict[str, tuple[str, ...]] = {
    "sustained_attention": (
        "attention",
        "vigilance",
        "tbr",
        "theta/beta",
        "theta beta",
        "theta",
        "alpha",
        "arousal",
        "cpt",
        "omission",
    ),
    "perceptual_efficiency": (
        "p300",
        "p3b",
        "erp",
        "visual",
        "perceptual",
        "processing speed",
        "reaction time",
        "oddball",
        "theta",
        "alpha",
    ),
    "cognitive_motor_integration": (
        "motor",
        "mu rhythm",
        "beta",
        "executive",
        "inhibition",
        "cognitive control",
        "frontal midline",
        "erd",
        "game",
        "serious game",
        "praxis",
        "go/no-go",
    ),
    "functional_coordination": (
        "connectivity",
        "wpli",
        "dwpli",
        "coherence",
        "synchronization",
        "network",
        "frontoparietal",
        "variability",
        "consistency",
        "inter-trial",
        "phase",
    ),
    "gross_motor_laterality": (
        "motor imitation",
        "hand imitation",
        "gross motor",
        "laterality",
        "lateralization",
        "asymmetry",
        "hemispheric",
        "contralateral",
        "mu suppression",
        "mu rhythm",
        "mu attenuation",
        "sensorimotor",
        "mirror neuron",
        "action observation",
        "action execution",
        "motor imagery",
        "praxis",
        "c3",
        "c4",
    ),
    "resting_baseline": (
        "resting-state",
        "resting state",
        "eyes open",
        "eyes closed",
        "baseline eeg",
        "spontaneous eeg",
        "power spectral",
        "alpha peak",
        "individual alpha frequency",
        "iaf",
        "spectral power",
        "background eeg",
        "qeeg",
        "quantitative eeg",
    ),
}

# Clinical noise regexes for filtering papers irrelevant to awake ASD cognitive-motor/resting assessment
_SLEEP_TITLE_RE = re.compile(
    r"\b(sleep|spindle\w*|non-rem|nrem|rem\s+sleep|polysomnograph\w*|nocturnal|insomnia|sleep-wake|sleep\s+deprivation|sleep\s+onset)\b",
    re.IGNORECASE,
)
_SLEEP_BODY_RE = re.compile(
    r"\b(sleep\s+eeg|slow-spindle|sleep\s+spindle|non-rem\s+sleep|polysomnograph\w*|sleep\s+deprivation|sleep\s+onset|nocturnal\s+eeg)\b",
    re.IGNORECASE,
)
_EPILEPSY_TITLE_RE = re.compile(
    r"\b(epilep\w*|seizure\w*|interictal|ictal|lennox-gastaut|west\s+syndrome|antiepileptic|dravet|landau-kleffner|status\s+epilepticus|chapeau\s+de\s+gendarme)\b",
    re.IGNORECASE,
)
_EPILEPSY_BODY_RE = re.compile(
    r"\b(epileptiform|seizure\s+detection|interictal\s+epileptiform|antiepileptic|ictal\s+eeg|epileptic\s+encephalopath\w*)\b",
    re.IGNORECASE,
)
_ANIMAL_MODEL_RE = re.compile(
    r"\b(rat\s+model|mouse\s+model|mice|rodent\w*|murine|zebrafish|macaque\w*|valproic\s+acid\s+model|btbr\s+mice|shank3\s+mice|mutant\s+dogs?|rats\b)\b",
    re.IGNORECASE,
)
_OFFTARGET_DISEASE_TITLE_RE = re.compile(
    r"\b(kawasaki|alzheimer\w*|parkinson\w*|schizophren\w*|dementia|stroke|migraine|tinnitus|major\s+depress\w*|bipolar\s+disorder|multiple\s+sclerosis|huntington|glioma|brain\s+tumor)\b",
    re.IGNORECASE,
)
_PHARMA_TRIAL_TITLE_RE = re.compile(
    r"\b(cannabidiol|cannabis|cbd|bumetanide|oxytocin|arbaclofen|memantine|risperidone|aripiprazole|suramin|"
    r"balovaptan|vasopressin|spg601|methylphenidate|atomoxetine|guanfacine|sulforaphane|melatonin|"
    r"folinic\s+acid|leucovorin|probiotic\w*|microbiota|blood\s+metabolite\w*|ketamine|baclofen|"
    r"serotonin\s+1a|nlx-101|pharmacolog\w*|antipsychotic\w*)\b",
    re.IGNORECASE,
)
_SYNDROMIC_TITLE_RE = re.compile(
    r"\b(fragile\s*x|\bfxs\b|rett\s+syndrome|tuberous\s+sclerosis|angelman|phelan-mcdermid|"
    r"dup15q|syngap1|shank3|scn2a|cdkl5|dyrk1a|down\s+syndrome|williams\s+syndrome|prader-willi|22q11)\b",
    re.IGNORECASE,
)
_ASD_MENTION_RE = re.compile(r"\b(autis\w*|asd)\b", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-/][a-z0-9]+)*|[\u4e00-\u9fff]+", re.IGNORECASE)
_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were", "have", "has",
    "had", "not", "but", "can", "into", "between", "during", "using", "based", "study", "analysis",
    "results", "showed", "compared", "than", "also", "more", "less", "high", "low", "may", "our",
    "their", "its", "these", "those", "which", "who", "when", "where", "while", "both", "all",
}


def _clean_str(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    s = str(val).strip()
    return "" if s.lower() == "nan" else s


def _tokenize_for_bm25(text: str) -> list[str]:
    tokens = [t.lower() for t in _TOKEN_RE.findall(text)]
    return [t for t in tokens if len(t) > 1 and t not in _STOPWORDS]


def infer_relevant_dimensions(text_blob: str) -> list[str]:
    """Infer all matching capability dimensions across Rest/R1/R2/R3 from lowercased text."""
    low = text_blob.lower()
    dims = [dim for dim, kws in DIMENSION_KEYWORDS.items() if any(kw in low for kw in kws)]
    return dims or ["sustained_attention"]


def classify_clinical_noise(
    rec: dict[str, Any],
    query_blob_lower: str = "",
) -> tuple[bool, float, list[str]]:
    """Evaluate whether a PubMed record is clinical noise for awake ASD game/resting EEG assessment.

    Returns:
        (is_excluded, penalty_multiplier_in_0_to_1, reasons)
    """
    title = rec.get("title", "")
    summary = rec.get("key_evidence_summary", "")
    body = f"{title} {summary}"
    reasons: list[str] = []

    query_wants_sleep = bool(re.search(r"\b(sleep|spindle|insomnia|nrem|polysomnograph)\b", query_blob_lower))
    query_wants_epilepsy = bool(re.search(r"\b(epilep|seizure|ictal|interictal)\b", query_blob_lower))
    query_wants_animal = bool(re.search(r"\b(mouse|mice|rat|rodent|animal)\b", query_blob_lower))
    query_wants_pharma = bool(re.search(r"\b(drug|medication|pharmac|cannabidiol|oxytocin|probiotic|memantine)\b", query_blob_lower))
    query_wants_syndromic = bool(re.search(r"\b(fragile\s*x|fxs|rett|tuberous\s+sclerosis|syngap1|shank3|scn2a|phelan)\b", query_blob_lower))

    # 1. Sleep EEG noise
    if not query_wants_sleep:
        if _SLEEP_TITLE_RE.search(title):
            reasons.append("sleep_title")
            return True, 0.0, reasons
        if _SLEEP_BODY_RE.search(summary):
            reasons.append("sleep_body")

    # 2. Epilepsy / seizure primary noise
    if not query_wants_epilepsy:
        if _EPILEPSY_TITLE_RE.search(title):
            reasons.append("epilepsy_title")
            return True, 0.0, reasons
        if _EPILEPSY_BODY_RE.search(summary):
            reasons.append("epilepsy_body")

    # 3. Animal models (we assess human children)
    if not query_wants_animal and _ANIMAL_MODEL_RE.search(title):
        reasons.append("animal_model_title")
        return True, 0.0, reasons

    # 4. Off-target non-ASD primary clinical disorder in title (e.g., Kawasaki disease, Alzheimer's)
    has_asd_in_title = bool(_ASD_MENTION_RE.search(title))
    if not has_asd_in_title and _OFFTARGET_DISEASE_TITLE_RE.search(title):
        reasons.append("offtarget_disease_title")
        return True, 0.0, reasons

    # 5. Pharmacological / drug / supplement trial noise (irrelevant to non-drug game EEG assessment)
    if not query_wants_pharma and _PHARMA_TRIAL_TITLE_RE.search(title):
        reasons.append("pharma_trial_title")
        return True, 0.0, reasons

    # 6. Monogenic / syndromic primary disorder noise (e.g., Fragile X, Tuberous Sclerosis, SYNGAP1)
    if not query_wants_syndromic and _SYNDROMIC_TITLE_RE.search(title):
        reasons.append("syndromic_disorder_title")
        return True, 0.0, reasons

    # Soft de-weighting for secondary mentions or non-ASD title focus
    multiplier = 1.0
    if "sleep_body" in reasons:
        multiplier *= 0.45
    if "epilepsy_body" in reasons:
        multiplier *= 0.50
    if not has_asd_in_title:
        # Still allow methodological EEG papers (e.g. Mu rhythm separation) or ADHD+ASD studies,
        # but mildly prefer papers explicitly centering on ASD in the title.
        multiplier *= 0.88
    if _ANIMAL_MODEL_RE.search(summary) and not query_wants_animal:
        reasons.append("animal_model_body")
        multiplier *= 0.60

    return False, multiplier, reasons


def build_curated_pubmed_corpus(
    out_jsonl_path: str | Path,
    paper_csv: Path = SENIOR_PAPER_CSV,
    unit_csv: Path = SENIOR_UNIT_CSV,
) -> list[dict[str, Any]]:
    """Filter high-purity ASD + EEG/cognitive/motor/intervention PubMed units into a compact local JSONL."""
    out_p = Path(out_jsonl_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    df_raw = pd.read_csv(paper_csv)
    df_unit = pd.read_csv(unit_csv)
    df_raw["id"] = df_raw["id"].astype(str)
    df_unit["id"] = df_unit["id"].astype(str)

    merged = df_unit.merge(
        df_raw[["id", "title", "authors", "journal", "year", "doi", "url", "query_tag"]],
        on="id",
        how="left",
        suffixes=("", "_raw"),
    )

    curated: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for _, r in merged.iterrows():
        pmid = _clean_str(r.get("id"))
        if not pmid or pmid in seen_ids:
            continue

        qtag = _clean_str(r.get("query_tag"))
        title = _clean_str(r.get("title"))
        disorder = _clean_str(r.get("Disorder"))
        findings = _clean_str(r.get("KeyFindings"))
        conclusion = _clean_str(r.get("MainConclusion"))
        significance = _clean_str(r.get("ApplicationOrSignificance"))
        modalities = _clean_str(r.get("UsedModalities"))
        methods = _clean_str(r.get("KeyMethods"))
        journal = _clean_str(r.get("journal")) or _clean_str(r.get("journal_raw"))
        year = _clean_str(r.get("year")) or _clean_str(r.get("year_raw"))
        doi = _clean_str(r.get("doi"))

        if not title or (not findings and not conclusion):
            continue

        blob = " ".join([title, disorder, modalities, methods, findings, conclusion, significance]).lower()

        has_asd = bool(_ASD_MENTION_RE.search(blob))
        has_domain_signal = bool(
            re.search(
                r"\b(eeg|electroencephalog\w*|erp|p300|theta|alpha|beta|mu rhythm|connectivity|wpli|coherence|attention|motor|executive|reaction time|game|serious game|neurofeedback|intervention|resting-state|laterality)\b",
                blob,
            )
        )
        if not (has_asd and has_domain_signal):
            continue
        if qtag != "EEG_ASD" and not re.search(
            r"\b(eeg|electroencephalog\w*|erp|p300|connectivity|motor|executive|resting-state)\b", blob
        ):
            continue

        rel_dims = infer_relevant_dimensions(blob)

        summary_parts = [p for p in [findings, conclusion] if p]
        summary_text = " ".join(summary_parts)
        if len(summary_text) > 480:
            summary_text = summary_text[:477] + "..."

        rec = {
            "ref_id": f"Ref-PMID_{pmid}",
            "pmid": pmid,
            "title": title,
            "journal": journal,
            "year": year,
            "doi": doi,
            "query_tag": qtag,
            "relevant_dimensions": rel_dims,
            "key_evidence_summary": summary_text,
            "search_text": f"{title} {modalities} {methods} {findings} {conclusion} {significance}",
        }
        curated.append(rec)
        seen_ids.add(pmid)

    with out_p.open("w", encoding="utf-8") as fh:
        for rec in curated:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return curated


def _corpus_fingerprint(records: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for r in records:
        h.update(str(r.get("ref_id", "")).encode("utf-8"))
        h.update(b"|")
        h.update(str(r.get("title", "")).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _doc_text_for_neural(rec: dict[str, Any]) -> str:
    """Compact high-signal document text for BGE bi-encoder and cross-encoder (fits 512 tokens cleanly)."""
    title = rec.get("title", "")
    summary = rec.get("key_evidence_summary", "")
    dims = ", ".join(rec.get("relevant_dimensions", []))
    return f"Title: {title}\nFindings: {summary}\nDomains: {dims}"


class ClinicalKnowledgeRetriever:
    """Hybrid Sparse (BM25/TF-IDF) + Dense (BGE) + RRF + Cross-Encoder Reranker over ASD-EEG PubMed & Home Cards."""

    def __init__(
        self,
        corpus_jsonl_path: str | Path,
        default_mode: RetrievalMode = "hybrid_rerank",
        dense_model_name: str = DEFAULT_DENSE_MODEL,
        reranker_model_name: str = DEFAULT_RERANKER_MODEL,
        embeddings_cache_path: str | Path | None = None,
        device: str = "auto",
        hf_mirror_fallback: bool = True,
    ) -> None:
        self.corpus_path = Path(corpus_jsonl_path)
        if not self.corpus_path.exists():
            build_curated_pubmed_corpus(self.corpus_path)

        self.default_mode: RetrievalMode = default_mode
        self.dense_model_name = dense_model_name
        self.reranker_model_name = reranker_model_name
        self.device = _resolve_device(device)
        self.hf_mirror_fallback = hf_mirror_fallback

        if embeddings_cache_path is not None:
            self.embeddings_cache_path = Path(embeddings_cache_path)
        else:
            safe_slug = re.sub(r"[^a-zA-Z0-9]+", "_", dense_model_name).strip("_").lower()
            self.embeddings_cache_path = self.corpus_path.parent / f"{self.corpus_path.stem}_{safe_slug}_embeddings.npy"
        self.embeddings_meta_path = self.embeddings_cache_path.with_suffix(".meta.json")

        # Load PubMed records & dynamically refresh 6-dimension tags (adds R1 gross_motor_laterality & Rest resting_baseline)
        raw_records: list[dict[str, Any]] = [
            json.loads(line)
            for line in self.corpus_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.records: list[dict[str, Any]] = []
        self._ref_index: dict[str, dict[str, Any]] = {}
        for rec in raw_records:
            blob = f"{rec.get('title', '')} {rec.get('search_text', '')} {rec.get('key_evidence_summary', '')}"
            merged_dims = list(dict.fromkeys([*rec.get("relevant_dimensions", []), *infer_relevant_dimensions(blob)]))
            rec["relevant_dimensions"] = merged_dims
            self.records.append(rec)
            self._ref_index[rec["ref_id"]] = {**rec, "source_type": "pubmed_literature"}

        self.home_cards: list[dict[str, Any]] = json.loads(HOME_CARDS_PATH.read_text(encoding="utf-8"))
        for card in self.home_cards:
            self._ref_index[card["ref_id"]] = {**card, "source_type": "home_guidance"}

        self._corpus_hash = _corpus_fingerprint(self.records)

        # Sparse indexes: TF-IDF (for exact tfidf_only baseline) + BM25Okapi (for hybrid sparse path)
        texts = [r["search_text"] for r in self.records]
        self._vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=15000,
            sublinear_tf=True,
        )
        self._matrix = self._vectorizer.fit_transform(texts) if texts else None

        self._bm25_corpus = [_tokenize_for_bm25(t) for t in texts]
        self._bm25 = BM25Okapi(self._bm25_corpus) if self._bm25_corpus else None

        # Lazy-loaded neural components & cached dense matrix
        self._dense_tokenizer: Any = None
        self._dense_model: Any = None
        self._rerank_tokenizer: Any = None
        self._rerank_model: Any = None
        self._dense_embeddings: np.ndarray | None = None

    # ------------------------------------------------------------------
    # Exact ref_id provenance lookup API (for Work Point 2 Verifier & UI)
    # ------------------------------------------------------------------
    def get_reference_by_id(self, ref_id: str) -> dict[str, Any] | None:
        """Exact O(1) lookup of full PubMed or home-guidance record by ref_id (e.g. 'Ref-PMID_27299750')."""
        rec = self._ref_index.get(ref_id.strip())
        return dict(rec) if rec is not None else None

    def get_references_by_ids(self, ref_ids: list[str]) -> dict[str, dict[str, Any]]:
        """Batch lookup of multiple ref_ids; returns mapping for all found IDs."""
        out: dict[str, dict[str, Any]] = {}
        for rid in ref_ids:
            rec = self.get_reference_by_id(rid)
            if rec is not None:
                out[rid] = rec
        return out

    def get_knowledge_reference_by_id(self, ref_id: str) -> KnowledgeReference | None:
        """Return a typed KnowledgeReference object for any valid ref_id."""
        rec = self.get_reference_by_id(ref_id)
        if rec is None:
            return None
        if rec["source_type"] == "home_guidance":
            return KnowledgeReference(
                ref_id=rec["ref_id"],
                source_type="home_guidance",
                title=rec["title"],
                citation_meta=rec["citation_meta"],
                relevant_dimensions=rec.get("relevant_dimensions", []),
                key_evidence_summary=rec["key_evidence_summary"],
                relevance_score=1.0,
            )
        return self._record_to_knowledge_ref(rec, score=1.0)

    def _record_to_knowledge_ref(self, rec: dict[str, Any], score: float) -> KnowledgeReference:
        meta_parts = [
            p
            for p in [rec.get("journal"), rec.get("year"), f"DOI:{rec['doi']}" if rec.get("doi") else ""]
            if p
        ]
        return KnowledgeReference(
            ref_id=rec["ref_id"],
            source_type="pubmed_literature",
            title=rec["title"],
            citation_meta=", ".join(meta_parts) or f"PMID:{rec['pmid']}",
            relevant_dimensions=rec.get("relevant_dimensions", []),
            key_evidence_summary=rec["key_evidence_summary"],
            relevance_score=round(float(score), 4),
        )

    # ------------------------------------------------------------------
    # Neural model loading & cached dense embedding index
    # ------------------------------------------------------------------
    def _configure_hf_env(self) -> None:
        # Respect user-configured HF_ENDPOINT; default to official huggingface.co
        return None

    def _ensure_dense_model(self) -> None:
        if self._dense_model is not None:
            return
        self._configure_hf_env()
        from transformers import AutoModel, AutoTokenizer

        model_src = resolve_local_or_hf_model(self.dense_model_name)
        self._dense_tokenizer = AutoTokenizer.from_pretrained(model_src)
        self._dense_model = AutoModel.from_pretrained(model_src)
        self._dense_model.eval()
        self._dense_model.to(self.device)

    def _ensure_reranker_model(self) -> None:
        if self._rerank_model is not None:
            return
        self._configure_hf_env()
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model_src = resolve_local_or_hf_model(self.reranker_model_name)
        self._rerank_tokenizer = AutoTokenizer.from_pretrained(model_src)
        self._rerank_model = AutoModelForSequenceClassification.from_pretrained(model_src)
        self._rerank_model.eval()
        self._rerank_model.to(self.device)

    def _encode_texts(self, texts: list[str], batch_size: int = 64, max_length: int = 384) -> np.ndarray:
        self._ensure_dense_model()
        import torch

        all_vecs: list[np.ndarray] = []
        use_fp16 = self.device.startswith("cuda")
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                encoded = self._dense_tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(self.device) for k, v in encoded.items()}
                if use_fp16:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        out = self._dense_model(**encoded)
                else:
                    out = self._dense_model(**encoded)
                # BGE uses normalized [CLS] pooling
                cls_emb = out.last_hidden_state[:, 0]
                cls_emb = torch.nn.functional.normalize(cls_emb.float(), p=2, dim=-1)
                all_vecs.append(cls_emb.cpu().numpy().astype(np.float32))
        return np.vstack(all_vecs) if all_vecs else np.empty((0, 0), dtype=np.float32)

    def build_or_load_dense_embeddings(self, force_rebuild: bool = False, batch_size: int = 64) -> np.ndarray:
        """Load cached `.npy` corpus embeddings or compute & persist them using local BGE model."""
        if self._dense_embeddings is not None and not force_rebuild:
            return self._dense_embeddings

        if not force_rebuild and self.embeddings_cache_path.exists() and self.embeddings_meta_path.exists():
            try:
                meta = json.loads(self.embeddings_meta_path.read_text(encoding="utf-8"))
                if (
                    meta.get("model_name") == self.dense_model_name
                    and meta.get("corpus_hash") == self._corpus_hash
                    and int(meta.get("n_docs", -1)) == len(self.records)
                ):
                    arr = np.load(self.embeddings_cache_path)
                    if arr.shape[0] == len(self.records):
                        self._dense_embeddings = arr.astype(np.float32, copy=False)
                        return self._dense_embeddings
            except Exception:
                pass

        doc_texts = [_doc_text_for_neural(r) for r in self.records]
        arr = self._encode_texts(doc_texts, batch_size=batch_size, max_length=384)
        self.embeddings_cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(self.embeddings_cache_path, arr)
        meta = {
            "model_name": self.dense_model_name,
            "corpus_hash": self._corpus_hash,
            "n_docs": int(arr.shape[0]),
            "dim": int(arr.shape[1]) if arr.ndim == 2 else 0,
            "device_used": self.device,
        }
        self.embeddings_meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        self._dense_embeddings = arr
        return arr

    def _score_cross_encoder_pairs(
        self,
        pairs: list[tuple[str, str]],
        batch_size: int = 32,
        max_length: int = 384,
    ) -> np.ndarray:
        self._ensure_reranker_model()
        import torch

        scores: list[np.ndarray] = []
        use_fp16 = self.device.startswith("cuda")
        with torch.no_grad():
            for i in range(0, len(pairs), batch_size):
                batch = pairs[i : i + batch_size]
                q_batch = [p[0] for p in batch]
                d_batch = [p[1] for p in batch]
                encoded = self._rerank_tokenizer(
                    q_batch,
                    d_batch,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(self.device) for k, v in encoded.items()}
                if use_fp16:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        logits = self._rerank_model(**encoded).logits
                else:
                    logits = self._rerank_model(**encoded).logits
                logits_1d = logits.float().view(-1)
                # Temperature-scaled sigmoid (T=2.5) prevents saturation for high MS-MARCO logits (+4..+9)
                probs = torch.sigmoid(logits_1d / 2.5).cpu().numpy()
                scores.append(probs)
        return np.concatenate(scores) if scores else np.empty((0,), dtype=np.float32)

    # ------------------------------------------------------------------
    # Retrieval stages (Sparse, Dense, RRF, Cross-Encoder, Diversity Quota)
    # ------------------------------------------------------------------
    def _build_noise_masks(
        self,
        queries: list[str],
        filter_clinical_noise: bool,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        n = len(self.records)
        if not filter_clinical_noise:
            return np.zeros(n, dtype=bool), np.ones(n, dtype=np.float32), 0

        q_blob = " ".join(queries).lower()
        excluded = np.zeros(n, dtype=bool)
        multipliers = np.ones(n, dtype=np.float32)
        for i, rec in enumerate(self.records):
            is_ex, mult, _ = classify_clinical_noise(rec, q_blob)
            excluded[i] = is_ex
            multipliers[i] = mult
        return excluded, multipliers, int(np.sum(excluded))

    def _sparse_bm25_matrix(self, queries: list[str]) -> np.ndarray:
        """Compute per-query normalized BM25 scores of shape (n_queries, n_docs)."""
        assert self._bm25 is not None
        n = len(self.records)
        per_q = np.zeros((len(queries), n), dtype=np.float32)
        for qi, q in enumerate(queries):
            q_toks = _tokenize_for_bm25(q)
            if not q_toks:
                continue
            sc = np.asarray(self._bm25.get_scores(q_toks), dtype=np.float32)
            mx = float(np.max(sc)) if sc.size else 0.0
            if mx > 1e-8:
                sc = sc / mx
            per_q[qi] = sc
        return per_q

    def _dense_bge_matrix(self, queries: list[str]) -> np.ndarray:
        """Compute per-query BGE cosine similarities of shape (n_queries, n_docs)."""
        doc_embs = self.build_or_load_dense_embeddings()
        instr_queries = [f"{BGE_EN_QUERY_INSTRUCTION}{q}" for q in queries]
        q_embs = self._encode_texts(instr_queries, batch_size=16, max_length=128)
        return np.matmul(q_embs, doc_embs.T)

    @staticmethod
    def _round_robin_top_k(
        per_query_scores: np.ndarray,
        excluded_mask: np.ndarray,
        noise_mult: np.ndarray,
        recall_k: int,
    ) -> list[int]:
        """Collect Top-recall_k docs ensuring every query contributes its strongest hits fairly."""
        n_q = per_query_scores.shape[0]
        adjusted = np.where(excluded_mask[None, :], -1e9, per_query_scores * noise_mult[None, :])
        per_q_sorted = [
            [int(i) for i in np.argsort(adjusted[qi])[::-1] if not excluded_mask[int(i)]]
            for qi in range(n_q)
        ]
        selected: list[int] = []
        seen: set[int] = set()
        ptr = [0] * n_q
        while len(selected) < recall_k:
            added_any = False
            for qi in range(n_q):
                if len(selected) >= recall_k:
                    break
                while ptr[qi] < len(per_q_sorted[qi]):
                    cand = per_q_sorted[qi][ptr[qi]]
                    ptr[qi] += 1
                    if cand not in seen:
                        seen.add(cand)
                        selected.append(cand)
                        added_any = True
                        break
            if not added_any:
                break
        return selected

    def _select_with_dimension_diversity(
        self,
        candidate_indices: list[int],
        score_map: dict[int, float],
        target_dimensions: list[str] | None,
        top_k: int,
        per_query_doc_scores: dict[int, dict[int, float]] | None = None,
    ) -> list[KnowledgeReference]:
        """Select Top-K deduplicated papers balancing query specificity and active-dimension coverage."""
        active_dims = [d for d in (target_dimensions or []) if d != "signal_quality"]
        ordered = sorted(candidate_indices, key=lambda idx: score_map[idx], reverse=True)

        selected_indices: list[int] = []
        used_titles: set[str] = set()
        used_idx: set[int] = set()
        covered_dims: set[str] = set()

        def _try_add(idx: int) -> bool:
            if idx in used_idx:
                return False
            rec = self.records[idx]
            t_norm = rec["title"].strip().lower()
            if t_norm in used_titles:
                return False
            selected_indices.append(idx)
            used_idx.add(idx)
            used_titles.add(t_norm)
            covered_dims.update(rec.get("relevant_dimensions", []))
            return True

        # Pass 1: If Cross-Encoder per-query scores are available, pick the #1 specialist paper for each query
        if per_query_doc_scores and top_k >= 2:
            # Order queries by their highest Cross-Encoder match score descending
            q_order = sorted(
                per_query_doc_scores.keys(),
                key=lambda qi: max(per_query_doc_scores[qi].values(), default=0.0),
                reverse=True,
            )
            for qi in q_order:
                if len(selected_indices) >= top_k:
                    break
                q_ranked = sorted(
                    per_query_doc_scores[qi].keys(),
                    key=lambda idx: per_query_doc_scores[qi][idx],
                    reverse=True,
                )
                for idx in q_ranked:
                    if per_query_doc_scores[qi][idx] < 0.35:
                        break
                    if _try_add(idx):
                        break

        # Pass 2: Guarantee every active capability dimension has >=1 covering paper
        if active_dims and top_k >= 2:
            for dim in active_dims:
                if len(selected_indices) >= top_k:
                    break
                if dim in covered_dims:
                    continue
                for idx in ordered:
                    if dim in self.records[idx].get("relevant_dimensions", []):
                        if _try_add(idx):
                            break

        # Pass 3: Fill remaining slots strictly by descending score
        for idx in ordered:
            if len(selected_indices) >= top_k:
                break
            _try_add(idx)

        selected_indices.sort(key=lambda idx: score_map[idx], reverse=True)
        return [self._record_to_knowledge_ref(self.records[idx], score_map[idx]) for idx in selected_indices]

    def retrieve_literature_with_diagnostics(
        self,
        queries: list[str],
        target_dimensions: list[str] | None = None,
        top_k: int = 6,
        mode: RetrievalMode | None = None,
        filter_clinical_noise: bool = True,
        recall_k: int = 20,
        rrf_k: int = 60,
    ) -> tuple[list[KnowledgeReference], dict[str, Any]]:
        """Run configurable retrieval pipeline and return both Top-K references and stage diagnostics."""
        if not self.records or self._matrix is None or not queries:
            return [], {"mode": mode or self.default_mode, "n_records": len(self.records)}

        active_mode: RetrievalMode = mode or self.default_mode
        dim_set = set(target_dimensions or []) - {"signal_quality"}
        excluded_mask, noise_mult, n_excluded = self._build_noise_masks(queries, filter_clinical_noise)

        # ---- Mode 1: Single-stage TF-IDF Baseline (Phase 2 compatibility & ablation) ----
        if active_mode == "tfidf_only":
            q_vecs = self._vectorizer.transform(queries)
            sims = cosine_similarity(q_vecs, self._matrix)
            scores = np.max(sims, axis=0).astype(np.float32)
            for i, rec in enumerate(self.records):
                if excluded_mask[i]:
                    scores[i] = -1.0
                    continue
                if rec.get("query_tag") == "EEG_ASD":
                    scores[i] += 0.03
                if dim_set and dim_set.intersection(rec.get("relevant_dimensions", [])):
                    scores[i] += 0.02
                scores[i] *= noise_mult[i]

            ranked_idx = [int(i) for i in np.argsort(scores)[::-1] if scores[int(i)] > 0][: max(top_k * 3, recall_k)]
            selected: list[KnowledgeReference] = []
            used_titles: set[str] = set()
            for idx in ranked_idx:
                if len(selected) >= top_k:
                    break
                rec = self.records[idx]
                t_norm = rec["title"].strip().lower()
                if t_norm in used_titles:
                    continue
                used_titles.add(t_norm)
                selected.append(self._record_to_knowledge_ref(rec, float(scores[idx])))
            return selected, {
                "mode": active_mode,
                "filter_clinical_noise": filter_clinical_noise,
                "n_excluded_noise": n_excluded,
                "device": self.device,
            }

        # ---- Mode 2 & 3: Sparse BM25 Top-20 + Dense BGE Top-20 -> RRF Top-20 ----
        sparse_mat = self._sparse_bm25_matrix(queries)
        dense_mat = self._dense_bge_matrix(queries)

        sparse_top = self._round_robin_top_k(sparse_mat, excluded_mask, noise_mult, recall_k=recall_k)
        dense_top = self._round_robin_top_k(dense_mat, excluded_mask, noise_mult, recall_k=recall_k)

        sparse_rank = {idx: rank + 1 for rank, idx in enumerate(sparse_top)}
        dense_rank = {idx: rank + 1 for rank, idx in enumerate(dense_top)}

        union_candidates = list(dict.fromkeys([*sparse_top, *dense_top]))
        rrf_scores: dict[int, float] = {}
        for idx in union_candidates:
            r_s = sparse_rank.get(idx)
            r_d = dense_rank.get(idx)
            val = (1.0 / (rrf_k + r_s) if r_s is not None else 0.0) + (1.0 / (rrf_k + r_d) if r_d is not None else 0.0)
            rec = self.records[idx]
            if rec.get("query_tag") == "EEG_ASD":
                val *= 1.04
            if dim_set and dim_set.intersection(rec.get("relevant_dimensions", [])):
                val *= 1.03
            rrf_scores[idx] = val

        rrf_top = sorted(union_candidates, key=lambda idx: rrf_scores[idx], reverse=True)[:recall_k]

        if active_mode == "hybrid_no_rerank":
            max_rrf = max((rrf_scores[i] for i in rrf_top), default=1.0) or 1.0
            norm_rrf = {i: rrf_scores[i] / max_rrf for i in rrf_top}
            refs = self._select_with_dimension_diversity(rrf_top, norm_rrf, target_dimensions, top_k=top_k)
            return refs, {
                "mode": active_mode,
                "filter_clinical_noise": filter_clinical_noise,
                "n_excluded_noise": n_excluded,
                "sparse_top_ids": [self.records[i]["ref_id"] for i in sparse_top[:10]],
                "dense_top_ids": [self.records[i]["ref_id"] for i in dense_top[:10]],
                "rrf_top_ids": [self.records[i]["ref_id"] for i in rrf_top[:10]],
                "device": self.device,
            }

        # ---- Mode 3: Cross-Encoder Reranker over RRF Top-20 ----
        pairs: list[tuple[str, str]] = []
        pair_meta: list[tuple[int, int]] = []  # (query_idx, doc_idx)
        doc_texts_map = {idx: _doc_text_for_neural(self.records[idx]) for idx in rrf_top}
        for qi, q in enumerate(queries):
            for idx in rrf_top:
                pairs.append((q, doc_texts_map[idx]))
                pair_meta.append((qi, idx))

        pair_probs = self._score_cross_encoder_pairs(pairs, batch_size=32, max_length=384)
        per_doc_ce: dict[int, list[float]] = {idx: [] for idx in rrf_top}
        per_query_doc_scores: dict[int, dict[int, float]] = {qi: {} for qi in range(len(queries))}
        for (qi, doc_idx), prob in zip(pair_meta, pair_probs):
            adj_p = float(prob) * float(noise_mult[doc_idx])
            per_doc_ce[doc_idx].append(adj_p)
            per_query_doc_scores[qi][doc_idx] = adj_p

        max_rrf = max((rrf_scores[i] for i in rrf_top), default=1.0) or 1.0
        final_scores: dict[int, float] = {}
        for idx in rrf_top:
            ce_vals = sorted(per_doc_ce[idx], reverse=True)
            best_ce = ce_vals[0] if ce_vals else 0.0
            top2_ce = float(np.mean(ce_vals[:2])) if ce_vals else 0.0
            rrf_norm = rrf_scores[idx] / max_rrf
            combined = 0.82 * best_ce + 0.08 * top2_ce + 0.10 * rrf_norm
            if self.records[idx].get("query_tag") == "EEG_ASD":
                combined = min(1.0, combined + 0.015)
            final_scores[idx] = combined

        refs = self._select_with_dimension_diversity(
            rrf_top,
            final_scores,
            target_dimensions,
            top_k=top_k,
            per_query_doc_scores=per_query_doc_scores,
        )
        return refs, {
            "mode": active_mode,
            "filter_clinical_noise": filter_clinical_noise,
            "n_excluded_noise": n_excluded,
            "sparse_top_ids": [self.records[i]["ref_id"] for i in sparse_top[:10]],
            "dense_top_ids": [self.records[i]["ref_id"] for i in dense_top[:10]],
            "rrf_top_ids": [self.records[i]["ref_id"] for i in rrf_top[:10]],
            "reranked_top_ids": [r.ref_id for r in refs],
            "device": self.device,
        }

    def retrieve_literature(
        self,
        queries: list[str],
        target_dimensions: list[str] | None = None,
        top_k: int = 6,
        mode: RetrievalMode | None = None,
        filter_clinical_noise: bool = True,
    ) -> list[KnowledgeReference]:
        """Retrieve top-K diverse PubMed papers grounded by PMID and DOI (backward-compatible API)."""
        refs, _ = self.retrieve_literature_with_diagnostics(
            queries=queries,
            target_dimensions=target_dimensions,
            top_k=top_k,
            mode=mode,
            filter_clinical_noise=filter_clinical_noise,
        )
        return refs

    def retrieve_home_guidance(
        self,
        focus_dimensions: list[str],
        include_low_qc_card: bool = False,
    ) -> list[KnowledgeReference]:
        """Select relevant warm Chinese parent-guidance cards matching active/focus dimensions."""
        dim_set = set(focus_dimensions)
        if include_low_qc_card:
            dim_set.add("signal_quality")

        out: list[KnowledgeReference] = []
        for card in self.home_cards:
            c_dims = set(card.get("relevant_dimensions", []))
            if c_dims.intersection(dim_set) or card["ref_id"] == "Ref-HOME_05":
                out.append(
                    KnowledgeReference(
                        ref_id=card["ref_id"],
                        source_type="home_guidance",
                        title=card["title"],
                        citation_meta=card["citation_meta"],
                        relevant_dimensions=card.get("relevant_dimensions", []),
                        key_evidence_summary=card["key_evidence_summary"],
                        relevance_score=1.0,
                    )
                )
        return out
