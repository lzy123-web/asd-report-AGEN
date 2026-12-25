"""Unit & integration tests for upgraded Hybrid RAG (BM25 + BGE Dense + RRF + Cross-Encoder + Noise Filter + ref_id lookup)."""

from __future__ import annotations

import json
from pathlib import Path

from src.knowledge_base.pubmed_rag import (
    ClinicalKnowledgeRetriever,
    classify_clinical_noise,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = PROJECT_ROOT / "outputs" / "phase2" / "asd_eeg_pubmed_corpus.jsonl"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "phase2" / "reports"


def test_dimension_coverage_includes_r1_and_rest_and_home_cards() -> None:
    """Corpus must dynamically tag R1 (gross_motor_laterality) and Rest (resting_baseline) papers & home cards."""
    retriever = ClinicalKnowledgeRetriever(CORPUS_PATH, default_mode="tfidf_only")
    assert len(retriever.records) >= 1135

    r1_docs = [r for r in retriever.records if "gross_motor_laterality" in r["relevant_dimensions"]]
    rest_docs = [r for r in retriever.records if "resting_baseline" in r["relevant_dimensions"]]
    assert len(r1_docs) >= 30, f"Expected >=30 R1 gross_motor_laterality papers, got {len(r1_docs)}"
    assert len(rest_docs) >= 50, f"Expected >=50 Rest resting_baseline papers, got {len(rest_docs)}"

    r1_home = {h.ref_id for h in retriever.retrieve_home_guidance(["gross_motor_laterality"])}
    rest_home = {h.ref_id for h in retriever.retrieve_home_guidance(["resting_baseline"])}
    assert "Ref-HOME_07" in r1_home
    assert "Ref-HOME_08" in rest_home


def test_exact_ref_id_provenance_lookup_api() -> None:
    """Work Point 2 Verifier must be able to look up any Ref-PMID_xxx or Ref-HOME_xx in O(1)."""
    retriever = ClinicalKnowledgeRetriever(CORPUS_PATH, default_mode="tfidf_only")

    pub = retriever.get_reference_by_id("Ref-PMID_27299750")
    assert pub is not None
    assert pub["source_type"] == "pubmed_literature"
    assert "P300" in pub["title"]
    assert pub["pmid"] == "27299750"

    home = retriever.get_reference_by_id("Ref-HOME_03")
    assert home is not None
    assert home["source_type"] == "home_guidance"

    assert retriever.get_reference_by_id("Ref-PMID_NONEXISTENT_999999") is None

    batch = retriever.get_references_by_ids(["Ref-PMID_27299750", "Ref-HOME_05", "Ref-FAKE_01"])
    assert set(batch.keys()) == {"Ref-PMID_27299750", "Ref-HOME_05"}

    typed = retriever.get_knowledge_reference_by_id("Ref-PMID_27299750")
    assert typed is not None
    assert typed.ref_id == "Ref-PMID_27299750"
    assert typed.source_type == "pubmed_literature"


def test_clinical_noise_filter_blocks_sleep_epilepsy_kawasaki_unless_queried() -> None:
    """Sleep EEG, epilepsy-primary, and off-target disorder papers must be excluded for awake cognitive-motor queries."""
    retriever = ClinicalKnowledgeRetriever(CORPUS_PATH, default_mode="tfidf_only")

    sleep_rec = retriever.get_reference_by_id("Ref-PMID_31204192")  # slow-spindle sleep EEG
    nrem_rec = retriever.get_reference_by_id("Ref-PMID_29971757")  # non-REM sleep EEG
    kd_rec = retriever.get_reference_by_id("Ref-PMID_36680389")  # Kawasaki disease
    cbd_rec = retriever.get_reference_by_id("Ref-PMID_41378349")  # Cannabidiol drug metabolite trial
    fxs_rec = retriever.get_reference_by_id("Ref-PMID_41051455")  # Fragile X syndrome
    dog_rec = retriever.get_reference_by_id("Ref-PMID_39257367")  # Shank3 mutant dogs
    assert sleep_rec and nrem_rec and kd_rec and cbd_rec and fxs_rec and dog_rec

    for rec in (sleep_rec, nrem_rec, kd_rec, cbd_rec, fxs_rec, dog_rec):
        is_ex, mult, _ = classify_clinical_noise(rec, "autism cognitive-motor attention p300 eeg")
        assert is_ex is True and mult == 0.0

    # If a query explicitly asks about sleep, sleep papers are NOT hard-excluded
    is_ex_sleep, _, _ = classify_clinical_noise(sleep_rec, "autism sleep spindle eeg")
    assert is_ex_sleep is False


def test_hybrid_rerank_pipeline_and_ablation_modes_on_noisy_stress_case() -> None:
    """Verify cached .npy dense embeddings, all 3 ablation modes, zero sleep/epilepsy noise, and dimension diversity."""
    retriever = ClinicalKnowledgeRetriever(CORPUS_PATH, default_mode="hybrid_rerank")
    assert retriever.embeddings_cache_path.exists(), "Dense BGE .npy cache must exist"
    embs = retriever.build_or_load_dense_embeddings()
    assert embs.shape[0] == len(retriever.records)
    assert embs.shape[1] >= 384

    trace = json.loads((REPORTS_DIR / "DEMO_NOISY_STRESS_01_agent_trace.json").read_text(encoding="utf-8"))
    queries = trace["knowledge_pack"]["queries_used"]
    active_dims = [d["dimension_key"] for d in trace["qc_scope_brief"]["active_dimension_directives"]]

    # 1. All 3 controllable ablation modes must execute cleanly and return 6 unique grounded refs
    for mode in ("tfidf_only", "hybrid_no_rerank", "hybrid_rerank"):
        refs, diag = retriever.retrieve_literature_with_diagnostics(
            queries=queries,
            target_dimensions=active_dims,
            top_k=6,
            mode=mode,  # type: ignore[arg-type]
            filter_clinical_noise=True,
        )
        assert len(refs) == 6
        assert diag["mode"] == mode
        assert len({r.ref_id for r in refs}) == 6
        # Must eliminate the notorious sleep-spindle mis-retrieval Ref-PMID_31204192
        assert "Ref-PMID_31204192" not in {r.ref_id for r in refs}
        for r in refs:
            raw = retriever.get_reference_by_id(r.ref_id)
            assert raw is not None
            is_ex, _, reasons = classify_clinical_noise(raw, " ".join(queries).lower())
            assert not is_ex, f"Mode {mode} returned excluded noise paper {r.ref_id}: {reasons}"

    # 2. Full hybrid_rerank mode must cover all 4 active R3 dimensions via diversity quota
    full_refs = retriever.retrieve_literature(queries=queries, target_dimensions=active_dims, top_k=6, mode="hybrid_rerank")
    covered = set()
    for r in full_refs:
        covered.update(set(active_dims).intersection(r.relevant_dimensions))
    assert len(covered) == len(active_dims), f"Expected all {len(active_dims)} active dims covered, got {covered}"
