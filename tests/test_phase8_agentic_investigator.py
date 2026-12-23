"""Unit & integration tests for Phase 8: Bounded Tool-Using Evidence Investigator Agent."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from src.agents.investigator_agent import run_evidence_investigator_agent
from src.agents.pipeline import run_five_agent_trustworthy_pipeline, run_qc_scope_agent
from src.agents.schemas import (
    DraftReport,
    InvestigatorSynthesisOutput,
    MultimodalAnalysisBrief,
)
from src.knowledge_base.pubmed_rag import ClinicalKnowledgeRetriever


PROJECT_ROOT = Path(__file__).resolve().parents[1]
P1_DEMO_DIR = PROJECT_ROOT / "outputs" / "phase1" / "demo_cases"
P2_REPORTS_DIR = PROJECT_ROOT / "outputs" / "phase2" / "reports"
P7_REPORTS_DIR = PROJECT_ROOT / "outputs" / "phase7" / "reports"
CORPUS_PATH = PROJECT_ROOT / "outputs" / "phase2" / "asd_eeg_pubmed_corpus.jsonl"


def _tc(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
        "parsed_arguments": args,
    }


def _load_sample_bundle_and_brief() -> tuple[dict[str, Any], MultimodalAnalysisBrief, DraftReport]:
    ev = json.loads((P1_DEMO_DIR / "DEMO_HOLDOUT_ASD_01_evidence.json").read_text(encoding="utf-8"))
    trace = json.loads((P2_REPORTS_DIR / "DEMO_HOLDOUT_ASD_01_agent_trace.json").read_text(encoding="utf-8"))
    brief = MultimodalAnalysisBrief.model_validate(trace["analysis_brief"])
    draft = DraftReport.model_validate_json(
        (P2_REPORTS_DIR / "DEMO_HOLDOUT_ASD_01_draft_report.json").read_text(encoding="utf-8")
    )
    return ev, brief, draft


def test_investigator_multi_step_tool_loop_query_refinement_and_zero_fabrication() -> None:
    ev, sample_brief, _ = _load_sample_bundle_and_brief()
    qc_brief = run_qc_scope_agent(ev)
    retriever = ClinicalKnowledgeRetriever(CORPUS_PATH, default_mode="tfidf_only")

    class _MockToolLLM:
        model = "mock-tool-llm"

        def __init__(self) -> None:
            self.step_idx = 0
            self.seen_tool_outputs: list[str] = []

        def call_with_tools(self, agent_name: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
            self.step_idx += 1
            for m in messages:
                if m.get("role") == "tool":
                    self.seen_tool_outputs.append(str(m.get("content", "")))
            if self.step_idx == 1:
                return {
                    "content": "先下钻查看核心异常维度并检索首轮文献。",
                    "tool_calls": [
                        _tc("c1", "inspect_dimension_evidence", {"dimension_key": "sustained_attention"}),
                        _tc("c2", "inspect_dimension_evidence", {"dimension_key": "perceptual_efficiency"}),
                        _tc("c3", "search_pubmed", {"query": "autism EEG overview", "target_dimension": "perceptual_efficiency", "top_k": 3}),
                    ],
                }
            if self.step_idx == 2:
                # Self-corrective query refinement on perceptual_efficiency + remaining dims + home cards
                return {
                    "content": "首轮检索偏泛，改写针对 P300 与视觉加工速度的精准关键词补搜，并下钻其余维度。",
                    "tool_calls": [
                        _tc("c4", "search_pubmed", {"query": "autism children P300 ERP visual processing latency reaction time", "target_dimension": "perceptual_efficiency", "top_k": 4}),
                        _tc("c5", "search_pubmed", {"query": "autism children EEG theta beta ratio attention connectivity wPLI", "target_dimension": "sustained_attention", "top_k": 4}),
                        _tc("c6", "inspect_dimension_evidence", {"dimension_key": "cognitive_motor_integration"}),
                        _tc("c7", "inspect_dimension_evidence", {"dimension_key": "functional_coordination"}),
                        _tc("c8", "get_home_guidance_cards", {"focus_dimensions": ["perceptual_efficiency", "cognitive_motor_integration"], "include_low_qc": False}),
                    ],
                }
            return {"content": "所有激活维度已下钻，文献池与家庭指引已充分收集。", "tool_calls": []}

        def call_json(self, agent_name: str, system_prompt: str, user_prompt: str, response_model: Any, **kwargs: Any) -> Any:
            # Intentionally inject a fabricated PMID to verify strict pool-filtering blocks it!
            return InvestigatorSynthesisOutput(
                analysis_brief=sample_brief,
                selected_literature_ref_ids=["Ref-PMID_99999999", "Ref-PMID_27299750"],
                selected_home_ref_ids=["Ref-HOME_02", "Ref-HOME_03"],
                selection_rationale_zh="首轮泛化查询后已针对 P300 与 TBR 改词补搜，精选高相关文献。",
            )

    llm = _MockToolLLM()
    brief, kpack, inv_trace = run_evidence_investigator_agent(
        llm=llm,
        evidence_bundle=ev,
        qc_brief=qc_brief,
        retriever=retriever,
        max_steps=4,
        top_k_lit=6,
    )

    assert brief.case_id == qc_brief.case_id
    assert inv_trace.mode == "agentic_tool_loop"
    assert 3 <= inv_trace.n_loop_steps <= 4
    assert inv_trace.n_tool_calls == 8
    assert inv_trace.n_pubmed_searches == 3
    assert inv_trace.n_query_refinements == 1
    assert set(inv_trace.dimensions_inspected) == {
        "sustained_attention",
        "perceptual_efficiency",
        "cognitive_motor_integration",
        "functional_coordination",
    }
    assert len(kpack.literature_references) == 6
    returned_rids = [r.ref_id for r in kpack.literature_references]
    assert "Ref-PMID_99999999" not in returned_rids
    assert all(retriever.get_reference_by_id(rid) is not None for rid in returned_rids)
    assert len(kpack.home_guidance_references) >= 2


def test_investigator_refuses_inactive_dimension_at_tool_runtime() -> None:
    ev, sample_brief, _ = _load_sample_bundle_and_brief()
    qc_brief = run_qc_scope_agent(ev)
    retriever = ClinicalKnowledgeRetriever(CORPUS_PATH, default_mode="tfidf_only")
    refusal_observed: list[dict[str, Any]] = []

    class _ScopeTestLLM:
        model = "mock-scope-llm"

        def __init__(self) -> None:
            self.step = 0

        def call_with_tools(self, agent_name: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
            self.step += 1
            for m in messages:
                if m.get("role") == "tool" and "inactive_or_unknown_dimension" in str(m.get("content", "")):
                    refusal_observed.append(json.loads(m["content"]))
            if self.step == 1:
                return {
                    "content": "尝试查询未采集维度 resting_baseline。",
                    "tool_calls": [
                        _tc("c1", "inspect_dimension_evidence", {"dimension_key": "resting_baseline"}),
                        _tc("c2", "search_pubmed", {"query": "autism EEG P300", "target_dimension": "perceptual_efficiency", "top_k": 3}),
                        _tc("c3", "get_home_guidance_cards", {"focus_dimensions": ["perceptual_efficiency"]}),
                    ],
                }
            return {"content": "确认未采集维度禁止下钻，结束调查。", "tool_calls": []}

        def call_json(self, agent_name: str, system_prompt: str, user_prompt: str, response_model: Any, **kwargs: Any) -> Any:
            return InvestigatorSynthesisOutput(
                analysis_brief=sample_brief,
                selected_literature_ref_ids=[],
                selected_home_ref_ids=[],
                selection_rationale_zh="测试越界拦截。",
            )

    _, _, inv_trace = run_evidence_investigator_agent(
        llm=_ScopeTestLLM(),
        evidence_bundle=ev,
        qc_brief=qc_brief,
        retriever=retriever,
        max_steps=2,
    )
    assert len(refusal_observed) >= 1
    assert refusal_observed[0]["error"] == "inactive_or_unknown_dimension"
    assert "resting_baseline" not in inv_trace.dimensions_inspected


def test_investigator_coverage_self_check_nudge_triggers_when_early_exit() -> None:
    ev, sample_brief, _ = _load_sample_bundle_and_brief()
    qc_brief = run_qc_scope_agent(ev)
    retriever = ClinicalKnowledgeRetriever(CORPUS_PATH, default_mode="tfidf_only")
    nudge_seen = {"flag": False}

    class _EarlyExitLLM:
        model = "mock-early-llm"

        def __init__(self) -> None:
            self.calls = 0

        def call_with_tools(self, agent_name: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
            self.calls += 1
            if any("调查完整性自查提醒" in str(m.get("content", "")) for m in messages if m.get("role") == "user"):
                nudge_seen["flag"] = True
            if self.calls == 1:
                return {"content": "我想直接结束。", "tool_calls": []}
            if self.calls == 2:
                return {
                    "content": "收到自查提醒，补齐工具检索。",
                    "tool_calls": [
                        _tc("c1", "search_pubmed", {"query": "autism EEG attention P300", "target_dimension": "sustained_attention", "top_k": 4}),
                        _tc("c2", "get_home_guidance_cards", {"focus_dimensions": ["sustained_attention"]}),
                    ],
                }
            return {"content": "补齐完成。", "tool_calls": []}

        def call_json(self, agent_name: str, system_prompt: str, user_prompt: str, response_model: Any, **kwargs: Any) -> Any:
            return InvestigatorSynthesisOutput(analysis_brief=sample_brief)

    _, kpack, inv_trace = run_evidence_investigator_agent(
        llm=_EarlyExitLLM(),
        evidence_bundle=ev,
        qc_brief=qc_brief,
        retriever=retriever,
        max_steps=4,
    )
    assert nudge_seen["flag"] is True
    assert inv_trace.n_pubmed_searches >= 1
    assert len(kpack.literature_references) >= 1


def test_investigator_queries_child_memory_tool_and_pipeline_mode_dispatch() -> None:
    ev, sample_brief, sample_draft = _load_sample_bundle_and_brief()
    # Attach realistic memory_context to verify query_child_memory tool
    ev_mem = copy.deepcopy(ev)
    ev_mem["memory_context"] = {
        "child_uid": "CHILD_MEM_TEST",
        "prior_visit_count": 1,
        "days_since_last_visit": 7,
        "freshness_policy": {"fresh_max_days": 30, "aging_max_days": 180},
        "memory_items": [
            {
                "memory_id": "M-01",
                "memory_type": "longitudinal_delta",
                "source_visit_id": "VIS_01",
                "source_visit_date": "2025-01-01",
                "days_ago": 7,
                "freshness_tier": "fresh",
                "task": "R3",
                "dimension": "perceptual_efficiency",
                "name_zh": "纵向维度变化：感知效率",
                "delta_value": 0.85,
                "change_status": "improved",
                "summary_zh": "较 7 天前明显提升 ΔZ=+0.85。",
            }
        ],
        "memory_guardrails": ["MEMORY_NAMESPACE_ISOLATION"],
    }
    retriever = ClinicalKnowledgeRetriever(CORPUS_PATH, default_mode="tfidf_only")

    class _FullAgenticMockLLM:
        model = "mock-agentic-5agent"

        def __init__(self) -> None:
            self.step = 0

        def call_with_tools(self, agent_name: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
            self.step += 1
            if self.step == 1:
                return {
                    "content": "查询记忆与文献。",
                    "tool_calls": [
                        _tc("m1", "query_child_memory", {"scope": "all"}),
                        _tc("p1", "search_pubmed", {"query": "autism EEG P300 motor connectivity", "target_dimension": "perceptual_efficiency", "top_k": 6}),
                        _tc("h1", "get_home_guidance_cards", {"focus_dimensions": ["perceptual_efficiency"]}),
                    ],
                }
            return {"content": "调查完成。", "tool_calls": []}

        def call_json(self, agent_name: str, system_prompt: str, user_prompt: str, response_model: Any, **kwargs: Any) -> Any:
            if agent_name == "EvidenceInvestigatorSynthesizer":
                return InvestigatorSynthesisOutput(analysis_brief=sample_brief)
            if agent_name == "AnalysisAgent":
                return sample_brief
            return copy.deepcopy(sample_draft)

    # 1) Auto dispatches to agentic when call_with_tools exists
    out_ag = run_five_agent_trustworthy_pipeline(
        ev_mem,
        llm=_FullAgenticMockLLM(),  # type: ignore[arg-type]
        retriever=retriever,
        max_revision_rounds=0,
        investigation_mode="auto",
    )
    assert out_ag["investigation_trace"].mode == "agentic_tool_loop"
    assert out_ag["investigation_trace"].memory_queried is True

    # 2) Explicit single_shot bypasses tool loop cleanly
    out_ss = run_five_agent_trustworthy_pipeline(
        ev_mem,
        llm=_FullAgenticMockLLM(),  # type: ignore[arg-type]
        retriever=retriever,
        max_revision_rounds=0,
        investigation_mode="single_shot",
    )
    assert out_ss["investigation_trace"].mode == "single_shot"
    assert out_ss["investigation_trace"].n_tool_calls == 0


def test_same_step_parallel_searches_not_counted_as_refinement() -> None:
    """Two parallel search_pubmed calls on the same dimension in Step 1 must NOT be labeled as refinements;
    only a later-step search (Step 2) after observing Step 1 results counts as a self-corrective refinement.
    """
    ev, sample_brief, _ = _load_sample_bundle_and_brief()
    qc_brief = run_qc_scope_agent(ev)
    retriever = ClinicalKnowledgeRetriever(CORPUS_PATH, default_mode="tfidf_only")

    class _ParallelSearchMockLLM:
        model = "mock-parallel-search-llm"

        def __init__(self) -> None:
            self.step = 0

        def call_with_tools(
            self, agent_name: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **kwargs: Any
        ) -> dict[str, Any]:
            self.step += 1
            if self.step == 1:
                # Two parallel searches on perceptual_efficiency in the SAME turn (before seeing any output)
                return {
                    "content": "同轮并行从 P300 与 Theta ERS 两个角度检索感知效率文献。",
                    "tool_calls": [
                        _tc(
                            "p1",
                            "search_pubmed",
                            {
                                "query": "autism children P300 latency visual oddball",
                                "target_dimension": "perceptual_efficiency",
                                "top_k": 3,
                            },
                        ),
                        _tc(
                            "p2",
                            "search_pubmed",
                            {
                                "query": "autism children occipital theta ERS visual attention",
                                "target_dimension": "perceptual_efficiency",
                                "top_k": 3,
                            },
                        ),
                    ],
                }
            if self.step == 2:
                # True cross-step refinement after inspecting Step 1 tool results
                return {
                    "content": "看完第 1 轮结果后，针对视觉加工速度延迟改词补查一轮。",
                    "tool_calls": [
                        _tc(
                            "p3",
                            "search_pubmed",
                            {
                                "query": "autism children P300 prolonged processing speed reaction time",
                                "target_dimension": "perceptual_efficiency",
                                "top_k": 3,
                            },
                        ),
                        _tc("h1", "get_home_guidance_cards", {"focus_dimensions": ["perceptual_efficiency"]}),
                    ],
                }
            return {"content": "调查完成。", "tool_calls": []}

        def call_json(
            self, agent_name: str, system_prompt: str, user_prompt: str, response_model: Any, **kwargs: Any
        ) -> Any:
            return InvestigatorSynthesisOutput(analysis_brief=sample_brief)

    _, _, inv_trace = run_evidence_investigator_agent(
        llm=_ParallelSearchMockLLM(),
        evidence_bundle=ev,
        qc_brief=qc_brief,
        retriever=retriever,
        max_steps=3,
    )

    pubmed_traces = [t for t in inv_trace.tool_calls if t.tool_name == "search_pubmed"]
    assert len(pubmed_traces) == 3
    step1_traces = [t for t in pubmed_traces if t.step == 1]
    step2_traces = [t for t in pubmed_traces if t.step == 2]
    assert len(step1_traces) == 2
    assert len(step2_traces) == 1
    assert all("反思改词补查" not in t.result_summary_zh for t in step1_traces)
    assert "反思改词补查" in step2_traces[0].result_summary_zh
    assert inv_trace.n_query_refinements == 1
