"""FastAPI service exposing paradigm registry, multimodal EEG analysis, 4-Agent report generation, and HTML export."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from src.agents.html_exporter import export_interactive_html_report
from src.agents.llm_client import UnifiedLLMClient
from src.agents.pipeline import run_four_agent_generation_pipeline, run_verifier_agent
from src.agents.schemas import DraftReport, VerificationResult
from src.data_io.paradigm_registry import ParadigmRegistry
from src.knowledge_base.pubmed_rag import ClinicalKnowledgeRetriever
from src.memory import ChildMemoryStore, LongitudinalMemoryRetriever
from src.normative.multi_task_aggregator import build_multitask_evidence_bundle
from src.normative.normative_model import load_normative_model
from src.signal_processing.slow_pipeline import analyze_file_slow_path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PARADIGMS_CFG = PROJECT_ROOT / "configs" / "paradigms.yaml"
R3_NORM_PATH = PROJECT_ROOT / "outputs" / "phase1" / "r3_td_normative_model.json"
R2_NORM_PATH = PROJECT_ROOT / "outputs" / "phase4" / "r2_td_normative_model.json"
CORPUS_PATH = PROJECT_ROOT / "outputs" / "phase2" / "asd_eeg_pubmed_corpus.jsonl"
MEMORY_STORE_DIR = PROJECT_ROOT / "outputs" / "memory_store"

app = FastAPI(
    title="ASD EEG Real-Time Assessment & Multi-Agent Report API",
    version="1.0.0",
)


def _load_normative_models() -> dict[str, dict[str, Any]]:
    models: dict[str, dict[str, Any]] = {}
    if R3_NORM_PATH.exists():
        models["R3"] = load_normative_model(R3_NORM_PATH)
    if R2_NORM_PATH.exists():
        models["R2"] = load_normative_model(R2_NORM_PATH)
    return models


class GenerateReportRequest(BaseModel):
    evidence_bundle: dict[str, Any]
    return_html: bool = True
    investigation_mode: str = "agentic"


class ExportHTMLRequest(BaseModel):
    draft_report: DraftReport
    evidence_bundle: dict[str, Any]
    verification_result: dict[str, Any] | None = None


class VerifyReportRequest(BaseModel):
    draft_report: DraftReport
    evidence_bundle: dict[str, Any]
    verifier_mode: str = "B2"


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    models = _load_normative_models()
    corpus_n = len(CORPUS_PATH.read_text(encoding="utf-8").splitlines()) if CORPUS_PATH.exists() else 0
    return {
        "status": "ok",
        "normative_models_loaded": sorted(models.keys()),
        "pubmed_corpus_size": corpus_n,
        "verifier_loaded": True,
        "verifier_version": "v0.1-offline-L1",
        "verifier_modes": ["B0", "B1", "B2"],
    }


@app.get("/api/paradigms")
def get_paradigms() -> dict[str, Any]:
    reg = ParadigmRegistry(PARADIGMS_CFG)
    return {
        "dimensions_pool": reg.dimensions_pool,
        "paradigms": {
            k: {
                "code": p.code,
                "name_zh": p.name_zh,
                "description": p.description,
                "has_behavioral_response": p.has_behavioral_response,
                "active_dimensions": p.active_dimensions,
            }
            for k, p in reg.profiles.items()
        },
    }


@app.post("/api/scope/preview")
def preview_scope(completed_tasks: list[str]) -> dict[str, Any]:
    reg = ParadigmRegistry(PARADIGMS_CFG)
    try:
        return reg.resolve_scope_for_tasks(completed_tasks)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/demos")
def list_demo_cases() -> dict[str, Any]:
    demos: list[dict[str, Any]] = []
    p1_dir = PROJECT_ROOT / "outputs" / "phase1" / "demo_cases"
    p2_dir = PROJECT_ROOT / "outputs" / "phase2" / "reports"
    p4_dir = PROJECT_ROOT / "outputs" / "phase4" / "multitask_demos"

    for ev_p in sorted(p1_dir.glob("*_evidence.json")) if p1_dir.exists() else []:
        cid = ev_p.name.replace("_evidence.json", "")
        demos.append(
            {
                "case_id": cid,
                "category": "phase1_r3_holdout",
                "evidence_path": str(ev_p),
                "has_cached_report": (p2_dir / f"{cid}_draft_report.json").exists(),
            }
        )
    for ev_p in sorted(p4_dir.glob("*_evidence.json")) if p4_dir.exists() else []:
        cid = ev_p.name.replace("_evidence.json", "")
        demos.append(
            {
                "case_id": cid,
                "category": "phase4_multitask",
                "evidence_path": str(ev_p),
                "has_cached_report": (p2_dir / f"{cid}_draft_report.json").exists(),
            }
        )
    return {"demos": demos}


@app.post("/api/analyze/upload")
async def analyze_uploaded_file(
    task: str = Form("R3"),
    case_id: str = Form("UPLOADED_CHILD_01"),
    file: UploadFile = File(...),
) -> dict[str, Any]:
    suffix = Path(file.filename or "upload.edf").suffix.lower()
    if suffix not in (".edf", ".set"):
        raise HTTPException(status_code=400, detail="Only .edf or .set EEG files are supported.")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir) / (file.filename or f"upload{suffix}")
        tmp_path.write_bytes(await file.read())
        res = analyze_file_slow_path(tmp_path, subject_id=case_id, task=task)
    models = _load_normative_models()
    return build_multitask_evidence_bundle(
        task_results={task: res},
        normative_models=models,
        paradigms_config_path=PARADIGMS_CFG,
        anonymous_case_id=case_id,
    )


@app.post("/api/report/generate")
def generate_report_endpoint(req: GenerateReportRequest) -> dict[str, Any]:
    retriever = ClinicalKnowledgeRetriever(CORPUS_PATH)
    llm = UnifiedLLMClient()
    out = run_four_agent_generation_pipeline(
        req.evidence_bundle,
        llm=llm,
        retriever=retriever,
        investigation_mode=req.investigation_mode,
    )
    draft: DraftReport = out["draft_report"]
    resp: dict[str, Any] = {
        "draft_report": draft.model_dump(),
        "usage": llm.get_usage_summary(),
        "qc_scope_brief": out["qc_scope_brief"].model_dump(),
        "knowledge_pack": out["knowledge_pack"].model_dump(),
        "investigation_trace": out["investigation_trace"].model_dump(),
    }
    if req.return_html:
        resp["html_report"] = export_interactive_html_report(draft, req.evidence_bundle)
    return resp


@app.post("/api/report/verify")
def verify_report_endpoint(req: VerifyReportRequest) -> dict[str, Any]:
    if req.verifier_mode not in {"B0", "B1", "B2", "ns_offline", "neuro_symbolic"}:
        raise HTTPException(
            status_code=400,
            detail="verifier_mode must be one of B0, B1, B2, ns_offline, neuro_symbolic",
        )
    vr: VerificationResult = run_verifier_agent(
        draft_report=req.draft_report,
        evidence_bundle=req.evidence_bundle,
        verifier_mode=req.verifier_mode,
    )
    return vr.model_dump()


@app.post("/api/export/html", response_class=HTMLResponse)
def export_html_endpoint(req: ExportHTMLRequest) -> HTMLResponse:
    html_doc = export_interactive_html_report(
        draft=req.draft_report,
        evidence_bundle=req.evidence_bundle,
        verification_result=req.verification_result,
    )
    return HTMLResponse(content=html_doc)


@app.get("/api/memory/children")
def list_memory_children() -> dict[str, Any]:
    store = ChildMemoryStore(MEMORY_STORE_DIR)
    children = store.list_children()
    summaries = []
    for uid in children:
        prof = store.get_profile(uid)
        if prof is not None:
            summaries.append(
                {
                    "child_uid": uid,
                    "total_visits": prof.total_visits,
                    "first_visit_date": prof.first_visit_date,
                    "latest_visit_date": prof.latest_visit_date,
                    "completed_task_history": prof.completed_task_history,
                }
            )
    return {"children": summaries}


@app.get("/api/memory/children/{child_uid}")
def get_memory_child(child_uid: str) -> dict[str, Any]:
    store = ChildMemoryStore(MEMORY_STORE_DIR)
    profile = store.get_profile(child_uid)
    if profile is None:
        raise HTTPException(status_code=404, detail=f"No longitudinal memory found for {child_uid}")
    return {
        "profile": profile.model_dump(),
        "visits": [v.model_dump() for v in store.get_visits(child_uid)],
        "interventions": [i.model_dump() for i in store.get_interventions(child_uid)],
    }


@app.post("/api/analyze/session")
async def analyze_multi_run_session(
    tasks_json: str = Form(..., description='JSON list of task codes matching uploaded files order, e.g. ["R3","R3"]'),
    case_id: str = Form("SESSION_CHILD_01"),
    child_uid: str | None = Form(None),
    visit_date: str | None = Form(None),
    files: list[UploadFile] = File(...),
) -> dict[str, Any]:
    """Analyze arbitrary multi-task and repeated-run EEG uploads with optional longitudinal memory retrieval."""
    try:
        task_list = json.loads(tasks_json)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid tasks_json: {exc}") from exc
    if not isinstance(task_list, list) or len(task_list) != len(files) or not files:
        raise HTTPException(status_code=400, detail="tasks_json length must equal number of uploaded files.")

    task_runs: dict[str, list[Any]] = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        for idx, (tcode, up) in enumerate(zip(task_list, files)):
            suffix = Path(up.filename or "upload.edf").suffix.lower()
            if suffix not in (".edf", ".set"):
                raise HTTPException(status_code=400, detail=f"Unsupported file format: {suffix}")
            tmp_path = Path(tmpdir) / f"{idx:02d}_{up.filename or f'run{suffix}'}"
            tmp_path.write_bytes(await up.read())
            res = analyze_file_slow_path(tmp_path, subject_id=case_id, task=str(tcode))
            task_runs.setdefault(str(tcode), []).append(res)

    models = _load_normative_models()
    bundle = build_multitask_evidence_bundle(
        task_results=task_runs,
        normative_models=models,
        paradigms_config_path=PARADIGMS_CFG,
        anonymous_case_id=case_id,
    )
    if child_uid and visit_date:
        store = ChildMemoryStore(MEMORY_STORE_DIR)
        ret = LongitudinalMemoryRetriever(store)
        mctx = ret.build_memory_context(
            child_uid=child_uid,
            current_visit_date=visit_date,
            current_evidence_bundle=bundle,
        )
        if mctx is not None:
            bundle["memory_context"] = mctx
            bundle["qc_and_safety_constraints"].extend(mctx.get("memory_guardrails", []))
    return bundle
