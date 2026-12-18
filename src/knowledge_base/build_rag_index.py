"""Offline CLI utility to compute & cache BGE dense embeddings (.npy) and warm up Cross-Encoder on GPU."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Respect user-provided HF_ENDPOINT if set; otherwise connect directly to huggingface.co


def main() -> None:
    import json
    import re
    import torch
    import numpy as np
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    from src.knowledge_base.pubmed_rag import (
        DEFAULT_DENSE_MODEL,
        DEFAULT_RERANKER_MODEL,
        _corpus_fingerprint,
        _doc_text_for_neural,
        infer_relevant_dimensions,
        resolve_local_or_hf_model,
    )

    corpus_path = PROJECT_ROOT / "outputs" / "phase2" / "asd_eeg_pubmed_corpus.jsonl"
    raw_records = [json.loads(l) for l in corpus_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    records = []
    for rec in raw_records:
        blob = f"{rec.get('title', '')} {rec.get('search_text', '')} {rec.get('key_evidence_summary', '')}"
        rec["relevant_dimensions"] = list(dict.fromkeys([*rec.get("relevant_dimensions", []), *infer_relevant_dimensions(blob)]))
        records.append(rec)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print(f"[RAG Index Builder] Device: {device} ({gpu_name}) | Corpus size: {len(records)}")

    t0 = time.perf_counter()
    dense_src = resolve_local_or_hf_model(DEFAULT_DENSE_MODEL)
    print(f"[1/2] Loading dense encoder: {dense_src} ...")
    tok = AutoTokenizer.from_pretrained(dense_src)
    model = AutoModel.from_pretrained(dense_src).to(device)
    model.eval()

    doc_texts = [_doc_text_for_neural(r) for r in records]
    batch_size = 64 if device == "cuda" else 32
    vecs: list[np.ndarray] = []
    t_enc = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(doc_texts), batch_size):
            batch = doc_texts[i : i + batch_size]
            enc = tok(batch, padding=True, truncation=True, max_length=384, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            if device == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = model(**enc)
            else:
                out = model(**enc)
            emb = torch.nn.functional.normalize(out.last_hidden_state[:, 0].float(), p=2, dim=-1)
            vecs.append(emb.cpu().numpy().astype(np.float32))
    arr = np.vstack(vecs)
    enc_sec = round(time.perf_counter() - t_enc, 2)

    safe_slug = re.sub(r"[^a-zA-Z0-9]+", "_", DEFAULT_DENSE_MODEL).strip("_").lower()
    cache_path = corpus_path.parent / f"{corpus_path.stem}_{safe_slug}_embeddings.npy"
    meta_path = cache_path.with_suffix(".meta.json")
    np.save(cache_path, arr)
    meta = {
        "model_name": DEFAULT_DENSE_MODEL,
        "corpus_hash": _corpus_fingerprint(records),
        "n_docs": int(arr.shape[0]),
        "dim": int(arr.shape[1]),
        "device_used": f"{device} ({gpu_name})",
        "encode_time_sec": enc_sec,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"      Saved {arr.shape} embeddings to {cache_path.name} in {enc_sec}s.")

    rerank_src = resolve_local_or_hf_model(DEFAULT_RERANKER_MODEL)
    print(f"[2/2] Pre-caching Cross-Encoder reranker: {rerank_src} ...")
    t_rr = time.perf_counter()
    rtok = AutoTokenizer.from_pretrained(rerank_src)
    rmodel = AutoModelForSequenceClassification.from_pretrained(rerank_src).to(device)
    rmodel.eval()
    # Quick sanity forward pass
    with torch.no_grad():
        inp = rtok(
            ["autism P300 amplitude perceptual efficiency"],
            ["Title: P300 amplitude and latency in autism spectrum disorder: a meta-analysis."],
            return_tensors="pt",
            truncation=True,
        )
        inp = {k: v.to(device) for k, v in inp.items()}
        prob = float(torch.sigmoid(rmodel(**inp).logits.float().view(-1))[0].cpu())
    print(f"      Reranker ready in {round(time.perf_counter() - t_rr, 2)}s (sanity score={prob:.4f}).")
    print(f"[Done] Total wall time: {round(time.perf_counter() - t0, 2)}s.")


if __name__ == "__main__":
    main()
