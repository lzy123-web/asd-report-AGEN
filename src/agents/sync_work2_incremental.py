"""Sync refreshed Hybrid-RAG samples, multi-task R2+R3 sample, and RAG lookup docs into work2/trust_verification_handoff."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
HANDOFF_DIR = PROJECT_ROOT / "work2" / "trust_verification_handoff"
SAMPLES_DIR = HANDOFF_DIR / "samples"
P1_DEMO_DIR = PROJECT_ROOT / "outputs" / "phase1" / "demo_cases"
P2_REPORTS_DIR = PROJECT_ROOT / "outputs" / "phase2" / "reports"
P4_DEMO_DIR = PROJECT_ROOT / "outputs" / "phase4" / "multitask_demos"


UPDATE_NOTE_MD = """# 上游接口与样例增量更新说明（v1.1 · 完全向后兼容）

> 本次更新**不破坏**任何既有的 `DraftReport` / `VerificationResult` 冻结接口（`schemas.py` 保持 `schema_version="1.0.0"` 完全向后兼容），新增以下两项能力以支撑工作点二的文献语义核验与多任务场景测试：

---

## 1. 上游 Clinical RAG 升级与 `ref_id` 原文精准反查接口

上游已将 PubMed 循证知识库升级为 **BM25 + BGE 稠密双路召回 + RRF + Cross-Encoder 精排 + 临床噪声过滤** 架构，并新增 $O(1)$ 精确反查 API，方便可信核验模块对报告中每一个 `[Ref-PMID_xxxx]` 或 `[Ref-HOME_xx]` 核对原始摘要与主要结论（检测引文真伪与语义错配）：

```python
from src.knowledge_base.pubmed_rag import ClinicalKnowledgeRetriever

retriever = ClinicalKnowledgeRetriever("outputs/phase2/asd_eeg_pubmed_corpus.jsonl")

# 单条精确反查（返回完整字典，含 title / journal / year / doi / key_evidence_summary / search_text）
ref = retriever.get_reference_by_id("Ref-PMID_27299750")

# 批量反查报告中所有引用编号（不存在的编号自动不出现在返回字典中，可直接识别伪造编号）
found_map = retriever.get_references_by_ids(["Ref-PMID_27299750", "Ref-HOME_03"])
```

- `samples/` 下原有的 3 组 R3 样例（`DEMO_HOLDOUT_TD_01`、`DEMO_HOLDOUT_ASD_01`、`DEMO_NOISY_STRESS_01`）已基于升级后的混合 RAG 重新生成，清除了旧版单阶段 TF-IDF 偶发的睡眠脑电/非 ASD 文献误召回。

---

## 2. 新增多任务自由组合样例（`MULTI_REAL_ASD32_R2_R3`）

- 在 `schemas.py` 的 `ProfessionalReportView` 中新增了向后兼容的可选字段 `cross_task_comparison_zh: str = ""`（单任务默认空字符串，多任务时用于承载跨难度适应性对比文本）。
- 在 `samples/` 中新增 1 组真实受试儿童的多任务（`R2 黄金矿工 + R3 打地鼠`）配对样例：
  - `MULTI_REAL_ASD32_R2_R3_evidence.json`
  - `MULTI_REAL_ASD32_R2_R3_draft_report.json`
  - `MULTI_REAL_ASD32_R2_R3_report.md`
- 该样例可作为工作点二验证“多任务跨难度结论一致性（如 R2→R3 正确率显著下降）”与“多任务证据跨度核查”的进阶测试集。
"""


def main() -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    # Sync updated backward-compatible schemas.py
    shutil.copy2(PROJECT_ROOT / "src" / "agents" / "schemas.py", HANDOFF_DIR / "schemas.py")

    # Sync refreshed 3 R3 demo samples
    for cid in ("DEMO_HOLDOUT_TD_01", "DEMO_HOLDOUT_ASD_01", "DEMO_NOISY_STRESS_01"):
        shutil.copy2(P1_DEMO_DIR / f"{cid}_evidence.json", SAMPLES_DIR / f"{cid}_evidence.json")
        shutil.copy2(P2_REPORTS_DIR / f"{cid}_draft_report.json", SAMPLES_DIR / f"{cid}_draft_report.json")
        shutil.copy2(P2_REPORTS_DIR / f"{cid}_report.md", SAMPLES_DIR / f"{cid}_report.md")

    # Sync new real multi-task R2+R3 sample
    cid_mt = "MULTI_REAL_ASD32_R2_R3"
    shutil.copy2(P4_DEMO_DIR / f"{cid_mt}_evidence.json", SAMPLES_DIR / f"{cid_mt}_evidence.json")
    shutil.copy2(P2_REPORTS_DIR / f"{cid_mt}_draft_report.json", SAMPLES_DIR / f"{cid_mt}_draft_report.json")
    shutil.copy2(P2_REPORTS_DIR / f"{cid_mt}_report.md", SAMPLES_DIR / f"{cid_mt}_report.md")

    # Write incremental update note (strictly clean professional phrasing)
    (HANDOFF_DIR / "RAG_PROVENANCE_AND_MULTITASK_UPDATE.md").write_text(UPDATE_NOTE_MD, encoding="utf-8")
    print(f"Synced 4 paired samples + schemas.py + update note to {HANDOFF_DIR}")


if __name__ == "__main__":
    main()
