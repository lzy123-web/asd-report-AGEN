"""Phase 0 Data Governance: build unified dataset manifest, reconcile stats tables, and audit quality."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.data_io.edf_inspector import infer_task_from_labels, inspect_edf
from src.data_io.xlsx_reader import read_xlsx_rows


# Known stats-table typos documented in data_overview.md
KNOWN_STATS_TYPOS = {
    "24120-ASD25-R3.edf": "241205-ASD25-R3.edf",
}


def parse_filename_metadata(filename: str, bucket: str) -> dict[str, Any]:
    """Extract normalized subject_id, group, filename_task, and filename quality hints."""
    stem = Path(filename).stem
    lower = stem.lower()

    # Determine group from bucket first, fallback to filename
    if "TD" in bucket.upper():
        group = "TD"
    elif "ASD" in bucket.upper():
        group = "ASD"
    elif "asd" in lower:
        group = "ASD"
    else:
        group = "unknown"

    # Filename task tag
    task_match = re.search(r"(?:^|[-_])(R[123]|RANK1|f[023])(?:$|[-_\(])", stem, flags=re.IGNORECASE)
    filename_task = "unknown"
    if task_match:
        tok = task_match.group(1).upper()
        if tok in ("R1", "RANK1", "F0"):
            filename_task = "R1"
        elif tok in ("R2", "F2"):
            filename_task = "R2"
        elif tok in ("R3", "F3"):
            filename_task = "R3"
    elif "R3" in bucket.upper():
        filename_task = "R3"
    elif "R2" in bucket.upper():
        filename_task = "R2"

    # Filename quality hints
    fn_hints: list[str] = []
    if "badchannels" in lower or "badchannel" in lower:
        fn_hints.append("badchannels")
    elif "bad" in lower:
        fn_hints.append("bad")
    if "no process" in lower or "noprocess" in lower:
        fn_hints.append("no_process")

    # Normalized subject_id to prevent leakage across repeat sessions
    # Pattern A: 241125-ASD1-R3 -> ASD_01 (globally sequential ASD IDs across dates)
    m_asd = re.search(r"ASD(\d+)", stem, flags=re.IGNORECASE)
    # Pattern B: 241028-T1-R3 / 241107-T1-R3-2_ -> TD_241028_T1 (date-scoped TD IDs)
    m_td = re.search(r"(\d{6})[-_](T\d+)", stem, flags=re.IGNORECASE)
    # Pattern C: 03_f0 / 03_f2 / 03_f3 -> ASD_LEGACY_03
    m_f = re.match(r"^(\d+)_f\d+$", stem, flags=re.IGNORECASE)
    # Pattern D: 1019R2 / 1019R3 / 1019R3-2 -> ASD_LEGACY_1019
    m_1019 = re.match(r"^(\d{4})R\d+", stem, flags=re.IGNORECASE)
    # Pattern E: data_0023 / 001 -> ASD_LEGACY_<stem>
    if m_asd:
        subject_id = f"ASD_{int(m_asd.group(1)):02d}"
    elif m_td:
        subject_id = f"TD_{m_td.group(1)}_{m_td.group(2).upper()}"
    elif m_f:
        subject_id = f"{group}_LEGACY_{m_f.group(1)}"
    elif m_1019:
        subject_id = f"{group}_LEGACY_{m_1019.group(1)}"
    else:
        clean_stem = re.sub(r"[-_]?R[123].*$", "", stem, flags=re.IGNORECASE)
        clean_stem = re.sub(r"\(.*?\)", "", clean_stem).strip("-_ ")
        subject_id = f"{group}_{clean_stem or stem}"

    return {
        "group": group,
        "subject_id": subject_id,
        "filename_task": filename_task,
        "filename_quality_hints": ";".join(fn_hints),
    }


def reconcile_stats_json(json_path: Path, actual_edf_names: set[str]) -> dict[str, Any]:
    """Reconcile a label-statistics JSON against actual EDF files on disk."""
    if not json_path.exists():
        return {"exists": False}

    raw_stats: dict[str, Any] = json.loads(json_path.read_text(encoding="utf-8"))
    corrected_map: dict[str, str] = {}
    missing_in_dir: list[str] = []
    matched: list[str] = []

    for fname in sorted(raw_stats.keys()):
        if fname in actual_edf_names:
            matched.append(fname)
        elif fname in KNOWN_STATS_TYPOS and KNOWN_STATS_TYPOS[fname] in actual_edf_names:
            corrected_map[fname] = KNOWN_STATS_TYPOS[fname]
            matched.append(KNOWN_STATS_TYPOS[fname])
        else:
            missing_in_dir.append(fname)

    unlisted_in_json = sorted(actual_edf_names - set(matched))
    return {
        "exists": True,
        "json_path": str(json_path),
        "total_json_entries": len(raw_stats),
        "total_disk_edfs": len(actual_edf_names),
        "matched_count": len(matched),
        "corrected_typos": corrected_map,
        "missing_on_disk": missing_in_dir,
        "unlisted_in_json": unlisted_in_json,
    }


def build_manifest(
    project_config_path: str | Path,
    compute_signal_stats_for_raw: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Scan raw and preprocessed directories, audit quality, and produce unified manifest."""
    cfg = yaml.safe_load(Path(project_config_path).read_text(encoding="utf-8"))
    raw_root = Path(cfg["data"]["raw_dir"])
    task_root = Path(cfg["data"]["task_dir"])

    # Load manual quality remarks from 数据质量描述.xlsx
    quality_xlsx = task_root / "数据处理（已完成部分ASD）" / "数据质量描述.xlsx"
    manual_quality: dict[str, str] = {}
    for row in read_xlsx_rows(quality_xlsx):
        name = str(row.get("文件名称", "")).strip()
        desc = str(row.get("描述", "")).strip()
        if name:
            manual_quality[name] = desc

    # Define scan targets
    edf_buckets = [
        ("raw/R3-TD", "raw", raw_root / "R3-TD" / "R3"),
        ("raw/R3-ASD", "raw", raw_root / "R3-ASD" / "R3"),
        ("task/TD-R3-completed", "preprocessed", task_root / "TD-处理完成" / "TD-R3-已完成"),
        ("task/ASD-label-corrected", "preprocessed", task_root / "数据处理（已完成部分ASD）- 标签矫正"),
        ("task/ASD-processed", "preprocessed", task_root / "数据处理（已完成部分ASD）"),
    ]

    # Track names in label-corrected ASD and raw R3-TD for overlap detection
    raw_td_names = {p.name for p in (raw_root / "R3-TD" / "R3").glob("*.edf")}
    asd_corrected_names = {
        p.name for p in (task_root / "数据处理（已完成部分ASD）- 标签矫正").glob("*.edf")
    }

    records: list[dict[str, Any]] = []

    for bucket, tier, folder in edf_buckets:
        if not folder.exists():
            continue
        # For task/ASD-processed, include 20240808 subfolder as well
        edf_files = sorted(folder.rglob("*.edf")) if bucket == "task/ASD-processed" else sorted(folder.glob("*.edf"))
        for edf_path in edf_files:
            meta = parse_filename_metadata(edf_path.name, bucket)
            # Compute signal stats on raw buckets and sample of TD-R3-completed for direct comparison
            do_stats = compute_signal_stats_for_raw and (
                tier == "raw" or bucket in ("task/TD-R3-completed", "task/ASD-label-corrected")
            )
            insp = inspect_edf(edf_path, compute_signal_stats=do_stats)
            label_task = infer_task_from_labels(insp.label_counts)

            # Determine resolved task & mismatch flag
            resolved_task = label_task if label_task in ("R1", "R2", "R3") else meta["filename_task"]
            task_name_mismatch = (
                meta["filename_task"] in ("R1", "R2", "R3")
                and label_task in ("R1", "R2", "R3")
                and meta["filename_task"] != label_task
            )

            # Determine duplicate/overlap role
            overlap_note = ""
            is_duplicate_copy = False
            if bucket == "task/TD-R3-completed" and edf_path.name in raw_td_names:
                overlap_note = "overlaps_with_raw/R3-TD"
                is_duplicate_copy = True
            elif bucket == "task/ASD-processed" and edf_path.name in asd_corrected_names:
                overlap_note = "overlaps_with_task/ASD-label-corrected"
                is_duplicate_copy = True

            manual_note = manual_quality.get(edf_path.stem, "")
            # Build usability flag
            exclusion_reasons: list[str] = []
            if insp.error:
                exclusion_reasons.append(f"read_error:{insp.error}")
            if insp.duration_sec < 30.0:
                exclusion_reasons.append("duration_lt_30s")
            if "bad" in meta["filename_quality_hints"]:
                exclusion_reasons.append("filename_marked_bad")
            if "数据太少" in manual_note or "数据量太少" in manual_note or "不可用" in manual_note:
                exclusion_reasons.append("manual_note_low_quality")
            if insp.high_amp_channel_count is not None and insp.high_amp_channel_count >= 5:
                exclusion_reasons.append(f"high_amp_ch_{insp.high_amp_channel_count}")
            if insp.flat_channel_count is not None and insp.flat_channel_count >= 3:
                exclusion_reasons.append(f"flat_ch_{insp.flat_channel_count}")

            records.append(
                {
                    "record_id": f"{bucket}::{edf_path.name}",
                    "bucket": bucket,
                    "source_tier": tier,
                    "format": "edf",
                    "filename": edf_path.name,
                    "rel_path": str(edf_path.relative_to(Path(cfg["data"]["root"]))),
                    "abs_path": str(edf_path),
                    "group": meta["group"],
                    "subject_id": meta["subject_id"],
                    "filename_task": meta["filename_task"],
                    "label_inferred_task": label_task,
                    "resolved_task": resolved_task,
                    "task_name_mismatch": task_name_mismatch,
                    "sfreq": insp.sfreq,
                    "n_channels": insp.n_channels,
                    "n_eeg_channels": len(insp.eeg_channels),
                    "has_status": insp.has_status,
                    "has_annotations": insp.has_annotations_channel,
                    "duration_sec": round(insp.duration_sec, 2),
                    "n_events_total": insp.n_events_total,
                    "label_counts_json": json.dumps(insp.label_counts, ensure_ascii=False),
                    "is_duplicate_copy": is_duplicate_copy,
                    "overlap_note": overlap_note,
                    "filename_quality_hints": meta["filename_quality_hints"],
                    "manual_quality_note": manual_note,
                    "dc_offset_median_uv": round(insp.dc_offset_median_uv, 2) if insp.dc_offset_median_uv is not None else None,
                    "median_abs_uv": round(insp.median_abs_uv, 2) if insp.median_abs_uv is not None else None,
                    "p99_abs_uv": round(insp.p99_abs_uv, 2) if insp.p99_abs_uv is not None else None,
                    "power_50hz_ratio": round(insp.power_50hz_ratio, 4) if insp.power_50hz_ratio is not None else None,
                    "power_lowfreq_ratio": round(insp.power_lowfreq_ratio, 4) if insp.power_lowfreq_ratio is not None else None,
                    "high_amp_channel_count": insp.high_amp_channel_count,
                    "flat_channel_count": insp.flat_channel_count,
                    "quality_flags": ";".join(exclusion_reasons),
                    "usable_basic": len(exclusion_reasons) == 0 and not is_duplicate_copy,
                }
            )

    # Also catalog EEGLAB .set datasets (R2 TD/ASD) for Phase 4 multi-task roadmap visibility
    set_buckets = [
        ("task/TD-R2-completed", "preprocessed", task_root / "TD-处理完成" / "TD-R2-已完成"),
        ("task/ASD-R2-completed", "preprocessed", task_root / "TD-处理完成" / "ASD-R2-已完成"),
    ]
    for bucket, tier, folder in set_buckets:
        if not folder.exists():
            continue
        for set_path in sorted(folder.glob("*.set")):
            meta = parse_filename_metadata(set_path.name, bucket)
            fdt_exists = set_path.with_suffix(".fdt").exists()
            records.append(
                {
                    "record_id": f"{bucket}::{set_path.name}",
                    "bucket": bucket,
                    "source_tier": tier,
                    "format": "eeglab_set",
                    "filename": set_path.name,
                    "rel_path": str(set_path.relative_to(Path(cfg["data"]["root"]))),
                    "abs_path": str(set_path),
                    "group": meta["group"],
                    "subject_id": meta["subject_id"],
                    "filename_task": meta["filename_task"],
                    "label_inferred_task": "eeglab_deferred",
                    "resolved_task": meta["filename_task"],
                    "task_name_mismatch": False,
                    "sfreq": None,
                    "n_channels": None,
                    "n_eeg_channels": None,
                    "has_status": None,
                    "has_annotations": None,
                    "duration_sec": None,
                    "n_events_total": None,
                    "label_counts_json": "{}",
                    "is_duplicate_copy": False,
                    "overlap_note": "" if fdt_exists else "missing_same_stem_fdt",
                    "filename_quality_hints": meta["filename_quality_hints"],
                    "manual_quality_note": manual_quality.get(set_path.stem, ""),
                    "dc_offset_median_uv": None,
                    "median_abs_uv": None,
                    "p99_abs_uv": None,
                    "power_50hz_ratio": None,
                    "power_lowfreq_ratio": None,
                    "high_amp_channel_count": None,
                    "flat_channel_count": None,
                    "quality_flags": "" if fdt_exists else "fdt_pairing_check_needed",
                    "usable_basic": fdt_exists and ("bad" not in meta["filename_quality_hints"]),
                }
            )

    df = pd.DataFrame(records)

    # Reconcile statistics JSONs
    reconciliation = {
        "raw/R3-TD": reconcile_stats_json(
            raw_root / "R3-TD" / "R3" / "TD-R3-已完成 - 标签矫正-标签统计信息.json",
            raw_td_names,
        ),
        "raw/R3-ASD": reconcile_stats_json(
            raw_root / "R3-ASD" / "R3" / "TR3-咸宁-241207-标签矫正-标签统计信息.json",
            {p.name for p in (raw_root / "R3-ASD" / "R3").glob("*.edf")},
        ),
        "task/ASD-label-corrected": reconcile_stats_json(
            task_root / "数据处理（已完成部分ASD）- 标签矫正" / "标签统计信息.json",
            asd_corrected_names,
        ),
    }

    return df, reconciliation
