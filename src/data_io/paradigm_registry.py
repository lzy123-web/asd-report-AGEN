"""Pluggable Paradigm Profile Registry loaded dynamically from configs/paradigms.yaml."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ParadigmProfile:
    name: str
    code: str
    name_zh: str
    description: str
    has_behavioral_response: bool
    active_dimensions: list[str]
    stimulus_labels: set[int] = field(default_factory=set)
    response_labels: set[int] = field(default_factory=set)
    stimulus_to_correct_response: dict[int, int] = field(default_factory=dict)
    boundary_labels: set[int] = field(default_factory=set)
    rt_min_sec: float = 0.15
    rt_max_sec: float = 4.5
    quality_gates: dict[str, Any] = field(default_factory=dict)


class ParadigmRegistry:
    """Central registry resolving active/inactive dimensions and trigger mappings for any task subset."""

    def __init__(self, config_path: str | Path) -> None:
        self.config_path = Path(config_path)
        raw = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        self.dimensions_pool: dict[str, dict[str, str]] = raw["dimensions_pool"]
        self.profiles: dict[str, ParadigmProfile] = {}

        for pname, spec in raw["paradigms"].items():
            correct_map = {
                int(k): int(v) for k, v in spec.get("stimulus_to_correct_response", {}).items()
            }
            self.profiles[pname] = ParadigmProfile(
                name=pname,
                code=str(spec.get("code", pname)),
                name_zh=str(spec.get("name_zh", pname)),
                description=str(spec.get("description", "")),
                has_behavioral_response=bool(spec.get("has_behavioral_response", False)),
                active_dimensions=list(spec.get("active_dimensions", [])),
                stimulus_labels={int(x) for x in spec.get("stimulus_labels", [])},
                response_labels={int(x) for x in spec.get("response_labels", [])},
                stimulus_to_correct_response=correct_map,
                boundary_labels={int(x) for x in spec.get("boundary_labels", [])},
                rt_min_sec=float(spec.get("rt_min_sec", 0.15)),
                rt_max_sec=float(spec.get("rt_max_sec", 4.5)),
                quality_gates=dict(spec.get("quality_gates", {})),
            )

    def get(self, task_name: str) -> ParadigmProfile:
        if task_name not in self.profiles:
            raise KeyError(f"Unknown paradigm '{task_name}'. Registered: {sorted(self.profiles.keys())}")
        return self.profiles[task_name]

    def resolve_scope_for_tasks(self, completed_tasks: list[str]) -> dict[str, Any]:
        """Compute union of active dimensions and inactive dimensions for any arbitrary subset of games."""
        active_ordered: list[str] = []
        dim_sources: dict[str, list[str]] = {}
        for t in completed_tasks:
            prof = self.get(t)
            for dim in prof.active_dimensions:
                if dim not in active_ordered:
                    active_ordered.append(dim)
                dim_sources.setdefault(dim, []).append(t)

        inactive = [
            {
                "key": d,
                "name_zh": self.dimensions_pool[d]["name_zh"],
                "reason": f"未采集对应任务（本次仅完成 {completed_tasks}）",
            }
            for d in self.dimensions_pool.keys()
            if d not in active_ordered
        ]

        # Determine cross-task incremental unlocks
        has_rest = "Rest" in completed_tasks
        task_only = [t for t in completed_tasks if t != "Rest"]
        has_difficulty_progression = len(set(task_only)) >= 2

        return {
            "completed_tasks": list(completed_tasks),
            "active_dimensions": active_ordered,
            "dimension_source_tasks": dim_sources,
            "inactive_dimensions": inactive,
            "unlocks": {
                "individual_resting_baseline_calibration": has_rest and len(task_only) >= 1,
                "cross_difficulty_adaptation": has_difficulty_progression,
            },
        }
