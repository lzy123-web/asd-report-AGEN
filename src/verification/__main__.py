"""Run the verifier against two local JSON files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex

from src.agents.schemas import DraftReport
from . import verify, verify_draft_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify a draft report against its paired Evidence JSON.")
    parser.add_argument("draft", type=Path)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--semantic-env", type=Path, help="Explicit local .env to enable cloud citation checks; off by default.")
    opts = parser.parse_args()
    draft = DraftReport.model_validate_json(opts.draft.read_text(encoding="utf-8"))
    evidence = json.loads(opts.evidence.read_text(encoding="utf-8"))
    if opts.semantic_env is None:
        result = verify_draft_report(draft, evidence)
    else:
        from .cloud import OpenAIReferenceJudge
        config = {}
        names = {"VERIFIER_API_KEY", "VERIFIER_MODEL", "VERIFIER_BASE_URL"}
        try:
            for line in opts.semantic_env.read_text(encoding="utf-8").splitlines():
                key, sep, val = line.strip().partition("=")
                if sep and key.strip() in names:
                    parts = shlex.split(val, comments=True)
                    if len(parts) != 1:
                        raise ValueError("invalid assignment")
                    config[key.strip()] = parts[0]
            judge = OpenAIReferenceJudge(api_key=config["VERIFIER_API_KEY"],
                                          model=config["VERIFIER_MODEL"],
                                          base_url=config["VERIFIER_BASE_URL"])
        except (OSError, KeyError, ValueError):
            parser.error("Cannot load semantic configuration; set the three VERIFIER_* values in the explicit file.")
        result = verify(draft, evidence, semantic=judge)
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
