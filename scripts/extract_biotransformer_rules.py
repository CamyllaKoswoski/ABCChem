"""Extract curated hydrolysis, oxidation, and ENVMICRO SMARTS/SMIRKS rules from local BioTransformer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from abcchem_ecotox.config import resolve_local_paths
from abcchem_ecotox.transformation.rule_schema import extract_biotransformer_rules


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract SMARTS/SMIRKS rule subsets offline from local BioTransformer database."
    )
    parser.add_argument(
        "--biotransformer-db",
        type=Path,
        default=None,
        help="Path to BioTransformer `database/` directory (defaults to BIOTRANSFORMER_DB_DIR in .env).",
    )
    parser.add_argument(
        "--rules-dir",
        type=Path,
        default=REPO_ROOT / "rules",
        help="Destination rules directory.",
    )
    args = parser.parse_args()

    paths = resolve_local_paths()
    bt_dir = args.biotransformer_db or paths.biotransformer_db_dir
    if bt_dir is None or not bt_dir.is_dir():
        print(
            "[ERROR] BioTransformer `database/` directory not found. "
            "Set BIOTRANSFORMER_DB_DIR in .env or pass --biotransformer-db.",
            file=sys.stderr,
        )
        return 1

    audit = extract_biotransformer_rules(bt_dir, args.rules_dir)
    out_report = REPO_ROOT / "outputs" / "reports" / "rules_extraction_report.json"
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
