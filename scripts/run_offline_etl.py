"""Run offline data integration (ECOTOX + DSSTox + ECHA metadata + local PubChem + OPERA)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from abcchem_ecotox.config import LocalDataPaths, resolve_local_paths
from abcchem_ecotox.data_engineering.integrator import run_offline_data_integration


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run strictly offline ETL & audit over local ECOTOX/DSSTox/ECHA/PubChem/OPERA data."
    )
    parser.add_argument("--dsstox-dir", type=Path, default=None)
    parser.add_argument("--ecotox-dir", type=Path, default=None)
    parser.add_argument("--echa-dir", type=Path, default=None)
    parser.add_argument("--pubchem-dir", type=Path, default=None)
    parser.add_argument("--opera-dir", type=Path, default=None)
    parser.add_argument("--pilot-file", type=Path, default=None)
    parser.add_argument("--extra-pubchem-csv", type=Path, action="append", default=[])
    parser.add_argument("--include-ec50", action="store_true", help="Also include EC50 records (tracked separately).")
    parser.add_argument("--duration-h", type=float, default=48.0, help="Observation duration filter in hours.")
    args = parser.parse_args()

    env_paths = resolve_local_paths()
    paths = LocalDataPaths(
        dsstox_dir=args.dsstox_dir or env_paths.dsstox_dir,
        ecotox_dir=args.ecotox_dir or env_paths.ecotox_dir,
        echa_dir=args.echa_dir or env_paths.echa_dir,
        pubchem_dir=args.pubchem_dir or env_paths.pubchem_dir,
        biotransformer_db_dir=env_paths.biotransformer_db_dir,
        envipath_dir=env_paths.envipath_dir,
        opera_dir=args.opera_dir or env_paths.opera_dir,
        vega_dir=env_paths.vega_dir,
        pilot_compounds_file=args.pilot_file or env_paths.pilot_compounds_file,
        extra_pubchem_csv=env_paths.extra_pubchem_csv,
        external_exports_dir=env_paths.external_exports_dir,
        cts_dir=env_paths.cts_dir,
        cts_exports_dir=env_paths.cts_exports_dir,
        rules_dir=env_paths.rules_dir,
    )

    extra_csvs: List[Path] = [p for p in args.extra_pubchem_csv if p.is_file()]
    if env_paths.extra_pubchem_csv and env_paths.extra_pubchem_csv.is_file():
        if env_paths.extra_pubchem_csv not in extra_csvs:
            extra_csvs.append(env_paths.extra_pubchem_csv)
    _, _, report = run_offline_data_integration(
        paths=paths,
        output_processed_dir=REPO_ROOT / "data" / "processed",
        output_reports_dir=REPO_ROOT / "outputs" / "reports",
        include_lc50=True,
        include_ec50=bool(args.include_ec50),
        duration_h=args.duration_h,
        extra_pubchem_csvs=extra_csvs,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
