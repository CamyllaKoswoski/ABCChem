"""Offline configuration & environment resolution (no hardcoded personal paths)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_dotenv_file(dotenv_path: Path) -> Dict[str, str]:
    """Load key=value pairs from a local `.env` file without requiring python-dotenv."""
    loaded: Dict[str, str] = {}
    if not dotenv_path.is_file():
        return loaded
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ and value:
            os.environ[key] = value
            loaded[key] = value
    return loaded


def load_yaml_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load `configs/pipeline.yaml` (uses PyYAML when installed, falls back cleanly)."""
    path = config_path or (REPO_ROOT / "configs" / "pipeline.yaml")
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            "PyYAML is required to parse configs/pipeline.yaml. "
            "Install dependencies from requirements.txt or environment.yml."
        ) from exc
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML root in {path}")
    if data.get("project", {}).get("mode") != "offline_only":
        raise ValueError("This pipeline enforces project.mode == 'offline_only'.")
    return data


@dataclass(frozen=True)
class LocalDataPaths:
    """Resolved local paths to offline datasets (None if unset/unavailable)."""

    dsstox_dir: Optional[Path]
    ecotox_dir: Optional[Path]
    echa_dir: Optional[Path]
    pubchem_dir: Optional[Path]
    biotransformer_db_dir: Optional[Path]
    envipath_dir: Optional[Path]
    opera_dir: Optional[Path]
    vega_dir: Optional[Path]
    pilot_compounds_file: Optional[Path]
    extra_pubchem_csv: Optional[Path] = None
    external_exports_dir: Optional[Path] = None
    cts_dir: Optional[Path] = None
    cts_exports_dir: Optional[Path] = None
    rules_dir: Path = REPO_ROOT / "rules"


def resolve_repo_path(raw_path: str | Path) -> Path:
    """Resolve a path relative to `REPO_ROOT` when not already absolute."""
    p = Path(raw_path).expanduser()
    return p if p.is_absolute() else (REPO_ROOT / p)


def _resolve_env_path(env_var: str) -> Optional[Path]:
    raw = os.environ.get(env_var, "").strip()
    if not raw:
        return None
    p = resolve_repo_path(raw)
    return p if p.exists() else None


def resolve_local_paths(dotenv_path: Optional[Path] = None) -> LocalDataPaths:
    """Resolve offline dataset directories from environment variables or `.env`."""
    load_dotenv_file(dotenv_path or (REPO_ROOT / ".env"))
    rules_resolved = _resolve_env_path("RULES_DIR") or (REPO_ROOT / "rules")
    return LocalDataPaths(
        dsstox_dir=_resolve_env_path("DSSTOX_DUMP_DIR"),
        ecotox_dir=_resolve_env_path("ECOTOX_DATA_DIR"),
        echa_dir=_resolve_env_path("ECHA_DATA_DIR"),
        pubchem_dir=_resolve_env_path("PUBCHEM_LOCAL_DIR"),
        biotransformer_db_dir=_resolve_env_path("BIOTRANSFORMER_DB_DIR"),
        envipath_dir=_resolve_env_path("ENVIPATH_LOCAL_DIR"),
        opera_dir=_resolve_env_path("OPERA_DATA_DIR"),
        vega_dir=_resolve_env_path("VEGA_LOCAL_DIR"),
        pilot_compounds_file=_resolve_env_path("PILOT_COMPOUNDS_FILE"),
        extra_pubchem_csv=_resolve_env_path("EXTRA_PUBCHEM_CSV"),
        external_exports_dir=_resolve_env_path("EXTERNAL_EXPORTS_DIR"),
        cts_dir=_resolve_env_path("CTS_LOCAL_DIR"),
        cts_exports_dir=_resolve_env_path("CTS_EXPORTS_DIR"),
        rules_dir=rules_resolved,
    )
