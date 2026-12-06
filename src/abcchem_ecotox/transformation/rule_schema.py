"""Schema, offline BioTransformer extractor, and loader for SMARTS/SMIRKS reaction rules."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_LINE_COMMENT_RE = re.compile(r"^\s*//.*$", flags=re.MULTILINE)


@dataclass(frozen=True)
class ReactionRule:
    """Single deterministic SMARTS/SMIRKS environmental transformation rule."""

    rule_id: str
    name: str
    pathway_type: str
    smirks: str
    reactant_smarts: List[str] = field(default_factory=list)
    excluded_reactant_smarts: List[str] = field(default_factory=list)
    prior_probability: float = 0.5
    matrix: str = "surface_water"
    source: str = ""
    btmr_id: Optional[str] = None


@dataclass
class RuleSet:
    """Collection of reaction rules for a specific degradation pathway."""

    pathway_type: str
    rules: List[ReactionRule]
    provenance: str
    source_file: Optional[str] = None
    license_notice: Optional[str] = None


def _load_commented_json(path: Path) -> Dict[str, Any]:
    raw = path.read_text(encoding="utf-8-sig")
    cleaned = _LINE_COMMENT_RE.sub("", raw)
    return json.loads(cleaned)


def extract_biotransformer_rules(
    biotransformer_db_dir: Path,
    rules_root: Path,
    default_prior: float = 0.5,
) -> Dict[str, Any]:
    """Extract curated hydrolysis, oxidation, and ENVMICRO SMARTS/SMIRKS rules offline.

    Preserves BioTransformer provenance and license notices.
    """
    audit: Dict[str, Any] = {
        "source": "BioTransformer_Local_Offline",
        "extracted": {},
    }
    if not biotransformer_db_dir.is_dir():
        audit["status"] = "missing_biotransformer_db_dir"
        return audit

    main_path = biotransformer_db_dir / "metabolicReactions.json"
    env_path = biotransformer_db_dir / "ENVMICRO" / "metabolicReactions.json"
    env_ratios_path = biotransformer_db_dir / "ENVMICRO" / "biosystemsReactionORatios.json"

    env_ratios: Dict[str, float] = {}
    if env_ratios_path.is_file():
        ratios_obj = _load_commented_json(env_ratios_path)
        env_ratios = {
            k: float(v)
            for k, v in ratios_obj.get("reactionsORatios", {}).get("ENVMICRO", {}).items()
        }

    hydrolysis_rules: List[Dict[str, Any]] = []
    oxidation_rules: List[Dict[str, Any]] = []
    if main_path.is_file():
        main_reactions = _load_commented_json(main_path).get("reactions", {})
        for rule_id in sorted(main_reactions.keys()):
            entry = main_reactions[rule_id]
            smirks = (entry.get("smirks") or "").strip()
            if not smirks or ">>" not in smirks:
                continue
            cname = (entry.get("commonName") or rule_id).strip()
            haystack = f"{rule_id} {cname}".lower()

            base_payload = {
                "rule_id": rule_id,
                "name": cname,
                "smirks": smirks,
                "reactant_smarts": list(entry.get("smarts") or []),
                "excluded_reactant_smarts": list(entry.get("excludedReactantSmarts") or []),
                "prior_probability": float(default_prior),
                "matrix": "surface_water",
                "source": "BioTransformer:metabolicReactions.json",
                "btmr_id": entry.get("btmrID"),
            }
            if "hydroly" in haystack:
                hydrolysis_rules.append({**base_payload, "pathway_type": "hydrolysis"})
            elif any(
                kw in haystack
                for kw in ("oxid", "hydroxyl", "epoxid", "dealkyl", "sulfoxid")
            ):
                oxidation_rules.append({**base_payload, "pathway_type": "oxidation"})

    envmicro_rules: List[Dict[str, Any]] = []
    if env_path.is_file():
        env_reactions = _load_commented_json(env_path).get("reactions", {})
        for rule_id in sorted(env_reactions.keys()):
            entry = env_reactions[rule_id]
            smirks = (entry.get("smirks") or "").strip()
            if not smirks or ">>" not in smirks:
                continue
            envmicro_rules.append(
                {
                    "rule_id": rule_id,
                    "name": (entry.get("commonName") or rule_id).strip(),
                    "pathway_type": "envmicro",
                    "smirks": smirks,
                    "reactant_smarts": list(entry.get("smarts") or []),
                    "excluded_reactant_smarts": list(entry.get("excludedReactantSmarts") or []),
                    "prior_probability": float(env_ratios.get(rule_id, default_prior)),
                    "matrix": "surface_water",
                    "source": "BioTransformer:ENVMICRO/metabolicReactions.json",
                    "btmr_id": entry.get("btmrID"),
                }
            )

    exports = [
        (
            rules_root / "hydrolysis" / "biotransformer_hydrolysis_rules.json",
            "hydrolysis",
            hydrolysis_rules,
            "GNU LGPL v2.1 — BioTransformer (Djoumbou-Feunang et al., 2019)",
        ),
        (
            rules_root / "oxidation" / "biotransformer_oxidation_rules.json",
            "oxidation",
            oxidation_rules,
            "GNU LGPL v2.1 — BioTransformer (Djoumbou-Feunang et al., 2019)",
        ),
        (
            rules_root / "envmicro" / "biotransformer_envmicro_rules.json",
            "envmicro",
            envmicro_rules,
            "CC-BY-NC-SA 4.0 — Eawag-BBD/PPS via BioTransformer ENVMICRO",
        ),
    ]

    for out_path, ptype, items, lic in exports:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "1.0.0",
            "pathway_type": ptype,
            "environmental_matrix": "surface_water",
            "license_notice": lic,
            "rule_count": len(items),
            "rules": items,
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        audit["extracted"][ptype] = {"file": out_path.name, "rule_count": len(items)}

    audit["photolysis_rules_in_biotransformer"] = 0
    audit["status"] = "ok"
    return audit


def validate_rule_file_schema(rule_path: Path) -> Dict[str, Any]:
    """Validate JSON rulebook schema and return structured validation results."""
    errors: List[str] = []
    if not rule_path.is_file():
        return {"valid": False, "file": rule_path.name, "errors": ["file_not_found"], "rule_count": 0}
    try:
        data = json.loads(rule_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"valid": False, "file": rule_path.name, "errors": [f"invalid_json:{exc}"], "rule_count": 0}

    if not isinstance(data, dict):
        return {"valid": False, "file": rule_path.name, "errors": ["root_must_be_object"], "rule_count": 0}

    for req_key in ("schema_version", "pathway_type", "environmental_matrix", "rules"):
        if req_key not in data:
            errors.append(f"missing_top_level_key:{req_key}")

    rules_list = data.get("rules")
    if not isinstance(rules_list, list):
        errors.append("rules_must_be_list")
        rules_list = []

    for idx, item in enumerate(rules_list):
        if not isinstance(item, dict):
            errors.append(f"rule[{idx}]:not_an_object")
            continue
        for rkey in ("rule_id", "name", "pathway_type", "smirks"):
            if not item.get(rkey):
                errors.append(f"rule[{idx}]:missing_{rkey}")
        smirks = str(item.get("smirks", ""))
        if smirks and ">>" not in smirks:
            errors.append(f"rule[{idx}]:smirks_missing_reaction_arrow")
        if "prior_probability" in item:
            try:
                p = float(item["prior_probability"])
                if not (0.0 < p < 1.0):
                    errors.append(f"rule[{idx}]:prior_probability_out_of_open_unit_interval")
            except (TypeError, ValueError):
                errors.append(f"rule[{idx}]:prior_probability_not_numeric")

    return {
        "valid": len(errors) == 0,
        "file": rule_path.name,
        "pathway_type": data.get("pathway_type"),
        "rule_count": len(rules_list),
        "errors": errors,
    }


def load_rule_file(rule_path: Path) -> Tuple[RuleSet, Dict[str, Any]]:
    """Load a standardized JSON rule file; handles empty rule lists (e.g., photolysis) cleanly."""
    if not rule_path.is_file():
        return (
            RuleSet(pathway_type="unknown", rules=[], provenance="missing_file", source_file=rule_path.name),
            {"file": rule_path.name, "status": "missing_file", "rule_count": 0},
        )
    data = json.loads(rule_path.read_text(encoding="utf-8"))
    ptype = data.get("pathway_type", "unknown")
    rules: List[ReactionRule] = []
    for raw in data.get("rules", []):
        smirks = (raw.get("smirks") or "").strip()
        if not smirks or ">>" not in smirks:
            continue
        rules.append(
            ReactionRule(
                rule_id=str(raw["rule_id"]),
                name=str(raw.get("name", raw["rule_id"])),
                pathway_type=str(raw.get("pathway_type", ptype)),
                smirks=smirks,
                reactant_smarts=list(raw.get("reactant_smarts") or []),
                excluded_reactant_smarts=list(raw.get("excluded_reactant_smarts") or []),
                prior_probability=float(raw.get("prior_probability", 0.5)),
                matrix=str(raw.get("matrix", data.get("environmental_matrix", "surface_water"))),
                source=str(raw.get("source", rule_path.name)),
                btmr_id=raw.get("btmr_id"),
            )
        )
    ruleset = RuleSet(
        pathway_type=ptype,
        rules=rules,
        provenance=str(data.get("provenance", rule_path.name)),
        source_file=rule_path.name,
        license_notice=data.get("license_notice"),
    )
    status = "empty_rulebook" if not rules else "ok"
    return ruleset, {"file": rule_path.name, "pathway_type": ptype, "status": status, "rule_count": len(rules)}


def load_configured_rules(
    repo_root: Path,
    pathway_configs: Dict[str, Dict[str, Any]],
) -> Tuple[List[ReactionRule], Dict[str, Any]]:
    """Load all enabled pathways from `configs/pipeline.yaml` in deterministic order."""
    all_rules: List[ReactionRule] = []
    seen_ids = set()
    audit: Dict[str, Any] = {}
    for ptype in sorted(pathway_configs.keys()):
        cfg = pathway_configs[ptype]
        if not cfg.get("enabled", True):
            audit[ptype] = {"status": "disabled", "rule_count": 0}
            continue
        rel_files: List[str] = []
        if cfg.get("rules_files"):
            rel_files.extend(str(p) for p in cfg["rules_files"] if p)
        elif cfg.get("rules_file"):
            rel_files.append(str(cfg["rules_file"]))
        if not rel_files:
            audit[ptype] = {"status": "no_rules_file_configured", "rule_count": 0}
            continue
        if len(rel_files) == 1:
            rset, r_audit = load_rule_file(repo_root / rel_files[0])
            for rule in rset.rules:
                if rule.rule_id not in seen_ids:
                    seen_ids.add(rule.rule_id)
                    all_rules.append(rule)
            audit[ptype] = r_audit
        else:
            file_audits: List[Dict[str, Any]] = []
            added_count = 0
            for rel_path in rel_files:
                rset, r_audit = load_rule_file(repo_root / rel_path)
                file_audits.append(r_audit)
                for rule in rset.rules:
                    if rule.rule_id not in seen_ids:
                        seen_ids.add(rule.rule_id)
                        all_rules.append(rule)
                        added_count += 1
            statuses = {a["status"] for a in file_audits}
            audit[ptype] = {
                "files": [a["file"] for a in file_audits],
                "pathway_type": ptype,
                "status": "ok" if added_count > 0 else ("missing_file" if statuses == {"missing_file"} else "empty_rulebook"),
                "rule_count": added_count,
                "sources": file_audits,
            }
    all_rules.sort(key=lambda r: (r.pathway_type, r.rule_id))
    return all_rules, audit
