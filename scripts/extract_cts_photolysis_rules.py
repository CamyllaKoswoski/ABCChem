"""Extract and RDKit-validate photolysis SMARTS/SMIRKS rules from local US EPA CTS gentrans CSVs.

Selects photochemical routes present in local CTS `gentrans*.csv` files, verifies
canonical product reproduction in RDKit, and derives `prior_probability` from
empirical CTS `production` percentages.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from abcchem_ecotox.config import resolve_local_paths
from abcchem_ecotox.transformation.rule_schema import validate_rule_file_schema

CTS_PHOTOLYSIS_SMIRKS_CATALOG: Dict[str, Tuple[str, str, List[str]]] = {
    "Aromatic Halide Photohydrolysis": (
        "CTS_PHOTO_001",
        "[c:1][Cl,Br,F,I]>>[c:1][OH]",
        ["[c][Cl,Br,F,I]"],
    ),
    "Aromatic Photohydrodehalogenation": (
        "CTS_PHOTO_002",
        "[c:1][Cl,Br,F,I]>>[cH:1]",
        ["[c][Cl,Br,F,I]"],
    ),
    "Aromatic Amine Photohydrolysis": (
        "CTS_PHOTO_003",
        "[c:1][NH2]>>[c:1][OH]",
        ["[c][NH2]"],
    ),
    "Aromatic Carbamate Photohydrolysis": (
        "CTS_PHOTO_004",
        "[C:1][O:2][C](=[O])[NH:5][c:6]>>[C:1][OH:2].[NH2:5][c:6]",
        ["[C][O][C](=[O])[NH][c]"],
    ),
    "Aromatic Ether Photohydrolysis": (
        "CTS_PHOTO_005",
        "[c:1][O:2][C:3]>>[c:1][OH:2].[C:3]O",
        ["[c][O][C]"],
    ),
    "Aromatic Acetic Acid Photodecarboxylation": (
        "CTS_PHOTO_006",
        "[c:1][C;X4:2][C](=[O])[OH]>>[c:1][C:2]",
        ["[c][C;X4][C](=[O])[OH]"],
    ),
    "Aromatic Acetic Acid Photodecarboxylation to Alcohol": (
        "CTS_PHOTO_007",
        "[c:1][C;X4:2][C](=[O])[OH]>>[c:1][C:2]O",
        ["[c][C;X4][C](=[O])[OH]"],
    ),
    "Aromatic Acetic Acid Photodecarboxylation to Carbonyl": (
        "CTS_PHOTO_008",
        "[c:1][C;X4;!H0:2][C](=[O])[OH]>>[c:1][C:2]=O",
        ["[c][C;X4;!H0][C](=[O])[OH]"],
    ),
    "Benzaldehyde Photooxidation to Carboxylic Acid": (
        "CTS_PHOTO_009",
        "[c:1][CH1:2]=[O:3]>>[c:1][C:2](=[O:3])O",
        ["[c][CH1]=[O]"],
    ),
    "Phenoxyacetic Acid Photodecarboxylation": (
        "CTS_PHOTO_010",
        "[c:1][O:2][CH2:3][C](=[O])[OH]>>[c:1][O:2][CH3:3]",
        ["[c][O][CH2][C](=[O])[OH]"],
    ),
    "Phenoxyacetic Acid Photodecarboxylation to Carbonyl": (
        "CTS_PHOTO_011",
        "[c:1][O:2][CH2:3][C](=[O])[OH]>>[c:1][O:2][CH1:3]=O",
        ["[c][O][CH2][C](=[O])[OH]"],
    ),
    "Phenoxyphenol Dehalogenative Photocyclization to Dioxin": (
        "CTS_PHOTO_012",
        "[c:1]([OH:2]):[c:3][O:4][c:5]:[c:6][Cl]>>[c:1]1:[c:3][O:4][c:5]:[c:6][O:2]1",
        ["[c]([OH]):[c][O][c]:[c][Cl]"],
    ),
    "Phenoxyphenol Ether Photocleavage": (
        "CTS_PHOTO_013",
        "[c]([OH]):[c][O:3][c:4]>>[c:4][OH:3]",
        ["[c]([OH]):[c][O][c]"],
    ),
    "Phenoxyphenol Dehalogenative Photorearrangement": (
        "CTS_PHOTO_014",
        "[c:1]([OH:2]):[c:3][O:4][c:5]:[c:6][Cl]>>[c:1]([OH:2]):[c:3]-[c:6]:[c:5][OH:4]",
        ["[c]([OH]):[c][O][c]:[c][Cl]"],
    ),
    "Diphenylamine Dehalogenative Photocyclization to Carbazole": (
        "CTS_PHOTO_015",
        "[cH1:1]:[c:2][NH:3][c:4]:[c:5][Cl]>>[c:1]1:[c:2][NH:3][c:4]:[c:5]1",
        ["[cH1]:[c][NH][c]:[c][Cl]"],
    ),
    "Diphenylamine Photocyclization to Carbazole": (
        "CTS_PHOTO_016",
        "[cH1:1]:[c:2][NH:3][c:4]:[cH1:5]>>[c:1]1:[c:2][NH:3][c:4]:[c:5]1",
        ["[cH1]:[c][NH][c]:[cH1]"],
    ),
    "N-aryl Amide Photohydrolysis": (
        "CTS_PHOTO_017",
        "[c:1][N:2][C:3](=[O:4])[C:5]>>[c:1][N:2].[C:5][C:3](=[O:4])O",
        ["[c][N][C](=[O])[C]"],
    ),
    "s-Triazine Side Chain N-alkyl Photooxidation to Carbonyl": (
        "CTS_PHOTO_018",
        "[c:1]1[n:2][c:3][n:4][c:5]([NH:6][CH2:7][C:8])[n:9]1>>[c:1]1[n:2][c:3][n:4][c:5]([NH:6][C:7](=O)[C:8])[n:9]1",
        ["c1ncnc(N[CH2]C)n1"],
    ),
    "s-Triazine Side Chain Photochemical N-dealkylation": (
        "CTS_PHOTO_019",
        "[c:1]1[n:2][c:3][n:4][c:5]([NH:6][C;X4])[n:9]1>>[c:1]1[n:2][c:3][n:4][c:5]([NH2:6])[n:9]1",
        ["c1ncnc([NH][C;X4])n1"],
    ),
    "Sulfonamide N-C Photocleavage (6-5)": (
        "CTS_PHOTO_020",
        "[c:1][S:2](=[O:3])(=[O:4])[NH:5][c:6]>>[c:1][S:2](=[O:3])(=[O:4])[NH2:5].[cH:6]",
        ["[c][S](=[O])(=[O])[NH][c]"],
    ),
    "Sulfonamide Photohydrolysis": (
        "CTS_PHOTO_021",
        "[c:1][S:2](=[O:3])(=[O:4])[NH:5][c:6]>>[c:1][S:2](=[O:3])(=[O:4])O.[NH2:5][c:6]",
        ["[c][S](=[O])(=[O])[NH][c]"],
    ),
    "Sulfonamide S-C Photohydrolysis": (
        "CTS_PHOTO_022",
        "[c:1][S:2](=[O:3])(=[O:4])[NH:5][c:6]>>[cH:1].O[S:2](=[O:3])(=[O:4])[NH:5][c:6]",
        ["[c][S](=[O])(=[O])[NH][c]"],
    ),
    "Phenylurea Photochemical N-dealkylation": (
        "CTS_PHOTO_023",
        "[c:1][NH:2][C:3](=[O:4])[N:5]([C;X4])[#6,#1:6]>>[c:1][NH:2][C:3](=[O:4])[N:5][#6,#1:6]",
        ["[c][NH][C](=[O])[N]([C;X4])"],
    ),
    "Phenylurea N-methyl Photooxidation to N-formyl": (
        "CTS_PHOTO_024",
        "[c:1][NH:2][C:3](=[O:4])[N:5]([CH3:6])[#6,#1:7]>>[c:1][NH:2][C:3](=[O:4])[N:5]([CH1:6]=O)[#6,#1:7]",
        ["[c][NH][C](=[O])[N]([CH3])"],
    ),
    "Phenylurea N-formyl Photocleavage": (
        "CTS_PHOTO_025",
        "[c:1][NH:2][C:3](=[O:4])[N:5]([CH1]=O)[#6,#1:6]>>[c:1][NH:2][C:3](=[O:4])[N:5][#6,#1:6]",
        ["[c][NH][C](=[O])[N]([CH1]=O)"],
    ),
    "Diarylethene Photohydration": (
        "CTS_PHOTO_026",
        "[c:1][CH1:2]=[CH1:3][c:4]>>[c:1][CH2:2][CH1:3](O)[c:4]",
        ["[c][CH1]=[CH1][c]"],
    ),
    "Carbamazepine Photoepoxidation": (
        "CTS_PHOTO_027",
        "[c:1][CH1:2]=[CH1:3][c:4]>>[c:1][CH1:2]1O[CH1:3]1[c:4]",
        ["[c][CH1]=[CH1][c]"],
    ),
    "Diarylethene Photooxidation": (
        "CTS_PHOTO_028",
        "([c:1][CH1:2]=[CH1:3][c:4])>>([c:1][CH1:2]=O.[c:4][CH1:3]=O)",
        ["[c][CH1]=[CH1][c]"],
    ),
    "Zepine Photochemical Ring Contraction to Acridine": (
        "CTS_PHOTO_029",
        "[c:1]1[c:2][c:3][c:4][c:5]2[c:6]1[CH1:7]=[CH1][c:8]3[c:9][c:10][c:11][c:12][c:13]3[N:14]2[C](=[O])[NH2]>>[c:1]1[c:2][c:3][c:4][c:5]2[c:6]1[cH1:7][c:8]3[c:9][c:10][c:11][c:12][c:13]3[n:14]2",
        ["c1ccc2c(c1)C=Cc1ccccc1N2C(=O)N"],
    ),
    "Organothiophosphorus Ester Photorearrangement": (
        "CTS_PHOTO_030",
        "[P:1](=[S:2])([O:3][C:4])([O:5][C:6])[O:7][c:8]>>[P:1](=[O:7])([O:3][C:4])([O:5][C:6])[S:2][c:8]",
        ["[P](=[S])([O][C])([O][C])[O][c]"],
    ),
    "Organophosphorus Ester Photohydrolysis": (
        "CTS_PHOTO_031",
        "[P:1](=[S,O:2])([O:3][C:4])([O:5][C:6])[O:7][c:8]>>[P:1](=[S,O:2])([O:3][C:4])([O:5][C:6])O.[c:8][OH:7]",
        ["[P](=[S,O])([O][C])([O][C])[O][c]"],
    ),
    "Acetanilide O-dealkyl Dehalogenative Photocyclization to Morpholinone": (
        "CTS_PHOTO_032",
        "[c:1][N:2]([CH2:3][O:4][CH3])[C:5](=[O:6])[CH2:7][Cl]>>[c:1][N:2]1[CH2:3][O:4][CH2:7][C:5](=[O:6])1",
        ["[c][N]([CH2][O][CH3])[C](=[O])[CH2][Cl]"],
    ),
    "2-Naphthoxy Photorearrangement (C1)": (
        "CTS_PHOTO_033",
        "[c:1]1([O:2][CH3:3]):[cH1:4]:[c:5]2:[c:6]:[c:7]:[c:8]:[c:9]:[c:10]2:[c:11]:[c:12]1>>[c:1]1([OH:2]):[c:4]([CH3:3]):[c:5]2:[c:6]:[c:7]:[c:8]:[c:9]:[c:10]2:[c:11]:[c:12]1",
        ["[c]1([O][CH3]):[cH1]:[c]2:[c]:[c]:[c]:[c]:[c]2:[c]:[c]1"],
    ),
    "Aromatic Carboxylic Acid Photodecarboxylation": (
        "CTS_PHOTO_034",
        "[c:1][C](=[O])[OH]>>[cH:1]",
        ["[c][C](=[O])[OH]"],
    ),
    "Aromatic Carboxylic Acid Photodecarboxylation to Alcohol": (
        "CTS_PHOTO_035",
        "[c:1][C](=[O])[OH]>>[c:1][OH]",
        ["[c][C](=[O])[OH]"],
    ),
    "Benzyl Phenyl Ether Photorearrangement (o)": (
        "CTS_PHOTO_036",
        "[c:1]([O:2][C;X4:3][c:4]):[cH1:5]>>[c:1]([OH:2]):[c:5][C:3][c:4]",
        ["[c]([O][C;X4][c]):[cH1]"],
    ),
    "Fluoroquinolone Ethylenediamine Photochemical N-dealkylation": (
        "CTS_PHOTO_037",
        "[c:1][NH:2][CH2][CH2][NH2]>>[c:1][NH2:2]",
        ["[c][NH][CH2][CH2][NH2]"],
    ),
    "Fluoroquinolone Fluoride Photohydrolysis": (
        "CTS_PHOTO_038",
        "[c:1]([F]):[c:2][#7:3]>>[c:1]([OH]):[c:2][#7:3]",
        ["[c]([F]):[c][#7]"],
    ),
    "Fluoroquinolone Photohydrodefluorination": (
        "CTS_PHOTO_039",
        "[c:1]([F]):[c:2][#7:3]>>[cH:1]:[c:2][#7:3]",
        ["[c]([F]):[c][#7]"],
    ),
    "Fluoroquinolone Piperazine Photochemical Bis N-dealkylation": (
        "CTS_PHOTO_040",
        "[c:1][N:2]1[CH2:3][CH2:4][NH:5][CH2][CH2]1>>[c:1][NH:2][CH2:3][CH2:4][NH2:5]",
        ["[c][N]1[CH2][CH2][NH][CH2][CH2]1"],
    ),
    "Trifluoromethyl Photohydrolysis": (
        "CTS_PHOTO_041",
        "[c:1][C:2]([F])([F])[F]>>[c:1][C:2](=O)O",
        ["[c][C]([F])([F])[F]"],
    ),
}

CTS_HYDROLYSIS_SMIRKS_CATALOG: Dict[str, Tuple[str, str, List[str]]] = {
    "Imide Hydrolysis": (
        "CTS_HYDRO_001",
        "[c:1]1:[c:10][n,N:8]([#6:9])[c,C:6](=[O:7])[n,N:4]([#6:5])[c,C:2]1(=[O:3])>>[c:1]([C:2](=[O:3])[OH]):[c:10][N:8]([#6:9])[C:6](=[O:7])[NH:4][#6:5]",
        ["[c]1:[c][n,N]([#6])[c,C](=[O])[n,N]([#6])[c,C]1(=[O])"],
    ),
    "Epoxide hydrolysis": (
        "CTS_HYDRO_002",
        "[C:1]1[O:2][C:3]1>>[C:1]([OH:2])[C:3][OH]",
        ["[C]1[O][C]1"],
    ),
    "Carbamate Hydrolysis": (
        "CTS_HYDRO_003",
        "[C:1][O:2][C](=[O])[NH:3][c:4]>>[C:1][OH:2].[NH2:3][c:4]",
        ["[C][O][C](=[O])[NH][c]"],
    ),
    "Lactam Hydrolysis": (
        "CTS_HYDRO_004",
        "[c:1][N:2]1[CH2:3][O:4][CH2:5][C:6]1(=[O:7])>>[c:1][NH:2][CH2:3][O:4][CH2:5][C:6](=[O:7])[OH]",
        ["[c][N]1[CH2][O][CH2][C]1(=[O])"],
    ),
    "Halogenated Aliphatics: Nucleophilic Substitution (no adjacent X)": (
        "CTS_HYDRO_005",
        "[C:1](=[O:2])[CH2:3][Cl,Br,I]>>[C:1](=[O:2])[CH2:3][OH]",
        ["[C](=[O])[CH2][Cl,Br,I]"],
    ),
}


def _validate_catalog_rules(
    catalog: Dict[str, Tuple[str, str, List[str]]],
    route_pairs: Dict[str, List[Tuple[str, str, str, float, str]]],
    pathway_type: str,
    reference_prefix: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    from rdkit import Chem
    from rdkit.Chem import rdChemReactions

    validated_rules: List[Dict[str, Any]] = []
    validation_details: List[Dict[str, Any]] = []

    for route_name in sorted(route_pairs.keys()):
        if route_name not in catalog:
            continue
        rule_id, smirks, reactant_smarts = catalog[route_name]
        rxn = rdChemReactions.ReactionFromSmarts(smirks)
        pairs = route_pairs[route_name]

        matched_pairs = 0
        total_pairs = 0
        prods_pct = []
        source_files = sorted({p[0] for p in pairs})
        seen_pair_keys = set()

        for _, p_smi, t_smi, prod_pct, _ in pairs:
            if prod_pct > 0:
                prods_pct.append(prod_pct)
            if (p_smi, t_smi) in seen_pair_keys:
                continue
            seen_pair_keys.add((p_smi, t_smi))
            pmol = Chem.MolFromSmiles(p_smi)
            tmol = Chem.MolFromSmiles(t_smi)
            if pmol is None or tmol is None:
                continue
            total_pairs += 1
            exp_iso = Chem.MolToSmiles(tmol, canonical=True, isomericSmiles=True)
            exp_flat = Chem.MolToSmiles(tmol, canonical=True, isomericSmiles=False)
            got_iso = set()
            got_flat = set()
            for pset in rxn.RunReactants((pmol,)):
                for out_m in pset:
                    try:
                        Chem.SanitizeMol(out_m)
                        got_iso.add(Chem.MolToSmiles(out_m, canonical=True, isomericSmiles=True))
                        got_flat.add(Chem.MolToSmiles(out_m, canonical=True, isomericSmiles=False))
                    except Exception:
                        pass
            if exp_iso in got_iso or exp_flat in got_flat:
                matched_pairs += 1

        if matched_pairs == 0:
            validation_details.append(
                {
                    "rule_id": rule_id,
                    "route": route_name,
                    "status": "rejected_failed_rdkit_reproduction",
                    "matched_pairs": matched_pairs,
                    "total_unique_pairs": total_pairs,
                }
            )
            continue

        mean_prod = (sum(prods_pct) / len(prods_pct)) if prods_pct else None
        prior_prob = round(min(max((mean_prod / 100.0) if mean_prod is not None else 0.5, 0.01), 0.99), 4)
        validated_rules.append(
            {
                "rule_id": rule_id,
                "name": route_name,
                "pathway_type": pathway_type,
                "smirks": smirks,
                "reactant_smarts": reactant_smarts,
                "excluded_reactant_smarts": [],
                "prior_probability": prior_prob,
                "matrix": "surface_water",
                "reference": (
                    f"{reference_prefix} ({len(source_files)} local exports: "
                    f"{', '.join(source_files[:3])}{'...' if len(source_files) > 3 else ''})"
                ),
                "cts_mean_production_pct": round(mean_prod, 2) if mean_prod is not None else None,
                "rdkit_verified_pairs": f"{matched_pairs}/{total_pairs}",
            }
        )
        validation_details.append(
            {
                "rule_id": rule_id,
                "route": route_name,
                "status": "validated",
                "matched_pairs": matched_pairs,
                "total_unique_pairs": total_pairs,
                "cts_mean_production_pct": round(mean_prod, 2) if mean_prod is not None else None,
                "prior_probability": prior_prob,
                "source_files_count": len(source_files),
            }
        )

    validated_rules.sort(key=lambda r: r["rule_id"])
    return validated_rules, validation_details


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract and RDKit-validate photolysis and hydrolysis SMARTS/SMIRKS rules from local CTS gentrans CSVs."
    )
    parser.add_argument("--cts-dir", type=Path, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "rules" / "photolysis" / "photolysis_rules.json",
    )
    parser.add_argument(
        "--hydrolysis-output",
        type=Path,
        default=REPO_ROOT / "rules" / "hydrolysis" / "cts_hydrolysis_rules.json",
    )
    args = parser.parse_args()

    paths = resolve_local_paths()
    search_dirs = [
        d for d in (args.cts_dir, paths.external_exports_dir, paths.cts_exports_dir, paths.cts_dir)
        if d and d.is_dir()
    ]

    gentrans_files: List[Path] = []
    seen = set()
    for d in search_dirs:
        for p in sorted(d.glob("gentrans_*.csv")):
            if p.resolve() not in seen and p.stat().st_size > 0:
                seen.add(p.resolve())
                gentrans_files.append(p)

    photo_route_pairs: Dict[str, List[Tuple[str, str, str, float, str]]] = defaultdict(list)
    hydro_route_pairs: Dict[str, List[Tuple[str, str, str, float, str]]] = defaultdict(list)
    unmapped_photo_routes = set()

    for fpath in gentrans_files:
        with fpath.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
            rows = list(csv.DictReader(fh))
        by_gk = {r["genKey"].strip(): r for r in rows if r.get("genKey")}
        for gk, row in by_gk.items():
            route = (row.get("routes") or "").strip()
            if not route:
                continue
            parts = gk.split(".")
            parent_gk = ".".join(parts[:-1]) if len(parts) > 1 else None
            parent_row = by_gk.get(parent_gk) if parent_gk else None
            if not parent_row:
                continue
            p_smi = (parent_row.get("smiles") or "").strip()
            t_smi = (row.get("smiles") or "").strip()
            try:
                prod_pct = float(row.get("production", ""))
            except ValueError:
                prod_pct = 0.0
            if not (p_smi and t_smi):
                continue
            item = (fpath.name, p_smi, t_smi, prod_pct, (row.get("likelihood") or "").strip())
            if "photo" in route.lower():
                if route in CTS_PHOTOLYSIS_SMIRKS_CATALOG:
                    photo_route_pairs[route].append(item)
                else:
                    unmapped_photo_routes.add(route)
            elif route in CTS_HYDROLYSIS_SMIRKS_CATALOG:
                hydro_route_pairs[route].append(item)

    validated_photo, photo_details = _validate_catalog_rules(
        CTS_PHOTOLYSIS_SMIRKS_CATALOG,
        photo_route_pairs,
        pathway_type="photolysis",
        reference_prefix="US EPA CTS Environmental Direct Photolysis",
    )
    validated_hydro, hydro_details = _validate_catalog_rules(
        CTS_HYDROLYSIS_SMIRKS_CATALOG,
        hydro_route_pairs,
        pathway_type="hydrolysis",
        reference_prefix="US EPA CTS Environmental Hydrolysis",
    )

    photo_payload = {
        "schema_version": "1.0.0",
        "pathway_type": "photolysis",
        "environmental_matrix": "surface_water",
        "status": "curated_from_local_us_epa_cts_gentrans",
        "provenance": (
            f"Regras SMARTS/SMIRKS de fotólise direta extraídas e validadas no RDKit "
            f"contra pares reais reagente->produto de {len(gentrans_files)} arquivos locais "
            f"US EPA CTS (gentrans*.csv, Reaction System Guidelines -> Environmental)."
        ),
        "rule_count": len(validated_photo),
        "rules": validated_photo,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(photo_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    hydro_payload = {
        "schema_version": "1.0.0",
        "pathway_type": "hydrolysis",
        "environmental_matrix": "surface_water",
        "status": "curated_from_local_us_epa_cts_gentrans",
        "provenance": (
            f"Regras SMARTS/SMIRKS de hidrólise ambiental extraídas e validadas no RDKit "
            f"contra pares reais reagente->produto de {len(gentrans_files)} arquivos locais "
            f"US EPA CTS (gentrans*.csv, Reaction System Guidelines -> Environmental)."
        ),
        "rule_count": len(validated_hydro),
        "rules": validated_hydro,
    }
    args.hydrolysis_output.parent.mkdir(parents=True, exist_ok=True)
    args.hydrolysis_output.write_text(json.dumps(hydro_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    photo_schema_check = validate_rule_file_schema(args.output)
    hydro_schema_check = validate_rule_file_schema(args.hydrolysis_output)
    report = {
        "gentrans_files_scanned": len(gentrans_files),
        "validated_photolysis_rules": len(validated_photo),
        "validated_cts_hydrolysis_rules": len(validated_hydro),
        "unmapped_photo_routes_in_cts": sorted(unmapped_photo_routes),
        "schema_validation": photo_schema_check,
        "hydrolysis_schema_validation": hydro_schema_check,
        "details": photo_details,
        "hydrolysis_details": hydro_details,
    }
    out_report = REPO_ROOT / "outputs" / "reports" / "cts_photolysis_extraction_report.json"
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
