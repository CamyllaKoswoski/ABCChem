"""Offline unit tests for cached batch connectors, deduplication, fault isolation, and metric evolution."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from abcchem_ecotox.data_engineering.online_connectors import (
    BatchConnectorConfig,
    CachedDatabaseClient,
    CompoundFetchResult,
    parse_pubchem_ecotox_daphnia_48h,
    resolve_compound_batch,
)
from abcchem_ecotox.transformation.cascade_engine import CascadeConfig, run_deterministic_cascade
from abcchem_ecotox.transformation.rule_schema import ReactionRule
from run_incremental_cycle import (
    compute_metric_deltas,
    extract_metric_snapshot,
    merge_and_deduplicate_cohort,
    merge_and_deduplicate_qsar_rows,
)


def test_offline_default_blocks_network_and_uses_disk_cache(tmp_path: Path) -> None:
    called = {"get": 0, "post": 0}

    def fail_get(url: str, timeout: float):
        called["get"] += 1
        raise AssertionError("HTTP GET should never be called when allow_online=False")

    def fail_post(url: str, payload: dict, timeout: float):
        called["post"] += 1
        raise AssertionError("HTTP POST should never be called when allow_online=False")

    cfg = BatchConnectorConfig(cache_dir=tmp_path)
    assert cfg.allow_online is False
    client = CachedDatabaseClient(cfg, http_get_fn=fail_get, http_post_fn=fail_post)

    miss = client.cached_get_json("pubchem_props", "caffeine", "https://example.invalid/caffeine")
    assert miss["ok"] is False
    assert miss["status"] == "offline_cache_miss"
    assert called["get"] == 0

    cfile = client._cache_file("pubchem_props", "caffeine")
    cfile.parent.mkdir(parents=True, exist_ok=True)
    cfile.write_text(
        json.dumps({"ok": True, "status": "http_200", "data": {"PropertyTable": {"Properties": [{"CID": 2519, "CanonicalSMILES": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "InChIKey": "RYYVLZVUVIJVGH-UHFFFAOYSA-N", "MolecularWeight": "194.19"}]}}}),
        encoding="utf-8",
    )
    hit = client.fetch_pubchem_by_name("Caffeine")
    assert hit["ok"] is True
    assert hit["status"] == "ok_cache"
    assert hit["cid"] == 2519
    assert called["get"] == 0


def test_partial_batch_failure_isolation_never_aborts_batch(tmp_path: Path) -> None:
    def stub_get(url: str, timeout: float):
        if "BrokenCompound" in url:
            raise TimeoutError("simulated upstream timeout")
        if "BadSmilesChem" in url:
            return 200, json.dumps(
                {
                    "PropertyTable": {
                        "Properties": [
                            {
                                "CID": 999999,
                                "CanonicalSMILES": "C1(invalid***smiles",
                                "InChIKey": "INVALID-KEY",
                                "MolecularWeight": "100.0",
                            }
                        ]
                    }
                }
            )
        if "Benzene" in url:
            return 200, json.dumps(
                {
                    "PropertyTable": {
                        "Properties": [
                            {
                                "CID": 241,
                                "CanonicalSMILES": "c1ccccc1",
                                "InChIKey": "UHOVQNZJYSORNB-UHFFFAOYSA-N",
                                "MolecularWeight": "78.11",
                            }
                        ]
                    }
                }
            )
        if "synonyms" in url:
            return 200, json.dumps({"InformationList": {"Information": [{"Synonym": ["71-43-2"]}]}})
        return 404, "{}"

    cfg = BatchConnectorConfig(
        cache_dir=tmp_path,
        allow_online=True,
        request_delay_seconds=0.0,
        query_cts=False,
        query_pubchem_ecotox=False,
    )
    client = CachedDatabaseClient(cfg, http_get_fn=stub_get)
    targets = [
        {"name": "BrokenCompound", "cohort": "incremental_batch"},
        {"name": "BadSmilesChem", "cohort": "incremental_batch"},
        {"name": "Benzene", "cohort": "incremental_batch"},
    ]
    results = resolve_compound_batch(targets=targets, client=client)
    assert len(results) == 3

    by_name = {r.input_name: r for r in results}
    assert by_name["BrokenCompound"].smiles_valid is False
    assert any("TimeoutError" in e for e in by_name["BrokenCompound"].errors)
    assert by_name["BadSmilesChem"].smiles_valid is False
    assert by_name["Benzene"].smiles_valid is True
    assert by_name["Benzene"].casrn == "71-43-2"
    assert by_name["Benzene"].inchikey == "UHOVQNZJYSORNB-UHFFFAOYSA-N"


def test_zero_tp_compound_preserves_precursor_only() -> None:
    rule = ReactionRule(
        rule_id="TEST_NO_MATCH",
        name="Halide only rule",
        pathway_type="photolysis",
        smirks="[c:1][Cl]>>[c:1][OH]",
        reactant_smarts=["[c][Cl]"],
        prior_probability=0.5,
    )
    nodes, edges, summary = run_deterministic_cascade(
        parent_smiles="CC(C)(c1ccc(O)cc1)c1ccc(O)cc1",
        parent_label="Bisphenol A",
        rules=[rule],
        config=CascadeConfig(max_generations=2),
    )
    assert len(nodes) == 1
    assert len(edges) == 0
    assert summary["total_nodes"] == 1
    assert summary["total_edges"] == 0


def test_deduplication_and_strict_pugview_parser() -> None:
    pugview_sample = {
        "Record": {
            "Section": [
                {
                    "Information": [
                        {"Value": {"StringWithMarkup": [{"String": "EC50; Species: Ceriodaphnia dubia; 8160 ug/L for 48 hr"}]}},
                        {"Value": {"StringWithMarkup": [{"String": "EC50; Species: Daphnia magna; 25720 ug/L for 24 hr"}]}},
                        {"Value": {"StringWithMarkup": [{"String": "LC50; Species: Daphnia magna; > 100 mg/L for 48 hr"}]}},
                        {"Value": {"StringWithMarkup": [{"String": "Daphnia magna 48 hr LC50 = 10 mg/L"}]}},
                    ]
                }
            ]
        }
    }
    parsed = parse_pubchem_ecotox_daphnia_48h(pugview_sample, mw=200.0)
    assert len(parsed) == 1
    assert parsed[0]["endpoint_group"] == "LC50"
    assert parsed[0]["conc_mg_L"] == 10.0
    assert abs(parsed[0]["pLC50"] - 4.3010) < 1e-3

    existing_qsar = [
        {
            "compound_key": "IK_EXIST",
            "dtxsid": "DTXSID0001",
            "casrn": "100-00-5",
            "inchikey": "IK_EXIST",
            "chemical_name": "ExistingChem",
            "species": "Daphnia magna",
            "duration_h": 48.0,
            "smiles": "c1ccccc1",
            "mw": 78.11,
            "n_records": 1,
            "n_lc50_records": 1,
            "n_ec50_records": 0,
            "endpoints_present": "LC50",
            "original_units_present": "mg/L",
            "target_unit": "-log10(mol/L)",
            "mass_unit": "mg/L",
            "median_conc_mg_L": 10.0,
            "median_pLC50": 3.89,
            "median_lc50_pLC50": 3.89,
            "median_ec50_pLC50": "",
            "pLC50_min": 3.89,
            "pLC50_max": 3.89,
            "opera_logp": "",
            "opera_ws": "",
            "opera_ws_unit": "",
            "opera_hl": "",
            "pubchem_cid": "",
            "pubchem_xlogp": "",
            "pubchem_tpsa": "",
            "echa_iuclid_record_count": 0,
        }
    ]
    fetch_batch = [
        CompoundFetchResult(
            input_name="DuplicateByCAS",
            casrn="100-00-5",
            inchikey="IK_OTHER",
            smiles="c1ccccc1",
            mw=78.11,
            smiles_valid=True,
            ecotox_experimental_pLC50=3.90,
            ecotox_n_records=1,
        ),
        CompoundFetchResult(
            input_name="NoEcotoxChem",
            casrn="200-00-1",
            inchikey="IK_NOECO",
            smiles="CCO",
            mw=46.07,
            smiles_valid=True,
            ecotox_experimental_pLC50=None,
            ecotox_n_records=0,
        ),
        CompoundFetchResult(
            input_name="BrandNewValidChem",
            casrn="300-00-2",
            inchikey="IK_NEW",
            smiles="CC(=O)O",
            mw=60.05,
            smiles_valid=True,
            ecotox_experimental_pLC50=3.15,
            ecotox_n_records=1,
            ecotox_records=parsed,
        ),
    ]
    merged_qsar, q_audit = merge_and_deduplicate_qsar_rows(existing_qsar, fetch_batch)
    assert len(merged_qsar) == 2
    assert q_audit["new_qsar_rows_added"] == 1
    assert q_audit["added_compounds"] == ["BrandNewValidChem"]
    assert q_audit["already_present_deduplicated"] == ["DuplicateByCAS"]
    assert q_audit["skipped_no_ecotox"] == ["NoEcotoxChem"]

    existing_pilots = [{"name": "ExistingChem", "casrn": "100-00-5", "inchikey": "IK_EXIST"}]
    merged_coh, c_audit = merge_and_deduplicate_cohort(existing_pilots, fetch_batch)
    assert c_audit["new_cohort_compounds_added"] == 2
    assert c_audit["already_in_cohort_deduplicated"] == ["DuplicateByCAS"]
    assert len(merged_coh) == 3


def test_before_after_metric_comparison_deltas() -> None:
    before_bench = {
        "dataset_counts": {"train_size": 100, "test_size": 30},
        "committee": {
            "calibration_scale": 1.25,
            "test_metrics": {"rmse": 1.15, "mae": 0.85, "r2": 0.55, "n_samples": 30},
            "test_uq_metrics": {"picp": 0.92, "mpiw": 4.40},
        },
        "individual_models": {
            "gnn": {
                "test_metrics": {"rmse": 1.20, "mae": 0.90, "r2": 0.50, "n_samples": 30},
                "test_uq_metrics": {"picp": 0.88, "mpiw": 3.80},
            }
        },
    }
    after_bench = {
        "dataset_counts": {"train_size": 120, "test_size": 35},
        "committee": {
            "calibration_scale": 1.20,
            "test_metrics": {"rmse": 1.05, "mae": 0.78, "r2": 0.62, "n_samples": 35},
            "test_uq_metrics": {"picp": 0.94, "mpiw": 4.10},
        },
        "individual_models": {
            "gnn": {
                "test_metrics": {"rmse": 1.12, "mae": 0.84, "r2": 0.57, "n_samples": 35},
                "test_uq_metrics": {"picp": 0.91, "mpiw": 3.70},
            }
        },
    }
    b_snap = extract_metric_snapshot(before_bench)
    a_snap = extract_metric_snapshot(after_bench)
    deltas = compute_metric_deltas(b_snap, a_snap)
    assert deltas["committee"]["rmse"] == -0.1
    assert deltas["committee"]["mae"] == -0.07
    assert deltas["committee"]["r2"] == 0.07
    assert deltas["committee"]["picp"] == 0.02
    assert deltas["committee"]["mpiw"] == -0.3
    assert deltas["individual_models"]["gnn"]["rmse"] == -0.08
