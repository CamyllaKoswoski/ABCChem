"""Offline unit tests for core scientific logic, parsers, Bayesian UQ, and public-repo hygiene."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from abcchem_ecotox.data_engineering.dsstox_loader import normalize_casrn
from abcchem_ecotox.data_engineering.ecotox_loader import (
    parse_duration_hours,
    standardize_concentration,
)
from abcchem_ecotox.evaluation.metrics import compute_regression_metrics, compute_uq_metrics
from abcchem_ecotox.graph.risk import classify_acute_aquatic_risk
from abcchem_ecotox.models.bayesian.pathway_uncertainty import BayesianPathwayModel
from abcchem_ecotox.models.bayesian.prediction_uncertainty import (
    EnsembleUncertaintyCalibrator,
    plc50_to_mg_l,
)
from abcchem_ecotox.config import load_yaml_config, resolve_local_paths
from abcchem_ecotox.data_engineering.external_benchmarks_loader import (
    load_cts_exports,
    load_echa_chem_search_exports,
    load_vega_hub_exports,
)
from abcchem_ecotox.transformation.rule_schema import load_rule_file, validate_rule_file_schema


class TestNormalizationAndUnits(unittest.TestCase):
    def test_normalize_casrn(self) -> None:
        self.assertEqual(normalize_casrn("121755"), "121-75-5")
        self.assertEqual(normalize_casrn("50000.0"), "50-00-0")
        self.assertEqual(normalize_casrn("1912-24-9"), "1912-24-9")
        self.assertIsNone(normalize_casrn("NR"))

    def test_duration_parsing(self) -> None:
        self.assertEqual(parse_duration_hours("48", "h"), 48.0)
        self.assertEqual(parse_duration_hours("2", "d"), 48.0)
        self.assertIsNone(parse_duration_hours("NR", "h"))

    def test_concentration_standardization(self) -> None:
        mg_l, mol_l, plc50, err = standardize_concentration("100", "mg/L", molecular_weight=100.0)
        self.assertIsNone(err)
        self.assertAlmostEqual(mg_l, 100.0, places=6)
        self.assertAlmostEqual(mol_l, 1e-3, places=9)
        self.assertAlmostEqual(plc50, 3.0, places=6)

        self.assertAlmostEqual(plc50_to_mg_l(3.0, 100.0), 100.0, places=6)

        mg_l2, mol_l2, plc50_2, err2 = standardize_concentration("10", "mg/L", molecular_weight=None)
        self.assertEqual(mg_l2, 10.0)
        self.assertIsNone(mol_l2)
        self.assertIsNone(plc50_2)
        self.assertEqual(err2, "missing_molecular_weight_for_pLC50")

        _, _, _, err3 = standardize_concentration("NR", "mg/dm3", molecular_weight=200.0)
        self.assertEqual(err3, "non_numeric_concentration")


class TestBayesianInferenceAndRisk(unittest.TestCase):
    def test_bayesian_pathway_updates_and_propagation(self) -> None:
        bm = BayesianPathwayModel(prior_strength=2.0, default_prior=0.5, mc_samples=500, seed=7)
        p0 = bm.register_rule("R1", 0.5)
        self.assertAlmostEqual(p0.mean, 0.5, places=6)

        p1 = bm.update_evidence("R1", successes=8, trials=10)
        self.assertAlmostEqual(p1.mean, 0.75, places=6)

        est = bm.estimate_path(["R1", "R2"])
        self.assertGreater(est.mean, 0.0)
        self.assertLess(est.ci_low, est.mean)
        self.assertGreater(est.ci_high, est.mean)

    def test_ensemble_uncertainty_calibrator(self) -> None:
        cal = EnsembleUncertaintyCalibrator(credible_interval=0.95)
        pred = cal.combine_single(
            {"rf": (4.0, 0.3), "gbm": (4.4, 0.25), "dnn": (4.2, 0.4)},
            molecular_weight=200.0,
        )
        self.assertGreater(pred.uncertainty_std, 0.0)
        self.assertLess(pred.ci_low, pred.plc50_pred)
        self.assertGreater(pred.ci_high, pred.plc50_pred)
        self.assertIsNotNone(pred.lc50_pred_mg_L)

    def test_ghs_risk_classification(self) -> None:
        self.assertEqual(classify_acute_aquatic_risk(0.5), "CRITICAL")
        self.assertEqual(classify_acute_aquatic_risk(5.0), "HIGH")
        self.assertEqual(classify_acute_aquatic_risk(50.0), "MODERATE")
        self.assertEqual(classify_acute_aquatic_risk(500.0), "LOW")
        self.assertEqual(classify_acute_aquatic_risk(None), "UNDETERMINED")


class TestRulesAndMetrics(unittest.TestCase):
    def test_photolysis_rulebook_schema_and_empty_handling(self) -> None:
        photo_file = REPO_ROOT / "rules" / "photolysis" / "photolysis_rules.json"
        schema_res = validate_rule_file_schema(photo_file)
        self.assertTrue(schema_res["valid"], msg=str(schema_res))
        self.assertGreaterEqual(schema_res["rule_count"], 32)

        rset, audit = load_rule_file(photo_file)
        self.assertEqual(rset.pathway_type, "photolysis")
        self.assertEqual(len(rset.rules), schema_res["rule_count"])
        self.assertEqual(audit["status"], "ok")

        with tempfile.TemporaryDirectory() as td:
            empty_path = Path(td) / "empty_photo.json"
            empty_path.write_text(
                '{"schema_version":"1.0.0","pathway_type":"photolysis","environmental_matrix":"surface_water","rules":[]}',
                encoding="utf-8",
            )
            e_rset, e_audit = load_rule_file(empty_path)
            self.assertEqual(len(e_rset.rules), 0)
            self.assertEqual(e_audit["status"], "empty_rulebook")

    def test_yaml_config_and_gitignore_safety(self) -> None:
        cfg = load_yaml_config(REPO_ROOT / "configs" / "pipeline.yaml")
        self.assertEqual(cfg["project"]["mode"], "offline_only")
        self.assertEqual(cfg["transformation_cascade"]["max_generations"], 2)

        gitignore_txt = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
        self.assertIn(".env", gitignore_txt)
        self.assertIn("*.pdf", gitignore_txt)
        self.assertIn("rules/**/biotransformer_*.json", gitignore_txt)

        env_example_txt = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
        self.assertNotIn("/home/", env_example_txt)

    def test_exact_metrics(self) -> None:
        reg = compute_regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
        self.assertAlmostEqual(reg["rmse"], 0.0, places=9)
        self.assertAlmostEqual(reg["r2"], 1.0, places=9)

        uq = compute_uq_metrics([1.0, 2.0], [1.0, 2.0], [0.5, 0.5], credible_interval=0.95)
        self.assertEqual(uq["picp"], 1.0)
        self.assertGreater(uq["mpiw"], 0.0)

    def test_external_exports_handle_empty_and_missing_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "pchemprop_batch_empty.csv").write_text("", encoding="utf-8")

            cts_rows, cts_audit = load_cts_exports([root])
            self.assertEqual(cts_rows, {})
            self.assertEqual(cts_audit["status"], "only_empty_0_byte_files_found")
            self.assertEqual(cts_audit["empty_files_0_bytes"], ["pchemprop_batch_empty.csv"])

            (root / "pchemprop_sample.csv").write_text(
                'smiles,formula,iupac,mass,exactMass,water_sol (chemaxon),"kow_no_ph (chemaxon, KLOP)","melting_point (epi, src=""/loader.gif"")","log_bcf (test)"\n'
                'CN(C)C(=O)NC1=CC(Cl)=C(Cl)C=C1,C9H10Cl2N2O,diuron,233.09,232.01,1.69e+2,2.35,<img,error\n',
                encoding="utf-8",
            )
            cts_map, cts_audit2 = load_cts_exports([root])
            self.assertEqual(cts_audit2["status"], "ok_pchemprop_only_no_transformations")
            self.assertEqual(cts_audit2["unique_pchemprop_compounds"], 1)
            self.assertEqual(cts_audit2["photolysis_reactions_found"], 0)
            rec = next(iter(cts_map.values()))
            self.assertAlmostEqual(rec["water_sol_chemaxon_mg_L"], 169.0, places=4)
            self.assertAlmostEqual(rec["kow_chemaxon_klop"], 2.35, places=4)
            self.assertEqual(rec["loading_placeholder_count"], 1)
            self.assertEqual(rec["error_or_empty_count"], 1)

            vega_preds, vega_audit = load_vega_hub_exports([root])
            self.assertEqual(vega_preds, {})
            self.assertEqual(vega_audit["status"], "no_vega_export_found")

            echa_map, echa_audit = load_echa_chem_search_exports([root])
            self.assertEqual(echa_map, {})
            self.assertEqual(echa_audit["status"], "no_files_found")


if __name__ == "__main__":
    unittest.main()
