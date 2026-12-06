"""Offline unit tests for core scientific logic, parsers, Bayesian UQ, and public-repo hygiene."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from abcchem_ecotox.data_engineering.dsstox_loader import (
    extract_casrns,
    normalize_casrn,
    validate_smiles,
)
from abcchem_ecotox.data_engineering.echa_loader import load_echa_local_sources
from abcchem_ecotox.data_engineering.ecotox_loader import (
    deduplicate_ecotox_records,
    load_ecotox_daphnia_dataset,
    parse_duration_hours,
    standardize_concentration,
)
from abcchem_ecotox.data_engineering.integrator import aggregate_daphnia_by_compound
from abcchem_ecotox.data_engineering.opera_loader import load_opera_physicochemical
from abcchem_ecotox.data_engineering.pubchem_loader import load_pubchem_local_cache
from abcchem_ecotox.evaluation.metrics import compute_regression_metrics, compute_uq_metrics
from abcchem_ecotox.graph.risk import classify_acute_aquatic_risk
from abcchem_ecotox.models.bayesian.pathway_uncertainty import BayesianPathwayModel
from abcchem_ecotox.models.bayesian.prediction_uncertainty import (
    EnsembleUncertaintyCalibrator,
    plc50_to_mg_l,
)
from abcchem_ecotox.config import REPO_ROOT as CONFIG_REPO_ROOT, load_yaml_config, resolve_local_paths, resolve_repo_path
from abcchem_ecotox.data_engineering.external_benchmarks_loader import (
    load_cts_exports,
    load_cts_gentrans_parents,
    load_echa_chem_search_exports,
    load_vega_hub_exports,
)
from abcchem_ecotox.transformation.rule_schema import (
    load_configured_rules,
    load_rule_file,
    validate_rule_file_schema,
)


class TestNormalizationAndUnits(unittest.TestCase):
    def test_normalize_casrn(self) -> None:
        self.assertEqual(normalize_casrn("121755"), "121-75-5")
        self.assertEqual(normalize_casrn("50000.0"), "50-00-0")
        self.assertEqual(normalize_casrn("1.0004441E7"), "10004-44-1")
        self.assertEqual(normalize_casrn("1912-24-9"), "1912-24-9")
        self.assertIsNone(normalize_casrn("NR"))

    def test_duration_parsing(self) -> None:
        self.assertEqual(parse_duration_hours("48", "h"), 48.0)
        self.assertEqual(parse_duration_hours("2", "d"), 48.0)
        self.assertEqual(parse_duration_hours("2", "Day(s)"), 48.0)
        self.assertIsNone(parse_duration_hours("NR", "h"))

    def test_deduplicate_ecotox_records(self) -> None:
        recs = [
            {"inchikey": "IK1", "casrn": "50-00-0", "endpoint_group": "LC50", "duration_h": 48.0, "pLC50": 4.1234, "reference_number": "344"},
            {"inchikey": "IK1", "casrn": "50-00-0", "endpoint_group": "LC50", "duration_h": 48.0, "pLC50": 4.12341, "reference_number": "344.0"},
            {"inchikey": "IK1", "casrn": "50-00-0", "endpoint_group": "EC50", "duration_h": 48.0, "pLC50": 4.1234, "reference_number": "344"},
        ]
        unique, removed = deduplicate_ecotox_records(recs)
        self.assertEqual(len(unique), 2)
        self.assertEqual(removed, 1)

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
        self.assertGreaterEqual(schema_res["rule_count"], 41)

        rset, audit = load_rule_file(photo_file)
        self.assertEqual(rset.pathway_type, "photolysis")
        self.assertEqual(len(rset.rules), schema_res["rule_count"])
        self.assertEqual(audit["status"], "ok")

        hydro_file = REPO_ROOT / "rules" / "hydrolysis" / "cts_hydrolysis_rules.json"
        h_schema = validate_rule_file_schema(hydro_file)
        self.assertTrue(h_schema["valid"], msg=str(h_schema))
        self.assertGreaterEqual(h_schema["rule_count"], 5)

        rules, multi_audit = load_configured_rules(
            REPO_ROOT,
            {
                "hydrolysis": {
                    "enabled": True,
                    "rules_files": [
                        "rules/hydrolysis/cts_hydrolysis_rules.json",
                    ],
                },
                "photolysis": {
                    "enabled": True,
                    "rules_file": "rules/photolysis/photolysis_rules.json",
                },
            },
        )
        self.assertEqual(multi_audit["hydrolysis"]["status"], "ok")
        self.assertEqual(multi_audit["photolysis"]["status"], "ok")
        self.assertEqual(len(rules), h_schema["rule_count"] + schema_res["rule_count"])

        with tempfile.TemporaryDirectory() as td:
            empty_path = Path(td) / "empty_photo.json"
            empty_path.write_text(
                '{"schema_version":"1.0.0","pathway_type":"photolysis","environmental_matrix":"surface_water","rules":[]}',
                encoding="utf-8",
            )
            e_rset, e_audit = load_rule_file(empty_path)
            self.assertEqual(len(e_rset.rules), 0)
            self.assertEqual(e_audit["status"], "empty_rulebook")

    def test_cts_gentrans_parents_zero_product_and_transforming(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "gentrans_bpa.csv").write_text(
                "genKey,routes,smiles,iupac,formula,mass,exactMass,preferredName,cas,production,accumulation,globalAccumulation,likelihood\n"
                "molecule 1,,CC(C)(C1=CC=C(O)C=C1)C1=CC=C(O)C=C1,bpa,C15H16O2,228.29,228.11,Bisphenol A,80-05-7,100,100,100,LIKELY\n",
                encoding="utf-8",
            )
            (root / "gentrans_caf.csv").write_text(
                "genKey,routes,smiles,iupac,formula,mass,exactMass,preferredName,cas,production,accumulation,globalAccumulation,likelihood\n"
                "molecule 1,,CN1C=NC2=C1C(=O)N(C)C(=O)N2C,caffeine,C8H10N4O2,194.19,194.08,Caffeine,58-08-2,100,0,0,UNLIKELY\n"
                "molecule 1.1,Imide Hydrolysis,CNC(=O)N(C)C1=C(N(C)C=N1)C(O)=O,acid,C8H12N4O3,212.2,212.09,N/A,N/A,100,71.43,71.43,LIKELY\n",
                encoding="utf-8",
            )
            parents, audit = load_cts_gentrans_parents([root])
            self.assertEqual(audit["files_scanned"], 2)
            self.assertEqual(audit["unique_parent_compounds"], 2)
            self.assertEqual(audit["parents_without_cts_products"], ["Bisphenol A"])
            by_name = {p["preferred_name"]: p for p in parents}
            self.assertEqual(by_name["Bisphenol A"]["gentrans_max_tp_rows"], 0)
            self.assertEqual(by_name["Caffeine"]["gentrans_routes"], ["Imide Hydrolysis"])

    def test_caffeine_and_bpa_deterministic_cts_cascades(self) -> None:
        from abcchem_ecotox.transformation.cascade_engine import CascadeConfig, run_deterministic_cascade

        rules, _ = load_configured_rules(
            REPO_ROOT,
            {
                "hydrolysis": {"enabled": True, "rules_file": "rules/hydrolysis/cts_hydrolysis_rules.json"},
                "photolysis": {"enabled": True, "rules_file": "rules/photolysis/photolysis_rules.json"},
            },
        )
        cfg = CascadeConfig(max_generations=2, min_pathway_probability=0.05)

        caf_nodes, caf_edges, _ = run_deterministic_cascade(
            parent_smiles="CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
            parent_label="Caffeine",
            rules=rules,
            config=cfg,
        )
        self.assertGreaterEqual(len(caf_nodes), 4)
        self.assertTrue(any(e.rule_id == "CTS_HYDRO_001" for e in caf_edges))
        self.assertTrue(any(e.pathway_type == "photolysis" for e in caf_edges))
        self.assertTrue(all(bool(n.inchikey) for n in caf_nodes))

        bpa_nodes, bpa_edges, _ = run_deterministic_cascade(
            parent_smiles="CC(C)(C1=CC=C(O)C=C1)C1=CC=C(O)C=C1",
            parent_label="Bisphenol A",
            rules=rules,
            config=cfg,
        )
        self.assertEqual(len(bpa_nodes), 1)
        self.assertEqual(len(bpa_edges), 0)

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


class TestStreamlitDashboardHelpers(unittest.TestCase):
    def test_cohort_filtering_zero_tp_and_pyvis_rendering(self) -> None:
        import importlib.util

        app_path = REPO_ROOT / "app" / "streamlit_app.py"
        spec = importlib.util.spec_from_file_location("abcchem_streamlit_app", app_path)
        self.assertIsNotNone(spec)
        module = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(module)

        self.assertEqual(
            module.COHORT_OPTIONS,
            ["Todos", "Piloto CompTox", "Expansão CTS", "Expansão Incremental"],
        )

        meta = module.load_cohort_metadata()
        catalog = module.load_graph_catalog(cohort_metadata=meta)
        self.assertGreaterEqual(len(catalog), 27)
        self.assertEqual(len(module.filter_catalog_by_cohort(catalog, "Todos")), len(catalog))
        self.assertEqual(len(module.filter_catalog_by_cohort(catalog, "Piloto CompTox")), 20)
        self.assertEqual(len(module.filter_catalog_by_cohort(catalog, "Expansão CTS")), 7)
        self.assertEqual(
            len(module.filter_catalog_by_cohort(catalog, "Expansão Incremental")),
            len(catalog) - 27,
        )

        by_name = {item["name"]: item for item in catalog}
        self.assertIn("Bisphenol A", by_name)
        self.assertFalse(by_name["Bisphenol A"]["has_transformation_products"])
        self.assertEqual(by_name["Bisphenol A"]["n_nodes"], 1)
        self.assertEqual(by_name["Bisphenol A"]["n_edges"], 0)

        self.assertIn("Caffeine", by_name)
        self.assertTrue(by_name["Caffeine"]["has_transformation_products"])
        self.assertGreaterEqual(by_name["Caffeine"]["n_nodes"], 4)

        html_caf = module.render_pyvis_graph_html(by_name["Caffeine"]["data"])
        html_bpa = module.render_pyvis_graph_html(by_name["Bisphenol A"]["data"])
        if module.PYVIS_AVAILABLE:
            self.assertIsNotNone(html_caf)
            self.assertIn("N000", html_caf)
            self.assertIsNotNone(html_bpa)
            self.assertIn("Bisphenol A", html_bpa)
        self.assertFalse((REPO_ROOT / "lib").exists())

    def test_interactive_html_builder_and_embedded_real_data(self) -> None:
        import importlib.util
        import json
        import re
        from html.parser import HTMLParser

        builder_path = REPO_ROOT / "scripts" / "build_interactive_html.py"
        spec = importlib.util.spec_from_file_location("abcchem_html_builder", builder_path)
        self.assertIsNotNone(spec)
        module = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(module)

        with tempfile.TemporaryDirectory() as td:
            out_html = Path(td) / "interactive_dashboard.html"
            module.build_interactive_html(output_path=out_html)
            self.assertTrue(out_html.is_file())
            txt = out_html.read_text(encoding="utf-8")

        class CommentScanner(HTMLParser):
            def __init__(self) -> None:
                super().__init__()
                self.comments: list[str] = []

            def handle_comment(self, data: str) -> None:
                self.comments.append(data)

        scanner = CommentScanner()
        scanner.feed(txt)
        self.assertEqual(scanner.comments, [])

        m = re.search(r'<script id="dashboard-data" type="application/json">(.*?)</script>', txt, flags=re.S)
        self.assertIsNotNone(m)
        assert m is not None
        payload = json.loads(m.group(1).replace("<\\/", "</"))
        self.assertGreaterEqual(len(payload["compounds"]), 27)
        self.assertGreaterEqual(len(payload["structures"]), 250)
        by_name = {c["name"]: c for c in payload["compounds"]}
        self.assertFalse(by_name["Bisphenol A"]["has_tps"])
        self.assertEqual(by_name["Bisphenol A"]["n_edges"], 0)
        self.assertTrue(by_name["Caffeine"]["has_tps"])
        self.assertNotIn("/home/", txt)


class TestEdgeCasesAndArtifactConsistency(unittest.TestCase):
    def test_extract_multi_casrns_and_smiles_validation(self) -> None:
        self.assertEqual(extract_casrns("54841-71-3, 67-56-1"), ["54841-71-3", "67-56-1"])
        self.assertEqual(
            extract_casrns("102962-29-8; 330-54-1 | 50-00-0"),
            ["102962-29-8", "330-54-1", "50-00-0"],
        )
        self.assertEqual(normalize_casrn("54841-71-3, 67-56-1"), "54841-71-3")
        self.assertIsNone(normalize_casrn("1234567890123"))

        ok, canon, err = validate_smiles("CCO")
        self.assertTrue(ok)
        self.assertEqual(canon, "CCO")
        self.assertIsNone(err)

        ok_empty, _, err_empty = validate_smiles("")
        self.assertFalse(ok_empty)
        self.assertEqual(err_empty, "empty_smiles")

        ok_mk, _, err_mk = validate_smiles("CC1=C([*])C=CC=C1 |$;;;_R1$|")
        self.assertFalse(ok_mk)
        self.assertEqual(err_mk, "markush_or_wildcard_smiles")

        ok_bad, _, err_bad = validate_smiles("O[Sn]1(O)(O)(O)O[Zn]O1")
        self.assertFalse(ok_bad)
        self.assertEqual(err_bad, "invalid_smiles_rdkit")

    def test_empty_and_incomplete_csvs_across_loaders(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            empty_ecotox = root / "empty_ecotox.csv"
            empty_ecotox.write_text("", encoding="utf-8")
            recs, e_audit = load_ecotox_daphnia_dataset(empty_ecotox, dsstox_map={})
            self.assertEqual(recs, [])
            self.assertEqual(e_audit["status"], "empty_file")

            pub_dir = root / "pubchem"
            pub_dir.mkdir()
            (pub_dir / "empty.csv").write_text("", encoding="utf-8")
            p_map, p_audit = load_pubchem_local_cache(pub_dir)
            self.assertEqual(p_map, {})
            self.assertEqual(p_audit["status"], "only_empty_or_incomplete_files")
            self.assertEqual(p_audit["empty_or_incomplete_files"], ["empty.csv"])

            op_dir = root / "opera"
            op_dir.mkdir()
            (op_dir / "LogP_2.9_update.csv").write_text("CASRN,bad_col\n50-00-0,1.2\n", encoding="utf-8")
            o_map, o_audit = load_opera_physicochemical(op_dir)
            self.assertEqual(o_map, {})
            self.assertEqual(o_audit["empty_or_incomplete_files"], ["LogP_2.9_update.csv"])

            echa_dir = root / "echa"
            echa_dir.mkdir()
            (echa_dir / "empty_echa.csv").write_text("", encoding="utf-8")
            _, aq, ec_audit = load_echa_local_sources(echa_dir)
            self.assertEqual(aq, [])
            self.assertEqual(ec_audit["empty_files_skipped"], ["empty_echa.csv"])

            cts_dir = root / "cts"
            cts_dir.mkdir()
            (cts_dir / "gentrans_empty.csv").write_text("", encoding="utf-8")
            (cts_dir / "gentrans_bad_smi.csv").write_text(
                "genKey,routes,smiles,preferredName\nmolecule 1,,CC1=C([*])C=CC=C1,BadParent\n",
                encoding="utf-8",
            )
            parents, c_audit = load_cts_gentrans_parents([cts_dir])
            self.assertEqual(parents, [])
            self.assertEqual(c_audit["empty_files_skipped"], ["gentrans_empty.csv"])
            self.assertEqual(c_audit["invalid_parent_smiles_files"], ["gentrans_bad_smi.csv"])

    def test_ecotox_valid_vs_discarded_and_endpoint_traceability(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "ecotox_sample.csv"
            csv_path.write_text(
                "test_id,cas_number,chemical_name,species,effect,endpoint,conc1_mean,conc1_unit,obs_duration_mean,obs_duration_unit,reference_number\n"
                "1,50-00-0,Formaldehyde,Daphnia magna,Mortality,LC50,10,mg/L,48,h,101\n"
                "2,50-00-0; 999-99-9,Formaldehyde,Daphnia magna,Intoxication,EC50,20,mg/L,48,h,102\n"
                "3,68908-87-2,MarkushChem,Daphnia magna,Mortality,LC50,5,mg/L,48,h,103\n"
                "4,12027-96-2,BadSnChem,Daphnia magna,Mortality,LC50,5,mg/L,48,h,104\n"
                "5,50-00-0,Formaldehyde,Daphnia magna,Mortality,LC50,10,%,48,h,105\n"
                "6,50-00-0,Formaldehyde,Daphnia magna,Mortality,LC50,10,mg/L,24,h,106\n",
                encoding="utf-8",
            )
            dsstox_map = {
                "50-00-0": {
                    "dtxsid": "DTXSID7020637",
                    "preferred_name": "Formaldehyde",
                    "casrn": "50-00-0",
                    "inchikey": "WSFSSNUMVMOOMR-UHFFFAOYSA-N",
                    "qsar_ready_smiles": "C=O",
                    "average_mass": 30.026,
                },
                "68908-87-2": {
                    "dtxsid": "DTXSID_MK",
                    "preferred_name": "MarkushChem",
                    "casrn": "68908-87-2",
                    "inchikey": "MKKEY",
                    "qsar_ready_smiles": "CC1=C([*])C=CC=C1 |$;;;_R1$|",
                    "average_mass": 150.0,
                },
                "12027-96-2": {
                    "dtxsid": "DTXSID_SN",
                    "preferred_name": "BadSnChem",
                    "casrn": "12027-96-2",
                    "inchikey": "SNKEY",
                    "qsar_ready_smiles": "O[Sn]1(O)(O)(O)O[Zn]O1",
                    "average_mass": 250.0,
                },
            }
            recs, audit = load_ecotox_daphnia_dataset(
                csv_path,
                dsstox_map=dsstox_map,
                include_lc50=True,
                include_ec50=True,
                duration_h=48.0,
            )
            self.assertEqual(audit["total_rows_read"], 6)
            self.assertEqual(audit["kept_rows"], 2)
            self.assertEqual(audit["discarded_rows"], 4)
            self.assertEqual(audit["kept_by_endpoint"], {"LC50": 1, "EC50": 1})
            self.assertEqual(audit["dropped_reasons"]["markush_or_wildcard_smiles"], 1)
            self.assertEqual(audit["dropped_reasons"]["invalid_smiles_rdkit"], 1)
            self.assertEqual(audit["dropped_reasons"]["duration_outside_filter"], 1)
            self.assertEqual(audit["dropped_reasons"]["unsupported_unit:%"], 1)

            agg = aggregate_daphnia_by_compound(recs)
            self.assertEqual(len(agg), 1)
            row = agg[0]
            self.assertEqual(row["species"], "Daphnia magna")
            self.assertEqual(row["target_unit"], "-log10(mol/L)")
            self.assertEqual(row["mass_unit"], "mg/L")
            self.assertEqual(row["n_lc50_records"], 1)
            self.assertEqual(row["n_ec50_records"], 1)
            self.assertIsNotNone(row["median_lc50_pLC50"])
            self.assertIsNotNone(row["median_ec50_pLC50"])
            self.assertGreater(row["median_lc50_pLC50"], row["median_ec50_pLC50"])

    def test_repo_anchored_paths_and_output_consistency(self) -> None:
        import json

        rel = resolve_repo_path("rules/photolysis/photolysis_rules.json")
        self.assertEqual(rel, CONFIG_REPO_ROOT / "rules" / "photolysis" / "photolysis_rules.json")
        self.assertTrue(rel.is_file())

        pilots = json.loads((REPO_ROOT / "data" / "processed" / "pilot_compounds.json").read_text(encoding="utf-8"))
        graphs = sorted((REPO_ROOT / "outputs" / "graphs").glob("*.json"))
        self.assertEqual(len(pilots), len(graphs))
        for gp in graphs:
            gd = json.loads(gp.read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(gd["nodes"]), 1)
            for node in gd["nodes"]:
                self.assertIsNotNone(node.get("plc50_pred"))
                self.assertTrue(bool(node.get("inchikey")))
            if gd["parent_name"] == "Bisphenol A":
                self.assertEqual(len(gd["nodes"]), 1)
                self.assertEqual(len(gd["edges"]), 0)


class TestNeuralTrainingAndApplicabilityDomain(unittest.TestCase):
    def test_tanimoto_applicability_domain_classification(self) -> None:
        from abcchem_ecotox.models.applicability_domain import TanimotoApplicabilityDomain

        train_smiles = [
            "CC(=O)Nc1ccc(O)cc1",
            "CC(=O)Nc1ccc(OC)cc1",
            "CC(=O)Nc1ccc(Cl)cc1",
            "c1ccc(O)cc1",
            "Cc1ccc(O)cc1",
            "CCc1ccc(O)cc1",
            "CCCc1ccc(O)cc1",
            "Clc1ccc(O)cc1",
            "Nc1ccc(O)cc1",
            "COc1ccc(O)cc1",
        ]
        ad = TanimotoApplicabilityDomain().fit(train_smiles)

        in_res = ad.assess("CC(=O)Nc1ccc(O)cc1")
        self.assertEqual(in_res.ad_status, "IN_DOMAIN")
        self.assertAlmostEqual(in_res.max_tanimoto, 1.0, places=4)

        ood_res = ad.assess("FC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(=O)O")
        self.assertEqual(ood_res.ad_status, "OUT_OF_DOMAIN")
        self.assertLess(ood_res.max_tanimoto, 0.25)

        bad_res = ad.assess("NOT_A_VALID_SMILES")
        self.assertEqual(bad_res.ad_status, "INVALID_STRUCTURE")

    def test_dnn_and_gnn_visible_training_history(self) -> None:
        from abcchem_ecotox.models.dnn.model import MolecularDNNRegressor
        from abcchem_ecotox.models.featurizer import smiles_to_feature_vector, smiles_to_pyg_graph
        from abcchem_ecotox.models.gnn.model import MolecularGNNRegressor

        sample_smiles = [
            ("CCO", 1.8),
            ("CCCO", 2.1),
            ("CCCCO", 2.5),
            ("c1ccccc1", 3.5),
            ("Cc1ccccc1", 3.8),
            ("Clc1ccccc1", 4.1),
            ("Oc1ccccc1", 3.7),
            ("Nc1ccccc1", 4.2),
            ("CC(=O)Nc1ccc(O)cc1", 4.1),
            ("CN1C=NC2=C1C(=O)N(C)C(=O)N2C", 3.1),
        ]
        X = [smiles_to_feature_vector(s) for s, _ in sample_smiles]
        y = [v for _, v in sample_smiles]

        dnn = MolecularDNNRegressor(hidden_dims=(16, 8), epochs=3, seed=42).fit(
            X[:8], y[:8], X_val=X[8:], y_val=y[8:], batch_size=4, verbose=False
        )
        self.assertEqual(len(dnn.training_history), 3)
        self.assertIsNotNone(dnn.best_epoch)
        self.assertIn("val_rmse", dnn.training_history[0])
        means, stds = dnn.predict_mean_std(X[8:], mc_passes=4)
        self.assertEqual(len(means), 2)
        self.assertTrue(all(s > 0 for s in stds))

        graphs = [smiles_to_pyg_graph(s, target=v) for s, v in sample_smiles]
        gnn = MolecularGNNRegressor(hidden_dim=16, num_layers=2, epochs=3, seed=42).fit(
            graphs[:8], val_graphs=graphs[8:], batch_size=4, verbose=False
        )
        self.assertEqual(len(gnn.training_history), 3)
        self.assertIsNotNone(gnn.best_epoch)
        self.assertIn("val_r2", gnn.training_history[0])
        g_means, g_stds = gnn.predict_mean_std(graphs[8:], mc_passes=4)
        self.assertEqual(len(g_means), 2)
        self.assertTrue(all(s > 0 for s in g_stds))

    def test_nn_training_predictability_report_integrity(self) -> None:
        import json

        rep_path = REPO_ROOT / "outputs" / "reports" / "nn_training_predictability_report.json"
        self.assertTrue(rep_path.is_file())
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        ds = rep["benchmark"]["dataset_counts"]
        self.assertEqual(ds["train_val_inchikey_overlap"], 0)
        self.assertEqual(ds["train_test_inchikey_overlap"], 0)
        self.assertEqual(ds["val_test_inchikey_overlap"], 0)
        self.assertEqual(len(rep["training_histories"]["gnn"]), 80)
        self.assertEqual(len(rep["training_histories"]["dnn"]), 80)
        self.assertGreater(rep["benchmark"]["individual_models"]["gnn"]["test_metrics"]["r2"], 0.50)
        self.assertIn("IN_DOMAIN", rep["benchmark"]["committee"]["test_metrics_by_ad"])
        coh = {c["label"]: c for c in rep["cohort_predictability"]}
        self.assertIn("Bisphenol A", coh)
        self.assertFalse(coh["Bisphenol A"]["has_transformation_products"])
        self.assertEqual(coh["Bisphenol A"]["n_edges"], 0)


if __name__ == "__main__":
    unittest.main()
