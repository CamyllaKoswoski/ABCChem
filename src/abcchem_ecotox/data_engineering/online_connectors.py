"""Modular cached batch connectors for PubChem, US EPA CTS, and local DSSTox/ECOTOX enrichment.

Strictly defaults to `allow_online=False`. Outbound HTTP calls occur only when explicitly
authorized with `allow_online=True` and when a valid local cache entry is absent.
Every single compound query is isolated with timeouts and exception handling so partial
failures never abort a batch and missing data are never fabricated.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any, Callable, Dict, List, Optional, Tuple

from .dsstox_loader import extract_casrns, normalize_casrn, validate_smiles

PUBCHEM_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
PUBCHEM_VIEW_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view"
CTS_GENTRANS_URL = "https://qed.epa.gov/cts/rest/gentrans/run"
CTS_CHEMAXON_URL = "https://qed.epa.gov/cts/rest/chemaxon/run"

_USER_AGENT = "ABCChem-Ecotox-Pipeline/1.0 (scientific research; non-commercial)"
_CAS_STRICT_RE = re.compile(r"\b(\d{2,7})-(\d{2})-(\d)\b")
_DAPHNIA_48H_RE = re.compile(
    r"(?:daphnia\s+magna).*?(?:48\s*(?:h|hr|hrs|hour|hours)\b)|"
    r"(?:48\s*(?:h|hr|hrs|hour|hours)\b).*?(?:daphnia\s+magna)",
    re.IGNORECASE,
)
_ENDPOINT_VAL_RE = re.compile(
    r"\b(LC50|EC50)\b(?:\s*\([^)]{0,30}\))?\s*(?:=|:|is|of|at)?\s*"
    r"([<>~]=?)?\s*(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*"
    r"(mg/L|mg/l|ug/L|ug/l|µg/L|µg/l|ng/L|ng/l|g/L|g/l|ppm|ppb|mmol/L|umol/L|µmol/L|mol/L)\b",
    re.IGNORECASE,
)


def _slugify(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", (text or "").strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned[:96] or "unknown"


def _is_valid_cas_checksum(casrn: str) -> bool:
    m = _CAS_STRICT_RE.fullmatch((casrn or "").strip())
    if not m:
        return False
    body = m.group(1) + m.group(2)
    check = int(m.group(3))
    total = sum((idx + 1) * int(ch) for idx, ch in enumerate(reversed(body)))
    return (total % 10) == check


def _convert_conc_to_mg_l(value: float, unit: str, mw: Optional[float]) -> Optional[float]:
    if value <= 0.0 or not math.isfinite(value):
        return None
    u = unit.strip().lower().replace("µ", "u")
    if u in {"mg/l", "ppm"}:
        return value
    if u in {"ug/l", "ppb"}:
        return value * 1e-3
    if u == "ng/l":
        return value * 1e-6
    if u == "g/l":
        return value * 1e3
    if mw is None or mw <= 0.0:
        return None
    if u == "mol/l":
        return value * mw * 1e3
    if u == "mmol/l":
        return value * mw
    if u == "umol/l":
        return value * mw * 1e-3
    return None


def _collect_strings_from_pugview(obj: Any, out: List[str]) -> None:
    if isinstance(obj, dict):
        if "String" in obj and isinstance(obj["String"], str):
            out.append(obj["String"])
        for val in obj.values():
            _collect_strings_from_pugview(val, out)
    elif isinstance(obj, list):
        for item in obj:
            _collect_strings_from_pugview(item, out)


def parse_pubchem_ecotox_daphnia_48h(
    pugview_payload: Dict[str, Any],
    mw: Optional[float],
) -> List[Dict[str, Any]]:
    """Extract strictly verified, uncensored 48 h Daphnia magna LC50/EC50 records from PUG-View JSON."""
    if not isinstance(pugview_payload, dict) or not mw or mw <= 0.0:
        return []
    strings: List[str] = []
    _collect_strings_from_pugview(pugview_payload, strings)

    records: List[Dict[str, Any]] = []
    seen_keys = set()
    for text in strings:
        cleaned = " ".join(text.split())
        if not _DAPHNIA_48H_RE.search(cleaned):
            continue
        for match in _ENDPOINT_VAL_RE.finditer(cleaned):
            ep = match.group(1).upper()
            op = (match.group(2) or "").strip()
            if op:
                continue
            try:
                raw_val = float(match.group(3))
            except ValueError:
                continue
            unit = match.group(4)
            mg_l = _convert_conc_to_mg_l(raw_val, unit, mw)
            if mg_l is None or mg_l <= 0.0:
                continue
            mol_l = (mg_l * 1e-3) / mw
            if mol_l <= 0.0:
                continue
            plc50 = -math.log10(mol_l)
            if plc50 < -2.0 or plc50 > 13.0:
                continue
            dedup_key = (ep, round(mg_l, 6))
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            records.append(
                {
                    "source": "PubChem_PUGView_Ecotoxicity",
                    "species": "Daphnia magna",
                    "duration_h": 48.0,
                    "endpoint_group": ep,
                    "original_value": raw_val,
                    "original_unit": unit,
                    "conc_mg_L": round(mg_l, 6),
                    "pLC50": round(plc50, 4),
                    "snippet": cleaned[:240],
                }
            )
    return records


@dataclass
class BatchConnectorConfig:
    """Configuration for cached online/offline chemical database connectors."""

    cache_dir: Path
    allow_online: bool = False
    timeout_seconds: float = 20.0
    request_delay_seconds: float = 0.25
    cts_timeout_seconds: float = 25.0
    query_cts: bool = True
    query_pubchem_ecotox: bool = True


@dataclass
class CompoundFetchResult:
    """Structured result for a single compound resolution across local and cached online sources."""

    input_name: str
    chemical_class: Optional[str] = None
    priority_group: Optional[str] = None
    cohort: str = "incremental_batch"
    dtxsid: Optional[str] = None
    casrn: Optional[str] = None
    inchikey: Optional[str] = None
    smiles: Optional[str] = None
    original_smiles: Optional[str] = None
    mw: Optional[float] = None
    pubchem_cid: Optional[int] = None
    pubchem_xlogp: Optional[float] = None
    pubchem_tpsa: Optional[float] = None
    cts_water_sol_chemaxon_mg_L: Optional[float] = None
    cts_kow_chemaxon_klop: Optional[float] = None
    cts_gentrans_routes: List[str] = field(default_factory=list)
    cts_gentrans_tp_count: int = 0
    ecotox_experimental_pLC50: Optional[float] = None
    ecotox_n_records: int = 0
    ecotox_source: Optional[str] = None
    ecotox_records: List[Dict[str, Any]] = field(default_factory=list)
    smiles_valid: bool = False
    source_status: Dict[str, str] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)

    def to_pilot_record(self) -> Dict[str, Any]:
        """Convert validated compound resolution into the pipeline cohort record schema."""
        return {
            "cohort": self.cohort,
            "chemical_class": self.chemical_class,
            "priority_group": self.priority_group,
            "dtxsid": self.dtxsid,
            "name": self.input_name,
            "casrn": self.casrn,
            "inchikey": self.inchikey,
            "smiles": self.smiles,
            "original_smiles": self.original_smiles or self.smiles,
            "mw": self.mw,
            "opera_logp": self.pubchem_xlogp,
            "opera_ws_mol_L": None,
            "opera_pkaa": None,
            "opera_pkab": None,
            "opera_hl_atm_m3_mol": None,
            "opera_koc_L_kg": None,
            "test_daphnia_48h_lc50_mol_L": None,
            "test_daphnia_48h_pLC50": None,
            "echa_iuclid_record_count": 0,
            "echa_ec_numbers": [],
            "echa_chem_name": None,
            "cts_source_file": "online_cts_rest_cache" if self.cts_gentrans_routes or self.cts_water_sol_chemaxon_mg_L is not None else None,
            "cts_numeric_property_count": int(self.cts_water_sol_chemaxon_mg_L is not None)
            + int(self.cts_kow_chemaxon_klop is not None),
            "cts_water_sol_chemaxon_mg_L": self.cts_water_sol_chemaxon_mg_L,
            "cts_kow_chemaxon_klop": self.cts_kow_chemaxon_klop,
            "cts_mol_diss_hl": None,
            "cts_gentrans_files": ["cts_rest_cached"] if self.cts_gentrans_routes else [],
            "cts_gentrans_routes": self.cts_gentrans_routes,
            "cts_gentrans_max_tp_rows": self.cts_gentrans_tp_count,
            "vega_hub_prediction": None,
            "pubchem_cid": self.pubchem_cid,
            "pubchem_tpsa": self.pubchem_tpsa,
            "ecotox_experimental_pLC50": self.ecotox_experimental_pLC50,
            "ecotox_n_records": self.ecotox_n_records,
            "ecotox_source": self.ecotox_source,
        }


class CachedDatabaseClient:
    """Disk-cached HTTP client enforcing `allow_online=False` by default and per-call fault isolation."""

    def __init__(
        self,
        config: BatchConnectorConfig,
        http_get_fn: Optional[Callable[[str, float], Tuple[int, str]]] = None,
        http_post_fn: Optional[Callable[[str, Dict[str, Any], float], Tuple[int, str]]] = None,
    ) -> None:
        self.config = config
        self._http_get = http_get_fn or self._default_http_get
        self._http_post = http_post_fn or self._default_http_post
        self._last_request_ts = 0.0

    @staticmethod
    def _default_http_get(url: str, timeout: float) -> Tuple[int, str]:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": _USER_AGENT, "Accept": "application/json"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            body = resp.read().decode("utf-8", errors="replace")
            return int(status), body

    @staticmethod
    def _default_http_post(url: str, payload: Dict[str, Any], timeout: float) -> Tuple[int, str]:
        raw = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=raw,
            headers={
                "User-Agent": _USER_AGENT,
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            body = resp.read().decode("utf-8", errors="replace")
            return int(status), body

    def _throttle(self) -> None:
        delay = float(self.config.request_delay_seconds)
        if delay <= 0.0:
            return
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < delay:
            time.sleep(delay - elapsed)
        self._last_request_ts = time.monotonic()

    def _cache_file(self, namespace: str, key: str) -> Path:
        slug = _slugify(key)
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:10]
        return self.config.cache_dir / namespace / f"{slug}_{digest}.json"

    def _read_cache(self, path: Path) -> Optional[Dict[str, Any]]:
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _write_cache(self, path: Path, payload: Dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def cached_get_json(
        self,
        namespace: str,
        cache_key: str,
        url: str,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Fetch JSON via GET with disk caching and offline safety guard."""
        cpath = self._cache_file(namespace, cache_key)
        cached = self._read_cache(cpath)
        if cached is not None:
            return {**cached, "from_cache": True}

        if not self.config.allow_online:
            return {"ok": False, "status": "offline_cache_miss", "data": None, "from_cache": False}

        self._throttle()
        to = float(timeout if timeout is not None else self.config.timeout_seconds)
        try:
            code, body = self._http_get(url, to)
            parsed = json.loads(body) if body.strip() else {}
            entry = {"ok": 200 <= code < 300, "status": f"http_{code}", "data": parsed}
            self._write_cache(cpath, entry)
            return {**entry, "from_cache": False}
        except urllib.error.HTTPError as exc:
            entry = {"ok": False, "status": f"http_{exc.code}", "error": str(exc.reason), "data": None}
            if exc.code in {400, 404}:
                self._write_cache(cpath, entry)
            return {**entry, "from_cache": False}
        except Exception as exc:
            return {"ok": False, "status": "request_error", "error": f"{type(exc).__name__}: {exc}", "data": None, "from_cache": False}

    def cached_post_json(
        self,
        namespace: str,
        cache_key: str,
        url: str,
        body_payload: Dict[str, Any],
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Fetch JSON via POST with disk caching and offline safety guard."""
        cpath = self._cache_file(namespace, cache_key)
        cached = self._read_cache(cpath)
        if cached is not None:
            return {**cached, "from_cache": True}

        if not self.config.allow_online:
            return {"ok": False, "status": "offline_cache_miss", "data": None, "from_cache": False}

        self._throttle()
        to = float(timeout if timeout is not None else self.config.cts_timeout_seconds)
        try:
            code, body = self._http_post(url, body_payload, to)
            parsed = json.loads(body) if body.strip() else {}
            entry = {"ok": 200 <= code < 300, "status": f"http_{code}", "data": parsed}
            self._write_cache(cpath, entry)
            return {**entry, "from_cache": False}
        except urllib.error.HTTPError as exc:
            entry = {"ok": False, "status": f"http_{exc.code}", "error": str(exc.reason), "data": None}
            if exc.code in {400, 404}:
                self._write_cache(cpath, entry)
            return {**entry, "from_cache": False}
        except Exception as exc:
            return {"ok": False, "status": "request_error", "error": f"{type(exc).__name__}: {exc}", "data": None, "from_cache": False}

    def fetch_pubchem_by_name(self, name: str) -> Dict[str, Any]:
        """Resolve CID, SMILES, InChIKey, MW, XLogP, TPSA, and CASRN via PubChem PUG-REST."""
        quoted = urllib.parse.quote(name.strip(), safe="")
        props = "CanonicalSMILES,ConnectivitySMILES,IsomericSMILES,InChIKey,MolecularWeight,XLogP,TPSA,IUPACName"
        url = f"{PUBCHEM_BASE}/compound/name/{quoted}/property/{props}/JSON"
        res = self.cached_get_json("pubchem_props", name.lower().strip(), url)
        if not res.get("ok") or not isinstance(res.get("data"), dict):
            return {"ok": False, "status": res.get("status", "error"), "error": res.get("error")}

        rows = res["data"].get("PropertyTable", {}).get("Properties") or []
        if not rows:
            return {"ok": False, "status": "empty_property_table"}
        row = rows[0]
        cid = row.get("CID")
        smiles = (
            row.get("CanonicalSMILES")
            or row.get("ConnectivitySMILES")
            or row.get("IsomericSMILES")
            or ""
        ).strip()
        inchikey = (row.get("InChIKey") or "").strip() or None
        mw_raw = row.get("MolecularWeight")
        try:
            mw = float(mw_raw) if mw_raw is not None else None
        except (TypeError, ValueError):
            mw = None

        casrn = None
        syn_status = "skipped"
        if cid is not None:
            syn_url = f"{PUBCHEM_BASE}/compound/cid/{cid}/synonyms/JSON"
            syn_res = self.cached_get_json("pubchem_synonyms", f"cid_{cid}", syn_url)
            syn_status = str(syn_res.get("status", "unknown"))
            if syn_res.get("ok") and isinstance(syn_res.get("data"), dict):
                info = syn_res["data"].get("InformationList", {}).get("Information") or []
                syns = info[0].get("Synonym", []) if info else []
                for syn in syns:
                    for cand in extract_casrns(str(syn)):
                        if _is_valid_cas_checksum(cand):
                            casrn = cand
                            break
                    if casrn:
                        break

        return {
            "ok": True,
            "status": "ok_cache" if res.get("from_cache") else "ok_online",
            "synonym_status": syn_status,
            "cid": int(cid) if cid is not None else None,
            "smiles": smiles or None,
            "inchikey": inchikey,
            "mw": mw,
            "xlogp": float(row["XLogP"]) if row.get("XLogP") is not None else None,
            "tpsa": float(row["TPSA"]) if row.get("TPSA") is not None else None,
            "casrn": casrn,
        }

    def fetch_pubchem_ecotox(self, cid: int, mw: Optional[float]) -> Dict[str, Any]:
        """Query PubChem PUG-View Ecotoxicity Values heading and parse 48 h Daphnia magna LC50/EC50."""
        url = f"{PUBCHEM_VIEW_BASE}/data/compound/{cid}/JSON?heading=Ecotoxicity+Values"
        res = self.cached_get_json("pubchem_ecotox", f"cid_{cid}", url)
        if not res.get("ok") or not isinstance(res.get("data"), dict):
            return {"ok": False, "status": res.get("status", "not_found"), "records": []}
        recs = parse_pubchem_ecotox_daphnia_48h(res["data"], mw=mw)
        return {
            "ok": True,
            "status": "ok_with_records" if recs else "ok_no_48h_daphnia",
            "records": recs,
        }

    def fetch_cts_gentrans(self, smiles: str) -> Dict[str, Any]:
        """Query US EPA CTS REST gentrans endpoint for environmental transformation routes."""
        payload = {
            "chemical": smiles,
            "generationLimit": 2,
            "transformationLibraries": [
                "hydrolysis",
                "photolysis_unranked",
                "abiotic_reduction",
            ],
        }
        res = self.cached_post_json("cts_gentrans", smiles, CTS_GENTRANS_URL, payload)
        if not res.get("ok") or not isinstance(res.get("data"), dict):
            return {
                "ok": False,
                "status": res.get("status", "error"),
                "routes": [],
                "tp_count": 0,
                "error": res.get("error"),
            }
        data = res["data"]
        routes = set()
        tp_count = 0

        def _walk_tree(node: Any) -> None:
            nonlocal tp_count
            if isinstance(node, dict):
                rname = node.get("routes") or node.get("route")
                if isinstance(rname, str) and rname.strip():
                    routes.add(rname.strip())
                gen = node.get("generation")
                if isinstance(gen, (int, float)) and gen > 0:
                    tp_count += 1
                for child in node.get("children", []) or []:
                    _walk_tree(child)
                for k in ("data", "products", "nodes"):
                    val = node.get(k)
                    if isinstance(val, (dict, list)):
                        _walk_tree(val)
            elif isinstance(node, list):
                for item in node:
                    _walk_tree(item)

        _walk_tree(data)
        return {
            "ok": True,
            "status": "ok_with_products" if tp_count > 0 else "ok_zero_products",
            "routes": sorted(routes),
            "tp_count": tp_count,
        }

    def fetch_cts_pchem(self, smiles: str) -> Dict[str, Any]:
        """Query US EPA CTS REST ChemAxon physicochemical endpoint for LogKow and water solubility."""
        payload = {
            "chemical": smiles,
            "prop": ["kow", "water_sol"],
            "ph": 7.0,
        }
        res = self.cached_post_json("cts_pchem", smiles, CTS_CHEMAXON_URL, payload)
        if not res.get("ok") or not isinstance(res.get("data"), dict):
            return {"ok": False, "status": res.get("status", "error"), "ws_mg_L": None, "kow": None}

        data = res["data"]
        ws_val = None
        kow_val = None
        inner = data.get("data") if isinstance(data.get("data"), dict) else data
        if isinstance(inner, dict) and isinstance(inner.get("data"), str) and "cannot reach" in inner["data"].lower():
            return {
                "ok": False,
                "status": "cts_backend_unavailable",
                "ws_mg_L": None,
                "kow": None,
                "error": inner["data"],
            }
        if isinstance(inner, dict):
            for key, target in (("water_sol", "ws"), ("kow", "kow"), ("logP", "kow")):
                val = inner.get(key)
                if isinstance(val, (int, float)) and math.isfinite(float(val)):
                    if target == "ws" and ws_val is None:
                        ws_val = float(val)
                    elif target == "kow" and kow_val is None:
                        kow_val = float(val)
        return {
            "ok": True,
            "status": "ok" if (ws_val is not None or kow_val is not None) else "ok_empty",
            "ws_mg_L": ws_val,
            "kow": kow_val,
        }


def resolve_compound_batch(
    targets: List[Dict[str, str]],
    client: CachedDatabaseClient,
    local_dsstox_by_name: Optional[Dict[str, Dict[str, Any]]] = None,
    local_dsstox_by_cas: Optional[Dict[str, Dict[str, Any]]] = None,
    local_dsstox_by_ik: Optional[Dict[str, Dict[str, Any]]] = None,
    local_qsar_by_ik: Optional[Dict[str, Dict[str, Any]]] = None,
    local_qsar_by_cas: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[CompoundFetchResult]:
    """Resolve a batch of compounds with per-item fault isolation and local-first enrichment."""
    dsstox_name = local_dsstox_by_name or {}
    dsstox_cas = local_dsstox_by_cas or {}
    dsstox_ik = local_dsstox_by_ik or {}
    qsar_ik = local_qsar_by_ik or {}
    qsar_cas = local_qsar_by_cas or {}

    results: List[CompoundFetchResult] = []
    for item in targets:
        name = (item.get("name") or "").strip()
        if not name:
            continue
        res = CompoundFetchResult(
            input_name=name,
            chemical_class=(item.get("chemical_class") or "").strip() or None,
            priority_group=(item.get("priority_group") or "").strip() or None,
            cohort=(item.get("cohort") or "incremental_batch").strip() or "incremental_batch",
        )
        try:
            drec = dsstox_name.get(name) or dsstox_name.get(name.lower()) or {}
            if drec:
                res.source_status["dsstox_local"] = "matched_by_name"
                res.dtxsid = drec.get("dtxsid")
                res.casrn = drec.get("casrn")
                res.inchikey = drec.get("inchikey")
                res.original_smiles = drec.get("smiles")
                res.smiles = drec.get("qsar_ready_smiles") or drec.get("smiles")
                res.mw = drec.get("average_mass")
            else:
                res.source_status["dsstox_local"] = "not_found_by_name"

            pc = client.fetch_pubchem_by_name(name)
            res.source_status["pubchem"] = str(pc.get("status", "error"))
            if pc.get("ok"):
                res.pubchem_cid = pc.get("cid")
                res.pubchem_xlogp = pc.get("xlogp")
                res.pubchem_tpsa = pc.get("tpsa")
                if not res.smiles and pc.get("smiles"):
                    res.smiles = pc.get("smiles")
                    res.original_smiles = pc.get("smiles")
                if not res.inchikey and pc.get("inchikey"):
                    res.inchikey = pc.get("inchikey")
                if not res.casrn and pc.get("casrn"):
                    res.casrn = normalize_casrn(pc.get("casrn") or "")
                if res.mw is None and pc.get("mw") is not None:
                    res.mw = pc.get("mw")
            elif pc.get("error"):
                res.errors.append(f"pubchem:{pc['error']}")

            if not res.dtxsid:
                d_extra = None
                if res.inchikey and res.inchikey in dsstox_ik:
                    d_extra = dsstox_ik[res.inchikey]
                    res.source_status["dsstox_local"] = "matched_by_inchikey"
                elif res.casrn and res.casrn in dsstox_cas:
                    d_extra = dsstox_cas[res.casrn]
                    res.source_status["dsstox_local"] = "matched_by_casrn"
                if d_extra:
                    res.dtxsid = d_extra.get("dtxsid")
                    res.casrn = res.casrn or d_extra.get("casrn")
                    res.inchikey = res.inchikey or d_extra.get("inchikey")
                    res.mw = res.mw or d_extra.get("average_mass")
                    if not res.smiles:
                        res.smiles = d_extra.get("qsar_ready_smiles") or d_extra.get("smiles")

            ok_smi, canon_smi, smi_err = validate_smiles(res.smiles or "")
            res.smiles_valid = ok_smi
            if ok_smi and canon_smi:
                res.smiles = canon_smi
                try:
                    from rdkit import Chem
                    from rdkit.Chem import Descriptors, rdinchi

                    mol = Chem.MolFromSmiles(canon_smi)
                    if mol is not None:
                        if not res.inchikey:
                            res.inchikey = (rdinchi.MolToInchiKey(mol) or "").strip() or None
                        if res.mw is None:
                            res.mw = round(float(Descriptors.MolWt(mol)), 4)
                except Exception:
                    pass
            else:
                res.errors.append(f"smiles_validation:{smi_err}")

            q_hit = None
            if res.inchikey and res.inchikey in qsar_ik:
                q_hit = qsar_ik[res.inchikey]
            elif res.casrn and res.casrn in qsar_cas:
                q_hit = qsar_cas[res.casrn]

            if q_hit is not None and q_hit.get("median_pLC50") is not None:
                res.ecotox_experimental_pLC50 = float(q_hit["median_pLC50"])
                res.ecotox_n_records = int(q_hit.get("n_records", 1))
                res.ecotox_source = "US_EPA_ECOTOX_local"
                res.source_status["ecotox"] = "matched_local_ecotox"
            elif client.config.query_pubchem_ecotox and res.pubchem_cid is not None and res.mw:
                pe = client.fetch_pubchem_ecotox(res.pubchem_cid, mw=res.mw)
                res.source_status["ecotox"] = f"pubchem_pugview:{pe.get('status')}"
                recs = pe.get("records") or []
                if recs:
                    res.ecotox_records = recs
                    res.ecotox_experimental_pLC50 = round(
                        float(median([r["pLC50"] for r in recs])), 4
                    )
                    res.ecotox_n_records = len(recs)
                    res.ecotox_source = "PubChem_PUGView_48h_Daphnia"
            else:
                res.source_status["ecotox"] = "not_found"

            if client.config.query_cts and res.smiles_valid and res.smiles:
                cts_g = client.fetch_cts_gentrans(res.smiles)
                res.source_status["cts_gentrans"] = str(cts_g.get("status", "error"))
                if cts_g.get("ok"):
                    res.cts_gentrans_routes = list(cts_g.get("routes") or [])
                    res.cts_gentrans_tp_count = int(cts_g.get("tp_count") or 0)
                cts_p = client.fetch_cts_pchem(res.smiles)
                res.source_status["cts_pchem"] = str(cts_p.get("status", "error"))
                if cts_p.get("ok"):
                    res.cts_water_sol_chemaxon_mg_L = cts_p.get("ws_mg_L")
                    res.cts_kow_chemaxon_klop = cts_p.get("kow")
            else:
                res.source_status["cts_gentrans"] = "skipped"
                res.source_status["cts_pchem"] = "skipped"
        except Exception as exc:
            res.errors.append(f"unhandled:{type(exc).__name__}: {exc}")
            res.source_status["fatal"] = "exception_isolated"

        results.append(res)

    return results
