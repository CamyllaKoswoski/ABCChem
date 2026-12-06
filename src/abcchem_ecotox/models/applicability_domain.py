"""Quantitative Applicability Domain (AD) based on Morgan Tanimoto similarity and descriptor bounds."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence

from .featurizer import compute_rdkit_descriptors


@dataclass(frozen=True)
class ApplicabilityDomainResult:
    """Applicability domain assessment for a single query molecule."""

    ad_status: str
    max_tanimoto: Optional[float]
    top5_mean_tanimoto: Optional[float]
    mw_in_range: Optional[bool]
    logp_in_range: Optional[bool]
    nearest_train_smiles: Optional[str]
    notes: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _compute_morgan_fp(smiles: str, radius: int = 2, fp_bits: int = 2048):
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        from rdkit.Chem import rdFingerprintGenerator

        gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=fp_bits)
        return gen.GetFingerprint(mol)
    except ImportError:
        from rdkit.Chem import AllChem

        return AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=fp_bits)


class TanimotoApplicabilityDomain:
    """Fits strictly on training SMILES to assess structural similarity and physicochemical bounds."""

    def __init__(
        self,
        in_domain_tanimoto: float = 0.40,
        borderline_tanimoto: float = 0.25,
        radius: int = 2,
        fp_bits: int = 2048,
    ) -> None:
        self.in_domain_tanimoto = float(in_domain_tanimoto)
        self.borderline_tanimoto = float(borderline_tanimoto)
        self.radius = int(radius)
        self.fp_bits = int(fp_bits)
        self._train_fps: List[Any] = []
        self._train_smiles: List[str] = []
        self.mw_bounds: Optional[tuple[float, float]] = None
        self.logp_bounds: Optional[tuple[float, float]] = None

    def fit(self, train_smiles: Sequence[str]) -> "TanimotoApplicabilityDomain":
        import numpy as np

        fps: List[Any] = []
        kept_smiles: List[str] = []
        mws: List[float] = []
        logps: List[float] = []
        for smi in train_smiles:
            fp = _compute_morgan_fp(smi, radius=self.radius, fp_bits=self.fp_bits)
            desc = compute_rdkit_descriptors(smi)
            if fp is None or desc is None:
                continue
            fps.append(fp)
            kept_smiles.append(smi)
            mws.append(desc["mw"])
            logps.append(desc["logp"])

        self._train_fps = fps
        self._train_smiles = kept_smiles
        if mws:
            self.mw_bounds = (float(np.percentile(mws, 1)), float(np.percentile(mws, 99)))
            self.logp_bounds = (float(np.percentile(logps, 1)), float(np.percentile(logps, 99)))
        return self

    def assess(self, smiles: str) -> ApplicabilityDomainResult:
        from rdkit import DataStructs

        if not self._train_fps:
            return ApplicabilityDomainResult(
                ad_status="UNDETERMINED",
                max_tanimoto=None,
                top5_mean_tanimoto=None,
                mw_in_range=None,
                logp_in_range=None,
                nearest_train_smiles=None,
                notes="Applicability domain not fitted.",
            )

        q_fp = _compute_morgan_fp(smiles, radius=self.radius, fp_bits=self.fp_bits)
        desc = compute_rdkit_descriptors(smiles)
        if q_fp is None or desc is None:
            return ApplicabilityDomainResult(
                ad_status="INVALID_STRUCTURE",
                max_tanimoto=None,
                top5_mean_tanimoto=None,
                mw_in_range=None,
                logp_in_range=None,
                nearest_train_smiles=None,
                notes="SMILES could not be parsed by RDKit.",
            )

        sims = DataStructs.BulkTanimotoSimilarity(q_fp, self._train_fps)
        best_idx = max(range(len(sims)), key=lambda i: sims[i])
        max_sim = float(sims[best_idx])
        top5 = sorted(sims, reverse=True)[:5]
        top5_mean = float(sum(top5) / len(top5))

        mw_ok = (
            self.mw_bounds[0] <= desc["mw"] <= self.mw_bounds[1]
            if self.mw_bounds is not None
            else True
        )
        logp_ok = (
            self.logp_bounds[0] <= desc["logp"] <= self.logp_bounds[1]
            if self.logp_bounds is not None
            else True
        )

        if max_sim < self.borderline_tanimoto:
            status = "OUT_OF_DOMAIN"
            note = (
                f"Low structural similarity to training set (max Tanimoto = {max_sim:.3f} < {self.borderline_tanimoto:.2f}); "
                "extrapolation risk is elevated."
            )
        elif max_sim >= self.in_domain_tanimoto and mw_ok and logp_ok:
            status = "IN_DOMAIN"
            note = f"Well supported by training chemical space (max Tanimoto = {max_sim:.3f})."
        else:
            status = "BORDERLINE"
            reasons: List[str] = []
            if max_sim < self.in_domain_tanimoto:
                reasons.append(f"moderate similarity (max Tanimoto = {max_sim:.3f})")
            if not mw_ok:
                reasons.append(f"MW={desc['mw']:.1f} outside training [p1,p99]")
            if not logp_ok:
                reasons.append(f"LogP={desc['logp']:.2f} outside training [p1,p99]")
            note = "Borderline applicability domain: " + "; ".join(reasons) + "."

        return ApplicabilityDomainResult(
            ad_status=status,
            max_tanimoto=round(max_sim, 4),
            top5_mean_tanimoto=round(top5_mean, 4),
            mw_in_range=mw_ok,
            logp_in_range=logp_ok,
            nearest_train_smiles=self._train_smiles[best_idx],
            notes=note,
        )

    def summary_metadata(self) -> Dict[str, Any]:
        return {
            "train_reference_count": len(self._train_fps),
            "in_domain_tanimoto_threshold": self.in_domain_tanimoto,
            "borderline_tanimoto_threshold": self.borderline_tanimoto,
            "mw_p01_p99": [round(x, 2) for x in self.mw_bounds] if self.mw_bounds else None,
            "logp_p01_p99": [round(x, 3) for x in self.logp_bounds] if self.logp_bounds else None,
        }
