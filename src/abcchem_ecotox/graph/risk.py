"""Explicit, documented acute aquatic toxicity risk classification (GHS / US EPA OPP)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class RiskThresholds:
    """Acute aquatic toxicity LC50/EC50 thresholds in mg/L (GHS Acute Aquatic Hazard).

    Reference:
        UN Globally Harmonized System (GHS) Part 4 — Hazards to the Aquatic Environment
        (Acute Category 1: <= 1 mg/L; Category 2: > 1 to <= 10 mg/L;
        Category 3: > 10 to <= 100 mg/L; > 100 mg/L: Low acute hazard).
    """

    critical_max_mg_L: float = 1.0
    high_max_mg_L: float = 10.0
    moderate_max_mg_L: float = 100.0
    standard_name: str = "GHS_EPA_Acute_Aquatic_Toxicity_mg_L"


def classify_acute_aquatic_risk(
    lc50_mg_L: Optional[float],
    thresholds: Optional[RiskThresholds] = None,
) -> str:
    """Classify acute aquatic risk strictly from predicted/observed LC50 (mg/L).

    Returns `"UNDETERMINED"` whenever `lc50_mg_L` is missing or non-positive.
    """
    if lc50_mg_L is None or lc50_mg_L <= 0.0:
        return "UNDETERMINED"
    th = thresholds or RiskThresholds()
    if lc50_mg_L <= th.critical_max_mg_L:
        return "CRITICAL"
    if lc50_mg_L <= th.high_max_mg_L:
        return "HIGH"
    if lc50_mg_L <= th.moderate_max_mg_L:
        return "MODERATE"
    return "LOW"
