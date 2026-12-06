"""Bayesian Beta-Binomial model for transformation pathway branching uncertainty.

Initializes each reaction rule with a conjugate Beta(alpha, beta) prior calibrated from
its local prior probability (e.g., BioTransformer `biosystemsReactionORatios.json` = 0.5)
and supports exact posterior updates when experimental transformation evidence is supplied.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple


@dataclass
class BetaRulePosterior:
    """Conjugate Beta posterior for a single reaction rule's occurrence probability."""

    rule_id: str
    alpha: float
    beta: float
    observed_successes: int = 0
    observed_trials: int = 0

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def variance(self) -> float:
        total = self.alpha + self.beta
        return (self.alpha * self.beta) / (total * total * (total + 1.0))

    @property
    def std(self) -> float:
        return math.sqrt(self.variance)

    def update(self, successes: int, trials: int) -> None:
        """Exact Bayesian conjugate update from observed experimental trials."""
        if trials < 0 or successes < 0 or successes > trials:
            raise ValueError("Require 0 <= successes <= trials.")
        self.alpha += successes
        self.beta += trials - successes
        self.observed_successes += successes
        self.observed_trials += trials

    def sample(self, rng: random.Random) -> float:
        return rng.betavariate(self.alpha, self.beta)


@dataclass(frozen=True)
class PathwayEstimate:
    """Posterior mean, std, and credible interval for a single step or multi-step path."""

    mean: float
    std: float
    ci_low: float
    ci_high: float
    credible_interval: float


class BayesianPathwayModel:
    """Manages rule-level Beta posteriors and propagates uncertainty along graph paths."""

    def __init__(
        self,
        prior_strength: float = 2.0,
        default_prior: float = 0.5,
        credible_interval: float = 0.95,
        mc_samples: int = 1000,
        seed: int = 42,
    ) -> None:
        if prior_strength <= 0:
            raise ValueError("prior_strength must be positive.")
        if not (0.0 < default_prior < 1.0):
            raise ValueError("default_prior must lie strictly in (0, 1).")
        self.prior_strength = prior_strength
        self.default_prior = default_prior
        self.credible_interval = credible_interval
        self.mc_samples = mc_samples
        self.seed = seed
        self._posteriors: Dict[str, BetaRulePosterior] = {}

    def register_rule(
        self,
        rule_id: str,
        prior_probability: Optional[float] = None,
    ) -> BetaRulePosterior:
        p = self.default_prior if prior_probability is None else float(prior_probability)
        p = min(max(p, 1e-3), 1.0 - 1e-3)
        alpha = p * self.prior_strength
        beta = (1.0 - p) * self.prior_strength
        post = BetaRulePosterior(rule_id=rule_id, alpha=alpha, beta=beta)
        self._posteriors[rule_id] = post
        return post

    def get_posterior(self, rule_id: str) -> BetaRulePosterior:
        if rule_id not in self._posteriors:
            return self.register_rule(rule_id, self.default_prior)
        return self._posteriors[rule_id]

    def update_evidence(self, rule_id: str, successes: int, trials: int) -> BetaRulePosterior:
        """Update a reaction rule posterior with real experimental validation counts."""
        post = self.get_posterior(rule_id)
        post.update(successes=successes, trials=trials)
        return post

    def estimate_path(self, rule_ids: Iterable[str]) -> PathwayEstimate:
        """Propagate multiplicative Beta uncertainty across a sequence of transformation steps."""
        ids = list(rule_ids)
        if not ids:
            return PathwayEstimate(
                mean=1.0, std=0.0, ci_low=1.0, ci_high=1.0, credible_interval=self.credible_interval
            )
        posteriors = [self.get_posterior(rid) for rid in ids]
        rng = random.Random(self.seed + hash(tuple(ids)) % 100000)
        draws: List[float] = []
        for _ in range(self.mc_samples):
            prod = 1.0
            for post in posteriors:
                prod *= post.sample(rng)
            draws.append(prod)
        draws.sort()
        mean_val = sum(draws) / len(draws)
        var_val = sum((x - mean_val) ** 2 for x in draws) / max(len(draws) - 1, 1)
        alpha_tail = (1.0 - self.credible_interval) / 2.0
        lo_idx = max(0, int(math.floor(alpha_tail * len(draws))))
        hi_idx = min(len(draws) - 1, int(math.ceil((1.0 - alpha_tail) * len(draws))) - 1)
        return PathwayEstimate(
            mean=mean_val,
            std=math.sqrt(var_val),
            ci_low=draws[lo_idx],
            ci_high=draws[hi_idx],
            credible_interval=self.credible_interval,
        )

    def normalize_sibling_branches(
        self,
        rule_ids: List[str],
    ) -> Dict[str, Tuple[float, float, float]]:
        """Return normalized branching probabilities (mean, ci_low, ci_high) across competing rules."""
        if not rule_ids:
            return {}
        posteriors = [self.get_posterior(rid) for rid in rule_ids]
        rng = random.Random(self.seed + len(rule_ids))
        samples: Dict[str, List[float]] = {rid: [] for rid in rule_ids}
        for _ in range(self.mc_samples):
            raw = [p.sample(rng) for p in posteriors]
            total = sum(raw) or 1.0
            for rid, val in zip(rule_ids, raw):
                samples[rid].append(val / total)

        alpha_tail = (1.0 - self.credible_interval) / 2.0
        result: Dict[str, Tuple[float, float, float]] = {}
        for rid, vals in samples.items():
            vals.sort()
            mean_v = sum(vals) / len(vals)
            lo = vals[max(0, int(math.floor(alpha_tail * len(vals))))]
            hi = vals[min(len(vals) - 1, int(math.ceil((1.0 - alpha_tail) * len(vals))) - 1)]
            result[rid] = (mean_v, lo, hi)
        return result
