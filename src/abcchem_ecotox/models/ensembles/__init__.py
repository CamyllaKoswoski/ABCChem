"""Ensemble QSAR regressors: Random Forest (RF) and Gradient Boosting Machines (GBM)."""

from .model import GradientBoostingQSAR, RandomForestQSAR

__all__ = ["RandomForestQSAR", "GradientBoostingQSAR"]
