"""Shared core utilities for the xg-model repository.

Submodules:
- poisson: exact independent-Poisson and Dixon-Coles probabilities
- additions: UTC-day historical league/venue penalty + own-goal additions
- metrics: regression, probabilistic, calibration and clustered bootstrap metrics
- placement: canonical frozen shot-placement ratio and rate helpers
- validation: reusable row alignment and causality assertions
- registry: frozen benchmark artifact loading and validation
"""

from .inference import predict_fixtures
from .registry import load_benchmark

__all__ = ["load_benchmark", "predict_fixtures"]
