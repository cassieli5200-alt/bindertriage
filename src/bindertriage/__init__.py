"""bindertriage - audit and triage de novo protein binder designs.

The library answers one question before it answers any other: how much is a
score actually worth on your data? Ranking comes second, and is refused when
the audit finds no evidence that a score beats random selection.
"""
from .audit import (
    ScoreAudit,
    audit_score,
    audit_frame,
    topk_precision,
    sign_stability,
)
from .triage import TriageResult, fit_calibrator, rank_designs
from .data import load_adaptyv, available_datasets

__version__ = "0.1.0"
__all__ = [
    "ScoreAudit", "audit_score", "audit_frame", "topk_precision",
    "sign_stability", "TriageResult", "fit_calibrator", "rank_designs",
    "load_adaptyv", "available_datasets",
]
