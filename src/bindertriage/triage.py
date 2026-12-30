"""Turn audited scores into a shortlist, or refuse to.

The refusal is the point. If :func:`bindertriage.audit_score` cannot show that
a score beats random ranking, this module declines to produce a ranking from
it rather than emitting confident probabilities that the data does not support.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .audit import ScoreAudit, audit_score, infer_lower_is_better, _clean, _orient


@dataclass
class Calibrator:
    """Monotone map from an oriented score to P(binder), by isotonic regression.

    Isotonic regression is used rather than a logistic fit because the
    score-to-outcome relationship in binder data is monotone but not
    logistic-shaped, and because it cannot extrapolate: outside the fitted
    range it returns the boundary value, which is the honest behaviour here.
    """

    x: np.ndarray
    y: np.ndarray
    base_rate: float
    name: str
    lower_is_better: bool
    n_fit: int

    def predict(self, values: Sequence) -> np.ndarray:
        v = _orient(np.asarray(values, dtype=float), self.name, self.lower_is_better)
        out = np.interp(v, self.x, self.y, left=self.y[0], right=self.y[-1])
        return np.clip(out, 0.0, 1.0)

    def in_range(self, values: Sequence) -> np.ndarray:
        """False where a value sits outside the fitted score range."""
        v = _orient(np.asarray(values, dtype=float), self.name, self.lower_is_better)
        return (v >= self.x[0]) & (v <= self.x[-1])


def _pava(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Pool-adjacent-violators: least-squares non-decreasing fit to ``y``.

    Single pass with a stack of (value, weight, size) blocks; adjacent blocks
    are merged whenever they violate monotonicity, then expanded back out.
    """
    values: list[float] = []
    weights: list[float] = []
    sizes: list[int] = []
    for value, weight in zip(y.astype(float), w.astype(float)):
        values.append(value)
        weights.append(weight)
        sizes.append(1)
        while len(values) > 1 and values[-2] > values[-1]:
            v2, w2, s2 = values.pop(), weights.pop(), sizes.pop()
            v1, w1, s1 = values.pop(), weights.pop(), sizes.pop()
            total = w1 + w2
            values.append((v1 * w1 + v2 * w2) / total if total else 0.0)
            weights.append(total)
            sizes.append(s1 + s2)

    out = np.empty(y.size, dtype=float)
    pos = 0
    for value, size in zip(values, sizes):
        out[pos:pos + size] = value
        pos += size
    return out


def fit_calibrator(
    y: Sequence,
    values: Sequence,
    name: str = "score",
    *,
    lower_is_better: bool | None = None,
) -> Calibrator:
    """Fit a monotone score -> P(binder) map on tested designs."""
    y_arr, v_arr = _clean(y, values)
    if y_arr.size == 0:
        raise ValueError("no finite (y, value) pairs to fit on")
    direction = (bool(lower_is_better) if lower_is_better is not None
                 else infer_lower_is_better(name))
    v_or = _orient(v_arr, name, lower_is_better)
    order = np.argsort(v_or, kind="mergesort")
    xs, ys = v_or[order], y_arr[order].astype(float)
    fitted = _pava(ys, np.ones_like(ys))
    return Calibrator(
        x=xs, y=fitted, base_rate=float(y_arr.mean()),
        name=name, lower_is_better=direction, n_fit=int(y_arr.size),
    )


@dataclass
class TriageResult:
    """A shortlist, or an explained refusal to produce one."""

    refused: bool
    reason: str
    score_name: str
    budget: int
    ranking: list = field(default_factory=list)       # indices, best first
    probabilities: np.ndarray | None = None
    out_of_range: int = 0
    audit: ScoreAudit | None = None
    expected_hits: float = float("nan")
    expected_hits_random: float = float("nan")

    def __str__(self) -> str:
        if self.refused:
            return f"REFUSED ({self.score_name}): {self.reason}"
        return (
            f"{self.score_name}: shortlisted {len(self.ranking)} of budget {self.budget}; "
            f"expected hits {self.expected_hits:.1f} vs {self.expected_hits_random:.1f} at random; "
            f"{self.out_of_range} design(s) outside the calibrated range"
        )


def rank_designs(
    values: Sequence,
    *,
    budget: int,
    calibrator: Calibrator | None = None,
    reference_y: Sequence | None = None,
    reference_values: Sequence | None = None,
    name: str = "score",
    lower_is_better: bool | None = None,
    require_informative: bool = True,
    n_bootstrap: int = 2000,
    seed: int = 0,
) -> TriageResult:
    """Rank candidate designs and take the top ``budget``.

    Either pass a fitted ``calibrator``, or pass ``reference_y`` and
    ``reference_values`` from a campaign with known outcomes to fit one here.

    With ``require_informative=True`` (the default) the call is refused unless
    the reference audit shows the score beating random ranking. Pass False to
    override, which is appropriate only when you have outside reason to trust
    the score and are willing to say so in your methods.
    """
    values = np.asarray(values, dtype=float)
    if budget < 1:
        raise ValueError("budget must be at least 1")

    audit = None
    if calibrator is None:
        if reference_y is None or reference_values is None:
            raise ValueError("pass either a calibrator, or reference_y and reference_values")
        audit = audit_score(reference_y, reference_values, name=name,
                            lower_is_better=lower_is_better,
                            n_bootstrap=n_bootstrap, seed=seed)
        if require_informative and not audit.informative:
            return TriageResult(
                refused=True,
                reason=(f"{audit.verdict}: AUC {audit.auc:.3f} "
                        f"[{audit.auc_lo:.3f}, {audit.auc_hi:.3f}] on {audit.n} tested designs "
                        f"({audit.n_positive} binders). Ranking a plate by this score is not "
                        f"supported by the reference data; pass require_informative=False to "
                        f"override, or audit a different score."),
                score_name=name, budget=budget, audit=audit,
            )
        calibrator = fit_calibrator(reference_y, reference_values, name=name,
                                    lower_is_better=lower_is_better)

    finite = np.isfinite(values)
    probs = np.full(values.shape, np.nan)
    probs[finite] = calibrator.predict(values[finite])

    order = np.argsort(-np.where(finite, probs, -np.inf), kind="mergesort")
    order = [int(i) for i in order if finite[i]][:budget]

    oor = int((~calibrator.in_range(values[finite])).sum()) if finite.any() else 0
    chosen = probs[order] if order else np.array([])

    return TriageResult(
        refused=False,
        reason="ok",
        score_name=name,
        budget=budget,
        ranking=order,
        probabilities=probs,
        out_of_range=oor,
        audit=audit,
        expected_hits=float(np.nansum(chosen)),
        expected_hits_random=float(calibrator.base_rate * len(order)),
    )
