"""Measure what a design score is worth, with uncertainty.

Every estimate here carries a bootstrap confidence interval, because the
datasets in this field are small: a typical binder campaign has tens of
positives, and a point estimate of AUC computed from 5 positives is not
distinguishable from noise. The ``informative`` flag is the one a caller
should branch on.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Iterable, Sequence

import numpy as np

# Tokens that mark a score where a LOWER value means a better design. A column
# name is split on separators and matched token-wise, so real-world names like
# "af3_rosetta_interface_dG", "af2_pae_interaction" and "boltz1_ipae" are all
# recognized without having to enumerate every predictor's prefix.
LOWER_IS_BETTER = frozenset({
    "pae", "ipae", "ipde", "pde",
    "rmsd", "dg", "ddg", "sap", "energy",
})
# Deliberately NOT here: "score". Rosetta's *_binder_score is lower-is-better,
# but most things called a score (ProTrek, confidence, similarity) are not, so
# inferring from that word flips more columns than it fixes. Pass
# lower_is_better=True explicitly for a Rosetta energy column.

# Tokens that override the above when present: a name carrying one of these is
# treated as higher-is-better even if it also carries a lower-is-better token.
# "ipsae" is a confidence score, not an error, despite containing "sae".
_HIGHER_OVERRIDE = frozenset({"ipsae", "iptm", "ptm", "plddt", "iplddt", "lis",
                              "pdockq", "pdockq2", "dockq", "actifptm"})

_TOKEN_SPLIT = re.compile(r"[^a-z0-9]+")


def infer_lower_is_better(name: str) -> bool:
    """Guess a score's direction from its name.

    Returns True when a *lower* value should rank a design higher. The guess is
    token-based: ``af3_rosetta_interface_dG`` yields ``dg`` and so counts as
    lower-is-better, while ``af3_ipSAE_min`` carries the overriding ``ipsae``
    token and does not. Always check this against your own columns, and pass
    ``lower_is_better=`` explicitly when a name is ambiguous.
    """
    tokens = set(_TOKEN_SPLIT.split(name.lower()))
    if tokens & _HIGHER_OVERRIDE:
        return False
    return bool(tokens & LOWER_IS_BETTER)


def _orient(values: np.ndarray, name: str | None, lower_is_better: bool | None) -> np.ndarray:
    """Flip a score so that larger always means better."""
    if lower_is_better is None:
        lower_is_better = name is not None and infer_lower_is_better(name)
    return -values if lower_is_better else values


def _auc(y: np.ndarray, v: np.ndarray) -> float:
    """Rank-based AUC, ties averaged. Equivalent to the Mann-Whitney statistic."""
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(v, kind="mergesort")
    ranks = np.empty(v.size, dtype=float)
    sorted_v = v[order]
    i = 0
    while i < v.size:
        j = i
        while j + 1 < v.size and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _average_precision(y: np.ndarray, v: np.ndarray) -> float:
    """Area under the precision-recall curve.

    Thresholds are taken at distinct score values, so designs that tie share a
    single point on the curve. This matters in practice: ipTM is commonly
    reported to two decimal places, which puts dozens of designs on the same
    value, and walking them in arbitrary order would make the result depend on
    row order in the input file.
    """
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")

    order = np.argsort(-v, kind="mergesort")
    y_sorted = y[order]
    v_sorted = v[order]

    # One cut after each run of equal scores.
    distinct = np.r_[np.nonzero(np.diff(v_sorted))[0], y.size - 1]
    tp = np.cumsum(y_sorted)[distinct]
    fp = (distinct + 1) - tp

    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / n_pos

    # Sum precision weighted by the recall gained at each cut.
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def _clean(y: Sequence, values: Sequence) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=float)
    values = np.asarray(values, dtype=float)
    if y.shape != values.shape:
        raise ValueError(f"y and values must have the same shape, got {y.shape} and {values.shape}")
    keep = np.isfinite(y) & np.isfinite(values)
    return y[keep].astype(int), values[keep]


@dataclass
class ScoreAudit:
    """What one score is worth on one dataset."""

    name: str
    n: int
    n_positive: int
    base_rate: float
    auc: float
    auc_lo: float
    auc_hi: float
    average_precision: float
    ap_lo: float
    ap_hi: float
    lower_is_better: bool
    n_bootstrap: int

    @property
    def informative(self) -> bool:
        """True only when the AUC interval excludes random ranking.

        This is deliberately strict. A score whose interval contains 0.5 has
        not been shown to beat picking designs at random, whatever its point
        estimate, and ranking a plate by it is not justified by this data.
        """
        if not np.isfinite(self.auc_lo):
            return False
        return self.auc_lo > 0.5

    @property
    def verdict(self) -> str:
        if not np.isfinite(self.auc):
            return "undefined (need both binders and non-binders)"
        if self.informative:
            return "informative"
        if np.isfinite(self.auc_hi) and self.auc_hi < 0.5:
            return "anti-predictive (ranks binders BELOW non-binders)"
        return "no evidence it beats random"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["informative"] = self.informative
        d["verdict"] = self.verdict
        return d

    def __str__(self) -> str:
        if not np.isfinite(self.auc):
            return f"{self.name}: {self.verdict} (n={self.n}, positives={self.n_positive})"
        return (
            f"{self.name}: AUC={self.auc:.3f} [{self.auc_lo:.3f}, {self.auc_hi:.3f}], "
            f"AP={self.average_precision:.3f} (base={self.base_rate:.3f}), "
            f"n={self.n}, positives={self.n_positive} -> {self.verdict}"
        )


def audit_score(
    y: Sequence,
    values: Sequence,
    name: str = "score",
    *,
    lower_is_better: bool | None = None,
    n_bootstrap: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> ScoreAudit:
    """Audit a single score against binary outcomes.

    Parameters
    ----------
    y
        1 for a confirmed binder, 0 for a tested non-binder. Untested designs
        must be excluded by the caller, not passed as 0.
    values
        The score, in its natural direction.
    lower_is_better
        Override the direction. ``None`` consults :data:`LOWER_IS_BETTER`.
    """
    y_arr, v_arr = _clean(y, values)
    v_or = _orient(v_arr, name, lower_is_better)
    direction = (bool(lower_is_better) if lower_is_better is not None
                 else infer_lower_is_better(name))

    n, n_pos = int(y_arr.size), int(y_arr.sum())
    base = float(n_pos / n) if n else float("nan")
    auc = _auc(y_arr, v_or)
    ap = _average_precision(y_arr, v_or)

    lo = hi = ap_lo = ap_hi = float("nan")
    if np.isfinite(auc) and n_bootstrap > 0:
        rng = np.random.default_rng(seed)
        idx = np.arange(n)
        aucs, aps = [], []
        for _ in range(n_bootstrap):
            b = rng.choice(idx, n, replace=True)
            yb = y_arr[b]
            if yb.sum() == 0 or yb.sum() == n:
                continue
            aucs.append(_auc(yb, v_or[b]))
            aps.append(_average_precision(yb, v_or[b]))
        if aucs:
            lo, hi = np.percentile(aucs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
            ap_lo, ap_hi = np.percentile(aps, [100 * alpha / 2, 100 * (1 - alpha / 2)])

    return ScoreAudit(
        name=name, n=n, n_positive=n_pos, base_rate=base,
        auc=float(auc), auc_lo=float(lo), auc_hi=float(hi),
        average_precision=float(ap), ap_lo=float(ap_lo), ap_hi=float(ap_hi),
        lower_is_better=direction, n_bootstrap=int(n_bootstrap),
    )


def audit_frame(
    frame,
    score_columns: Iterable[str],
    outcome_column: str = "y",
    **kwargs,
) -> list[ScoreAudit]:
    """Audit several score columns of a dataframe, best first."""
    audits = [
        audit_score(frame[outcome_column], frame[c], name=c, **kwargs)
        for c in score_columns
        if c in frame.columns
    ]
    return sorted(audits, key=lambda a: (-a.auc if np.isfinite(a.auc) else 0.0))


def topk_precision(
    y: Sequence,
    values: Sequence,
    k: int,
    *,
    name: str = "score",
    lower_is_better: bool | None = None,
    n_bootstrap: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """Precision and lift over the base rate among the top ``k`` designs.

    This is the number that maps onto a decision: you have one plate, you can
    test ``k`` designs, how many binders should you expect?
    """
    y_arr, v_arr = _clean(y, values)
    if k < 1:
        raise ValueError("k must be at least 1")
    k_eff = min(k, y_arr.size)
    v_or = _orient(v_arr, name, lower_is_better)

    def _prec(yy, vv):
        top = np.argsort(-vv, kind="mergesort")[:k_eff]
        return float(yy[top].mean())

    obs = _prec(y_arr, v_or)
    base = float(y_arr.mean())

    lo = hi = float("nan")
    if n_bootstrap > 0 and y_arr.size > k_eff:
        rng = np.random.default_rng(seed)
        idx = np.arange(y_arr.size)
        vals = []
        for _ in range(n_bootstrap):
            b = rng.choice(idx, y_arr.size, replace=True)
            vals.append(_prec(y_arr[b], v_or[b]))
        lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])

    return {
        "name": name, "k": k_eff, "n": int(y_arr.size),
        "precision": obs, "precision_lo": float(lo), "precision_hi": float(hi),
        "base_rate": base,
        "lift": float(obs / base) if base > 0 else float("nan"),
        "expected_hits": obs * k_eff,
        "expected_hits_random": base * k_eff,
    }


def audit_by_group(
    frame,
    score: str,
    group_column: str,
    outcome_column: str = "y",
    *,
    min_positives: int = 1,
    **kwargs,
) -> dict[str, ScoreAudit]:
    """Audit one score separately within each group (usually each target).

    A score can look strong pooled and be useless on your target: pooled
    estimates are dominated by whichever target contributed most designs. This
    splits the audit so that per-target behaviour is visible.

    Groups with fewer than ``min_positives`` binders are skipped, since an AUC
    from zero or one positive carries no information.
    """
    out = {}
    for key, part in frame.groupby(group_column):
        labelled = part[part[outcome_column].isin([0, 1])]
        if labelled[outcome_column].sum() < min_positives:
            continue
        if labelled[outcome_column].nunique() < 2:
            continue
        out[str(key)] = audit_score(labelled[outcome_column], labelled[score],
                                    name=score, **kwargs)
    return dict(sorted(out.items(), key=lambda kv: -kv[1].auc))


def pooled_vs_per_group(audits: dict[str, ScoreAudit], pooled: ScoreAudit) -> dict:
    """Summarize how a pooled estimate relates to its per-group estimates."""
    if not audits:
        return {"n_groups": 0, "verdict": "no group had both classes"}
    aucs = {k: v.auc for k, v in audits.items()}
    informative = {k for k, v in audits.items() if v.informative}
    worse_than_random = {k for k, v in audits.items()
                         if np.isfinite(v.auc_hi) and v.auc_hi < 0.5}
    return {
        "n_groups": len(audits),
        "pooled_auc": pooled.auc,
        "per_group_auc": aucs,
        "best": max(aucs, key=aucs.get),
        "worst": min(aucs, key=aucs.get),
        "range": (min(aucs.values()), max(aucs.values())),
        "n_informative": len(informative),
        "n_worse_than_random": len(worse_than_random),
        "verdict": (
            f"pooled AUC {pooled.auc:.3f}; per-group {min(aucs.values()):.3f} to "
            f"{max(aucs.values()):.3f} across {len(audits)} groups; "
            f"{len(informative)} of {len(audits)} clear random individually"
        ),
    }


def sign_stability(audits_by_dataset: dict[str, ScoreAudit]) -> dict:
    """Check whether a score points the same way across campaigns.

    A score that helps in one campaign and hurts in another cannot be used
    with a fixed threshold, however good its pooled estimate looks. Published
    work has found exactly this for interface confidence metrics: thresholds
    transfer poorly across targets even when ranking works within one.

    Returns a verdict plus the per-dataset AUCs. ``consistent`` is only True
    when every dataset's interval excludes 0.5 on the same side, which small
    campaigns will usually fail for lack of positives rather than for conflict.
    """
    items = {k: v for k, v in audits_by_dataset.items() if np.isfinite(v.auc)}
    if len(items) < 2:
        return {"verdict": "need at least two datasets with both classes",
                "consistent": False, "per_dataset": {k: v.auc for k, v in items.items()}}

    above = {k for k, v in items.items() if v.auc_lo > 0.5}
    below = {k for k, v in items.items() if np.isfinite(v.auc_hi) and v.auc_hi < 0.5}
    undetermined = set(items) - above - below

    if above and below:
        verdict = "CONFLICT: significantly helpful in one campaign, harmful in another"
        consistent = False
    elif undetermined:
        verdict = (f"undetermined in {sorted(undetermined)} (interval spans 0.5); "
                   "too few positives to confirm or rule out a sign change")
        consistent = False
    elif above and not below:
        verdict = "consistent: helpful in every campaign tested"
        consistent = True
    else:
        verdict = "consistent: harmful in every campaign tested"
        consistent = False

    return {
        "verdict": verdict,
        "consistent": consistent,
        "per_dataset": {k: v.auc for k, v in items.items()},
        "per_dataset_ci": {k: (v.auc_lo, v.auc_hi) for k, v in items.items()},
        "point_estimate_sign_flip": (
            max(v.auc for v in items.values()) > 0.5 > min(v.auc for v in items.values())
        ),
    }
