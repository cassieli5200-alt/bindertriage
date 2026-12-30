"""Reproduce the figure and results table in the README.

Usage:  python analysis/reproduce_figure.py [output_dir]

Everything it reports comes from the bundled campaigns and the package's own
audit functions, so the numbers in the README can be regenerated from scratch.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from bindertriage import audit_score, load_adaptyv, sign_stability, topk_precision
from bindertriage.data import SCORE_COLUMNS

CAMPAIGNS = ["adaptyv_egfr_r1", "adaptyv_egfr_r2"]
PRETTY = {"adaptyv_egfr_r1": "EGFR round 1", "adaptyv_egfr_r2": "EGFR round 2"}
N_BOOT = 4000


def collect(n_bootstrap: int = N_BOOT) -> dict:
    out = {}
    for camp in CAMPAIGNS:
        df = load_adaptyv(camp)
        tested = df[df["y"].isin([0, 1])]
        out[camp] = {
            "frame": tested,
            "audits": {
                col: audit_score(tested["y"], tested[col], name=col,
                                 n_bootstrap=n_bootstrap, seed=0)
                for col in SCORE_COLUMNS[camp]
            },
        }
    return out


def lift_curve(frame, score: str, ks, n_bootstrap: int = 1000) -> list[dict]:
    return [topk_precision(frame["y"], frame[score], k, name=score,
                           n_bootstrap=n_bootstrap, seed=0) for k in ks]


def main(argv: list[str]) -> int:
    outdir = Path(argv[1] if len(argv) > 1 else ".")
    outdir.mkdir(parents=True, exist_ok=True)
    results = collect()

    # ---- table -------------------------------------------------------
    rows = []
    for camp, payload in results.items():
        for col, a in payload["audits"].items():
            rows.append({
                "campaign": camp, "score": col, "n": a.n, "n_binders": a.n_positive,
                "base_rate": round(a.base_rate, 4),
                "auc": round(a.auc, 4), "auc_lo": round(a.auc_lo, 4),
                "auc_hi": round(a.auc_hi, 4),
                "average_precision": round(a.average_precision, 4),
                "informative": a.informative, "verdict": a.verdict,
            })
    import pandas as pd
    table = pd.DataFrame(rows)
    table.to_csv(outdir / "score_audit.csv", index=False)
    print(table.to_string(index=False))

    shared = sorted(set(SCORE_COLUMNS["adaptyv_egfr_r1"])
                    & set(SCORE_COLUMNS["adaptyv_egfr_r2"]))
    print()
    for col in shared:
        res = sign_stability({PRETTY[c]: results[c]["audits"][col] for c in CAMPAIGNS})
        print(f"cross-campaign {col}: {res['verdict']}")

    # ---- figure ------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not installed; skipping the figure "
              "(pip install 'bindertriage[plot]')")
        return 0

    r2 = results["adaptyv_egfr_r2"]["frame"]
    ks = [12, 24, 48, 96, 192]
    curve = lift_curve(r2, "plddt", ks)

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9), width_ratios=[1.15, 1.0],
                             layout="constrained")
    ax = axes[0]
    labels, centres, los, his, colours = [], [], [], [], []
    for camp in CAMPAIGNS:
        for col, a in sorted(results[camp]["audits"].items(),
                             key=lambda kv: -kv[1].auc):
            short = {"adaptyv_egfr_r1": "R1", "adaptyv_egfr_r2": "R2"}[camp]
            labels.append(f"{col}  ({short}: {a.n_positive}/{a.n})")
            centres.append(a.auc); los.append(a.auc_lo); his.append(a.auc_hi)
            colours.append("#1B5E9C" if a.informative else "#9A9A9A")
    ypos = np.arange(len(labels))[::-1]
    ax.axvline(0.5, color="#6B6B6B", lw=1.0, ls="--", zorder=1)
    for y, c, lo, hi, col in zip(ypos, centres, los, his, colours):
        ax.plot([lo, hi], [y, y], color=col, lw=2.0, solid_capstyle="round", zorder=2)
        ax.plot([c], [y], "o", color=col, ms=5.5, zorder=3)
    ax.set_yticks(ypos); ax.set_yticklabels(labels)
    ax.set_xlim(0.0, 1.0); ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("AUC  (0.5 = random ranking)")
    ax.set_title("Three of six beat random", loc="left")

    ax2 = axes[1]
    prec = [c["precision"] for c in curve]
    lo = [c["precision_lo"] for c in curve]
    hi = [c["precision_hi"] for c in curve]
    base = curve[0]["base_rate"]
    ax2.fill_between(ks, lo, hi, color="#1B5E9C", alpha=0.16, lw=0, zorder=1)
    ax2.plot(ks, prec, "-o", color="#1B5E9C", ms=4.5, lw=1.6, zorder=3, label="ranked by pLDDT")
    ax2.axhline(base, color="#6B6B6B", lw=1.0, ls="--", zorder=2, label="test at random")
    ax2.set_xscale("log"); ax2.set_xticks(ks)
    ax2.set_xticklabels([str(k) for k in ks])
    ax2.set_xlabel("designs tested (plate size)")
    ax2.set_ylabel("fraction that bind")
    ax2.set_ylim(0.0, 0.55)
    ax2.set_title("Lift stays under 2x", loc="left")
    ax2.legend(loc="upper right", frameon=False)
    ax2.margins(x=0.08)

    try:
        panel_letter(axes[0], "a"); panel_letter(axes[1], "b")  # noqa: F821
    except NameError:
        for a_, letter in zip(axes, "ab"):
            a_.text(-0.18, 1.02, letter, transform=a_.transAxes,
                    fontweight="bold", va="bottom", ha="left")

    path = outdir / "score_audit.png"
    fig.savefig(path, dpi=400, bbox_inches="tight")
    print(f"\nwrote {path} and {outdir / 'score_audit.csv'}")
    return fig, path, axes


if __name__ == "__main__":
    res = main(sys.argv)
    raise SystemExit(0 if not isinstance(res, int) else res)
