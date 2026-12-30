"""Per-target variation of the best pooled score, on the Overath campaigns.

Usage:  python analysis/target_variation_figure.py [output_dir]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from bindertriage import audit_by_group, audit_score, load_adaptyv, pooled_vs_per_group

SCORE = "af3_ipSAE_min"
N_BOOT = 4000


def compute(n_bootstrap: int = N_BOOT):
    df = load_adaptyv("overath_binders")
    tested = df[df["y"].isin([0, 1])]
    pooled = audit_score(tested["y"], tested[SCORE], name=SCORE,
                         n_bootstrap=n_bootstrap, seed=0)
    per = audit_by_group(tested, SCORE, "target_id", "y", min_positives=3,
                         n_bootstrap=n_bootstrap, seed=0)
    return tested, pooled, per


def main(argv: list[str]) -> int:
    outdir = Path(argv[1] if len(argv) > 1 else ".")
    outdir.mkdir(parents=True, exist_ok=True)
    tested, pooled, per = compute()

    summary = pooled_vs_per_group(per, pooled)
    print(summary["verdict"])
    import pandas as pd
    rows = [{"target": k, "n": a.n, "n_binders": a.n_positive,
             "base_rate": round(a.base_rate, 4), "auc": round(a.auc, 4),
             "auc_lo": round(a.auc_lo, 4), "auc_hi": round(a.auc_hi, 4),
             "informative": a.informative} for k, a in per.items()]
    table = pd.DataFrame(rows)
    table.to_csv(outdir / "per_target_audit.csv", index=False)
    print(table.to_string(index=False))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not installed; skipping the figure")
        return 0

    fig, ax = plt.subplots(figsize=(6.0, 3.4), layout="constrained")
    names = list(per)
    ypos = np.arange(len(names))[::-1]
    ax.axvspan(pooled.auc_lo, pooled.auc_hi, color="#1B5E9C", alpha=0.12, lw=0, zorder=1)
    ax.axvline(pooled.auc, color="#1B5E9C", lw=1.2, ls="-", zorder=2)
    ax.axvline(0.5, color="#6B6B6B", lw=1.0, ls="--", zorder=2)
    for y, name in zip(ypos, names):
        a = per[name]
        colour = "#1B5E9C" if a.informative else "#C2541B"
        ax.plot([a.auc_lo, a.auc_hi], [y, y], color=colour, lw=1.9,
                solid_capstyle="round", zorder=3)
        ax.plot([a.auc], [y], "o", color=colour, ms=5.0, zorder=4)
    ax.set_yticks(ypos)
    ax.set_yticklabels([f"{n}  ({per[n].n_positive}/{per[n].n})" for n in names])
    ax.set_xlim(0.3, 1.04)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel("AUC within target  (0.5 = random ranking)")
    ax.set_title("One score, 12 targets, AUC 0.57 to 1.00", loc="left")
    ax.set_ylim(ypos.min() - 1.1, ypos.max() + 0.7)
    ax.text(pooled.auc, ypos.min() - 0.95, "pooled", color="#1B5E9C",
            fontsize=8, ha="center", va="bottom")

    path = outdir / "target_variation.png"
    fig.savefig(path, dpi=400, bbox_inches="tight")
    print(f"\nwrote {path}")
    return fig, path, ax


if __name__ == "__main__":
    res = main(sys.argv)
    raise SystemExit(0 if isinstance(res, int) else 0)
