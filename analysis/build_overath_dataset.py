"""Build the bundled Overath subset from the full Zenodo release.

The published file is 82 MB and 312 columns; this keeps a 17-feature panel
spanning all four structure predictors plus interface descriptors, with the
target and source labels needed for per-target and cross-target analysis.

Usage:
    python analysis/build_overath_dataset.py final_dataset.csv out.csv

Source: https://doi.org/10.5281/zenodo.15722219  (CC BY 4.0)
"""
from __future__ import annotations

import csv
import sys

META = ["binder_id", "target_id", "source"]

FEATURES = [
    # AlphaFold 3 — the paper's best-performing predictor
    "af3_ipSAE_min", "af3_iptm_avg", "af3_ptm_avg", "af3_LIS",
    "af3_pDockQ2_max", "af3_ipae",
    # AF3-derived interface descriptors
    "af3_rosetta_interface_dG", "af3_rosetta_interface_dG_SASA_ratio",
    "af3_pymol_delta_SASA", "af3_pymol_hbonds",
    # AlphaFold 2 initial-guess
    "af2_pae_interaction", "af2_plddt_binder", "af2_binder_aligned_rmsd",
    # ColabFold
    "colab_iptm_avg", "colab_ipSAE_min",
    # Boltz-1
    "boltz1_iptm_avg", "boltz1_ipSAE_min",
]


def build(src: str, dst: str) -> dict:
    kept, dropped_unlabelled = [], 0
    with open(src, newline="") as handle:
        reader = csv.DictReader(handle)
        missing = [c for c in META + FEATURES if c not in reader.fieldnames]
        if missing:
            raise SystemExit(f"columns absent from {src}: {missing}")
        for row in reader:
            label = row["binder"].strip().lower()
            if label not in ("true", "false"):
                dropped_unlabelled += 1
                continue
            out = {k: row[k] for k in META}
            out["y"] = 1 if label == "true" else 0
            out.update({k: row[k] for k in FEATURES})
            kept.append(out)

    with open(dst, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=META + ["y"] + FEATURES)
        writer.writeheader()
        writer.writerows(kept)

    pos = sum(r["y"] for r in kept)
    return {"rows": len(kept), "binders": pos, "dropped_unlabelled": dropped_unlabelled,
            "targets": len({r["target_id"] for r in kept}),
            "sources": len({r["source"] for r in kept})}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    stats = build(sys.argv[1], sys.argv[2])
    print(stats)
