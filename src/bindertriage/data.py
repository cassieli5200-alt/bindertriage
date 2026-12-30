"""Bundled reference campaigns with candidate-level experimental outcomes.

Both datasets come from Adaptyv Bio's public EGFR protein design competitions,
redistributed here under the terms of the source repositories. Each row is one
design that was expressed and assayed; ``y`` is 1 for a confirmed binder.

Designs that were submitted but never tested, and designs whose binding call
was reported as unknown, are excluded rather than recorded as non-binders.

Important: these are *selected* designs, not a random sample of submissions.
The organizers chose which designs to test, ranking candidates by pAE
interaction, ipTM and ESM2 PLL. An audit run on this data therefore measures
discrimination within a pool already filtered on those same scores, which
restricts their range and biases the measured AUC downward. See the Limitations
section of the README.

Round 1 carries only ``pae_interaction`` and ``plddt``; round 2 adds ``iptm``
and ``esm_pll``. The two rounds used different structure-prediction settings,
so a score's values are not interchangeable between them -- which is exactly
why the package ships both.

``overath_binders`` is a 17-feature subset of the Overath et al. meta-analysis:
3,669 designs with a binding call across 15 targets, re-predicted by the
authors with AF2 initial-guess, ColabFold, AF3 and Boltz-1. It is the only
bundled campaign with enough targets to ask whether a score transfers.

OVERLAP: the Overath set includes 302 designs from the two Adaptyv rounds
(``source`` values beginning "Adaptyv binder comp"). Those rows are kept so the
dataset matches its published form, but they are NOT independent of
``adaptyv_egfr_r1`` and ``adaptyv_egfr_r2``. Exclude them before using one as a
held-out test for the other; :func:`load_adaptyv` does not do it for you.

Sources
-------
https://github.com/adaptyvbio/egfr_competition_1
https://github.com/adaptyvbio/egfr_competition_2
https://doi.org/10.5281/zenodo.15722219  (Overath et al. 2025, CC BY 4.0)
"""
from __future__ import annotations

from importlib import resources

_FILES = {
    "adaptyv_egfr_r1": "adaptyv_egfr_r1.csv",
    "adaptyv_egfr_r2": "adaptyv_egfr_r2.csv",
    "overath_binders": "overath_binders.csv",
}

SCORE_COLUMNS = {
    "adaptyv_egfr_r1": ["pae_interaction", "plddt"],
    "adaptyv_egfr_r2": ["pae_interaction", "esm_pll", "iptm", "plddt"],
    "overath_binders": [
        "af3_ipSAE_min", "af3_iptm_avg", "af3_ptm_avg", "af3_LIS",
        "af3_pDockQ2_max", "af3_ipae",
        "af3_rosetta_interface_dG", "af3_rosetta_interface_dG_SASA_ratio",
        "af3_pymol_delta_SASA", "af3_pymol_hbonds",
        "af2_pae_interaction", "af2_plddt_binder", "af2_binder_aligned_rmsd",
        "colab_iptm_avg", "colab_ipSAE_min",
        "boltz1_iptm_avg", "boltz1_ipSAE_min",
    ],
}

#: Datasets carrying a per-target column, so audits can be split by target.
TARGET_COLUMN = {"overath_binders": "target_id"}


def available_datasets() -> list[str]:
    """Names accepted by :func:`load_adaptyv`."""
    return sorted(_FILES)


def load_adaptyv(name: str = "adaptyv_egfr_r2"):
    """Load a bundled campaign as a pandas DataFrame.

    Raises
    ------
    KeyError
        If ``name`` is not one of :func:`available_datasets`.
    """
    import pandas as pd

    if name not in _FILES:
        raise KeyError(f"unknown dataset {name!r}; available: {available_datasets()}")
    with resources.files("bindertriage._datafiles").joinpath(_FILES[name]).open() as handle:
        return pd.read_csv(handle)
