"""Bundled reference campaigns with candidate-level experimental outcomes.

Both datasets come from Adaptyv Bio's public EGFR protein design competitions,
redistributed here under the terms of the source repositories. Each row is one
design that was expressed and assayed; ``y`` is 1 for a confirmed binder.

Designs that were submitted but never tested, and designs whose binding call
was reported as unknown, are excluded rather than recorded as non-binders.

Round 1 carries only ``pae_interaction`` and ``plddt``; round 2 adds ``iptm``
and ``esm_pll``. The two rounds used different structure-prediction settings,
so a score's values are not interchangeable between them -- which is exactly
why the package ships both.

Sources
-------
https://github.com/adaptyvbio/egfr_competition_1
https://github.com/adaptyvbio/egfr_competition_2
"""
from __future__ import annotations

from importlib import resources

_FILES = {
    "adaptyv_egfr_r1": "adaptyv_egfr_r1.csv",
    "adaptyv_egfr_r2": "adaptyv_egfr_r2.csv",
}

SCORE_COLUMNS = {
    "adaptyv_egfr_r1": ["pae_interaction", "plddt"],
    "adaptyv_egfr_r2": ["pae_interaction", "esm_pll", "iptm", "plddt"],
}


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
