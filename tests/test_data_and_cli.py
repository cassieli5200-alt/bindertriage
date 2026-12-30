import numpy as np
import pytest

from bindertriage.cli import main
from bindertriage.data import SCORE_COLUMNS, available_datasets, load_adaptyv


def test_all_campaigns_are_bundled():
    assert available_datasets() == ["adaptyv_egfr_r1", "adaptyv_egfr_r2", "overath_binders"]


def test_unknown_dataset_raises():
    with pytest.raises(KeyError):
        load_adaptyv("no_such_campaign")


@pytest.mark.parametrize("name", ["adaptyv_egfr_r1", "adaptyv_egfr_r2", "overath_binders"])
def test_bundled_data_is_well_formed(name):
    df = load_adaptyv(name)
    assert len(df) > 100
    assert set(df["y"].unique()) <= {0, 1}
    assert df["y"].sum() > 0, "a reference campaign needs at least one binder"
    assert df["y"].sum() < len(df), "a reference campaign needs at least one non-binder"
    for col in SCORE_COLUMNS[name]:
        assert col in df.columns
        assert df[col].notna().sum() > 0.9 * len(df)


def test_round2_matches_the_published_counts():
    # Adaptyv reported 400 tested designs with 53-55 binders depending on how
    # unknown calls are handled; we keep only true/false calls.
    df = load_adaptyv("adaptyv_egfr_r2")
    assert len(df) == 380
    assert int(df["y"].sum()) == 55


def test_audit_cli_runs_on_bundled_data(capsys):
    assert main(["audit", "adaptyv_egfr_r2", "--bootstrap", "200", "--budget", "24"]) == 0
    out = capsys.readouterr().out
    assert "tested designs" in out
    assert "Score audit" in out


def test_audit_cli_reports_missing_outcome_column(capsys):
    code = main(["audit", "adaptyv_egfr_r2", "--outcome", "nope", "--bootstrap", "10"])
    assert code == 2
    assert "no outcome column" in capsys.readouterr().err


def test_crosscheck_cli_runs(capsys):
    code = main(["crosscheck", "adaptyv_egfr_r1", "adaptyv_egfr_r2",
                 "--score", "plddt", "--bootstrap", "200"])
    assert code == 0
    assert "Cross-campaign check" in capsys.readouterr().out


def test_rank_cli_refuses_uninformative_score(capsys):
    # esm_pll audits with a CI spanning 0.5 on round 2, so ranking is refused.
    code = main(["rank", "adaptyv_egfr_r2", "--reference", "adaptyv_egfr_r2",
                 "--score", "esm_pll", "--budget", "24", "--bootstrap", "400"])
    assert code == 1
    assert "REFUSED" in capsys.readouterr().err


def test_rank_cli_succeeds_on_informative_score(capsys):
    code = main(["rank", "adaptyv_egfr_r2", "--reference", "adaptyv_egfr_r2",
                 "--score", "plddt", "--budget", "12", "--bootstrap", "400"])
    assert code == 0
    out = capsys.readouterr().out
    assert "P(bind)" in out
    assert "shortlisted 12" in out


# --- Overath campaign -------------------------------------------------------

def test_overath_matches_published_counts():
    df = load_adaptyv("overath_binders")
    assert len(df) == 3669
    assert int(df["y"].sum()) == 394
    assert df["target_id"].nunique() == 15


def test_overath_carries_a_target_column():
    from bindertriage.data import TARGET_COLUMN
    assert TARGET_COLUMN["overath_binders"] == "target_id"
    assert "target_id" in load_adaptyv("overath_binders").columns


def test_overath_overlap_with_adaptyv_is_findable_and_documented():
    # The Overath set re-uses designs from both Adaptyv rounds. Anyone treating
    # one as a held-out test for the other must be able to find and drop them.
    import bindertriage.data as data_mod
    df = load_adaptyv("overath_binders")
    overlap = df[df["source"].str.startswith("Adaptyv binder comp")]
    assert len(overlap) == 302, "overlap size changed; update the README caveat"
    assert "OVERLAP" in data_mod.__doc__
    remaining = df[~df["source"].str.startswith("Adaptyv binder comp")]
    assert len(remaining) == 3367


def test_af3_ipsae_min_is_the_best_single_score_on_overath():
    # Reproduces the central claim of Overath et al. 2025 from our own code.
    from bindertriage import audit_frame
    from bindertriage.data import SCORE_COLUMNS
    df = load_adaptyv("overath_binders")
    audits = audit_frame(df, SCORE_COLUMNS["overath_binders"], "y", n_bootstrap=0)
    assert audits[0].name == "af3_ipSAE_min"
    assert audits[0].auc > 0.75


def test_audit_cli_by_target(capsys):
    code = main(["audit", "overath_binders", "--by-target", "--bootstrap", "150"])
    assert code == 0
    out = capsys.readouterr().out
    assert "Per-target audit" in out
    assert "Mdm2" in out
    assert "clear random individually" in out


def test_audit_cli_by_target_needs_a_target_column(capsys):
    code = main(["audit", "adaptyv_egfr_r2", "--by-target", "--bootstrap", "50"])
    assert code == 2
    assert "needs a target column" in capsys.readouterr().err
