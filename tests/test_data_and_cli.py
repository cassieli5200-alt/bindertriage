import numpy as np
import pytest

from bindertriage.cli import main
from bindertriage.data import SCORE_COLUMNS, available_datasets, load_adaptyv


def test_both_campaigns_are_bundled():
    assert available_datasets() == ["adaptyv_egfr_r1", "adaptyv_egfr_r2"]


def test_unknown_dataset_raises():
    with pytest.raises(KeyError):
        load_adaptyv("no_such_campaign")


@pytest.mark.parametrize("name", ["adaptyv_egfr_r1", "adaptyv_egfr_r2"])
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
