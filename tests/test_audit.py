import numpy as np
import pytest

from bindertriage.audit import (
    _auc, _average_precision, audit_score, audit_frame, sign_stability, topk_precision,
)


def test_auc_perfect_and_inverted():
    y = np.array([0, 0, 1, 1])
    assert _auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert _auc(y, np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(0.0)


def test_auc_all_ties_is_one_half():
    y = np.array([0, 1, 0, 1])
    assert _auc(y, np.ones(4)) == pytest.approx(0.5)


def test_auc_matches_brute_force_on_random_data():
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, 60)
    v = rng.normal(size=60)
    pos, neg = v[y == 1], v[y == 0]
    brute = np.mean([(1.0 if p > n else 0.5 if p == n else 0.0) for p in pos for n in neg])
    assert _auc(y, v) == pytest.approx(brute)


def test_auc_undefined_with_one_class():
    assert np.isnan(_auc(np.zeros(5), np.arange(5.0)))


def test_average_precision_perfect_ranking():
    y = np.array([1, 1, 0, 0])
    assert _average_precision(y, np.array([4.0, 3, 2, 1])) == pytest.approx(1.0)


def test_lower_is_better_is_applied_by_name():
    # pae_interaction is lower-is-better, so a score anti-correlated with
    # binding in raw units should audit as informative once oriented.
    y = np.array([1] * 10 + [0] * 10)
    values = np.array([1.0] * 10 + [9.0] * 10)  # binders have LOW pae
    good = audit_score(y, values, name="pae_interaction", n_bootstrap=200)
    assert good.lower_is_better is True
    assert good.auc == pytest.approx(1.0)
    naive = audit_score(y, values, name="some_other_score", n_bootstrap=200)
    assert naive.lower_is_better is False
    assert naive.auc == pytest.approx(0.0)


def test_explicit_direction_overrides_the_name():
    y = np.array([1] * 6 + [0] * 6)
    values = np.array([1.0] * 6 + [9.0] * 6)
    a = audit_score(y, values, name="pae_interaction", lower_is_better=False, n_bootstrap=100)
    assert a.auc == pytest.approx(0.0)


def test_informative_requires_interval_above_half():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    noise = audit_score(y, rng.normal(size=200), name="noise", n_bootstrap=500)
    assert not noise.informative
    assert "no evidence" in noise.verdict

    separated = np.where(y == 1, rng.normal(3, 1, 200), rng.normal(0, 1, 200))
    strong = audit_score(y, separated, name="strong", n_bootstrap=500)
    assert strong.informative
    assert strong.verdict == "informative"


def test_anti_predictive_verdict():
    y = np.array([1] * 40 + [0] * 40)
    values = np.concatenate([np.linspace(0, 1, 40), np.linspace(2, 3, 40)])
    a = audit_score(y, values, name="backwards", n_bootstrap=500)
    assert a.auc < 0.5
    assert "anti-predictive" in a.verdict
    assert not a.informative


def test_nan_rows_are_dropped_not_imputed():
    y = [1, 0, 1, 0]
    v = [1.0, 2.0, np.nan, 4.0]
    a = audit_score(y, v, name="s", n_bootstrap=50)
    assert a.n == 3
    assert a.n_positive == 1


def test_mismatched_shapes_raise():
    with pytest.raises(ValueError):
        audit_score([1, 0], [1.0, 2.0, 3.0])


def test_audit_frame_sorts_best_first():
    import pandas as pd
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 150)
    df = pd.DataFrame({
        "y": y,
        "good": np.where(y == 1, rng.normal(2, 1, 150), rng.normal(0, 1, 150)),
        "junk": rng.normal(size=150),
    })
    audits = audit_frame(df, ["good", "junk"], n_bootstrap=200)
    assert audits[0].name == "good"
    assert audits[0].auc > audits[1].auc


def test_topk_precision_and_lift():
    y = np.array([1] * 10 + [0] * 90)
    values = np.concatenate([np.linspace(10, 9, 10), np.linspace(1, 0, 90)])
    out = topk_precision(y, values, 10, name="s", n_bootstrap=200)
    assert out["precision"] == pytest.approx(1.0)
    assert out["base_rate"] == pytest.approx(0.1)
    assert out["lift"] == pytest.approx(10.0)
    assert out["expected_hits"] == pytest.approx(10.0)


def test_topk_clamps_k_to_dataset_size():
    out = topk_precision([1, 0, 1], [3.0, 2.0, 1.0], 50, n_bootstrap=0)
    assert out["k"] == 3


def test_topk_rejects_nonpositive_k():
    with pytest.raises(ValueError):
        topk_precision([1, 0], [1.0, 2.0], 0, n_bootstrap=0)


def test_sign_stability_detects_conflict():
    y = np.array([1] * 50 + [0] * 50)
    helpful = np.concatenate([np.linspace(2, 3, 50), np.linspace(0, 1, 50)])
    harmful = np.concatenate([np.linspace(0, 1, 50), np.linspace(2, 3, 50)])
    a = audit_score(y, helpful, name="s", n_bootstrap=400)
    b = audit_score(y, harmful, name="s", n_bootstrap=400)
    res = sign_stability({"camp_a": a, "camp_b": b})
    assert res["consistent"] is False
    assert "CONFLICT" in res["verdict"]
    assert res["point_estimate_sign_flip"] is True


def test_sign_stability_needs_two_datasets():
    a = audit_score([1, 0, 1, 0], [4.0, 1, 3, 2], n_bootstrap=50)
    res = sign_stability({"only": a})
    assert res["consistent"] is False
    assert "at least two" in res["verdict"]


def test_sign_stability_reports_undetermined_for_small_campaigns():
    rng = np.random.default_rng(11)
    y_small = np.array([1, 1] + [0] * 30)
    a = audit_score(y_small, rng.normal(size=32), name="s", n_bootstrap=300)
    b = audit_score(y_small, rng.normal(size=32), name="s", n_bootstrap=300)
    res = sign_stability({"a": a, "b": b})
    assert not res["consistent"]
    assert "undetermined" in res["verdict"]


def test_average_precision_is_invariant_to_row_order_under_ties():
    # ipTM and similar scores arrive rounded to 2 dp, so ties are common and
    # the metric must not depend on the order of rows in the input file.
    rng = np.random.default_rng(42)
    y = np.array([1, 0, 1, 0, 1, 0] * 12)
    v = np.round(rng.normal(size=y.size), 1)
    perm = rng.permutation(y.size)
    assert _average_precision(y, v) == pytest.approx(_average_precision(y[perm], v[perm]))
    assert _auc(y, v) == pytest.approx(_auc(y[perm], v[perm]))


def test_average_precision_ties_share_one_curve_point():
    # Two binders and two non-binders all on the same score: precision is the
    # base rate, not 1.0 from a lucky ordering.
    y = np.array([1, 1, 0, 0])
    assert _average_precision(y, np.ones(4)) == pytest.approx(0.5)


def test_metrics_agree_with_sklearn_when_it_is_installed():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(3)
    for _ in range(40):
        n = int(rng.integers(30, 150))
        y = rng.integers(0, 2, n)
        if y.sum() in (0, n):
            continue
        v = np.round(rng.normal(size=n), int(rng.integers(0, 3))).astype(float)
        assert _average_precision(y, v) == pytest.approx(sk.average_precision_score(y, v))
        assert _auc(y, v) == pytest.approx(sk.roc_auc_score(y, v))
