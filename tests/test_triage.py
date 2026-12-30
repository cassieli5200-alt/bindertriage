import numpy as np
import pytest

from bindertriage.triage import _pava, fit_calibrator, rank_designs


def test_pava_is_monotone_and_preserves_mean():
    rng = np.random.default_rng(5)
    y = rng.normal(size=50)
    fitted = _pava(y, np.ones(50))
    assert np.all(np.diff(fitted) >= -1e-12)
    assert fitted.mean() == pytest.approx(y.mean())
    assert fitted.size == y.size


def test_pava_leaves_sorted_input_untouched():
    y = np.array([0.0, 1.0, 2.0, 3.0])
    assert _pava(y, np.ones(4)) == pytest.approx(y)


def test_pava_pools_a_single_violation():
    y = np.array([0.0, 1.0, 0.0, 1.0])
    out = _pava(y, np.ones(4))
    assert out == pytest.approx([0.0, 0.5, 0.5, 1.0])


def test_calibrator_is_monotone_in_the_score():
    y = np.array([0] * 50 + [1] * 50)
    values = np.linspace(0, 10, 100)
    cal = fit_calibrator(y, values, name="s")
    probs = cal.predict(np.linspace(0, 10, 25))
    assert np.all(np.diff(probs) >= -1e-12)
    assert probs.min() >= 0.0 and probs.max() <= 1.0


def test_calibrator_does_not_extrapolate_beyond_fitted_range():
    y = np.array([0] * 20 + [1] * 20)
    values = np.linspace(0, 1, 40)
    cal = fit_calibrator(y, values, name="s")
    assert cal.predict([500.0])[0] == pytest.approx(cal.predict([1.0])[0])
    assert cal.predict([-500.0])[0] == pytest.approx(cal.predict([0.0])[0])
    assert not cal.in_range([500.0])[0]
    assert cal.in_range([0.5])[0]


def test_calibrator_honours_lower_is_better():
    y = np.array([1] * 20 + [0] * 20)
    values = np.concatenate([np.linspace(0, 1, 20), np.linspace(5, 6, 20)])
    cal = fit_calibrator(y, values, name="pae_interaction")
    assert cal.predict([0.2])[0] > cal.predict([5.5])[0]


def test_calibrator_rejects_empty_input():
    with pytest.raises(ValueError):
        fit_calibrator([], [], name="s")


def _separable(n=160, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    v = np.where(y == 1, rng.normal(3, 1, n), rng.normal(0, 1, n))
    return y, v


def test_rank_refuses_an_uninformative_score():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 150)
    noise = rng.normal(size=150)
    res = rank_designs(rng.normal(size=40), budget=10,
                       reference_y=y, reference_values=noise,
                       name="noise", n_bootstrap=400)
    assert res.refused
    assert "no evidence" in res.reason
    assert res.ranking == []
    assert "REFUSED" in str(res)


def test_force_overrides_the_refusal():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 150)
    noise = rng.normal(size=150)
    res = rank_designs(rng.normal(size=40), budget=10,
                       reference_y=y, reference_values=noise, name="noise",
                       require_informative=False, n_bootstrap=400)
    assert not res.refused
    assert len(res.ranking) == 10


def test_rank_returns_budget_sized_shortlist_best_first():
    y, v = _separable()
    cand = np.linspace(-2, 6, 50)
    res = rank_designs(cand, budget=12, reference_y=y, reference_values=v,
                       name="s", n_bootstrap=400)
    assert not res.refused
    assert len(res.ranking) == 12
    probs = res.probabilities[res.ranking]
    assert np.all(np.diff(probs) <= 1e-12)
    assert res.expected_hits >= res.expected_hits_random


def test_rank_budget_larger_than_candidate_pool():
    y, v = _separable()
    res = rank_designs(np.linspace(0, 5, 7), budget=100,
                       reference_y=y, reference_values=v, name="s", n_bootstrap=300)
    assert len(res.ranking) == 7


def test_rank_skips_nan_candidates():
    y, v = _separable()
    cand = np.array([5.0, np.nan, 4.0, np.nan, 3.0])
    res = rank_designs(cand, budget=5, reference_y=y, reference_values=v,
                       name="s", n_bootstrap=300)
    assert len(res.ranking) == 3
    assert 1 not in res.ranking and 3 not in res.ranking


def test_rank_counts_out_of_range_candidates():
    y, v = _separable()
    res = rank_designs(np.array([1e6, 0.0, -1e6]), budget=3,
                       reference_y=y, reference_values=v, name="s", n_bootstrap=300)
    assert res.out_of_range == 2


def test_rank_requires_a_reference_or_calibrator():
    with pytest.raises(ValueError):
        rank_designs([1.0, 2.0], budget=1, name="s")


def test_rank_rejects_bad_budget():
    y, v = _separable()
    with pytest.raises(ValueError):
        rank_designs([1.0], budget=0, reference_y=y, reference_values=v)


def test_prefitted_calibrator_skips_the_audit():
    y, v = _separable()
    cal = fit_calibrator(y, v, name="s")
    res = rank_designs(np.linspace(0, 4, 10), budget=3, calibrator=cal, name="s")
    assert not res.refused
    assert res.audit is None
