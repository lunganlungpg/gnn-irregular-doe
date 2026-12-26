import numpy as np
import pytest

import gnnfield as F
from gnnfield.policy import embed, features_for, score, static_inputs


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def cut():
    mask = np.ones((4, 7), bool)
    mask[:, 3] = False
    return F.make_field(mask)


def test_regions_and_kernel(cut):
    assert set(cut.region) == {0, 1}
    W = np.eye(2)[cut.region]
    assert np.allclose(cut.M @ W, 0)
    assert np.linalg.eigvalsh(cut.M)[0] > -1e-10


def test_pair_variance_of_blocks():
    """Without correlation and with one region the variance is 2/r."""
    f = F.make_field(np.ones((3, 4), bool), rho=1e-12, nugget=1.0)
    assert F.pair_variance(np.tile(np.arange(4), 3), f, 4) == pytest.approx(2 / 3)


def test_disconnected_layout_is_detected_and_repaired(cut):
    d = np.where(cut.region == 0, 0, 3) + np.array([i % 3 for i in range(cut.n)])
    assert F.connectivity(d, cut, 6) == pytest.approx(0, abs=1e-9)
    assert F.pair_variance(d, cut, 6) == float("inf")
    e = F.repair(d, cut, 6)
    assert F.connectivity(e, cut, 6) > 1e-3
    assert np.array_equal(np.bincount(e), np.bincount(d))


def test_random_masks(rng):
    for _ in range(20):
        m = F.random_mask(30, rng)
        assert m.sum() == 30
        assert np.bincount(F.regions(m)[m]).min() >= 4


@pytest.mark.parametrize("v,r", [(6, 5), (12, 3), (20, 2)])
def test_network_keeps_replication_and_beats_chance(v, r, rng):
    f = F.make_field(F.random_mask(v * r, rng))
    d = F.fill(f, v)
    assert np.all(np.bincount(d, minlength=v) == r)
    values = [F.pair_variance(F.random_layout(f, v, rng), f, v) for _ in range(50)]
    assert F.pair_variance(d, f, v) < np.mean(values)


def test_equivariance_to_treatment_names(cut, rng):
    """Renaming the treatments on the field permutes the scores in the same way."""
    p = F.trained_weights()
    x, mean = static_inputs(cut)
    h = embed(p, x, cut.side, cut.corner, mean)
    X = np.zeros((cut.n, 6))
    X[np.arange(10), rng.integers(0, 6, 10)] = 1
    left = 4.0 - X.sum(0)

    def scores(X, left):
        return score(p, h[10], features_for(10, cut, X, mean, left, 4), X.T @ h / 4)

    s = rng.permutation(6)
    assert np.allclose(scores(X[:, s], left[s]), scores(X, left)[s])


def test_embedding_does_not_depend_on_plot_order(cut, rng):
    p = F.trained_weights()
    s = rng.permutation(cut.n)
    x, mean = static_inputs(cut)
    a = embed(p, x, cut.side, cut.corner, mean)
    b = embed(p, x[s], cut.side[np.ix_(s, s)], cut.corner[np.ix_(s, s)], mean[np.ix_(s, s)])
    assert np.allclose(a[s], b)


def test_swap_gains_and_descent(cut, rng):
    from gnnfield.search import swap_gains

    v = 6
    d = F.repair(F.random_layout(cut, v, rng), cut, v)
    g = swap_gains(d, cut, v)
    scale = 2 / (v - 1)
    for i, j in [(0, 5), (3, 20), (7, 15)]:
        if d[i] == d[j]:
            continue
        e = d.copy()
        e[i], e[j] = e[j], e[i]
        assert scale * g[i, j] == pytest.approx(
            F.pair_variance(d, cut, v) - F.pair_variance(e, cut, v)
        )
    best = F.improve(d, cut, v)
    assert swap_gains(best, cut, v).max() < 1e-9


@pytest.mark.parametrize("v", [5, 9, 13])
def test_any_number_of_plots(cut, rng, v):
    """28 plots: the treatments get as many plots as possible, and at most one more or less."""
    for d in (F.fill(cut, v), F.fill(cut, v, rng), F.random_layout(cut, v, rng)):
        r = np.bincount(d, minlength=v)
        assert len(d) == cut.n and r.max() - r.min() <= 1
    chance = [F.pair_variance(F.random_layout(cut, v, rng), cut, v) for _ in range(50)]
    best = F.improve(F.fill(cut, v), cut, v)
    assert np.array_equal(np.bincount(best), np.bincount(F.fill(cut, v)))
    assert F.pair_variance(best, cut, v) < np.quantile(chance, 0.1)


def test_more_treatments_than_plots(cut):
    with pytest.raises(ValueError, match="cannot hold"):
        F.fill(cut, 29)
