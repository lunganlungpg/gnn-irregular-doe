import numpy as np
import pytest

jax = pytest.importorskip("jax")

import gnnfield as F  # noqa: E402
from gnnfield import train  # noqa: E402
from gnnfield.policy import static_inputs  # noqa: E402


def test_training_policy_and_numpy_policy_are_the_same():
    """The JAX rollout replayed in NumPy gives the same log-probability."""
    from gnnfield.policy import embed, features_for, score

    p = train.init(0)
    f = F.make_field(np.ones((4, 5), bool))
    v, r = 5, 4
    x, mean = static_inputs(f)
    arrays = tuple(jax.numpy.asarray(a, np.float32) for a in (f.M, f.side, f.corner, x, mean))
    key = jax.random.PRNGKey(3)
    logp, _ = train.rollout(p, arrays, key, v, r)
    q = {k: np.asarray(a, float) for k, a in p.items()}
    h = embed(q, x, f.side, f.corner, mean)
    X, left, total = np.zeros((20, v)), np.full(v, 4.0), 0.0
    for i, k in enumerate(jax.random.split(key, 20)):
        s = score(q, h[i], features_for(i, f, X, mean, left, r), X.T @ h / r)
        s = np.where(left > 0, s, -1e9)
        pick = int(jax.random.categorical(k, np.asarray(s, np.float32)))
        total += s[pick] - np.logaddexp.reduce(s)
        X[i, pick] = 1
        left[pick] -= 1
    assert float(logp) == pytest.approx(total, abs=1e-3)


def test_short_training_runs():
    weights, history = train.train(minutes=0.05, batch=4, samples=4)
    assert np.all([np.isfinite(a).all() for a in weights.values()])
    assert len(history) > 0
