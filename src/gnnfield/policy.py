"""The graph network that fills a field plot by plot (NumPy, no training code).

Two rounds of message passing over the plot graph give every plot an embedding. The
plots are then filled in turn. For the current plot, every treatment is scored by the
same small network from what is around the plot and from where the treatment already
stands. Sharing the network makes the policy equivariant: renaming the treatments
renames the layout and changes nothing else.
"""

from __future__ import annotations

from functools import lru_cache
from importlib.resources import files

import numpy as np

from .field import Field

HIDDEN = 8
WIDTH = 16
DYNAMIC = 7


def static_inputs(field: Field) -> tuple[np.ndarray, np.ndarray]:
    """Plot features and the averaging matrix over the plots of the same region."""
    same = (field.region[:, None] == field.region[None]).astype(float)
    size = same.sum(1)
    diag = np.diag(field.M)
    x = np.stack(
        [field.side.sum(1) / 4, field.corner.sum(1) / 4, size / field.n, diag / diag.mean()], 1
    )
    return x, same / size[:, None]


def embed(p: dict, x, side, corner, mean, xp=np):
    """Two rounds of message passing over edges, corners and the whole region."""
    h = xp.tanh(x @ p["in_w"] + p["in_b"])
    for k in ("a", "b"):
        h = xp.tanh(
            h @ p[k + "_self"]
            + side @ h @ p[k + "_side"]
            + corner @ h @ p[k + "_corner"]
            + mean @ h @ p[k + "_region"]
            + p[k + "_bias"]
        )
    return h


def score(p: dict, h_plot, features, h_treat, xp=np):
    """Score of each treatment for one plot: a two-layer network, shared by treatments."""
    v = features.shape[0]
    z = xp.concatenate([xp.broadcast_to(h_plot, (v, HIDDEN)), features, h_treat], 1)
    return (xp.tanh(z @ p["s_w"] + p["s_b"]) @ p["o_w"])[:, 0]


@lru_cache(maxsize=1)
def trained_weights() -> dict:
    with np.load(files("gnnfield") / "weights.npz") as f:
        return {k: f[k].astype(float) for k in f.files}


def features_for(i, field, X, region_mean, left, r):
    """What is known about each treatment when plot i is filled. X has rows of placed plots."""
    near = field.side[i] @ X  # copies among the edge neighbours
    touch = field.corner[i] @ X
    pull = -(field.M[i] @ X) / field.M[i, i]
    here = region_mean[i] @ X * X.shape[1]
    meet = X.T @ field.side @ X  # how often two treatments are already neighbours
    meet_region = X.T @ region_mean @ X
    return np.stack([near, touch, pull, here, left / r, meet @ near / r, meet_region @ here / r], 1)


def fill(
    field: Field,
    v: int,
    rng: np.random.Generator | None = None,
    weights: dict | None = None,
    temperature: float = 1.0,
) -> np.ndarray:
    """One layout with equal replication. Greedy without rng, random with rng."""
    if field.n % v:
        raise ValueError("the number of plots must be a multiple of v")
    p = trained_weights() if weights is None else weights
    r = field.n // v
    x, mean = static_inputs(field)
    h = embed(p, x, field.side, field.corner, mean)
    X = np.zeros((field.n, v))
    left = np.full(v, float(r))
    for i in range(field.n):
        s = score(p, h[i], features_for(i, field, X, mean, left, r), X.T @ h / r)
        s = np.where(left > 0, s, -np.inf)
        if rng is None:
            k = int(np.argmax(s))
        else:
            k = int(np.argmax(s / temperature + rng.gumbel(size=v)))
        X[i, k] = 1
        left[k] -= 1
    return X.argmax(1)
