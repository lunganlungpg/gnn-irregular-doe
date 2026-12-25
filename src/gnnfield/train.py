"""Training by policy gradient (JAX). `python -m gnnfield.train --minutes 8`."""

from __future__ import annotations

import argparse
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .field import make_field, random_mask
from .policy import DYNAMIC, HIDDEN, WIDTH, embed, score, static_inputs

SHAPES = [(6, 5), (8, 4), (10, 4)]  # (treatments, replicates) seen in training


def init(seed: int) -> dict:
    g = np.random.default_rng(seed)

    def w(a, b, s=0.3):
        return g.normal(0, s / np.sqrt(a), (a, b))

    p = {"in_w": w(4, HIDDEN, 1), "in_b": np.zeros(HIDDEN)}
    for k in ("a", "b"):
        for part in ("self", "side", "corner", "region"):
            p[f"{k}_{part}"] = w(HIDDEN, HIDDEN)
        p[f"{k}_bias"] = np.zeros(HIDDEN)
    p |= {"s_w": w(2 * HIDDEN + DYNAMIC, WIDTH, 1), "s_b": np.zeros(WIDTH), "o_w": w(WIDTH, 1, 0.1)}
    return {k: jnp.asarray(x, jnp.float32) for k, x in p.items()}


def rollout(p, f, key, v, r):
    """Sample one layout; returns log-probability and log average pair variance."""
    M, side, corner, x, mean = f
    n = M.shape[0]
    h = embed(p, x, side, corner, mean, jnp)

    def step(state, inp):
        X, left = state
        i, key = inp
        near, touch = side[i] @ X, corner[i] @ X
        pull = -(M[i] @ X) / M[i, i]
        here = mean[i] @ X * v
        meet, meet_region = X.T @ side @ X, X.T @ mean @ X
        z = jnp.stack(
            [near, touch, pull, here, left / r, meet @ near / r, meet_region @ here / r], 1
        )
        s = jnp.where(left > 0, score(p, h[i], z, X.T @ h / r, jnp), -1e9)
        k = jax.random.categorical(key, s)
        X = X.at[i, k].set(1.0)
        return (X, left.at[k].add(-1.0)), jax.nn.log_softmax(s)[k]

    start = (jnp.zeros((n, v)), jnp.full(v, float(r)))
    (X, _), logp = jax.lax.scan(step, start, (jnp.arange(n), jax.random.split(key, n)))
    C = X.T @ M @ X
    value = jnp.trace(jnp.linalg.inv(C + 1 / v + 1e-3 * jnp.eye(v)))
    return logp.sum(), jnp.log(value)


@partial(jax.jit, static_argnames=("v", "r", "samples"))
def update(p, m, s, t, fields, key, lr, v, r, samples):
    batch = fields[0].shape[0]
    keys = jax.random.split(key, (batch, samples))

    def loss(p):
        one = jax.vmap(jax.vmap(rollout, (None, None, 0, None, None)), (None, 0, 0, None, None))
        logp, cost = one(p, fields, keys, v, r)
        a = cost - cost.mean(1, keepdims=True)
        a = a / (cost.std() + 1e-6)
        return jnp.mean(jax.lax.stop_gradient(a) * logp), cost.mean()

    (_, cost), g = jax.value_and_grad(loss, has_aux=True)(p)
    norm = jnp.sqrt(sum(jnp.sum(x**2) for x in jax.tree.leaves(g)))
    g = jax.tree.map(lambda x: x / jnp.maximum(1.0, norm), g)
    m = jax.tree.map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
    s = jax.tree.map(lambda a, b: 0.99 * a + 0.01 * b**2, s, g)
    p = jax.tree.map(
        lambda q, a, b: q - lr * (a / (1 - 0.9**t)) / (jnp.sqrt(b / (1 - 0.99**t)) + 1e-8), p, m, s
    )
    return p, m, s, cost


def pool(v, r, count, rng):
    """A stack of random fields as arrays."""
    out = []
    for _ in range(count):
        f = make_field(random_mask(v * r, rng), rng.uniform(0.3, 0.9), rng.uniform(0.05, 0.5))
        x, mean = static_inputs(f)
        out.append((f.M, f.side, f.corner, x, mean))
    return tuple(jnp.asarray(np.stack(a), jnp.float32) for a in zip(*out))


def train(minutes: float, seed: int = 0, batch: int = 32, samples: int = 16, lr: float = 3e-3):
    rng = np.random.default_rng(seed)
    pools = [pool(v, r, 1024, rng) for v, r in SHAPES]
    p = init(seed)
    m = s = jax.tree.map(jnp.zeros_like, p)
    key = jax.random.PRNGKey(seed)
    begin, t, history = time.time(), 0, []
    while time.time() - begin < 60 * minutes or t < 1:
        k = t % len(SHAPES)
        t += 1
        key, sub = jax.random.split(key)
        pick = rng.integers(0, 1024, batch)
        rate = lr * max(0.05, 1 - (time.time() - begin) / (60 * minutes))
        p, m, s, cost = update(
            p, m, s, t, tuple(a[pick] for a in pools[k]), sub, rate, *SHAPES[k], samples
        )
        history.append(float(cost))
        if t % 300 == 0:
            print(
                t, [round(float(np.mean(history[-90 + j :: 3])), 4) for j in range(3)], flush=True
            )
    return {k: np.asarray(x) for k, x in p.items()}, history


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--minutes", type=float, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("weights.npz"))
    a = ap.parse_args()
    weights, _ = train(a.minutes, a.seed)
    np.savez(a.out, **weights)
