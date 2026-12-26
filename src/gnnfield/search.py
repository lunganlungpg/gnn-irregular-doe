"""Classical search on the same fields: random layouts, swap descent, repair."""

from __future__ import annotations

import numpy as np

from .field import Field, connectivity, pair_variance, replication


def random_layout(field: Field, v: int, rng: np.random.Generator) -> np.ndarray:
    """Replication as equal as possible, no other restriction."""
    return rng.permutation(np.repeat(np.arange(v), replication(field.n, v, rng)))


def swap_gains(d: np.ndarray, field: Field, v: int) -> np.ndarray:
    """Decrease of trace(C^+) for every swap of two plots (rank-two update formula)."""
    M = field.M
    X = np.eye(v)[d]
    B = X.T @ M
    G = np.linalg.inv(B @ X + 1 / v)

    def forms(S):
        SB = S @ B
        q = B.T @ SB
        dq, ds = np.diag(q), np.diag(S)[d]
        t = SB[d]
        own = np.diag(t)
        return (
            ds[:, None] + ds[None] - 2 * S[np.ix_(d, d)],
            t.T - own[None] - own[:, None] + t,
            dq[:, None] + dq[None] - 2 * q,
        )

    m = np.diag(M)
    uu, uw, ww = forms(G)
    b, c = 1 + uw, ww - (m[:, None] + m[None] - 2 * M)
    det = uu * c - b * b
    kuu, kuw, kww = forms(G @ G)
    with np.errstate(divide="ignore", invalid="ignore"):
        gain = (c * kuu - 2 * b * kuw + uu * kww) / det
    return np.where((d[:, None] != d[None]) & (np.abs(det) > 1e-10), gain, -np.inf)


def improve(d: np.ndarray, field: Field, v: int, max_swaps: int = 10_000) -> np.ndarray:
    """Make the best swap until none helps. Replication does not change."""
    d = repair(d, field, v)
    for _ in range(max_swaps):
        g = swap_gains(d, field, v)
        i, j = np.unravel_index(np.argmax(g), g.shape)
        if g[i, j] <= 1e-10:
            break
        d[i], d[j] = d[j], d[i]
    return d


def repair(d: np.ndarray, field: Field, v: int, floor: float = 1e-6) -> np.ndarray:
    """Reconnect a disconnected layout with swaps that raise the Fiedler value most."""
    d = d.copy()
    while connectivity(d, field, v) < floor:
        best, move = -1.0, None
        for i in range(field.n):
            for j in range(i + 1, field.n):
                if d[i] == d[j] or field.region[i] == field.region[j]:
                    continue
                d[i], d[j] = d[j], d[i]
                C = np.linalg.eigvalsh(np.eye(v)[d].T @ field.M @ np.eye(v)[d])
                rank, value = np.sum(C > 1e-8), C[C > 1e-8].min()
                d[i], d[j] = d[j], d[i]
                if rank + value / (1 + value) > best:
                    best, move = rank + value / (1 + value), (i, j)
        if move is None:
            raise ValueError("this field cannot be connected with these replications")
        i, j = move
        d[i], d[j] = d[j], d[i]
    return d


def best_of(layouts, field: Field, v: int) -> np.ndarray:
    """The layout with the smallest average pairwise variance."""
    return min(layouts, key=lambda d: pair_variance(d, field, v))
