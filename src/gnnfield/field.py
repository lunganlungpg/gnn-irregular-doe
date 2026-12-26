"""Irregular fields as graphs, and the information a layout gives on them."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Field:
    """Plots at grid positions `xy` (row, column) that belong to `region`.

    Plots of different regions are separated by a gap (channel, road). Every region gets
    its own fixed effect, because its level says nothing about the treatments.
    """

    xy: np.ndarray
    region: np.ndarray
    M: np.ndarray
    side: np.ndarray  # 1 for plots that share an edge
    corner: np.ndarray  # 1 for plots that touch at a corner

    @property
    def n(self) -> int:
        return len(self.xy)


def regions(mask: np.ndarray) -> np.ndarray:
    """Label the connected parts of a True/False map; -1 where there is no plot."""
    label = np.full(mask.shape, -1)
    current = 0
    for start in np.argwhere(mask):
        if label[tuple(start)] >= 0:
            continue
        stack = [tuple(start)]
        label[tuple(start)] = current
        while stack:
            r, c = stack.pop()
            for a, b in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if (
                    0 <= a < mask.shape[0]
                    and 0 <= b < mask.shape[1]
                    and mask[a, b]
                    and label[a, b] < 0
                ):
                    label[a, b] = current
                    stack.append((a, b))
        current += 1
    return label


def make_field(mask, rho: float = 0.6, nugget: float = 0.2) -> Field:
    """Field from a True/False map of usable grid cells.

    Errors have correlation (1 - nugget) rho^(row distance + column distance) within the
    field; region effects are fixed.
    """
    mask = np.asarray(mask, bool)
    label = regions(mask)
    xy = np.argwhere(mask)
    region = label[mask]
    dr = np.abs(np.subtract.outer(xy[:, 0], xy[:, 0]))
    dc = np.abs(np.subtract.outer(xy[:, 1], xy[:, 1]))
    V = (1 - nugget) * rho ** (dr + dc) + nugget * np.eye(len(xy))
    Vi = np.linalg.inv(V)
    W = (region[:, None] == np.arange(region.max() + 1)[None]).astype(float)
    M = Vi - Vi @ W @ np.linalg.solve(W.T @ Vi @ W, W.T @ Vi)
    side = ((dr + dc) == 1).astype(float)
    corner = ((dr == 1) & (dc == 1)).astype(float)
    return Field(xy, region, (M + M.T) / 2, side, corner)


def random_mask(n: int, rng: np.random.Generator, grid: int = 9, split: float = 0.4) -> np.ndarray:
    """Random irregular field with n plots, sometimes cut by a channel."""
    while True:
        free = np.ones((grid, grid), bool)
        if rng.random() < split:
            k = rng.integers(3, grid - 3)
            if rng.random() < 0.5:
                free[k] = False
            else:
                free[:, k] = False
        mask = np.zeros_like(free)
        r, c = rng.integers(2, grid - 2, 2)
        if not free[r, c]:
            continue
        mask[r, c] = True
        for _ in range(60 * n):
            if mask.sum() == n:
                break
            r, c = rng.integers(0, grid, 2)
            near = mask[max(0, r - 1) : r + 2, c].sum() + mask[r, max(0, c - 1) : c + 2].sum()
            across = mask[max(0, r - 2) : r + 3, max(0, c - 2) : c + 3].any()
            # grow next to existing plots; now and then jump over the channel
            if (
                free[r, c]
                and not mask[r, c]
                and (near >= rng.integers(1, 3) or (across and rng.random() < 0.03))
            ):
                mask[r, c] = True
        label = regions(mask)
        size = np.bincount(label[mask])
        if mask.sum() == n and size.min() >= 4:
            return mask


def replication(n: int, v: int, rng: np.random.Generator | None = None) -> np.ndarray:
    """Plots per treatment, as equal as possible: n = 38 plots and v = 8 give 5, 5, 5, 5, 5, 5, 4, 4.

    Which treatments get one plot more is random with rng, otherwise the first ones.
    """
    if not 2 <= v <= n:
        raise ValueError(f"{n} plots cannot hold {v} treatments")
    count = n // v + (np.arange(v) < n % v)
    return count if rng is None or n % v == 0 else rng.permutation(count)


def information(d: np.ndarray, M: np.ndarray, v: int) -> np.ndarray:
    X = np.eye(v)[d]
    return X.T @ M @ X


def connectivity(d: np.ndarray, field: Field, v: int) -> float:
    """Second smallest eigenvalue of C, relative to its average. 0 = disconnected.

    C is a weighted graph Laplacian on the treatments when its off-diagonal elements are
    not positive, and the value is then the algebraic connectivity (Fiedler value).
    """
    C = information(d, field.M, v)
    return float(np.linalg.eigvalsh(C)[1] / (np.trace(C) / (v - 1)))


def pair_variance(d: np.ndarray, field: Field, v: int) -> float:
    """Average variance of a treatment comparison; inf for disconnected layouts."""
    C = information(d, field.M, v)
    if np.linalg.eigvalsh(C)[1] < 1e-8:
        return float("inf")
    return float(2 * (np.trace(np.linalg.inv(C + 1 / v)) - 1) / (v - 1))
