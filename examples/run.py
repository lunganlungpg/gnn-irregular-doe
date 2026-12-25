"""Worked examples. `python examples/run.py` rewrites results/ and assets/.

--quick runs small versions and does not touch the stored files.
"""

import json
import sys
import time

import figstyle as fs
import numpy as np

import gnnfield as F

QUICK = "--quick" in sys.argv
if QUICK:
    fs.save = lambda fig, name: fs.plt.close(fig)
    fs.table = lambda name, rows, digits=5: print(name, rows[0])


def field(n, rng):
    grid = int(np.ceil(np.sqrt(n * 2.2)))
    return F.make_field(
        F.random_mask(n, rng, grid=max(9, grid)), rng.uniform(0.3, 0.9), rng.uniform(0.05, 0.5)
    )


def benchmark():
    """Network, swap descent and random layouts on new random fields."""
    rows = []
    sizes = [(6, 5), (10, 4)] if QUICK else [(6, 5), (10, 4), (12, 3), (20, 4), (40, 4), (80, 4)]
    for v, r in sizes:
        rng = np.random.default_rng([v, r])
        fields = 2 if QUICK else (50 if v <= 20 else 10)
        out, ms = [], np.zeros(3)
        for _ in range(fields):
            f = field(v * r, rng)
            random = [F.random_layout(f, v, rng) for _ in range(100)]
            values = np.array([F.pair_variance(d, f, v) for d in random])
            base = values[np.isfinite(values)].mean()
            t = [time.perf_counter()]
            net = F.fill(f, v)
            t.append(time.perf_counter())
            swap = F.improve(random[0], f, v)
            t.append(time.perf_counter())
            both = F.improve(net, f, v)
            t.append(time.perf_counter())
            ms += 1000 * np.diff(t) / fields
            out.append([values.min(), *(F.pair_variance(d, f, v) for d in (net, swap, both))])
            out[-1] = np.array(out[-1]) / base
        m = np.mean(out, 0)
        rows.append(
            dict(treatments=v, plots=v * r, seen_in_training="yes" if (v, r) in [(6, 5), (8, 4), (10, 4)] else "no",
                 best_of_100_random=float(m[0]), network=float(m[1]), swap_descent=float(m[2]),
                 network_then_swaps=float(m[3]), ms_network=float(ms[0]), ms_swap=float(ms[1]), ms_polish=float(ms[2]))
        )  # fmt: skip
    fs.table("benchmark", rows, 3)
    return rows


def channel():
    """A field cut by a channel: what happens to connectivity."""
    mask = np.ones((5, 9), bool)
    mask[:, 4] = False
    mask[0, 8] = mask[4, 8] = mask[4, 7] = mask[0, 5] = False
    f = F.make_field(mask, 0.7, 0.2)
    v = 9
    # the worst habit: one half of the treatments on each side as far as possible
    order = np.lexsort((np.arange(f.n), f.region))
    split = np.empty(f.n, int)
    split[order] = np.repeat(np.arange(v), f.n // v)
    net = F.fill(f, v)
    rows = []
    for name, d in (("separated", split), ("separated, repaired", F.repair(split, f, v)),
                    ("network", net), ("network, then swaps", F.improve(net, f, v))):  # fmt: skip
        rows.append(
            dict(
                layout=name,
                connectivity=F.connectivity(d, f, v),
                pair_variance=F.pair_variance(d, f, v),
            )
        )
    fs.table("channel", rows, 3)
    return f, split, net


def draw(ax, f, d, title):
    rows, cols = f.xy.max(0) + 1
    grid = [[None] * cols for _ in range(rows)]
    for (r, c), k in zip(f.xy, d):
        grid[r][c] = chr(65 + k)
    fs.layout(ax, grid, title)


if __name__ == "__main__":
    rows = benchmark()
    f, split, net = channel()
    fig, ax = fs.plt.subplots(1, 3, figsize=(11, 3.4), width_ratios=[1, 1, 1.25])
    draw(ax[0], f, split, "Disconnected: no treatment on both sides")
    draw(ax[1], f, net, "Filled by the network")
    x = np.arange(len(rows))
    for key, color, label, dx in (
        ("best_of_100_random", fs.GREY, "best of 100 random", -0.2),
        ("network", fs.BLUE, "network", 0),
        ("swap_descent", fs.ORANGE, "swap descent", 0.2),
    ):
        ax[2].plot(x + dx, [r[key] for r in rows], "o", color=color, label=label, ms=6)
    ax[2].set(xticks=x, xticklabels=[r["treatments"] for r in rows], xlabel="treatments",
              ylabel="variance, average random = 1")  # fmt: skip
    ax[2].legend(loc="lower right")
    fs.save(fig, "fields")
    if not QUICK:
        w = {k: np.round(a, 4).tolist() for k, a in F.trained_weights().items()}
        (fs.ROOT / "results" / "weights.json").write_text(
            json.dumps(w, separators=(",", ":")) + "\n"
        )
