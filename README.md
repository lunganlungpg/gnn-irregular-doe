![gnn-irregular-doe](assets/banner.svg)

[![tests](https://github.com/lunganlungpg/gnn-irregular-doe/actions/workflows/tests.yml/badge.svg)](https://github.com/lunganlungpg/gnn-irregular-doe/actions/workflows/tests.yml)

Most design software expects a rectangle. Fields have ditches, trees and odd corners. Here a field is a graph of plots, and a small graph neural network (968 weights, trained by reinforcement learning) fills it with treatments in about a millisecond.

**[Draw your own field in the browser](https://lunganlungpg.github.io/gnn-irregular-doe/)** · [Maths](docs/methods.md)

## What came out

New random fields that were not used in training, about 40 % of them cut by a channel. Average variance of a treatment comparison, average random layout = 1:

| Treatments | Plots | Size seen in training | Best of 100 random | Network | Swap descent | Network, then swaps |
| ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| 6 | 30 | yes | 0.872 | 0.805 | 0.795 | **0.793** |
| 10 | 40 | yes | 0.916 | 0.859 | 0.846 | **0.845** |
| 12 | 36 | no | 0.924 | 0.886 | 0.869 | **0.868** |
| 20 | 80 | no | 0.957 | 0.921 | 0.902 | **0.901** |
| 40 | 160 | no | 0.980 | 0.990 | 0.943 | **0.942** |
| 80 | 320 | no | 0.990 | 1.010 | 0.961 | **0.960** |

- The network comes within 1 to 2 % of swap descent up to 20 treatments, also at sizes it never saw.
- **It does not extend to 40 or 80 treatments.** There it is no better than chance. Train it on such sizes, or use swaps.
- Swap descent with fast updates is just as quick (1 to 8 ms at these sizes). The best use of the network is as a starting point: swaps then need about half the time and end slightly better.

![A disconnected layout, the layout of the network, and the benchmark](assets/fields.svg)

## Quick start

```bash
git clone https://github.com/lunganlungpg/gnn-irregular-doe
cd gnn-irregular-doe
pip install -e ".[dev]"
pytest
python examples/run.py                     # rebuilds results/ and assets/
python -m gnnfield.train --minutes 9       # trains new weights on a CPU
```

```python
import numpy as np
import gnnfield as F

usable = np.ones((8, 10), bool)
usable[:, 4] = False                       # a ditch
field = F.make_field(usable, rho=0.7, nugget=0.2)

layout = F.fill(field, v=8)                # the network
layout = F.improve(layout, field, v=8)     # swap descent on top
print(F.pair_variance(layout, field, 8), F.connectivity(layout, field, 8))
```

Using the trained network needs NumPy only. JAX is needed for training (`pip install -e ".[train]"`).

## Why connection matters

Plots on the two sides of a ditch belong to different regions, and each region gets its own fixed effect. If no treatment grows on both sides, comparisons across the ditch are impossible, however many plots there are. The second smallest eigenvalue of the information matrix $C$ (the Fiedler value of the treatment graph) is then 0. `connectivity` reports it and `repair` fixes such a layout with as few swaps as it can. In the example, a separated layout goes from *not estimable* to a variance of 0.61 after repair, and the network reaches 0.20.

```mermaid
flowchart LR
  A[Map of usable cells] --> B[Plot graph and regions]
  B --> C[Two rounds of message passing]
  C --> D{Next plot}
  D -->|score every treatment| E[Choose, update counts]
  E --> D
  E --> F[Connected?]
  F -->|no| G[Repair]
  F -->|yes| H[Swap descent]
  G --> H
```

## Limits

- Equal replication only, and at least two copies of each treatment.
- One correlation for rows and columns, between 0.3 and 0.9 in training.
- The network fills plots in reading order. Turning the map can change the result a little.

## References

- Butler, D. G., Smith, A. B. and Cullis, B. R. (2014). On the design of field experiments with correlated treatment effects. *JABES* 19, 539–555.
- Gilmer, J. et al. (2017). Neural message passing for quantum chemistry. *ICML*.
- Kool, W., van Hoof, H. and Welling, M. (2019). Attention, learn to solve routing problems! *ICLR*.
- Koutra, V., Gilmour, S. G. and Parker, B. M. (2021). Optimal block designs for experiments on networks. *JRSS C* 70, 596–618. [arXiv:1902.01352](https://arxiv.org/abs/1902.01352)
- Koutra, V., Gilmour, S. G., Parker, B. M. and Mead, A. (2023). Design of agricultural field experiments accounting for both complex blocking structures and network effects. *JABES*. [arXiv:2012.13425](https://arxiv.org/abs/2012.13425)

MIT licence. To cite, see [CITATION.cff](CITATION.cff).
