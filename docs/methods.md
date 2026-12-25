# Methods

## Field and model

A map of usable cells gives $n$ plots. Plots that share an edge are connected, and the connected parts of the map are the regions $g = 1, \dots, G$. The model is

$$y = X\tau + W\beta + e, \qquad \operatorname{cov}(e_i, e_j) = (1-\eta)\thinspace \rho^{|r_i-r_j| + |c_i-c_j|} + \eta\thinspace [i=j],$$

with fixed region effects $\beta$ ($W$ is the indicator of regions), correlation $0<\rho<1$ and nugget $0 \le \eta < 1$. Variances are relative to the variance of one plot. The information matrix of the treatments is

$$C = X^\top M X, \qquad M = V^{-1} - V^{-1}W(W^\top V^{-1}W)^{-1}W^\top V^{-1}.$$

The criterion is the average variance of a pairwise difference, $\frac{2}{v-1}\operatorname{tr}(C^{+})$.

## Connectivity

$C\mathbf 1 = 0$ always. All treatment contrasts are estimable exactly when the second smallest eigenvalue $\lambda_2(C)$ is positive. For block designs $C$ is the Laplacian of the treatment concurrence graph and $\lambda_2$ is its algebraic connectivity. We report $\lambda_2(v-1)/\operatorname{tr}C$, which is 1 for perfectly balanced designs.

With one region and equal replication, $C$ has rank $v-1$ for any covariance. Disconnection comes from the regions.

`repair` looks for the swap between two regions that raises the rank of $C$, and among those the smallest positive eigenvalue, until the layout is connected.

## The network

**Plots.** Each plot starts with four numbers: edge neighbours / 4, corner neighbours / 4, size of its region / $n$, and $M_{ii}$ relative to the mean. Two rounds of message passing follow,

$$h_i \leftarrow \tanh\Big(h_i A + \sum_{j \sim i} h_j B + \sum_{j \times i} h_j D + \tfrac{1}{|g_i|}\sum_{j \in g_i} h_j E + b\Big),$$

over edge neighbours, corner neighbours and the region. The embedding has 8 numbers.

**Treatments.** Plots are filled in reading order. For plot $i$ and every treatment $k$ the inputs are:

| Input | Meaning |
| --- | --- |
| near, touch | copies of $k$ on edge and corner neighbours |
| pull | $-\sum_{j \in k} M_{ij}/M_{ii}$, the model's own measure of closeness |
| here | copies of $k$ in the region, relative to equal shares |
| left | copies of $k$ still to be placed, divided by $r$ |
| met | how often $k$ has already been a neighbour of the treatments around $i$ |
| met in region | the same with regions instead of neighbours |
| $\frac1r\sum_{j\in k} h_j$ | what kind of places $k$ already has |

One network with 16 hidden units turns $h_i$ and these numbers into a score. A softmax over the treatments that still have copies left gives the probabilities. Replication is therefore exact.

**Equivariance.** The same weights are used for every treatment and no input depends on a treatment's name. For a permutation $\pi$ of the names, the scores satisfy $s(\pi X) = \pi s(X)$. The plot embeddings are equivariant to the order of the plots. Both are tested.

**Size.** The network has 968 weights whatever the numbers of plots and treatments are.

## Training

For a field, 16 layouts $d_1, \dots, d_{16}$ are sampled. With cost $c = \log\operatorname{tr}(C + \tfrac1v J + 10^{-3}I)^{-1}$ the update follows

$$\frac{1}{16}\sum_s \frac{c(d_s) - \bar c}{\operatorname{sd}(c)}\thinspace \nabla \log p(d_s),$$

that is REINFORCE with the mean of the same field as baseline. Fields are random growths of 30, 32 or 40 plots, 40 % of the time with a one-cell channel, $\rho \in (0.3, 0.9)$ and $\eta \in (0.05, 0.5)$. The stored weights come from 9 minutes (about 6000 updates of 512 layouts) on two CPU cores with seed 0. Because training stops by the clock, a new run gives similar but not identical weights.

## Swap descent

All swaps are evaluated at once by the rank-two formula: for a swap of plots $i, j$ with treatments $a, b$ the matrix $C$ changes by $wu^\top + uw^\top + g\thinspace uu^\top$ with $u = e_b - e_a$, $w = X^\top M(e_i - e_j)$, $g = M_{ii} + M_{jj} - 2M_{ij}$.

## Benchmark

50 new fields per size (10 for 40 and 80 treatments). Every value is divided by the average of 100 random layouts on the same field. "Swap descent" starts from one random layout. Times are for one layout on one CPU core, without building the field.
