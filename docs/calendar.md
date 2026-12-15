# Which requests should get the next batch?

When the supply of batches is fixed, serving the longest remaining ready chains first maximizes the number of requests served by every deadline under a common return order. The rule needs no forecast of future batch times or capacity. The result concerns completed requests. It says nothing about how quickly the first episode finishes, or about which jobs to admit into a simulator.

A system may spend seconds reloading an environment or waiting for a GPU. That motivates separating the supply of starts from the choice among eligible requests. [The finite single-server model](return_schedule.md) optimizes the timing of homogeneous calls. Here timing can vary arbitrarily, but we condition on it.

## Fixed supply theorem

There are finitely many episodes. Episode $i$ becomes eligible at time $a_i$ and requests $q_i$ actions or chunks in sequence. The first request of each episode is available from its release. Opportunity $j$ admits $b_j$ distinct eligible episodes at time $t_j$. Each selected episode with work left returns at $u_j>t_j$. Both $t_j$ and $u_j$ are nondecreasing in $j$. Durations, idle gaps, capacities and releases can all vary. Service opportunities, releases and return times are independent of the selected identity. At a tie in start time the order of opportunities is specified. Releasing at a start allows service at that start.

**For every prefix, the maximum number of requests served is achieved by always selecting up to $b_j$ ready episodes with the largest numbers of remaining requests.** Ties can be broken arbitrarily. In particular this schedule finishes all work at the earliest feasible opportunity. A batching system with a common delay after service and nondecreasing completion times satisfies the ordering condition even when its servers have different speeds. Supply that depends on batch composition falls outside the theorem.

### Proof

Expand a batch of width $b_j$ into consecutive positions, each with interval $[t_j,u_j)$. Intersecting intervals cannot belong to the same episode. Take any optimal assignment of a fixed prefix. Consider the first position where it disagrees with the rule. The two schedules have identical pasts.

If greedy is idle, no eligible work exists for either. If the optimum is idle, move the first later occurrence of greedy's choice to this position. Its earlier release after service keeps every later occurrence feasible. If none exists, inserting the choice would strictly improve the optimum.

Otherwise greedy chooses $i$ and the optimum chooses $k$. Both are eligible. Let $r_i\ge r_k$ denote the true remaining counts just before this position. Restrict the suffix of the optimal assignment to positions colored $i$ or $k$. Intersections are possible only between consecutive positions in this subsequence. Indeed, if the first and last of three intervals intersect, monotone endpoints imply all three pairwise intersect, impossible for two colors. Thus each connected component is an alternating path, possibly a singleton. Both colors are valid at every position considered with respect to preceding assignments and releases.

Exchange the colors of the first component, which starts with $k$. An even component preserves the totals. An odd component adds one use of $i$ and removes one of $k$. This is legal if fewer than $r_i$ uses of $i$ were scheduled. Otherwise the old suffix had at least as many uses of $i$ as of $k$, since $r_i\ge r_k$. Another component must have one excess use of $i$. Exchange its colors as well. These changes preserve prefix optimality and the corrected choice. Repetition proves the result. The same online choices work for every prefix because they do not use the prefix length.

The interval exchange has close antecedents in graph coloring. In the all-ready case with no unused positions, [Matherne, Morales and Selover, Section 4](https://jpmather.math.ncsu.edu/documents/nplpcsf.pdf) characterize coloring weights of indifference graphs using greedy coloring and dominance. Here positions may be unused, clients can arrive at different times, and we choose labels online in time order. We make no priority claim about the combinatorial argument. [Engels et al.](https://people.csail.mit.edu/ruhl/papers/2001-soda-1.html) instead consider scheduling with precedence and delays on parallel processors.

## Forecast and return errors

In deployment, set one integer prediction $\hat q_i\ge0$ at each first arrival. Rank by $\max(0,\hat q_i-n_i)$ after $n_i$ requests have actually been served. A zero rank remains eligible. Only the episode itself determines when to stop.

**With ordered common returns, the request shortfall at any prefix is at most $\sum_i |q_i-\hat q_i|$.** This is a deterministic bound for the realized predictions. It does not require independent errors or unbiased completion data. Predictions may use only history visible at the first arrival in an online application.

To prove it, keep a shadow demand equal to the unspent predictions of unfinished episodes. Compare with the maximum future service of these demands from the current state. Each positive-priority choice spends one unit of this potential by the fixed supply theorem. A zero-priority choice can only use an empty position in that shadow schedule. When an episode actually finishes early, discarding its remaining prediction decreases the potential by at most the overestimate. Initially, reducing each underestimated demand can cost at most its deficit, since deleting positions preserves feasibility. Combining the two charges proves the bound. Equivalently one can expose all predictions at time zero in the proof, since no greedy decision consults them before release.

**An additional, observable charge covers late returns and overtaking.** For the observed opportunities define $\ell_j=\min_{k\ge j}u_k$. These are nondecreasing and strictly greater than $t_j$. Suppose the actual reusable time after selecting $i$ at $j$ is $v_{ij}\ge\ell_j$. It may depend on the client and its history. Compare with an oracle using the same starts, releases and capacities, with all reusable times set to $\ell_j$. This oracle upper-bounds any alternative that also respects those lower limits.

Let $A_j(v)$ be the largest number of later positions that one episode can use starting in $[\ell_j,v)$ under the lower limits. It is counted by taking the earliest start, then the earliest start at or after its reuse time, and repeating. This is interval scheduling with ordered endpoints. When an episode continues, replace its nominal release by the actual one in the shadow schedule. Removing its intervening assignments restores feasibility. The potential drops by at most

$$
\min\!\left\{(\hat q_i-n_i)_+,\, A_j(v_{ij})\right\},
$$

where $n_i$ now includes the current service. Add these charges to the absolute error bound. The calculation can be loose. If a delay crosses no additional start its charge is zero. At a prefix the bound can always be capped by remaining true demand.

The unit coefficients are necessary. Two episodes require one and two requests. At starts 0, 1, 2 with width one and return delay two, selecting the short episode first loses one request. Predictions $(1,1)$ or $(2,2)$ with the same tie break have absolute error one. With perfect predictions but reusable times 4, 2, 3, choosing the longer episode first still loses one. The earlier opportunity has been overtaken and its charge is one. This also rules out unconditional optimality under arbitrary returns.

## Application and checks

[assign_calendar](../src/robosched/core/calendar.py) uses two heaps. For $n$ clients, $h$ opportunities and $Q$ assignments it takes $O(h+(n+Q)\log(n+1))$ time for nominal returns. Charging delayed returns adds at most $O((Q+P)\log(h+1))$ time for total charge $P$. The output itself takes $O(h+Q)$ space.

```python
from robosched.core.calendar import Opportunity, assign_calendar

slots = [Opportunity(t, 1, t+2) for t in range(3)]
assert assign_calendar([1, 2], slots).selected == ((1,), (0,), (1,))
run = assign_calendar([1, 2], slots, forecasts=[1, 1])
assert run.completed_requests == 2 and run.prefix_loss_bound == 1
```

In the LIBERO adapter, `--batch-order remaining` ranks every unreserved request and `--batch-order drain` starts ranking after the final episode makes its first request. The latter is a way to limit the influence of replacement jobs. It has no optimality guarantee for the preceding FIFO phase. Both use a frozen lower median of completed lengths within the same job, group and horizon. A new group uses its cap. This estimator can be biased toward short completions. [The service log](../src/robosched/serving/remaining.py) records arrivals, selection, and observed episode closure. The comparison tool reconstructs every prediction and choice. Input preparation may reserve a full batch early. A reservation is irrevocable.

Real LIBERO service opportunities and new episode release times respond to these choices. Action chunks, GPU contention and simulation times also vary. No wall-clock guarantee follows for the live policy. The [tests](../tests/test_calendar.py) use a separate optimizer with deliberate idling and underfilled calls. They test both the positive result and counterexamples.
