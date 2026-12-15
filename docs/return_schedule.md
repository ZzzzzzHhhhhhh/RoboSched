# When should the service wait for another world?

A deliberately short pause can finish a finite evaluation sooner. Suppose eight slots cost 10 ms, a simulator returns its next input 2 ms after a reply, and twelve worlds are circulating. Always issuing partial batches to serve all twelve in two calls gives 12 requests in 20 ms. Issuing eight requests every 12 ms gives a higher rate. Rotate the twelve world IDs through those slots. With fourteen circulating worlds the comparison reverses. No change to image sampling, policy calls per episode or model precision is involved.

## Scope

Consider one synchronous batch server of capacity $B$. Any nonempty batch costs exactly $S>0$ regardless of occupancy. A single world can use at most one position per call. Its next start must be at least $d=S+G$ after its previous start, where $G\geq 0$ is the common time from reply to next eligible request. Worlds have independent chains, all initially ready. Time is continuous. Waiting is allowed. The finite objective is the time of the last reply, assuming known chain lengths. Simulator preparation, interference, resets, and final action execution are outside this model.

The scalar case $B=1$ has prior polynomial algorithms for identical processing times and constant delays in [Munier and Sourd (2003)](https://doi.org/10.1007/s001860200242). [Brucker, Knust and Oğuz (2006)](https://ideas.repec.org/a/spr/mathme/v63y2006i1p63-75.html) study a completion-sum objective. [Scheduling chains with delays](https://arxiv.org/abs/2007.09023) also considers cases with different delays and deadlines. We give a constructive calculation for synchronized batches. The [integer-slot expression](closed_loop.md) is recovered when $d/S$ is integral. We make no priority claim.

## Two possible periods

Let $m=\lfloor d/S\rfloor,\ h=mB,\ H=(m+1)B$. For a fixed population of $K>0$ indefinitely repeating worlds, the maximum sustained request rate is

$$
R^* = \max\left\{\frac{\min(K,h)}{d},
                  \frac{\min(K,H)}{(m+1)S}\right\}.
$$

**Upper bound.** Start a round at the first unassigned batch start $t$. Group together the starts in $[t,t+d)$. All their world IDs are distinct. There are at most $m+1$ starts. If there are at most $m$, the round serves at most $\min(K,h)$ requests and the next round begins at least $d$ later. If there are $m+1$, the last service finishes at least $(m+1)S$ after $t$ and the round serves at most $\min(K,H)$. Every completed round therefore respects the maximum of the two rates. The last unfinished round adds at most $H$ requests to any finite prefix.

**Attainment.** In the first pattern consume $\min(K,h)$ entries of a circular list of world IDs every $d$, in groups of up to $B$ consecutive IDs. If $K<h$, the same positions repeat exactly. Otherwise successive starts of the same ID span at least $m$ batch intervals, taking at least $d$. In the second pattern consume $\min(K,H)$ every $(m+1)S$. All positions repeat when $K\le H$. A larger population rotates with at least $m+1$ intervals between uses of one ID. Both constructions serve every world. A rate tie permits either pattern.

This separates three questions. A saturated service needs $B\lceil d/S\rceil$ worlds in this ideal model. Launching every available partial batch need not achieve the best rate below saturation. The best number of workers in a real system also depends on how $S$ and $G$ change with contention.

## Exact finite horizon

Let $n_i$ be positive integer query counts sorted in decreasing order. Write $Q=\sum_i n_i$, $M=n_1$ and $a=\#\{i:n_i=M\}$. For nonempty demand the following minimization gives the optimal completion time, including any deliberate idle time. Empty demand has time zero.

1. Enumerate $q=0,\dots,\max(M,\lceil Q/H\rceil)$. This counts long rounds with $m+1$ calls available in each.
2. Compute $V(q)=\max(Q-qH,\sum_{i\le H}(n_i-q)_+)$, taking only existing entries of the sequence.
3. Set $p=\max(0,M-q-1,\lceil V(q)/h\rceil-1)$, the number of complete short rounds. Set $b=\max(0,V(q)-ph,a\,\mathbf{1}_{M=q+p+1})$.
4. Minimize $q(m+1)S+pd+\lceil b/B\rceil S$.

The [implementation](../src/robosched/core/return_schedule.py) sorts once and maintains the positive residual sum while increasing $q$. For $K$ chains the value calculation costs $O(K\log K+M+\lceil Q/H\rceil)$ time and $O(K)$ space in the unit-cost arithmetic model. The bound depends on the number of requests. A witness can be streamed separately.

### Why the minimization is exact

**A necessary capacity condition follows by grouping any feasible schedule.** Use the same half-open rounds as in the rate bound. Charge each nonterminal short round $d$, each long round $(m+1)S$, and any final short round of $s\le m$ calls just $sS$. Allow $s=0$ after a long round. These durations lower-bound elapsed time. A round can serve each chain at most once. For every $k$, its first $k$ chains require

$$
P_k = \sum_{i\le k} n_i \le q\min(k,H)+p\min(k,h)+\min(k,sB). \tag{1}
$$

**These constraints suffice.** Allocate one unit per requested chain occurrence to distinct rounds with capacities $H,h,sB$. In a flow network, give the source-to-chain edges capacities $n_i$, every chain-to-round edge capacity one and each round-to-sink edge its round capacity. A cut retaining $k$ chains has its tightest constraint on the largest $k$ demands. Each round contributes the smaller of $k$ and its capacity. Thus (1) ensures an integral flow of size $Q$.

Process the long rounds first, then the short ones, then the terminal one. At each round take as many distinct unfinished chains as fit, longest remaining first with a fixed tie break. This preserves feasibility. Unused capacity can take a later occurrence of a missing chain. If a preferred chain is missing while a lower-ranked one is assigned, the preferred one has at least as many remaining occurrences and appears in some later round that omits the lower-ranked chain. Swap these occurrences. Repeat until the greedy row is obtained.

Within each round, schedule the chosen chains in priority order, $B$ per batch. A chain selected in consecutive rounds never moves to an earlier position. Every chain ahead of it remains positive and ahead if that chain needs another request. The next start of the same chain is therefore separated by at least the round duration, at least $d$. A skipped full round supplies the required gap by itself. This constructs a schedule of at most the charged length.

**Only one short-round count is needed per $q$.** For $k\le h$, (1) requires $M\le q+p+1$. If equality holds the terminal capacity must accommodate the chains of maximum length up to $h$. For $k>h$, (1) reduces to $P_k-q\min(k,H)\le ph+sB$. The maximum left side over all prefixes including the empty one is $V(q)$. For $k\le h$, the latter inequality already follows from (1). If $M=q+p+1$ and more than $h$ chains tie, (1) fails at $k=h+1$. Thus replacing the tied count by its full value is valid.

The smallest feasible $p$ satisfies $q+p+1\ge M$ and $(p+1)h\ge V(q)$, giving step 3. For this $p$, $s=\lceil b/B\rceil\le m$ satisfies all inequalities. Raising $p$ by one costs $d$ and can save at most $mS\le d$ on the final round. The largest enumerated $q$ suffices by itself, so any larger count is unnecessary. For $d=mS$ the half-open construction never needs a long round. If $K\le h$, the terminal requests of the $a$ longest chains give a tight lower bound $(M-1)d+\lceil a/B\rceil S$.

## Checks and use

```python
from robosched.core.return_schedule import fastest_period, plan_returns

# One tick is a millisecond here.
print(fastest_period(clients=12, width=8, service=10, gap=2))
plan = plan_returns([4, 4, 3, 2, 2], width=3, service=10, gap=2)
print(plan.ticks, list(plan.batches()))
```

[Independent tests](../tests/test_return_schedule.py) try every nonempty subset of ready clients up to capacity, and separately allow idling until the next release. For a fixed batch order every start can move left until a prerequisite binds. The integer-tick search thus suffices for integer inputs. The tests cover 26,040 small cases with up to six worlds, four requests per world, four service slots per batch, and reduced ratios with service up to five ticks and gap between zero and three service times. They also check the constructed schedules, the integral special case and the periodic rotation.

Real workloads have varying service times, asynchronous initial releases, unknown chain lengths and contention. Plugging in measured medians produces a forecast. A lower bound for a real trace would require certified minima on service and gaps under the relevant conditions. The [call-count lower bound](closed_loop.md) with unit spacing remains available when such constants are unknown. The planner never truncates an episode.

