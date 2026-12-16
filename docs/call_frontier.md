# How much time does saving one batch cost?

**The minimum number of calls and the earliest final reply may be incompatible.** Suppose ten worlds each need two requests. A batch holds eight requests, each call takes one tick and each world returns one tick after its reply. Four calls at times 0, 1, 2 and 3 can finish in four ticks by serving the same eight worlds at 0 and 2 and the other two at 1 and 3. Three calls suffice in five ticks. Serve eight worlds at 0, the two new worlds and six earlier ones at 2, then the four remaining requests at 4. No three-call schedule finishes in four ticks. Two of its starts would be adjacent. Those two calls together serve at most ten requests, and the other call serves at most eight.

The [solver](../src/robosched/core/call_frontier.py) gives every undominated pair of total nonempty calls and completion time. Each comes with a schedule. A hard call budget, a penalty per invocation and the CPU work calculation below all use the same frontier. This targets finite jobs on one shared lane. The [return planner](return_schedule.md) is faster if only the earliest final reply is needed.

```python
from robosched.core.call_frontier import call_frontier, work_budget

plans = call_frontier([2] * 10, width=8, service=1, gap=1)
assert [(p.calls, p.ticks) for p in plans] == [(3, 5), (4, 4)]
timeline = list(plans[0].batches())
fit = work_budget(plans, cores=4, fixed_cpu=2, call_cpu=5)
assert (fit.plan.calls, fit.ticks) == (3, 5)
```

## Assumptions and relation to existing work

Each chain $i$ is initially ready and has a known positive integer demand $n_i$. There are $K$ chains and $Q$ requests in total. A nonempty batch of up to $B$ distinct chains lasts $S>0$. Consecutive starts of one chain are separated by at least $d=S+G$ for a common $G\ge 0$. Arbitrary idle time is allowed. These are assumptions about a simplified server. The code uses integer ticks and does not require $d/S$ to be an integer. If a fixed worker executes several episodes without migration, the chain may represent their combined requests under a homogeneous return time across resets.

[Active processor time](https://arxiv.org/abs/1208.0312) and [busy time](https://arxiv.org/abs/1610.08154) are established scheduling objectives. The active time of this lane equals its call count times $S$. [Parallel batching with precedence constraints](https://doi.org/10.1016/j.cor.2003.09.001) considers identical processing times with release dates. Our calculation uses the common delay measured from one world’s own reply to its next release and optimizes both objectives. We use a standard capacitated bipartite matching condition for rows. We make no priority claim.

## Reducing an arbitrary schedule to balanced rounds

**Any feasible schedule can be replaced by one with the same or fewer calls and no later finish in a restricted family.** Begin a round at the first unassigned start $t$ and include all starts in $[t,t+d)$. Its chains are distinct. A round contains at most $L=\min(\lceil d/S\rceil,\lceil K/B\rceil)$ calls after discarding unnecessary capacity. To see the second bound, a row has at most $K$ distinct chains and can fit in $\lceil K/B\rceil$ calls. We compress capacities in the counting argument and construct new start times only after assigning all rows. Immediate compaction in the original timeline could violate return delays.

Suppose $r$ nonterminal rounds use $c_1,\ldots,c_r$ calls and the last uses $s$. Elapsed time is at least

$$
sS + \sum_{j=1}^r \max(d,c_jS).
$$

A row with $c$ calls can serve at most $\min(k,cB)$ requests from any $k$ chains. For every $k$, the sum of the $k$ largest demands must therefore fit in the sum of these row capacities, including the terminal row. The condition suffices by the integral flow argument in [the finite planner](return_schedule.md). The function $\min(k,cB)$ is concave in $c$ and $\max(d,cS)$ is convex. Moving a call from a bigger nonterminal row to a smaller one when their counts differ by at least two weakly improves every capacity bound and weakly decreases time. At fixed $r,s$ and total nonterminal calls $A$, balanced rows suffice.

**All bounds used in this calculation have constructive witnesses.** In any chosen order of the rows, fill a row greedily with distinct chains in descending remaining demand, breaking ties by a fixed index. An unused slot can take a later occurrence. If a preferred missing chain has no smaller remaining demand than a selected one, some later row contains the preferred one without the selected one. Swap their occurrences. This preserves feasibility and proves the greedy step, including when the terminal row is considered first for counting.

For execution, restore chronological row order and apply the same greedy rule from scratch. Split each chosen row in priority order into contiguous batches of at most $B$. Separate round starts by $\max(d,c_j S)$. A chain chosen in consecutive rounds cannot move to an earlier position because every preceding chain was served too and remains ahead whenever that chain needs another request. Skipping a round leaves at least $d$ before the next use. Thus every chain separation is valid. Unused calls only reduce the charged time and count. Any strict improvement would dominate the proposed pair, so every returned frontier point attains both reported values.

## Counting the calls

For each $1\le s\le L$, decrease the largest $\min(K,sB)$ demands by one, sort again and write $P_k$ for the new prefix sums, $V=P_K$. If $V=0$, this terminal row suffices. Otherwise search integer $r$ from $\max(P_1,\lceil V/(LB)\rceil)$ to $\max(P_1,\lceil V/B\rceil)$. Fewer rounds violate chain or volume constraints. At the upper end we can assign one call to each round, which attains the minimum possible nonterminal call count.

For a fixed $r$, write $b=\lfloor V/(rB)\rfloor$. Let $A=br+a$ with $0\le a\le r$. There are $a$ rows of $b+1$ calls and $r-a$ of $b$ calls. No smaller base is needed since $A\ge\lceil V/B\rceil$, and $a=r$ always suffices when $b<L$. For $b=L$ all capacity is used. The first $bB$ prefix conditions hold by $P_1\le r$. At and beyond $(b+1)B$ only volume matters. The remaining ranks give the exact minimum

$$
a = \max\left\{\left\lceil\frac{V-rbB}{B}\right\rceil,
\max_{bB<k<(b+1)B,\ k\le K}
\left\lceil\frac{P_k-rbB}{k-bB}\right\rceil\right\}.
$$

Write $m=\lfloor d/S\rfloor$. The charged time at this minimum count is

$$
T=rd + \max(0,A-mr)\big((m+1)S-d\big) + sS.
$$

Increasing $A$ cannot improve time at a fixed $r$. Once $A$ hits its lower bound, increasing $r$ at fixed $A$ cannot help either. The two possible slopes in $r$ are $d$ and $(m+1)(d-mS)$, both nonnegative. Discard dominated pairs over all $r,s$. The search is pseudopolynomial. Sorting per terminal size costs $O(K\log K)$, each tested round count then needs at most $\min(K,B)$ prefix checks. A compressed plan stores two counts in addition to the shared input and timing values. Streaming a schedule takes $O(K)$ auxiliary space.

## Interpreting CPU work and overlapped preparation

Suppose $C$ CPU cores are available. Hold fixed $F$ core-ticks of other work, $U$ core-ticks per call and $D$ elapsed ticks outside the lane. Any execution satisfying those costs needs at least

$$
\min_{(N,T)} \max\big(D+T,\lceil (F+UN)/C\rceil\big)
$$

ticks, where the minimization uses the frontier. This relaxation assumes CPU work can be placed anywhere in the time budget. It ignores instantaneous contention and dependencies. It does not prove a corresponding CPU schedule exists. With a dedicated preparation stage and an execution stage, [the two-stage reduction](population.md) gives $S=\max(P,E)$, $d=P+E+G$ and $D$ includes the one-time fill and drain of $P+E-S$. The start of a batch refers to its longest stage. The actual pipeline has a bounded input buffer.

A median measured from a single run is a scenario input. It is not a certified minimum. The same applies to CPU estimates. Changes to batch composition, CPU sharing, cache misses and episode resets can move the costs. Use [paired trajectory checks](libero_evaluation.md) and independent timings for deployment decisions. The [independent tests](../tests/test_call_frontier.py) enumerate subsets and voluntary waits without the balanced-round restriction.
