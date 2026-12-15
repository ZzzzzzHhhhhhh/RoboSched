# How many simulators does a finite sweep need?

A full queue can still run out of work near the end of a sweep. Consider six episodes of three requests each, nine batch starts spaced one tick apart, two seats per batch and a two-tick delay between starts of the same simulator. Four simulators suffice to fill the service indefinitely. For these six finite jobs, even five simulators cannot fill nine calls. At least one simulator would have to make six requests and has time for only five. Six simulators suffice.

The calculation below turns this packing effect into a test for any fixed service calendar. The result for equal jobs also gives a queue rule that can account for work after the current episode finishes. It only changes the order of ready requests.

## Model and relation to prior results

Each of $K$ simulation slots starts available and runs at most one episode at a time. Each episode needs a positive integral number of sequential requests and stays on its assigned slot until completion. A service opportunity $j$ has start $t_j$, capacity $b_j$ and earliest return $u_j>t_j$. Starts and returns are both nondecreasing. Each chosen slot contributes one request and becomes available again at $u_j$, even at an episode boundary. Unstarted episodes are always available. There is no additional cost for a reset or a layout change. These assumptions apply to the theorem throughout. The objective is completed requests by a deadline in the supplied calendar.

The interval coloring argument has a close precedent in [Matherne, Morales and Selover, Section 4](https://jpmather.math.ncsu.edu/documents/nplpcsf.pdf). They characterize the possible color weights of an indifference graph using dominance and greedy coloring. [Gardi](https://doi.org/10.1016/j.dam.2008.04.016) considers mutual exclusion scheduling with bounds on color class size. We derive the partial-coverage calculation explicitly, then apply it to indivisible episodes, finite simulator counts and service across resets. The placement heuristic is the classical [longest processing time rule](https://doi.org/10.1137/0117039).

## A cut for every number of busy slots

Concatenate each slot's assigned episodes into a chain. Write their total demands in decreasing order $x_1\ge\dots\ge x_K$. Append zeros for empty slots. Define $P_k(x)=\sum_{i\le k}x_i$. Let $R_k$ be the most requests that $k$ unrestricted chains can get from the calendar, with $R_0=0$.

**The exact number of unserved requests is**

$$
D(x)=\max_{0\le k\le K} \{P_k(x)-R_k\}.
$$

This is a count over the given prefix. Apply the same formula to any other prefix. [Longest remaining chain first](calendar.md) realizes all the prefix optima for fixed totals. A finite set of whole episodes can be ordered arbitrarily inside each chain when transitions have the common return time.

**Compute all the ranks at once.** Give each service seat, in chronological order, to the smallest numbered free slot up to $K$. The first $k$ labels see exactly the same placements as when only those $k$ labels exist. Each restriction is optimal for unrestricted chains. To see this, assign artificial demands decreasing by more than the total number of seats, all exceeding that total. The algorithm is then longest remaining first, so the fixed calendar theorem applies. Hence $R_i-R_{i-1}$ counts uses of label $i$. These counts are nonincreasing, since swapping a later, larger count with an earlier one would beat some $R_i$.

**Prove the cut.** The heaviest $k$ slots can receive at most $R_k$ requests. To see sufficiency, set $V=\sum_i x_i-D(x)$ and retain the first $V$ seats in order of label in the preceding coloring. These are positions at their original times, with label counts $c$ satisfying $P_k(c)=\min(V,R_k)$. A target count vector $y$ of total $V$ can be made by filling the slots as evenly as possible, capped at $x$. More precisely, raise all unsaturated counts together, assigning an incomplete integer level to the earliest eligible indices.

Then $P_k(y)\le P_k(c)$ for every $k$. If $V=\sum_i x_i$ this follows immediately from the cuts. Otherwise let $h$ be the number of caps strictly above the last completely filled level. The suffix after $h$ is filled to its caps. For $k\ge h$ we have $P_k(y)=V-\sum_{i>k}x_i\le R_k$. For $k<h$, the first $h$ entries of $y$ differ by at most one. This is the smallest possible set of leading partial sums among decreasing integer vectors with their total. The first $h$ counts of $c$ have at least that total.

To turn $c$ into $y$, take the first surplus index and the next deficit. A unit transfer preserves dominance, since each affected prefix has at least one unit of surplus. Before transfer the donor has at least two more seats than the receiver. Among these two labels the intersection graph of $[t_j,u_j)$ is a union of alternating paths, as shown in [the exchange proof](calendar.md). One component has an extra donor. Swapping its colors realizes the transfer. Re-sort labels and repeat. The sum of squares decreases at each transfer and labels are interchangeable at time zero. This gives a legal coloring of $V$ seats under caps $x$.

## Equal episodes and the last wave

Given $N$ whole jobs of $p$ requests, write $N=mK+r$ with $0\le r<K$. Every feasible placement majorizes the one with $r$ slots of $(m+1)p$ requests and $K-r$ of $mp$. Therefore this balanced placement is optimal simultaneously for all prefixes. The cut expression is convex on the two linear pieces of its cumulative demand curve, because the ranks are concave. It suffices to test $0,r,K$.

$$
\text{maximum served}=\min\{Np,\ R_K,\ R_r+(K-r)mp\}.
$$

The last term accounts for the final extra job on $r$ slots. A service can have enough total positions and still fail that test. Binary search gives the smallest feasible worker count, since extra workers may stay idle. With $h$ opportunities, [slot_ranks](../src/robosched/core/slot_work.py) takes $O(h+K+R_K\log(K+1))$ time. The validated rank vector costs $O(K)$ to check once. Each population test then reads two entries.

```python
from robosched.core.calendar import Opportunity
from robosched.core.slot_work import least_workers, slot_ranks, uniform_capacity

r = slot_ranks([Opportunity(i, 2, i+2) for i in range(9)], workers=6)
assert r == (0, 5, 10, 14, 18, 18, 18)
assert uniform_capacity(6, 3, r[:5]).requests == 16
assert least_workers(6, 3, r) == 6
```

## Unequal jobs

Optimizing arbitrary assignments already contains identical-machine makespan scheduling. Give each unit-time start $K$ seats and return at the next tick. Finishing in $T$ ticks then amounts to placing all jobs into $K$ bins of size $T$. This also explains why a simple greedy placement cannot always achieve the best timing. For job sizes 3, 3, 2, 2, 2 on two slots, longest processing time first gives loads 7 and 5, while 6 and 6 fit six starts of width two.

A computable certificate still applies to any assignment. Let $F_k$ lower-bound the sum of the largest $k$ loads for every placement. A placement $x$ can miss at most $\max_k(P_k(x)-F_k)$ more requests than the best placement on **any** prefix. For a specific prefix a sharper bound is $D(x)-\max_k(F_k-R_k)$. Both follow by subtracting the cuts. These are upper bounds on the loss in requests. Neither bounds the cost of opening additional environments.

[pack_slots](../src/robosched/core/slot_work.py) places jobs longest first and uses the larger of two floors at each $k$.

1. Divide job sizes by their greatest common divisor. The largest $i$ jobs reside on at most $i$ slots, so their total lower-bounds $P_i$. Keep peeling off a largest size if it exceeds the floor of the remaining average. Divide the remaining total as evenly as possible in integer units. Restore the original units. This produces a lower bound for every prefix. For the peeled part, use the largest-jobs constraint. For the rest, if the peeled slots actually hold more, the smallest $K-k$ remaining loads can only sum to less than or equal to their balanced sum.
2. Some $k$ slots contain at least $km+\min(k,r)$ jobs by balancing the job counts. Even the shortest such subset must fit in the heaviest $k$ loads.

For fixed assignments and predicted chain totals the [forecast loss bound](calendar.md) applies to **sums within slots**. Errors of opposite sign on one slot can cancel. This observation requires an unchanged assignment and fixed opportunities. It does not justify treating the live, changing assignments as fixed.

## Live requests

`--batch-order caps` ranks by remaining calls to the episode limit. `--batch-order slots` also counts unstarted successors. Start with $K$ balanced counts of whole episodes. Each new episode takes the largest free count. A completion returns its count minus one. If a new arrival has no free credit, move one unstarted successor from the largest live count, with ties by first arrival. Under a common known size $p$, rank a waiting request by its count times $p$ minus the number served in its current episode. Count changes never block a request or mark an episode complete.

In the ideal equal-job model, initialize every nonempty slot at time zero. Process each end and its immediate refill together at the nominal return time, before serving requests at that time. Up to a transfer the rule is longest remaining first on concatenated chains. At a transfer, the freed slot is eligible now. Move the donor's final episode there. Every previously feasible future continuation remains feasible by moving any of those last $p$ positions to the freed slot at exactly the same starts. This preserves the attainable optimum after every choice. No assignment can beat the balanced cut. This proves prefix optimality under immediate refill, including when a spare slot takes over an unstarted job.

The [running server](../src/robosched/serving/remaining.py) sees the first request after setup and the measured completion after actions. Activation is asynchronous, success can shorten an episode, the successor may have a different cap and the batch calendar itself depends on the queue. Credits are hints. Priority uses the current episode's cap as a proxy for each successor and admits early arrivals. A separate event replay recomputes every transfer, score and decision. The CPU worker and original simulator retain control of termination. [Allocation tests](../tests/test_slot_work.py) and [queue tests](../tests/test_slot_queue.py) include both the ideal calculation and behavior outside its assumptions.

## Inspect an actual assignment

[slot_report.py](../examples/libero_sipb/slot_report.py) estimates the number of simulators needed for a finite target. It reads the episode sizes and the allocation of episodes to workers from a verified single-replica run. The default scenario uses the median service and within-episode return times in microseconds. Override either time for a sensitivity check.

```bash
PYTHONPATH=src python3 examples/libero_sipb/slot_report.py /path/to/one/job
```

Let $Q$ be the request count, $B$ the width, $S$ the common service time and $G$ the return delay. The volume target is $T=\lceil Q/B\rceil$ calls in $TS$ time. Attainment requires uninterrupted calls starting at time zero. On this grid a slot needs $d=\lceil(S+G)/S\rceil$ starts between uses. Write $T=hd+a$ with $0\le a<d$. In any complete group of $d$ starts a slot can be used at most once. Assigning the first $k$ slot IDs repeatedly in each group attains all the bounds

$$R_k=h\min(k,dB)+\min(k,aB).$$

If even one slot per episode misses the target, the report marks the target unattainable. Otherwise it bounds the minimum simulator count from below by the first count passing the load-floor tests, and from above by the first explicit feasible assignment. The endpoints coincide for equal jobs. The output also includes the optimal times for unrestricted episodes, the recorded allocation and the longest-first allocation under the [continuous return model](return_schedule.md). These can differ from the grid test because they allow idle time. All deficits count requests. Real elapsed seconds include work outside both models.
