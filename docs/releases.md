# When does opening another simulator still help?

A worker may need to load a scene before its first action. It then has to wait for the preceding action to execute before it can ask again. Under regular service, the set of possible first-action times gives a sharp test for whether a proposed split can finish by a target time. A cold start can miss this target even when the total number of calls fits and each simulator could finish alone.

[Hu](https://peterhuistyping.github.io/CPU_Scheduling_Review/Sched/SMP-1961-USA_Hu-ParallelSequencingAssembly.pdf) gives classic precedence scheduling results. [Engels et al.](https://people.csail.mit.edu/ruhl/papers/2001-soda-1.html) consider precedence and communication delays on parallel processors. [Bodlaender and van der Wegen](https://arxiv.org/abs/2007.09023) consider chains with individual release times, deadlines and variable or exact delays. We specialize to a common minimum spacing and one common deadline. We make no claim of priority for longest-chain ordering. Our aim here is a computable setup threshold for a closed-loop worker.

## A tight relaxation at every deadline

A server has $B$ seats per tick. A chain $i$ has $q_i$ unit requests, the first ready at integer tick $r_i\ge0$. Consecutive requests in one chain must start at least $d$ ticks apart, $d\ge1$. Selecting an eligible chain means serving one request. A deadline $T$ allows ticks $0,\dots,T-1$. Supply is fixed, even when a batch is partly empty.

**Pretend each chain runs alone.** Let $V$ be the multiset of the resulting dates $r_i+jd$ for $0\le j<q_i$. Write $N(t)$ for the number of dates at or after $t$. Every individual date lower-bounds the corresponding real service tick. Ignoring dependence, the server needs at least $N(t)$ seats from $t$ onward. These simple bounds are jointly attainable. In particular

$$
\begin{aligned}
\text{fewest requests missed by }T &=\max_{0\le t\le T}\{N(t)-B(T-t)\},\\
\text{earliest completion} &=\max_{t\in V}\{t+\lceil N(t)/B\rceil\}.
\end{aligned}
$$

An empty workload finishes at zero. The second formula follows from the first since $N(t)$ is a staircase and the strongest cut between successive dates is at the later date. These are values of the relaxed problem. A schedule that serves its individual dates in arbitrary order can violate the real minimum spacing.

**Proof.** The result for a deadline also allows capacities $b_s\ge0$ that satisfy $b_{s+d}\le b_s$, with the suffix capacity $\sum_{s=t}^{T-1} b_s$ replacing $B(T-t)$. Let $\delta$ be the maximum initial shortfall over these cuts. At tick $s$, serve up to $b_s$ ready chains with the most requests left. Compute the remaining solo dates from each chain's current earliest start. For each served chain simply remove its current date. For a ready but unserved chain shift all its dates one tick later. No other dates change.

For each future cut the shortfall stays at most $\delta$. Only cuts at $t=s+1+jd$ can gain dates from a shift. If no shifted date crosses the cut, the claim follows from the old cut at $t$. Otherwise an unserved chain had at least $j+1$ requests. Thus all $b_s$ chosen chains had at least that many. Each had a date at $t-1$ which does not contribute to the new count at $t$. This includes $j=0$, when the date was consumed. The new count is at most the old count at $t-1$ minus $b_s$. The available suffix lost only $b_{t-1}\le b_s$ positions. The claim follows by induction. At $T$ every remaining request appears in $N(T)$, proving optimality. The decisions work for all deadlines at once.

The capacity assumption matters. At two ticks with widths one and three, two ready chains of length two with $d=1$ fit all the relaxed cuts, but the later batch cannot serve three requests. For varying supplies with ordered return times, the [fixed calendar proof](calendar.md) still establishes the greedy assignment, even when the solo-date bound is loose.

## The latest useful opening

Hold other chains fixed. Put $s(t)=B(T-t)-N(t)$ and allow a total of $\delta$ unfinished requests. If any $s(t)+\delta<0$, the existing clients already fail the target. For an extra chain of $z>\delta$ requests, the latest feasible first tick is

$$
r^*=\min_{0\le t\le T:\ s(t)+\delta<z}
  \{t-1-(z-1-s(t)-\delta)d\}.
$$

A negative value means an immediate opening fails. The proof is to require at least $z-s(t)-\delta$ of its solo dates to be strictly before each binding cut. The release can include loading, resetting, settling and preparing the first input. For a split, **remove the transferred work from its old owner first**. To test a strict improvement set $T$ to the old optimum minus one.

[ReleaseGrid](../src/robosched/core/releases.py) skips empty ranges and repeated rounds. In round $m$, tick $md+a$ has phase $a$. A chain contributes one solo date in the same phase of each of a consecutive set of rounds. There are at most twice as many change points as chains. In every intervening range $N(md+a)$ is affine in $m$. A maximum shortfall only needs the two endpoints of each active phase and the deadline. For the opening test, while $N$ is constant the bound on $r^*$ decreases or stays equal with $t$. Hence only dates and the deadline matter. Within a phase, $s$ changes by an integer $c$ per round and the limit changes by $d(1+c)$. If $c\ge0$ the first endpoint suffices. Otherwise the last suffices. In particular, a billion requests do not require a billion entries. For $K$ chains the implementation uses $O(K)$ working memory and $O(K^2\log(K+1))$ time.

### Linear time when just one worker is cold

For $\delta=0$, suppose every other chain is initially ready. First check that even opening at zero is feasible, using [the ordinary count](closed_loop.md). Write $T=hd+a$ with $0\le a<d$. If $a>0$ and exactly $aB$ warm chains require $h+1$ requests, set $L=T-a$. Otherwise set $L=T$. Then

$$r^*=L-1-(z-1)d.$$

Every warm chain with $h+1$ requests needs a position in the last partial round. If they occupy all such positions, the new worker must finish before that round. This proves necessity.

For sufficiency, reserve $z$ seats for the new worker counting backward from $L-1$ in steps of $d$. The remaining widths cannot increase along any phase. The warm clients have solo dates only at multiples of $d$, so check cuts at $\ell d$ for $0\le\ell\le h$. Before reservation the spare suffix capacity at these cuts is

$$s_\ell=B(T-\ell d)-\sum_i (q_i-\ell)_+.$$

Its integer first differences are nonincreasing. Also $s_0\ge z$ and $s_h\ge0$. Therefore $s_\ell\ge\min(z,s_h+h-\ell)$. Indeed if $s_\ell<z$ the sequence has already fallen by at least one in a step, and continues falling by at least one per step. When $L=hd$ the reservation needs at most $\min(z,h-\ell)$ seats in each suffix. Otherwise $s_h\ge1$ and it needs at most $\min(z,1+h-\ell)$. The generalized cut proof completes the construction.

```python
from robosched.core.releases import ReleaseGrid, latest_opening

# Seven ticks would accommodate the volume. The long warm chain
# needs ticks 0, 3, 6. A second chain released at 3 cannot take 3, 6.
assert latest_opening([3, 2], 2, 1, 3, 7) == 2
grid = ReleaseGrid([3, 2, 2], 1, 3, releases=[0, 0, 3])
assert grid.finish().ticks == 8
assert grid.missed(7) == 1
```

## Use and limitations

[Tests](../tests/test_releases.py) check compression, ties, budgets, large workloads and the linear shortcut. Absolute dates for setup are external. A reset between two episodes that takes longer than the common return time cannot simply be treated as free. Extra delays from queuing, different CPU demand and early success affect the measured application. A service time $S$ and return gap $G$ suggest a grid with $d=\lceil(S+G)/S\rceil$ when starts are back-to-back. A service that can wait between calls can choose a [faster nongrid schedule](return_schedule.md). Replacing $S,G$ by sample estimates gives a scenario for planning. Only a run on the actual system verifies the effect of an opening.
