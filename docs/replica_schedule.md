# How many simulated worlds keep several policy replicas busy?

Moving a returning world to a different replica can reduce the number of worlds needed for full batches. The gain comes from access to a different start time. This calculation assumes identical service and simulation times. It predicts neither the wall time of a finite evaluation nor the performance of the online router.

[Kar et al.](https://arxiv.org/abs/2009.09433) study throughput and batch-size selection for a closed queueing network with multiple servers using Markov and mean-field models. [Engels et al.](https://people.csail.mit.edu/ruhl/papers/2001-soda-1.html) consider parallel machines with precedence and communication delays. Here we fix the batch width, require whole synchronous calls, and study the best sustainable rate at finite population under deterministic delays. We use [Karp's cycle-mean characterization](https://www2.eecs.berkeley.edu/Pubs/TechRpts/1977/29121.html) for the unresolved cases. No priority claim is intended.

## Model and conclusion

Let $K$ independent worlds make repeated requests to $R$ identical replicas of a frozen policy. A call starts 1 to $B$ requests together, lasts $S>0$, and occupies one replica. A world can return $G\ge0$ after completion. Its consecutive starts are separated by at least $d=S+G$. Any free replica can accept it. We allow waiting and simultaneous calls. We maximize the long-run request rate with no initial setup cost. The implementation uses integer ticks, permitting arbitrary rational time ratios.

**The exact population for full rate $RB/S$ is $B\lceil Rd/S\rceil$.** Permanently assigning each world to one replica requires $RB\lceil d/S\rceil$. These thresholds can differ even when the replicas have equal speed. At $R=2,B=8,S=10$ ms and $G=2$ ms, the flexible threshold is 24 and the fixed threshold is 32. Alternating eight requests at 0 and 5 ms every 10 ms serves all 24 in a circular list. Each world returns every 15 ms. In the same example, equally partitioning the 24 worlds gives 1,333 requests/s, the best fixed partition $(16,8)$ gives 1,467, and the rotating solution gives 1,600. These are model values.

**For one or two replicas there is an exact constant-time expression for the optimal rate.** Let $m=\lfloor Rd/S\rfloor$, $\delta=Rd/S-m$, $a=\min(K,mB)$, and $c=\min(K,(m+1)B)$. Define

$$
L=\max\{a/d,\ cR/((m+1)S)\},\qquad
U=((1-\delta)a+\delta c)/d.
$$

The optimal rate lies in $[L,U]$. It equals $L$ if $m\bmod R$ is 0 or $R-1$, covering every case for $R\le2$. It also equals $L$ outside $mB<K<(m+1)B$, or when $\delta=0$. For larger groups a small number of populations may need an irregular pattern.

## Bounds and construction

**A feasible repeating schedule attains each term of $L$.** For $a/d$, divide $a$ consecutive world IDs into $q=\lceil a/B\rceil$ calls every $d$ time units. Space them $d/q$ apart. For the other term, issue $m+1$ calls spaced $S/R$ apart with $c$ total requests each period. When $K<(m+1)B$, use the first construction alone if $K\le mB$, since its rate is already $K/d$. In the remaining case the second construction has $m$ full calls and one possibly partial call. Rotate both the replica and world indices across period boundaries. Every $R$ successive call intervals span at least $S$. In any half-open window of length $d$ there are at most $K$ individual starts. Thus the same world is never used too early. For integer $S,G$, flooring all timestamps preserves every separation inequality with integer right side. A fractional period can be repeated until its length is integral.

**A sliding window upper-bounds all placements.** A length-$d$ window containing $n$ calls holds at most $\min(K,nB)$ requests. Linear interpolation of these values at integer $n$ is concave and nondecreasing. The time-average call count per such window is at most $Rd/S$ up to a vanishing boundary term. Averaging the window bound and applying Jensen's inequality gives $U$. For $K<B\lceil Rd/S\rceil$ this is strictly below full rate. The equally staggered full-batch schedule attains full rate at and above the threshold. Applying the one-replica threshold separately gives the fixed threshold.

**The best permanent partition can be asymmetric.** By the [one-replica formula](return_schedule.md), each marginal world up to $h=B\lfloor d/S\rfloor$ contributes $1/d$. Later increments are no larger. Between $h$ and the next knee $h+B$ the rate is the maximum of a constant and a linear function, hence convex. First fill all replicas up to $h$ as resources permit. Then concentrate extra clients on one replica at a time, up to saturation. Moving one extra from a less populated interior replica to a more populated one cannot lower their total rate. Counts beyond saturation may be balanced arbitrarily.

### Why the lower rate is exact for two residue classes

Suppose $mB<K<(m+1)B$ and $0<\delta<1$. Write the call start times as $t_1\le\dots\le t_N$, including ties. Each $t_{i+R}\ge t_i+S$ because each replica is busy for at least $S$.

**If $m+1$ is divisible by $R$, group starts into disjoint rounds.** Begin each round at the earliest remaining start $t$ and take all starts in $[t,t+d)$. There are at most $m+1$ calls, since each replica contributes at most $\lceil d/S\rceil=(m+1)/R$. A round with at most $m$ calls serves at most $mB$ and the next round starts at least $d$ later. In a round with $m+1$ calls every replica is occupied through at least $t+(m+1)S/R$. This round serves at most $K$. Either rate is bounded by $L$, with one final bounded round.

**If $m$ is divisible by $R$, count the unused batch slots forced by short windows.** Put $\epsilon=d-mS/R>0$ and let $T$ be the total elapsed time including completion. Then $Z=T-NS/R\ge0$. All $N-m$ quantities $t_{i+m}-t_i-mS/R$ are nonnegative. Their sum is at most $mZ+O(1)$ by telescoping, with boundary constant depending only on the fixed model parameters. At most $mZ/\epsilon+O(1)$ of them are at least $\epsilon$. Each remaining window of $m+1$ starts must leave at least $r=(m+1)B-K$ slots unused. Each unused slot belongs to at most $m+1$ such windows. Total requests therefore satisfy

$$
Q \le NB-\frac{r}{m+1}\max\{0,N-mZ/\epsilon\}+O(1).
$$

Divide by $T=NS/R+Z$. As a function of $Z/N$ the leading ratio is linear-fractional on each side of $\epsilon/m$. The maximum occurs at 0 or $\epsilon/m$, giving $L$. These two proofs cover both residues modulo two.

### Why a larger group can require a different pattern

At $R=3,B=2,S=2,G=1,K=9$ the sequence of total requests per tick $(4,2,3,2)$ repeats with rate $11/4$, exceeding $L=27/10$. The corresponding numbers of calls are $(2,1,2,1)$. Each two-tick window uses three replicas and each three-tick window uses at most nine worlds. Evenly spaced full calls and a fixed final partial call miss this schedule.

## Exact fallback and independent checks

**Integer tick counts characterize the feasible schedules.** If $x_t$ requests start at tick $t$, the last $S$ ticks use at most $R$ calls, with tick $j$ requiring $\lceil x_j/B\rceil$ calls. The last $d$ ticks use at most $K$ requests. These two necessary conditions suffice. Pack each tick into the minimum number of calls and assign consecutive calls and requests to the respective circular lists. No overlap violation is possible by the two window conditions. Flooring proves the tick representation also suffices for continuous-time starts with integral separations.

**For a given sequence of available call counts we can always fill as much as possible.** If $u_t$ calls are reserved at tick $t$, the largest cumulative request count obeys $X_t=\min(X_{t-1}+Bu_t,X_{t-d}+K)$ with zero initial counts. Induction gives an upper bound on every other packing with the same reservations. The recurrence attains it. Unneeded reservations may be dropped. This justifies considering only a choice of the number of calls and filling each choice maximally.

**The residual optimization is a maximum mean cycle.** Use the previous $d-1$ request counts as state. The two windows give all legal choices, and the newly issued count is the reward. Every reachable state can drain to the empty one. Repetition of a best cycle is feasible even from empty, and no long walk beats its mean asymptotically. The implementation uses two passes of Karp's formula with integer cross-products and verifies a tight cycle using a longest-path potential. After dividing both times by their gcd, with $V$ states and $E$ transitions the cycle calculation costs $O(VE)$ time and $O(V+E)$ working memory. Building the graph separately stores $O(Vd+E)$ integers and can be exponential in the reduced time resolution. The state limit raises an explicit error. The analytical bounds remain available.

[Tests](../tests/test_replica_schedule.py) independently enumerate vectors of remaining busy times for each server and world, including deliberately underfilled and simultaneous calls. They rule out a positive cycle at the computed rate and replay the actual client and replica allocations. The [implementation](../src/robosched/core/replica_schedule.py) also checks the analytical interval.

## Practical use

```bash
PYTHONPATH=src python examples/libero_sipb/replicas.py \
  --workers 24 40 --replicas 1 2 --batch 8 --service-us 10000 --return-us 2000 --show-pattern
PYTHONPATH=src python examples/libero_sipb/replicas.py --run RUN_DIR --replicas 1 2
```

The trace mode uses medians of complete service calls and within-episode client intervals from receiving one reply to starting the next request. The return measurement excludes setup and terminal chunks. Call times include any slow first calls. Both distributions can change with concurrency, device choice and other tenants.

A guarantee on a varying system requires assumptions on every call. For example, suppose every service duration and required return delay for every feasible assignment lies within a common multiplicative factor $1\pm e$ of its nominal value, with $0\le e<1$. The nominal schedule stretched by $1+e$ is then feasible on the varying system. Conversely, stretching any feasible schedule of that system by $1/(1-e)$ makes it feasible in the nominal model. Thus the optimal rates are bracketed by $R^*/(1+e)$ and $R^*/(1-e)$ where $R^*$ is the nominal optimum. A median alone establishes no such guarantee.
