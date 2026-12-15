# When a partial batch merits a wait

**Maximizing the number of occupied replicas can reduce useful throughput.** Consider 11 worlds, four replicas, width two, service time five and return delay two. The best steady schedule with no idle replica serves $22/15$ requests per tick. The unrestricted optimum is $28/19$. It uses 15 calls in 19 ticks and leaves one replica-tick idle. The gap in this example is small. Its value is to rule out a general assumption behind some utilization targets.

The model is the [uniform returning-world model](replica_schedule.md). Let $K$ be the population, $R$ the number of replicas, $B$ the width, $S$ the constant call duration, $G$ the return gap, $d=S+G$, $m=\lfloor Rd/S\rfloor$, and $\ell=m+1$. Only the band $K=mB+e$ with $0<e<B$ and $m<Rd/S<\ell$ needs this analysis. Outside the band the previous formulas are exact. Here $x=e/B$ and $\Delta=B-e$. Simultaneous calls are legal. Durations and gaps are common to every call and independent of the number and identity of its requests.

## One decision graph covers all batch widths

**For any finite horizon, some optimal packing uses only full groups of $B$ and a single reusable group of $e$.** Start with $m$ disjoint full groups and one residual group. Fix the ordered call opportunities, counting tied starts individually. At opportunity $i$, let $j$ be the last earlier opportunity at least $d$ before it, or 0. Cumulative starts obey

$$
X_i \le \min(X_{i-1}+B,\ X_j + K).
$$

Greedy filling attains this upper recurrence, with $X_0=0$. By induction it dominates every other packing at every prefix of that same calendar. A full group is used if one is ready. Otherwise only the residual group or nothing is available. Releasing the same groups $d$ later preserves this property. Binding the same worlds to the same groups suffices for the proof. For replay we may instead assign worlds in one circular list since every length-$d$ window contains at most $K$ requests.

**The only choice is whether to use a ready partial group or wait for a full one.** For integral durations, flooring timestamps preserves all required separations. Among finite-horizon optima, minimize first the number of calls and then the sum of their start times. Greedy repacking cannot leave any empty call since dropping it would improve this tie break. For the resulting order of group types, each call can start at its earliest feasible time given the preceding starts. If a call started later, move just that call earlier. Its original replica and client assignments can be replaced by the earliest free identical replica and group, with later calls assigned in circular order. Moving a start earlier while keeping the type order and all earlier constraints feasible cannot hurt later window constraints. This contradicts minimality. When both types are ready at the earliest feasible time, greedy repacking takes a full group. When the partial group is available strictly earlier, either use it now or wait for the first full group. The argument optimizes over whole calendars. It does not assert that maximizing immediate occupancy is always optimal.

**Event times can be normalized to the next opportunity.** Keep sorted residual release times for $R$ replicas, $m$ full groups and the residual group. At a call, replace the earliest replica time by start plus $S$ and the earliest time of the chosen group type by start plus $d$. Translate the state to the next opportunity and clip past releases to zero. A transition records both its elapsed time and the offset of the call. Contract all forced paths between decisions. Such a path cannot continue forever. The residual group becomes available within $d$, and full groups alone supply at most $m/d<R/S$ calls per unit time. Every contracted edge has strictly positive duration. A wait advances the clock and use of a partial group prevents another partial decision until it returns.

**The best long-run throughput is the maximum reward-to-time ratio on a reachable cycle.** If a cycle has $F$ full calls, $P$ partial calls and duration $T$, its normalized rate is $(F+xP)/T$. Repeating it from its reachable state is feasible. Starting its periodic calendar from an empty history also works. Every finite optimal prefix has an event path, with a bounded initial path and possibly an incomplete final edge. Deleting cycles leaves a bounded path since the graph is finite. Thus the maximum cycle ratio is also an upper bound on the limit superior. The same graph and call types work for all widths and all $0<x<1$.

At trial rate $p/q$ the edge test uses weights $q(BF+eP)-pT$. A positive cycle improves the candidate. A potential with $L_v\ge L_u+w_{uv}$ on every edge certifies the absence of a better one by summing along any cycle. The implementation alternates direct improvements and bisection on rational rates. A simple cycle has at most $n$ edges for $n$ decisions. For integer rewards the denominator of its ratio is at most $n$ times the largest edge duration. Distinct rates have separation at least the inverse square of that bound. Each decision test uses at most $n$ complete relaxation sweeps and checks the predecessor graph for positive cycles. This is an application of the [cost-to-time ratio cycle problem](https://arxiv.org/abs/1704.08122). The older unit-tick formulation can use [Karp's cycle mean](https://www2.eecs.berkeley.edu/Pubs/TechRpts/1977/29121.html) since all its edges have equal duration.

**The exact frontier is an upper envelope of lines in $x$.** At $x=0$, repeating $m$ full groups every $d$ suffices. A periodic full-only stream at that rate has all full group reuse gaps equal to $d$ and repeats its phases every $d$. It leaves only $Rd-mS<S$ replica-ticks free in any such period, too little to insert a partial call. At $x=1$ maximum call rate forces uninterrupted service on any optimal cycle. Among these schedules the one with the fewest partial groups per unit time is optimal just to the left of 1. Its formula follows below.

For two endpoint patterns, solve at their intersection. If no other line is higher, linearity certifies both adjacent segments. Otherwise insert the returned line and recurse on the two subintervals. Remove point-only ties. This is a two-objective [dichotomic search](https://arxiv.org/abs/1911.08937). In the opening example the exact normalized rate is
$$
\max\{5/7,\ (13+2x)/19,\ (10+2x)/15\}.
$$
Waiting for a full group beats both simple alternatives for $2/7<x<5/8$. At $R=5,S=29,G=8$ there are four segments, with switches at $130/259$, $46/73$ and $169/235$.

## Exact rate with uninterrupted service

**Allow arbitrary start phases, then require every replica to stay busy after warmup.** Put
$$
\beta=\max_{0\le q<R}\frac{\ell-\lceil qd/S\rceil}{R-q}.
$$
The optimum under this requirement is $(RB-\Delta/\beta)/S$. Computing the value takes $O(R)$ arithmetic operations.

**Construction.** For a maximizing $q$ put $h=\lceil qd/S\rceil$. Circulate $h$ full groups on $q$ replicas at intervals $S/q$ if $q>0$. On the other $R-q$ replicas circulate $\ell-h$ groups at intervals $S/(R-q)$, including the one partial group. The return intervals are at least $d$ since $\beta\ge\ell/R>d/S$. Every replica repeats with period $S$. Exactly one partial start occurs per $\beta S$ time units on average. Flooring the times preserves the service period and reuse constraints for integer $S,d$.

**Upper bound.** Let $t_i$ be the sorted starts in the infinite steady calendar, including ties. Then $t_{i+R}=t_i+S$. Unused slots in a call are its width minus the number served. Each length-$d$ window has at most $K$ requests.

* If a window holds at least $\ell+1$ starts, it loses at least $B+\Delta$ slots. Repeat this window at intervals $\lceil d/S\rceil S$ to get disjoint windows. The loss per $S$ is at least $(B+\Delta)/\lceil d/S\rceil\ge\Delta R/\ell\ge\Delta/\beta$, using $\lceil d/S\rceil\le2d/S$.
* Otherwise $t_{i+\ell}\ge t_i+d$ for every $i$. Call an index short if $t_{i+m}<t_i+d$. Short indices are periodic modulo $R$ and nonempty because the mean of $t_{i+m}-t_i$ is $mS/R<d$. Each block of $\ell$ calls starting at a short index loses at least $\Delta$ slots.

**Packing disjoint short blocks gives the required density.** From a short index $i$, jump to the first short index at or after $i+\ell$. On residues modulo $R$ this map has a cycle of $v$ distinct residues. Lift those residues to all integers and write them in increasing order as $a_j$, with $a_{j+v}=a_j+R$. The jump is nondecreasing and permutes the selected residues. On this lift it is therefore an increasing bijection, hence sends each $a_j$ to $a_{j+u}$ for one fixed positive integer $u$. After $v$ jumps we have advanced $uR$ calls. This packs $v$ disjoint blocks per $uS$, counting a final bounded boundary error. It suffices to show $u/v\le\beta$.

If $v=R$ then $u=\ell$. Otherwise let $q=R-v$ and enumerate the complementary positions as $c_n$, with $c_{n+q}=c_n+R$. For $x_0=c_n$ between $a_j$ and $a_{j+1}$, the integer interval $[x_0,x_0+\ell)$ contains $u$ or $u-1$ selected positions. Indeed $a_{j+u-1}<a_j+\ell$ and $a_{j+u+1}\ge a_{j+1}+\ell$.

* With $u$ selected positions, $c_{n+\ell-u}\ge x_0+\ell$. Thus $t_{c_{n+\ell-u}+m}\ge t_{x_0+m}+d$.
* With $u-1$ selected positions, $x_0+m$ lies in $[a_j+\ell,a_{j+u})$. Every index in that interval is non-short by the jump rule and belongs to the complement. Hence $c_{n+\ell-u}=x_0+m$ and again $t_{c_{n+\ell-u}+m}\ge t_{x_0+m}+d$.

Summing over $q$ complementary positions gives $(\ell-u)S\ge qd$. Consequently $u\le\ell-\lceil qd/S\rceil$ and $u/v\le\beta$. This argument applies to arbitrary underfilled calls and arbitrary start phases. The formula is restricted to uninterrupted service, as the opening counterexample requires.

## A rate certificate at reduced precision

**For integer $p\ge1$, one smaller instance suffices to bound the rate within a factor $1+1/p$.** First consider the [analytical bounds](replica_schedule.md) $L,U$ and put $\delta=Rd/S-m$. The ratio $U/L$ as a function of $x$ is largest where the two lower rates are equal, at $x=m(1-\delta)/(m+\delta)$. It is at most
$$
1+\delta(1-\delta)/(m+\delta)\ \le\ 1+1/(4m).
$$
This suffices immediately if $4m\ge p$. Otherwise $R\le m<p/4$. Choose the first integer $1\le q\le\lceil pS/d\rceil$ with $z=\lceil qd/S\rceil$ and $zS/(qd)\le1+1/p$. The last candidate always works. Solve for service $q$ and total delay $z$, obtaining rate $A$. The original optimum lies in $[Aq/S,Az/d]$. Stretch the coarse schedule by $S/q$ for the lower bound and the original by $z/d$ for the upper bound. Intersect with $[L,U]$.

All counts and both durations on the coarse grid, except the batch width and population, are $O(p)$ in a remaining interior instance. Sorted residual times give at most $\binom{R+q}{R}\binom{m'+z}{m'}(z+1)$ states, where $m'=\lfloor Rz/q\rfloor$. Thus the rate can be bracketed in $2^{O(p)}$ times a polynomial in input bit length without expanding the individual worlds. The state limit in the software can still be exceeded. It raises an explicit exception. This is a worst-case bound for this uniform rate model only.

## Using and checking the model

```bash
PYTHONPATH=src python examples/libero_sipb/replicas.py \
  --workers 11 --replicas 4 --batch 2 --service-us 5 --return-us 2 --frontier --show-pattern
PYTHONPATH=src python examples/libero_sipb/replicas.py \
  --workers 35 --replicas 3 --batch 8 --service-us 700003 --return-us 300002 --precision 100
```

The [tests](../tests/test_replica_frontier.py) enumerate all start phases on small grids and check unrestricted client-level graphs, calendar replay, staged waits, several switching fractions and large time units. A real GPU has load-dependent call durations. Different tasks can have different return delays, end early, and contend for CPU cores. A scenario fitted to medians can indicate a useful range of concurrency for measurement. Its optimal pattern is not a guarantee for a live service.
