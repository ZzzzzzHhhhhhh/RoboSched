# Warm placement and the decision to split

**A ready environment has value until its owner accumulates more sequential work than it can finish.** A batch server can absorb an extra ready observation, but it cannot serve a later observation from the same simulation before the preceding action is executed. The [release grid](releases.md) lets us separate this serialization cost from the cost of opening an additional environment.

## Eligibility with an arbitrary ready time for each worker

Start with a fixed set of workers. Worker $i$ has a nonnegative initial load of $x_i$ sequential requests, starts at $r_i$ and returns after $d$ ticks. Each additional job needs $p>0$ consecutive requests on one worker in its eligibility set. Here consecutive means consecutive in that worker's ordered list, possibly separated by many other workers' requests. Transitions between jobs take the usual $d$ ticks. No job has started at the placement stage.

**A single placement maximizes completed requests at every deadline, for every fixed batch width.** Give worker $i$ virtual positions for its first, second and later additional jobs. The position with zero-based index $j$ contributes $p$ solo dates starting at

$$r_i+d(x_i+jp),$$

followed by $p-1$ dates at distance $d$. A job may use any position of an eligible worker. These are planning positions only. No other episodes or actions are created.

Process jobs in any order. From a new job, visit all its eligible workers. From a visited worker, follow previously assigned jobs to all their other eligible workers. Among the reachable workers choose the one with the earliest next unused position. Reassign along the resulting path backward and place the new job. Only the final worker increases its load. There are no gaps in any worker's assigned positions.

**Why this works.** Fix any threshold on position start time. Assume the current matching maximizes the number of positions up to that threshold. A new job can increase this number by at most one, since removing it from a better solution gives a matching on the old jobs. If an increase is possible, compare with the better matching. The symmetric difference is a collection of alternating cycles and paths. Components that omit the new job cannot increase the threshold count, since they could have been used on the old jobs. The new job therefore has an alternating path to a previously unused position at or before the threshold. The search finds one at least as early. This proves the claim simultaneously for every threshold. Equal jobs add the same pattern of dates at each position, so the assignment minimizes the number of solo dates in every suffix. Apply the release theorem.

This is a use of established matching machinery. Related results include [Harvey et al. on balanced semi-matchings](https://people.csail.mit.edu/nickh/Publications/SemiMatching/WADS-SemiMatching.pdf) and [Frank and Murota on decreasing minimization](https://arxiv.org/abs/2007.09616). The connection here is between the sorted starts of eligible positions and attainable service in a closed loop. Different job sizes need not share a placement that is best at every deadline. The [implementation](../src/robosched/core/openings.py) stores a witness job for each directed move and never moves a running episode.

## A linear-time opening test

Now consider one group with $n$ pending equal jobs of $p$ requests each. Any of several warm owners with residual loads $x_i$ may take them. All existing workers start ready. Other running chains keep their known loads, and **one additional worker** may be opened for this group after a delay. The desired deadline is $T=hd+a$, where $0\le a<d$ and each tick has $B$ seats. Check total volume, including all pending jobs, against $BT$. Check existing loads against $h+1$. Count all existing loads of $h+1$, including those in other groups, and subtract that count from $aB$ to obtain $f$. Negative $f$ is infeasible.

Every warm owner with $x_i\le h$ can take $\lfloor(h-x_i)/p\rfloor$ more jobs without using the last partial round. Let the sum be $A$. If $h-x_i$ leaves remainder $p-1$ on division by $p$, this worker can take one extra job by using a seat in that round. Let $E$ be the number of such owners. The existing owners can therefore take up to

$$C=A+\min(E,f)$$

of the requested jobs, subject to the aggregate volume check. This is exact by the all-ready [grid condition](closed_loop.md). If $n\le C$, no additional environment is necessary. Otherwise the new worker must take at least $z=n-C$ jobs. Its latest permissible first tick is

$$r^*=T-1-(zp-1)d-a\,\mathbf 1\{E\ge f\}.$$

To prove this expression, place all $C$ jobs and apply the single-late-worker formula. Placing fewer on the warm workers increases the required new load by at least $p$ requests. The lost $pd$ ticks exceed the possible recovery of $a<d$ ticks in the last round. A negative threshold signals that a single extra worker cannot suffice at the target. Different additional openings can interact, so the single-opening gain must be recomputed after assignment.

## Live scheduling

Use `--policy worker_affinity --affinity-tail openings` in the core runtime, or `--scheduler openings` in the LIBERO harness. This option retains the ownership, stale-lease checks, prediction history and bounded group limits of `capacity`. It falls back to that rule when the single-lane measurements or one-episode leases needed for the test are unavailable. At larger widths the same linear split fallback applies to both rules.

[OpeningWindow](../src/robosched/core/window.py) uses measured batch service $S$ as a tick and estimates $d=1+\lceil G/S\rceil$ from the measured return gap $G$. Progress, past completions and declared horizons estimate remaining calls. The target is the larger of an optimistic service horizon with independent pending episodes and the projected total time occupying workers divided by worker count, including resets and uncovered builds. Only the active owners of the tested group are credited with further episodes. Unassigned compatible workers can still take actual warm leases. Other pending jobs are relaxed to independent chains. The controller recomputes the affected group after each lease.

An urgent candidate would miss its estimated opening limit after another local warm job and its setup. These candidates come first. Otherwise the controller prefers a hit, then an uncovered group, then a duplicate for a group that already has enough capacity. The existing duration and build-cost rule breaks ties. The trace includes the inputs and threshold for each selected lease. No lease is released before the current owner finishes, no selected episode is shortened and no preference can mark a result successful.

These live decisions are heuristic. The estimates are conditional on contention, launches occur asynchronously and the server can collect partial batches. The reset budget is averaged across workers, actual delays between episodes are variable and the service queue need not choose the longest remaining chain. The theorem concerns placement and emission dates in the specified grid. It does not imply that the live rule always beats the simpler split controller.
