# Scheduling independent agent sessions

The objective depends on the environment. When private state is frozen between actions, compare elapsed time for the same complete set of effects. When the environment advances independently, compare useful effects, actual reward and expired attempts at fixed resources. In each case enforce the tool contract. A faster failure is not a successful completion.

## Why bound observations as well as sessions

Let `r`, `d` and `a` be fixed nonnegative durations for reading, decision service and application. Each turn uses one of `L` live slots. Reads and applications share `T` tool slots. A decision uses one of `K` model slots. A read credit of capacity `W` spans read admission through release of the decision lane. The average time per completed turn is bounded below by

$$
h_0 = \max\left\{\frac{r+a}{T},\frac{d}{K},\frac{r+d+a}{L}\right\},\qquad
h \ge \max\left\{h_0,\frac{r+d}{W}\right\}.
$$

For a finite set of complete turns that start and finish inside the interval, multiply each workload by the turn count and divide by the resource count. This bounds the interval length. In steady state the same argument holds when boundary terms vanish. Waiting, construction and retries can increase the actual costs. Reaching `h0` requires at least `ceil((r+d)/h0)` credits. `capacity` calculates this number exactly for integer durations. The online scheduler substitutes empirical medians and never treats the result as an optimality certificate.

Average work can miss conflicts at a particular time. Let `r=d=a=1`, `T=K=1`, `L=2` and require application to start at age two. The work bound is two units per turn. Uniform reads at 0, 2, 4 conflict with applications at 2, 4, 6. Reads at 0 and 1, decisions at 1 and 2 and applications at 2 and 3, repeated every four units, attain the same bound with valid ages. This example also illustrates why a scalar rate alone cannot determine freshness.

## When to make the next observation

For one occupied decision slot, let `D` denote the current service time and `R` the duration of the next read. Starting that read `x` time units after service starts incurs an early wait or a late gap. The local objective is

$$
\ell(x) = \mathbb E[(D-R-x)_+ + c(x+R-D)_+],\qquad x\ge0.
$$

The left and right derivatives are given by the left and right cumulative probabilities of `D-R` multiplied by `1+c`, minus one. The smallest minimizer is the lower `1/(1+c)` quantile, clipped at zero. `release_delay` uses the empirical product of two recent duration samples. For `n` equally weighted offsets the zero-based index is `floor((n-1)/(1+c))`. The solution is exact for that empirical loss. Correlated operations, changing costs and multiple active lanes can alter the best real-world schedule.

- `paced` estimates completions and read duration from separate medians with a hard limit on in-flight work. It is the default. One reader plus one running decision is often enough for one service lane.
- `adaptive` uses the width estimate above. For a decision bottleneck it uses the local quantile with a default lateness weight of four. `margin_ns` can release a read earlier. This is a heuristic across multiple lanes.
- `window` applies only the count limit. `eager` leaves the model queue unconstrained up to the live and tool limits. Both are useful controls.

Read age runs from read start to the attempted effect. Time waiting for an independent readiness event, a live slot or a read reservation still counts toward elapsed time. An idle signal, an early renderer allocation and a protected snapshot have different costs. Only the last one observes the mutable input used by the decision.

## Whole-session clocks

For a single non-idling serial machine and jobs all available now, let `w_i` denote remaining work and `b_i` time to expiry. Every order satisfies every deadline exactly when total work is at most the smallest remaining budget. Sufficiency follows by bounding every completion time by the total. Necessity follows by placing the earliest-deadline job last. This is an all-orders test. A chosen order can be feasible even when this test fails.

`Starts` uses a conservative estimate from recent tool and decision service times for the class, with the nearest-rank 90th percentile of the last 33 committed turns times the remaining attempt budget. It admits a first job even with no history so progress remains possible. For an already active session it accounts for elapsed time. Background failures, queues, unknown work, readiness waits and competing unclocked jobs can invalidate this estimate. Multiple servers can make it conservative. Only the external tool can determine actual expiry.

## Backends and reuse

For each nonempty class with capacity, the dispatcher inserts its oldest pending arrival in a heap. A capped backend that is full leaves the heap until a slot returns. The scheduler never drops a task to improve a timing metric. Earliest arrival applies among admitted jobs, so a small streaming backlog can hide work behind a burst of a saturated class.

With `locality=B` the selected class may reuse a matching resource within `B` original positions of its oldest pending job. Consider an unserved job with original class rank `i`. The current head has rank at most `i`, so no job with rank above `i+B` can overtake it. At most `B` later jobs of that class can pass it. This does not bound absolute wall-clock waiting time. The implementation scans at most `B+1` original positions, and each heap update costs logarithmic time in the number of service classes.

The hint is optional. The adapter owns reset, observer validity, process health, identities, tenant isolation and state. Service classes and keys must describe real resource compatibility. Unknown or external state changes must invalidate a cached observation. An acknowledgement lost after an effect is an error requiring reconciliation.

The [agent tests](../tests/test_agent_sessions.py) check the local quantile against exhaustive integer search, the serial admission rule against all permutations, finite capacity inequalities, bounded overtaking, streams, stale-state handling and cancellation.
