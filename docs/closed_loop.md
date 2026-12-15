# Where did the wall time go?

Run `python examples/libero_sipb/diagnose.py A B --include-simulation` on two
fresh runs from the same checkout. Install this checkout or set
`PYTHONPATH=src`. The command checks the full manifest, protocol, resource
settings, per-episode queries and recorded trajectories before computing a
speedup. It requires one checkpoint, one service replica and a complete batch
trace. The server retains at most 20,000 calls. Use `compare.py` for the
four-process comparison.

## A measured identity

Let C be the number of calls and S their arithmetic mean duration. The
single-replica service trace gives disjoint intervals. Sum the time from
benchmark start to opening the first collection window, the gaps between
successive calls and windows, collection time, CS, and the remaining outer
timer residual. The sum is elapsed wall time. The residual includes process
startup outside the monotonic timer as well as final shutdown. Worker-seconds
can overlap each other and these intervals. Never add them to this sum.

For reference A and alternative B the service time saved is exactly

```text
C_A S_A - C_B S_B
    = (C_A - C_B) (S_A + S_B)/2 + (S_A - S_B) (C_A + C_B)/2.
```

The two terms are reported as `calls_s` and `per_call_s`. A negative value
means time increased. Contention, host preprocessing and batch composition
can all change S. This arithmetic identity does not identify their causes.
`empty_share_s` weights each batch duration by the fraction of unused slots.
It is a utilization diagnostic. Removing one empty slot need not save any
wall time. The completion tail begins just after all but B episodes have
returned. It overlaps the service trace and is undefined if at most B
episodes were requested.

## Exact optimum of a simplified closed-loop model

See [return scheduling](return_schedule.md) for continuous start times,
including noninteger ratios of return delay to service time, and a
constructive finite optimum that also permits deliberate waiting.

Suppose every episode i is ready at time zero and needs a known positive
integer number q_i of serial requests. One service slot can process up to B
distinct episodes. Consecutive requests from the same episode must be at
least D slots apart, where D is a common positive integer. Assume unlimited
resident simulators, equal service time, no setup, no model changes and no
other compatibility constraints. Count idle slots as well. With Q = sum q_i,
m = max q_i and k episodes attaining m, the optimum is

```text
max(ceil(Q/B), (m - 1)D + ceil(k/B)).
```

The first term is a volume bound. No longest chain can issue its final
request before slot 1 + (m - 1)D. Its k final requests need at least
ceil(k/B) slots in total.

**Construction.** First use a scalar service with separation h = BD. In each
round select up to h distinct nonempty chains in decreasing order of remaining
length with a fixed tie break. Take one from each, then idle to the end of
the round unless finished. For a chain selected in adjacent rounds, every
chain ahead of it in the earlier round remains positive and ahead of it
whenever that chain itself needs another request. Thus its position cannot
move earlier. Skipping a round also respects h.

**Length.** Write F = max(Q, (m - 1)h + k). If m = 1, use the Q positions
without gaps. If fewer than h chains remain and m > 1, all are served and
the longest chains still determine F after it falls by h. Otherwise Q
decreases by h. If k > h the longest length is unchanged and its multiplicity
drops by h. If k ≤ h the new longest length is m - 1 with k + u ties, where
u counts previously unselected chains of length m - 1. When u = 0, the
second term drops by h. When u > 0, the original volume satisfies
Q ≥ km + (h - k + u)(m - 1) ≥ (m - 1)h + k + u. In all cases the residual
F is at most the original F minus h. Induction gives length at most F.
Group consecutive B scalar positions into a single slot, including possible
idle positions. Separation h implies at least D grouped slots of separation.
The grouped length ceil(F/B) meets the two lower bounds. An empty input
requires zero slots. [The tests](../tests/test_chain_cost.py) independently
enumerate finite schedules to check the formula.

This is a specialization of established scheduling ideas. See
[Hu's precedence scheduling](https://doi.org/10.1287/opre.9.6.841),
the [scalar cooldown problem](https://leetcode.com/problems/task-scheduler/),
and [scheduling chains with delays](https://arxiv.org/abs/2007.09023).
**D = 1** gives an unconditional lower bound on real calls for one
non-speculative replica and fixed query counts. For D > 1 the expression
is about elapsed *slots* in the idealized model. Do not substitute a measured
mean return delay to claim a lower bound on real wall time.

## Consequences for measurement

A suite barrier forces a sum of separate optima. A pooled service can always
replicate such a schedule in the ideal model and may do better. Four suites
with one request each and B = 4 need four separate slots or one pooled slot.
For large balanced suites, the two D = 1 lower bounds can be almost identical
even if the measured difference is large. Measure actual calls, service time,
world construction and tail delay. Cache eviction or contention can reverse a
wall-time gain.

In approximate steady state, if a worker returns G seconds after a response
and calls take S seconds, sustaining B/S requests per second requires roughly
B(1 + G/S) workers even before queueing. This follows from the
[interactive response time law](https://www.columbia.edu/~ww2040/8100S12/DenningBuzen1978.pdf).
Use this as a starting point for a concurrency sweep. G and S themselves
change under pressure. Increasing worker count can make the job slower.
