# Worker demand with overlapped CPU preparation

**Overlapping work shortens the interval between batches. Each world still has to go through both stages.** A pool that kept a serial service busy may be too small after pipelining.

Each lane has a dedicated CPU stage of duration $P$ and a dedicated execution stage of duration $E$. A job first uses its lane's CPU, then its execution stage, and the same simulation becomes eligible $G$ after execution. All requests in a batch start together. Batches are indivisible and take the same time regardless of occupancy. Jobs are ready indefinitely. Lane resources, clocks and return times are identical. Without overlap the lane spacing is $S=P+E$. With independent stages it is $S=\max(P,E)$. In either case the minimum round trip is $d=P+E+G$.

Under those assumptions, the [single-stage capacity result](replica_schedule.md) applies exactly with spacing $S$ and return delay $d-S$. For $R$ lanes and width $B$, a fixed assignment needs $RB\lceil d/S\rceil$ worlds to sustain full batches. A shared pool needs $B\lceil Rd/S\rceil$. This is an ideal routing calculation. The live system has finite episodes, competing resources and a bounded input buffer.

## Why the reduction is exact

Look at the start of the longest stage of each call, breaking a tie consistently. Two such starts on the same lane must be separated by $S$ or more. Two requests from one world must be separated by the duration from that stage start to the end of the pipeline, the return delay, and the time from the beginning of the next pipeline to that stage start. The total is $d$. Any waiting increases the separation. This gives the upper bound. For a construction, take a feasible sequence of starts in the reduced model, shift them by the time needed before the longest stage and schedule each call without internal waiting. No stage overlaps another call on its lane since every stage lasts at most $S$. The separation $d$ keeps every simulation eligible. The constant shift disappears in the long-run rate. The same reasoning applies to a fixed, longer list of stages if each has a dedicated resource and whole batches travel together without splitting.

The minimum population for a chosen fraction of the attainable rate follows by binary search. Adding a client increases one lane's population in the fixed modulo assignment. The rate of each lane is nondecreasing by the [one-lane formula](return_schedule.md). The two constructive rates in the pooled bound are both nondecreasing as well. Where the bounds differ, the code targets the lower bound and reports the upper bound at the chosen population. It does not assert that this population is globally minimal in that interval.

## Example

With $P=6$, $E=10$, $G=3$ ms and eight slots, eight worlds can supply just $8/19$ requests per millisecond in either mode. With sixteen worlds the pipelined rate reaches $8/10$. Substituting $10+3$ into the denominator of a single world's rate would count the saved preparation time twice.

```python
from fractions import Fraction
from robosched.core.population import size_pool
from robosched.serving import SIPBProfilePoint, plan_sipb_pipeline

workers = size_pool(32, 1, 8, 6, 10, 3, overlap=True, target=Fraction(19, 20))
assert workers.workers == 16

plan = plan_sipb_pipeline(
    [SIPBProfilePoint(batch_size=8, prep_ms=6, gpu_ms=10, vram_gib=7.0)],
    canonical_b=8, routing="fixed", max_replicas=1, max_workers=32,
    sim_chunk_ms=3, action_horizon=8, gpu_vram_gib=24, worker_vram_gib=0,
    allow_async_prep=True,
)
assert plan.workers == plan.saturation_workers == 16
```

Use `canonical_b` for a fixed protocol. Omitting it keeps the earlier fluid planner that can compare widths. Memory is a single total budget across the candidate replicas. For multiple GPUs, also check each device's headroom separately. Enter a profile measured at the intended resource allocation. Multiple replicas sharing a single GPU rarely achieve independent service rates. A suggested overlap mode assumes any admitted batch can overlap. The current implementation only reserves a complete following batch. This distinction matters at the tail.

[Gallego's production throughput notes](https://www.columbia.edu/~gmg2/4000/pdfold/throughput.pdf) give the classical bottleneck and cycle-time reasoning behind critical work in process. [Kar et al.](https://arxiv.org/abs/2009.09433) study batching with a finite population and a stochastic return model. This sizing calculation is a deterministic resource model. Validate any change using paired full-manifest measurements.
