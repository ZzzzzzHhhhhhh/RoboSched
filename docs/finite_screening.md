# Choosing checkpoints on a fixed evaluation table

Use `--budget-mode exact` for a complete table of benchmark scores. A selection run can skip episodes once their outcomes can no longer change the top set under its assumptions. A skipped episode has no observed label. Partial success rates must never replace full benchmark results.

| Goal | Mode | Evidence and limits |
|---|---|---|
| Score every episode | `exact` | Full manifest, default mode |
| Select from a fixed binary table | `finite-logical` | Integer bounds on every possible completion, optional bounded disagreements |
| Screen a randomized fixed binary table | `finite-paired` | Count bounds and a paired without-replacement test under the assumptions below |
| Estimate a population quantity with fresh sampling | `adaptive-savi` | Original stratified bounds, requiring stable conditional means across rounds and conditional independence across tasks within a round |

The runtime scores **success** consistently in live and recovered sweeps. Progress is auxiliary. The standalone population controller also accepts bounded scores. Reaching a target interval width stops sampling while retaining eligibility. A precision stop alone cannot certify rank.

## Try the complete pipeline on CPU

The example uses a deterministic worker with a deliberately misleading progress field. The winner is `late` with 128 successes in 160 trials. Each command uses a fresh output directory.

```bash
export PYTHONPATH="$PWD/src:$PWD/examples"
run_fixture() {
    python -m robosched.cli.main sweep --continuous --backend persistent-cmd \
        --cmd "python $PWD/examples/fixed_table_worker.py" \
        --node a:cpu:2:1 --node b:cpu:2:1 --checkpoints early middle late \
        --tasks 0-7 --episodes 20 --speculative-mode off --savi-seed 42 "$@"
}
run_fixture --policy central_fifo --budget-mode exact --output-root runs/full
run_fixture --policy failure_first --budget-mode finite-logical \
    --pilot-episodes-per-task 1 --output-root runs/race
run_fixture --policy cost_aware_rebalance --budget-mode finite-paired \
    --selection-only --output-root runs/select
python -m robosched.cli.main audit-pairs runs/full/continuous__default \
    runs/race/continuous__default --out runs/paired.json
```

For real runs, supply the same base manifest and ordered checkpoint list in each comparison. Use `--protocol-id` for the immutable weights, data and code revision. The launcher also hashes local checkpoint file names, sizes and modification times, which can miss same-metadata changes. It cannot verify the contents of remote weights. Explicitly check that the backend loads each checkpoint, consumes both seed streams and preserves the trial key across models. Forwarding a seed does not ensure the simulator or policy uses it. Batched stochastic policies can change outcomes as a function of neighbors and device.

- The continuous sweep creates `checkpoint::trial` IDs. Both finite modes require one binary result per item and the same number of trials per task. They validate shared IDs, payloads, horizons, environment seeds and policy seeds. The CLI generates the same within-task order for all candidates and separate shuffles across tasks. An omitted seed is sampled once. The manifest stores the realized seed and order. Choose a seed independently of the outcomes. Do not try seeds and select a favorable result.
- The default completes every retained candidate. `--selection-only` also stops assigning new work to the survivors when the top set is identified. Existing leases drain. `summary.json` records `savi.decision`, `retained`, `eliminated`, `witnesses`, `per_checkpoint.is_complete` and the score scope. Check for `unresolved` and `tie_at_cutoff`. The interval fields in finite mode are completion bounds. Its partial mean covers observed items only.
- `audit-pairs` matches canonical IDs, conditions, seeds and record IDs against a full reference. It reports lost successes, gained successes and length changes by task. Overlap with a screened run is selected. Use two **full** runs for comparisons of outcome drift. Predefine acceptable discrepancies, check the worst task and also compare actions or trajectories. A spot check cannot establish a worst-case bound.
- Speculative races are disabled for fixed tables. Elsewhere, `seed_coupled` requires an explicit deterministic declaration in the runtime and verified repeatability across actual batch shapes and devices. Canceled copies supply no parity evidence. Unobserved agreement rates are null. Use `off` or `failover_only` when uncertain. Cooperative cancellation depends on backend support.
- `--resume` validates the versioned manifest before replaying the WAL. The controller reconstructs decisions and skips unfinished work on stopped checkpoints. A torn final WAL write may require re-executing an item. A persisted malformed interior line is an error. A pre-change manifest lacks the new identity checks. Keep the original version to finish those jobs. Bare legacy WAL imports remain possible outside fixed-table mode and are flagged in the summary.

## Why prioritize failures

For checkpoint $c$ let $S_c$ and $F_c$ be the successes and failures already returned out of $N$ trials. Assume at most $B$ observed labels **per checkpoint** can disagree with the target table. The target success count belongs to

$$
 [L_c,U_c]=[\max(0,S_c-B),\ \min(N,N-F_c+B)].
$$

Every unseen trial can succeed or fail. The lower endpoint is attained by making the remaining trials failures and flipping up to $B$ observed successes. The upper endpoint follows symmetrically. This argument is deterministic, hence holds for every completion order, adaptive dispatch decision and stopping time, including outcome-dependent delays. Eliminate $c$ only when at least $k$ other candidates have $L_a>U_c$. On these assumptions a true top-$k$ candidate, including any tie at the boundary, cannot be eliminated. A strict gap exceeding $2B$ between observed counts is needed to separate two completed candidates.

For one fully measured leader with $f$ observed failures, an opponent must return at least $f+2B+1$ failures to certify strict inferiority to this leader. For $B=0$ and a unique winner, any procedure guaranteed correct over **all binary completions** that also reports the winner's full score needs at least $N+(M-1)(f+1)$ observations, where $M$ is the number of candidates. To see necessity, fill any opponent's unseen trials with successes. Fewer failures would allow a tie or a win. The bound is attained with an oracle that knows the winner and where the required failures are. It measures the size of a certificate. It gives no guarantee about the running time of the online scheduler.

`failure_first` uses observed results to seek the required failures. It optionally dispatches a small balanced pilot for each candidate, chooses the most promising unstarted candidate by smoothed observed success, then prioritizes trials with high historical failure probability per estimated step. For a task with $f_g$ failures in $n_g$ returns the smoothed risk is $(f_g+1)/(n_g+2)$. For a trial with $f_i$ failures in $n_i$ returns across models, shrink toward this task risk using $(f_i+\hat p_g)/(n_i+1)$. Divide by mean task steps with one global pseudo-observation. A block's order uses only results available when that block is scheduled. Predictions affect efficiency. Only the controller can eliminate a candidate.

If failures have independent known probabilities $p_i$ and positive expected costs $d_i$, the expected cost until the next failure in a serial search is minimized by decreasing $p_i/d_i$. Swapping two adjacent trials changes their expected cost from $d_i+(1-p_i)d_j$ to $d_j+(1-p_j)d_i$. The probability of reaching later trials is unchanged. This exchange argument also applies conditional on one more failure being needed at a given position. Real estimates, correlated tasks, reloads and parallel batches do not satisfy this simple model.

Use `--pilot-episodes-per-task 0` when the first checkpoint is a credible reference. If the models are supplied in improving order, this can degenerate to a full run. A one-round pilot can help in that case but adds weight switches. Test both on held-out sweeps and compare with `central_fifo` plus the same logical rule. Use `--max-flips B` only with `finite-logical`. The default $B=0$ assumes stable outcomes. No empirical rate is automatically converted to a hard bound.

## Randomized paired alternative

For `finite-paired` assume the full table is fixed independently of the random order, each task is independently uniformly permuted without replacement, all candidates share each task permutation, and no execution choice changes a cell. The target weights every task equally. This can be modeled by conditioning on independently fixed policy random streams and initial states. The implementation uses seeded pseudorandom permutations. The result below concerns the ideal randomization model.

For an ordered pair $(a,c)$ write $D_{rg}=X_{arg}-X_{crg}$ for the difference on task $g$ in zero-indexed round $r$. Suppose $G$ tasks and $n$ rounds. Under the null that the full-table difference is nonpositive, after observing $r$ full rounds with cumulative difference $C_r$, the conditional mean of the next round averaged over tasks is at most

$$
 b_r=\mathrm{clip}\left(-C_r/[G(n-r)],-1,1\right).
$$

This follows by subtracting the observed difference from the null total. At each fixed stake $\lambda\in\{0.05,0.15,0.30,0.45\}$ the next multiplier is $\prod_g(1+\lambda(D_{rg}-b_r))$. The factors are positive. Conditional independence across **task permutations** yields a product of conditional expectations. The arithmetic-geometric mean inequality bounds that product by one. Thus each wealth process starting at one is a nonnegative supermartingale and the equal mixture is also one.

Ville's inequality bounds the probability of ever crossing $M(M-1)/\alpha$ for a true ordered null by $\alpha/[M(M-1)]$. A union bound covers all ordered pairs. A checkpoint needs at least $k$ distinct strict dominators, by integer bounds or rejection. The probability of eliminating any true top-$k$ candidate on this fixed table is at most $\alpha$. The proof runs on the **entire hypothetical sequence of canonical prefixes**. The scheduler can observe partial future rounds and trigger checks at arbitrary wall times. Every rejection is still contained in the event of a crossing somewhere on the full sequence. There is no claim that the wealth is a martingale in wall-clock order.

This construction adapts [confidence sequences without replacement](https://arxiv.org/abs/2006.04347) and [betting for bounded means](https://arxiv.org/abs/2010.09686). It targets the realized benchmark table. Extrapolation to unseen tasks or future policy randomness requires separate evidence.
