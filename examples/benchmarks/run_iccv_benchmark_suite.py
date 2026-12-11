#!/usr/bin/env python3
"""One-command reproducible ICCV-ready benchmark suite for RoboSched v1.0.

Runs:
1. Full 9-policy comparison + Clairvoyant Oracle across 3 heterogeneous/drift topologies
2. Empirical Speculative Selection-Bias Audit (LATE unsafe_race vs RoboSched seed_coupled)
3. Multi-Checkpoint Sweep comparison (Serial Modulo vs Continuous Exact vs Continuous+SAVI)
4. Large-scale 4 -> 256 heterogeneous GPU scaling benchmark
5. Exports structured JSON results + LaTeX booktabs tables for paper inclusion.

Run:
  PYTHONPATH=src python3 examples/benchmarks/run_iccv_benchmark_suite.py --out-dir runs/iccv_suite
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from robosched.cli.replay import run_replay_suite


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=None)
    parser.add_argument("--episodes-per-task", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/iccv_suite"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "iccv_benchmark_results.json"
    res = run_replay_suite(
        records_path=args.records,
        episodes_per_task=args.episodes_per_task,
        seed=args.seed,
        switch_overhead_s=2.0,
        run_bias_audit=True,
        run_sweep_sim=True,
        scale_gpus=[4, 16, 64, 128, 256],
        export_json=out_json,
    )

    # Export clean LaTeX summary table for the scaling study.
    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{rrrrrrrr}",
        r"\toprule",
        r"GPUs & Episodes & Modulo (s) & FIFO (s) & HEFT (s) & RoboSched (s) & Speedup & Oracle Gap \\",
        r"\midrule",
    ]
    for row in res.get("scaling_study", []):
        tex_lines.append(
            f"{row['gpus']} & {row['episodes']} & {row['modulo_s']:.1f} & "
            f"{row['central_fifo_s']:.1f} & {row['heft_s']:.1f} & "
            f"\\textbf{{{row['robosched_s']:.1f}}} & "
            f"\\textbf{{{row['speedup_vs_modulo']:.2f}$\\times$}} & "
            f"{row['oracle_gap_pct']:+.1f}\\% \\\\"
        )
    tex_lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Large-scale heterogeneous GPU scaling study (4 to 256 GPUs, 3-tier hardware mix with mid-run contention).}",
            r"\label{tab:robosched_scaling}",
            r"\end{table}",
        ]
    )
    tex_path = args.out_dir / "scaling_table.tex"
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    print(f"\nSaved full JSON results -> {out_json}")
    print(f"Saved LaTeX scaling table -> {tex_path}")


if __name__ == "__main__":
    main()
