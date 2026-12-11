#!/usr/bin/env python3
"""Generate Figure 0 / Paper Figure 1: RoboSched Mechanism Contrast Teaser.

Combines:
- Panel A (Schematic): Failure modes of classical evaluation schedulers on heterogeneous
  shared GPUs (startup barrier, timeout straggler, tail batch collapse B: K->1, naive LATE bias).
- Panel B (Exact Model): Analytical Censored-Bimodal Survival ERT E[T - s | T > s] computed
  directly from `robosched.core.estimator.CostEstimator`, contrasting linear decay vs hazard
  inversion once an in-flight episode crosses the success window without terminating.
- Panel C (Schematic): RoboSched closed-loop execution (async zero-barrier start, locality
  blocks, elastic VRAM throttling, seed-coupled speculation with active cancellation, and
  barrier-free checkpoint pipelining).

Outputs both 300-DPI PNG and vector PDF in `docs/figures/`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robosched.core.estimator import CostEstimator  # noqa: E402
from robosched.core.types import NodeState  # noqa: E402

OUT_DIR = ROOT / "docs" / "figures"

C_GRAY = "#94A3B8"
C_DARK = "#334155"
C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_RED = "#D55E00"
C_AMBER = "#E69F00"
C_BG_IDLE = "#F1F5F9"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def compute_exact_survival_curve() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact Censored-Bimodal Survival ERT directly via RoboSched's CostEstimator."""
    est = CostEstimator()
    node = NodeState(node_id="g0", gpu_device="0", concurrency=4, replicas=1)
    est.init_node(node)
    rng = np.random.default_rng(7)
    horizon = 520
    # Feed 40 episodes: 60% succeed around 160 +/- 25 steps, 40% fail at 520 steps.
    for i in range(40):
        ok = i < 24
        st = int(np.clip(rng.normal(160.0, 22.0), 100, 230)) if ok else horizon
        est.observe_completion(
            node,
            group_id="kitchen_task",
            work_units=float(st),
            worker_elapsed_s=st / 20.0,
            now_ts=float(i + 1),
            success=ok,
            max_steps=horizon,
            update_node_rate=False,
        )

    s_vals = np.linspace(0, 500, 126)
    bimodal_rem = np.array(
        [est.expected_remaining_units("kitchen_task", float(s), max_steps=horizon) for s in s_vals]
    )
    mean_total = est.task_cost_units("kitchen_task")
    linear_rem = np.maximum(1.0, mean_total - s_vals)
    p_timeout = np.array(
        [est.timeout_posterior_prob("kitchen_task", float(s), max_steps=horizon) for s in s_vals]
    )
    return s_vals, bimodal_rem, linear_rem, p_timeout


def draw_gantt_bar(ax, y, start, dur, color, label="", hatch=None, alpha=0.92, edgecolor="white"):
    rect = patches.FancyBboxPatch(
        (start, y - 0.30),
        max(0.01, dur),
        0.60,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=color,
        edgecolor=edgecolor,
        linewidth=0.9,
        hatch=hatch,
        alpha=alpha,
    )
    ax.add_patch(rect)
    if label:
        ax.text(
            start + dur / 2.0,
            y,
            label,
            ha="center",
            va="center",
            fontsize=7.3,
            fontweight="bold",
            color="white" if color not in (C_BG_IDLE, "#FEF3C7") else C_DARK,
        )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(
        1, 3, figsize=(16.5, 4.9), gridspec_kw={"width_ratios": [1.15, 1.05, 1.15], "wspace": 0.27}
    )

    gpus = ["GPU 0\n(Fast)", "GPU 1\n(Fast)", "GPU 2\n(Medium)", "GPU 3\n(Contended)"]

    # ------------------------------------------------------------------
    # Panel A: Classical Schedulers (Schematic)
    # ------------------------------------------------------------------
    ax = axes[0]
    ax.set_title(
        "A. Classical Evaluation Schedulers (Schematic)\nBarriers, Timeout Stragglers & Unbiasedness Trap",
        fontweight="bold",
        fontsize=10.4,
        pad=10,
    )
    # Startup barrier
    for y in range(4):
        draw_gantt_bar(ax, y, 0.0, 1.2, C_BG_IDLE, "", hatch="///", edgecolor="#CBD5E1")
    ax.text(0.6, 3.55, "Startup\nbarrier", ha="center", va="bottom", fontsize=7.6, color=C_DARK)

    # GPU 0 & 1 finish early, then sit idle waiting on GPU 3!
    draw_gantt_bar(ax, 0, 1.2, 1.4, C_BLUE, "T1")
    draw_gantt_bar(ax, 0, 2.6, 1.5, C_GRAY, "T2")
    draw_gantt_bar(ax, 0, 4.1, 1.1, C_BLUE, "T3")
    draw_gantt_bar(ax, 0, 5.2, 4.4, C_BG_IDLE, "Tail Idle (38%)", hatch="///", edgecolor="#CBD5E1")

    draw_gantt_bar(ax, 1, 1.2, 1.5, C_GRAY, "T2")
    draw_gantt_bar(ax, 1, 2.7, 1.3, C_BLUE, "T3")
    draw_gantt_bar(ax, 1, 4.0, 1.4, C_GRAY, "T1")
    draw_gantt_bar(ax, 1, 5.4, 4.2, C_BG_IDLE, "Tail Idle (B: 8 -> 1)", hatch="///", edgecolor="#CBD5E1")

    draw_gantt_bar(ax, 2, 1.2, 2.2, C_BLUE, "T1")
    draw_gantt_bar(ax, 2, 3.4, 2.3, C_GRAY, "T2")
    draw_gantt_bar(ax, 2, 5.7, 1.2, C_AMBER, "sw")
    draw_gantt_bar(ax, 2, 6.9, 2.7, C_BG_IDLE, "Idle", hatch="///", edgecolor="#CBD5E1")

    # GPU 3 slow & hits bimodal timeout straggler
    draw_gantt_bar(ax, 3, 1.2, 2.6, C_GRAY, "T2")
    draw_gantt_bar(ax, 3, 3.8, 5.8, C_RED, "Timeout Straggler (520 steps)")

    ax.axvline(9.6, color=C_RED, linestyle="--", linewidth=1.3)
    ax.text(9.6, -0.58, "Makespan", ha="right", va="top", fontsize=8.0, fontweight="bold", color=C_RED)

    # Callout box on naive LATE bias trap
    ax.text(
        5.1,
        2.08,
        "Naive LATE Race:\n+25.4% SR bias!",
        ha="center",
        va="center",
        fontsize=7.9,
        fontweight="bold",
        color=C_RED,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF1F2", edgecolor=C_RED, linewidth=1.0),
    )

    ax.set_yticks(range(4))
    ax.set_yticklabels(gpus, fontsize=8.6)
    ax.invert_yaxis()
    ax.set_xlim(0, 10.2)
    ax.set_ylim(3.7, -0.75)
    ax.set_xlabel("Wall-Clock Time (normalized)")
    ax.grid(axis="x", linestyle="--", color="#E2E8F0", linewidth=0.7)

    # ------------------------------------------------------------------
    # Panel B: Exact Censored-Bimodal Survival ERT (Hazard Inversion)
    # ------------------------------------------------------------------
    ax = axes[1]
    s_vals, bi_rem, lin_rem, p_to = compute_exact_survival_curve()
    ax.set_title(
        "B. Censored-Bimodal Survival ERT (Exact Model)\nHazard Inversion Past the Success Window",
        fontweight="bold",
        fontsize=10.4,
        pad=10,
    )
    ax.axvspan(115, 215, color="#ECFDF5", alpha=0.85, label="Success window (120–210 steps)")
    ax.plot(s_vals, lin_rem, "--", color=C_GRAY, linewidth=2.0, label="Linear ERT (mean - s)")
    ax.plot(s_vals, bi_rem, "-", color=C_RED, linewidth=2.6, label="Bimodal Survival E[T - s | T > s]")

    # Highlight the peak of the hazard inversion jump right after the success window!
    post_mask = (s_vals >= 150) & (s_vals <= 230)
    idx_peak = int(np.where(post_mask)[0][np.argmax(bi_rem[post_mask])])
    ax.scatter([s_vals[idx_peak]], [bi_rem[idx_peak]], color=C_RED, s=55, zorder=5)
    ax.annotate(
        f"Hazard inversion!\nAt s={int(s_vals[idx_peak])}, E[rem] surges\nto {bi_rem[idx_peak]:.0f} vs {lin_rem[idx_peak]:.0f} (linear)",
        xy=(s_vals[idx_peak], bi_rem[idx_peak]),
        xytext=(248, 368),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.3),
        fontsize=8.0,
        fontweight="bold",
        color=C_RED,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF7ED", edgecolor=C_RED, lw=0.9),
    )

    idx_lin = int(np.argmin(np.abs(s_vals - 245)))
    ax.annotate(
        "Linear ERT thinks\nepisode is almost done",
        xy=(s_vals[idx_lin], lin_rem[idx_lin]),
        xytext=(24, 52),
        arrowprops=dict(arrowstyle="->", color=C_DARK, lw=1.1, connectionstyle="arc3,rad=0.10"),
        fontsize=7.6,
        color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", lw=0.8),
    )

    ax.set_xlabel("Observed In-Flight Episode Step s")
    ax.set_ylabel("Expected Remaining Steps")
    ax.set_xlim(0, 510)
    ax.set_ylim(0, 495)
    ax.grid(True, linestyle="--", color="#E2E8F0", linewidth=0.7)
    ax.legend(loc="upper left", frameon=True, framealpha=0.96, fontsize=7.4)

    # ------------------------------------------------------------------
    # Panel C: RoboSched Closed-Loop Execution (Schematic)
    # ------------------------------------------------------------------
    ax = axes[2]
    ax.set_title(
        "C. RoboSched Closed-Loop Orchestration (Schematic)\nZero Barriers, Elastic Throttle & Seed-Coupled Tail",
        fontweight="bold",
        fontsize=10.4,
        pad=10,
    )
    # Zero startup barrier: fast GPUs start immediately!
    draw_gantt_bar(ax, 0, 0.2, 2.25, C_TEAL, "T1 (B=8)")
    draw_gantt_bar(ax, 0, 2.5, 2.05, C_BLUE, "T2 (migr.)")
    draw_gantt_bar(ax, 0, 4.6, 1.15, C_AMBER, "Backup")

    draw_gantt_bar(ax, 1, 0.3, 2.35, C_BLUE, "T2 (B=8)")
    draw_gantt_bar(ax, 1, 2.7, 1.90, C_TEAL, "T3 (B=8)")
    draw_gantt_bar(ax, 1, 4.65, 1.12, C_TEAL, "Ckpt+1")

    draw_gantt_bar(ax, 2, 0.7, 2.45, C_TEAL, "T3 block")
    draw_gantt_bar(ax, 2, 3.2, 2.55, C_BLUE, "T1 block")

    # GPU 3 starts later, elastic throttle triggers, backlog migrated, redundant copy cancelled!
    draw_gantt_bar(ax, 3, 1.2, 2.15, C_GRAY, "T2 (K:8->1)")
    draw_gantt_bar(ax, 3, 3.4, 2.35, C_RED, "Timeout", alpha=0.55)
    draw_gantt_bar(ax, 3, 5.8, 0.48, C_BG_IDLE, "X", hatch="xxx", edgecolor=C_RED)

    # Migration arrow from GPU 3 -> GPU 0 and cancel arrow from GPU 0 -> GPU 3
    ax.annotate(
        "Elastic migrate",
        xy=(3.55, 0.32),
        xytext=(6.65, 0.58),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.3, connectionstyle="arc3,rad=0.18"),
        fontsize=7.8,
        fontweight="bold",
        color=C_BLUE,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#EFF6FF", edgecolor=C_BLUE, lw=0.85),
    )
    ax.annotate(
        "Cancel loser\n(0.00% bias)",
        xy=(6.05, 2.72),
        xytext=(6.65, 2.05),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.3),
        fontsize=7.8,
        fontweight="bold",
        color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#ECFDF5", edgecolor=C_TEAL, lw=0.9),
    )

    ax.axvline(5.78, color=C_TEAL, linestyle="--", linewidth=1.5)
    ax.text(5.78, -0.58, "RoboSched Makespan\n(Tail Idle < 2%)", ha="center", va="top", fontsize=7.9, fontweight="bold", color=C_TEAL)

    ax.set_yticks(range(4))
    ax.set_yticklabels(gpus, fontsize=8.6)
    ax.invert_yaxis()
    ax.set_xlim(0, 10.2)
    ax.set_ylim(3.7, -0.75)
    ax.set_xlabel("Wall-Clock Time (same scale as Panel A)")
    ax.grid(axis="x", linestyle="--", color="#E2E8F0", linewidth=0.7)

    fig.suptitle(
        "RoboSched: Closing the Gap Between Fast Simulators and Heterogeneous Multi-GPU Embodied Evaluation",
        fontsize=12.6,
        fontweight="bold",
        y=1.04,
    )
    fig.savefig(OUT_DIR / "fig0_method_teaser.png")
    fig.savefig(OUT_DIR / "fig0_method_teaser.pdf")
    plt.close(fig)
    print(f"Saved {OUT_DIR / 'fig0_method_teaser.png'} and .pdf")


if __name__ == "__main__":
    main()
