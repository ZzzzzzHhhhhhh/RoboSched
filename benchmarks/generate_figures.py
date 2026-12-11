#!/usr/bin/env python3
"""Generate publication-quality figures for RoboSched benchmarks.

Run:
  uv run --with matplotlib --with numpy python3 benchmarks/generate_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "benchmarks" / "results_summary.json"
OUT_DIR = ROOT / "docs" / "figures"

# Clean, colorblind-safe palette (Okabe-Ito inspired)
C_GRAY = "#8C96A0"
C_SLATE = "#5B6B7C"
C_AMBER = "#E69F00"
C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_RED = "#D55E00"
C_PURPLE = "#6A5ACD"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": "#E5E7EB",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "axes.titlesize": 11.2,
    "axes.labelsize": 10.2,
    "legend.fontsize": 9.0,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def load_data() -> dict:
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))


def save_dual(fig: plt.Figure, stem: str) -> None:
    """Export both 300-DPI PNG (for README/web) and vector PDF (for LaTeX/ICCV)."""
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def wilson_ci_pct(successes: int, total: int, z: float = 1.959964) -> tuple[float, float, float]:
    """Return (pct, err_low_pct, err_high_pct) for a 95% Wilson score CI."""
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = z * np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total) / denom
    lo = max(0.0, center - half) * 100.0
    hi = min(1.0, center + half) * 100.0
    pct = p * 100.0
    return pct, max(0.0, pct - lo), max(0.0, hi - pct)


def fig1_multi_model_multi_sim(d: dict) -> None:
    mm = d["multi_model_multi_sim"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), gridspec_kw={"wspace": 0.28})

    # Panel A: GR00T-N1.7 on 4x RTX 4090 (Suite A, same K=4/2/2/1)
    ax = axes[0]
    rows = mm["groot_4x4090_suite_a_60ep"]
    xs = np.arange(len(rows))
    vals = [r["makespan_s"] for r in rows]
    bars = ax.bar(xs, vals, width=0.52, color=[C_GRAY, C_BLUE], edgecolor="white", linewidth=1.2)
    ax.set_xticks(xs)
    ax.set_xticklabels([r["label"] for r in rows])
    ax.set_ylabel("Makespan (s)  [lower is better]")
    ax.set_title("A. GR00T-N1.7 + LIBERO\n(4x RTX 4090, K=4/2/2/1, 60 ep)", fontweight="bold", pad=10)
    ax.set_ylim(0, max(vals) * 1.24)
    for idx, (b, r) in enumerate(zip(bars, rows)):
        sp = vals[0] / r["makespan_s"]
        tag = f"{r['makespan_s']:.1f}s\nidle={r['tail_idle_pct']:.0f}%" if idx == 0 else f"{r['makespan_s']:.1f}s ({sp:.2f}x)\nidle={r['tail_idle_pct']:.1f}%"
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 6, tag, ha="center", va="bottom",
                fontsize=9.2, fontweight="bold" if idx == 1 else "normal", color=C_BLUE if idx == 1 else "#333")

    # Panel B: 3.64B Pi0.5 on 4x A100-80G
    ax = axes[1]
    rows = mm["pi05_4xa100_60ep"]
    xs = np.arange(len(rows))
    vals = [r["makespan_s"] for r in rows]
    colors = [C_GRAY, C_AMBER, C_BLUE, C_TEAL]
    bars = ax.bar(xs, vals, width=0.58, color=colors, edgecolor="white", linewidth=1.2)
    ax.set_xticks(xs)
    ax.set_xticklabels([r["label"] for r in rows], fontsize=8.8)
    ax.set_ylabel("Makespan (s)")
    ax.set_title("B. 3.64B Pi0.5 + LIBERO\n(4x A100-80G, 60 ep, 8xA100 500ep = 29.6x)", fontweight="bold", pad=10)
    ax.set_ylim(0, max(vals) * 1.26)
    for idx, (b, r) in enumerate(zip(bars, rows)):
        sp = vals[0] / r["makespan_s"]
        tag = f"{r['makespan_s']:.1f}s\nsw={r['switches']}" if idx == 0 else f"{r['makespan_s']:.1f}s\n{sp:.2f}x | sw={r['switches']}"
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 5, tag, ha="center", va="bottom",
                fontsize=8.3, fontweight="bold" if idx >= 2 else "normal", color="#111")

    # Panel C: OpenWAM + RoboCasa365 (3x Idle A100, ZERO RoboScope-Kit)
    ax = axes[2]
    rows = mm["robocasa365_openwam_3xidle_a100_24ep"]
    xs = np.arange(len(rows))
    vals = [r["makespan_s"] for r in rows]
    colors = [C_GRAY, C_AMBER, C_TEAL]
    bars = ax.bar(xs, vals, width=0.54, color=colors, edgecolor="white", linewidth=1.2)
    ax.set_xticks(xs)
    ax.set_xticklabels([r["label"] for r in rows])
    ax.set_ylabel("Makespan (s)")
    ax.set_title("C. OpenWAM + RoboCasa365 (persistent-cmd)\n(3x Idle A100, 0% contention, Zero RoboScope-Kit)", fontweight="bold", pad=10)
    ax.set_ylim(0, max(vals) * 1.26)
    for idx, (b, r) in enumerate(zip(bars, rows)):
        sp = vals[0] / r["makespan_s"]
        tag = (
            f"{r['makespan_s']:.1f}s\nidle={r['tail_idle_pct']:.1f}% | sw={r['switches']}"
            if idx == 0
            else f"{r['makespan_s']:.1f}s ({sp:.2f}x)\nidle={r['tail_idle_pct']:.1f}% | sw={r['switches']}"
        )
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 8, tag, ha="center", va="bottom",
                fontsize=8.5, fontweight="bold" if idx == 2 else "normal", color=C_TEAL if idx == 2 else "#222")

    fig.suptitle("RoboSched Multi-Model & Multi-Simulator Real-Cluster Evaluation", fontsize=13.5, fontweight="bold", y=1.04)
    save_dual(fig, "fig1_multi_model_multi_sim")


def fig2_scaling_real_and_256gpu(d: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.7), gridspec_kw={"wspace": 0.30})

    # Panel A: Real A100 strong scaling (1 -> 2 -> 4 -> 8 GPUs)
    ax = axes[0]
    sc = d["strong_scaling_a100_groot_200ep"]
    gpus = [r["gpus"] for r in sc]
    sps = [r["steps_per_s"] for r in sc]
    ideal = [sps[0] * g for g in gpus]
    ax.plot(gpus, ideal, "--", color="#9CA3AF", linewidth=1.6, label="Ideal linear scaling")
    ax.plot(gpus, sps, "-o", color=C_BLUE, linewidth=2.4, markersize=7.5, label="200 ep (cold pilot)")
    # Highlight 500-ep 8xA100 steady-state points
    full = d["a100_8gpu_500ep_full"]
    ax.scatter([8, 8], [full["groot_native"]["steps_per_s"], full["groot_smooth_2p0x"]["steps_per_s"]],
               color=C_TEAL, s=85, zorder=5, marker="D", label="500 ep (steady-state)")
    ax.annotate("500 ep smooth: 407.6 st/s\n(6.44x = 80.5% eff.)", xy=(7.88, 407.58), xytext=(1.2, 435),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2), fontsize=8.4, fontweight="bold", color=C_TEAL)
    ax.annotate("500 ep native: 349.0 st/s", xy=(7.88, 349.0), xytext=(1.2, 345),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2), fontsize=8.3, color=C_TEAL)
    for g, y in zip(gpus, sps):
        off_y = -18 if g == 8 else 10
        ax.annotate(f"{y:.0f}", (g, y), textcoords="offset points", xytext=(0, off_y), ha="center", fontsize=8.8, color=C_BLUE, fontweight="bold")
    ax.set_xticks(gpus)
    ax.set_xlabel("Number of NVIDIA A100-80G GPUs")
    ax.set_ylabel("Aggregate Throughput (env steps/s)")
    ax.set_title("A. Real Hardware Strong Scaling\n(1 -> 8x A100, GR00T-N1.7)", fontweight="bold", pad=10)
    ax.set_ylim(0, 545)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.4)

    # Panel B: 8x A100 4-way Scheduler Comparison (200 ep)
    ax = axes[1]
    rows = d["a100_8gpu_4way_groot_200ep"]
    xs = np.arange(len(rows))
    vals = [r["makespan_s"] for r in rows]
    colors = [C_GRAY, C_AMBER, C_BLUE, C_TEAL]
    bars = ax.bar(xs, vals, width=0.58, color=colors, edgecolor="white", linewidth=1.2)
    ax.set_xticks(xs)
    ax.set_xticklabels([r["label"] for r in rows], fontsize=8.8)
    ax.set_ylabel("Makespan (s)")
    ax.set_title("B. 8x A100 4-Way Comparison\n(GR00T-N1.7, libero_goal, 200 ep)", fontweight="bold", pad=10)
    ax.set_ylim(0, max(vals) * 1.26)
    for idx, (b, r) in enumerate(zip(bars, rows)):
        sp = vals[0] / r["makespan_s"]
        tag = f"{r['makespan_s']:.1f}s\nidle={r['tail_idle_pct']:.1f}%\nsw={r['switches']}" if idx == 0 else f"{r['makespan_s']:.1f}s ({sp:.2f}x)\nidle={r['tail_idle_pct']:.1f}%\nsw={r['switches']}"
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 3, tag, ha="center", va="bottom",
                fontsize=7.8, fontweight="bold" if idx >= 2 else "normal")

    # Panel C: Calibrated 4 -> 256 Heterogeneous GPU Scaling
    ax = axes[2]
    cal = d["calibrated_scaling_4_to_256"]
    xs = np.arange(len(cal))
    w = 0.20
    ax.bar(xs - 1.5 * w, [r["modulo_s"] for r in cal], width=w, color=C_GRAY, label="modulo")
    ax.bar(xs - 0.5 * w, [r["heft_s"] for r in cal], width=w, color=C_SLATE, label="HEFT")
    ax.bar(xs + 0.5 * w, [r["central_fifo_s"] for r in cal], width=w, color=C_AMBER, label="central_fifo")
    bars_rs = ax.bar(xs + 1.5 * w, [r["robosched_s"] for r in cal], width=w, color=C_TEAL, label="RoboSched")
    for b, r in zip(bars_rs, cal):
        ax.text(b.get_x() + b.get_width() / 2 + 0.04, b.get_height() * 1.12, f"{r['speedup']:.1f}x", ha="center", va="bottom",
                fontsize=7.6, fontweight="bold", color=C_TEAL, rotation=0)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{r['gpus']} GPUs\n({r['episodes']} ep)" for r in cal], fontsize=8.3)
    ax.set_ylabel("Makespan (s)  [log scale]")
    ax.set_yscale("log")
    ax.set_ylim(80, 9000)
    ax.set_title("C. Large-Scale Heterogeneous Replay\n(4 -> 256 GPUs, up to 10,240 ep)", fontweight="bold", pad=10)
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92, fontsize=8.2)

    fig.suptitle("Strong Scaling Across Real A100 Hardware & Calibrated 256-GPU Heterogeneous Clusters", fontsize=13.2, fontweight="bold", y=1.04)
    save_dual(fig, "fig2_scaling_real_and_256gpu")


def fig3_ablation_and_bias_audit(d: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.7), gridspec_kw={"wspace": 0.30})

    # Panel A: 3-Repeat Controlled Ablation (mean +/- std)
    ax = axes[0]
    rows = d["controlled_ablation_3rep_4xa100"]
    xs = np.arange(len(rows))
    means = [r["makespan_mean"] for r in rows]
    stds = [r["makespan_std"] for r in rows]
    colors = [C_GRAY, C_SLATE, C_AMBER, C_BLUE, C_TEAL]
    bars = ax.bar(xs, means, yerr=stds, capsize=4, width=0.58, color=colors,
                  edgecolor="white", linewidth=1.1, error_kw={"elinewidth": 1.3, "ecolor": "#222"})
    ax.set_xticks(xs)
    ax.set_xticklabels([r["label"] for r in rows], fontsize=8.2)
    ax.set_ylabel("Makespan (s)  [mean ± std, n=3]")
    ax.set_title("A. 3-Repeat Controlled Ablation\n(4x A100, K=4/2/2/1, 900 real ep)", fontweight="bold", pad=10)
    ax.set_ylim(0, 165)
    for idx, (b, r) in enumerate(zip(bars, rows)):
        top = r["makespan_mean"] + r["makespan_std"]
        txt = f"{r['makespan_mean']:.1f}s\nidle={r['tail_idle_mean']:.1f}%\nsw={r['switches_mean']:.0f}"
        ax.text(b.get_x() + b.get_width() / 2, top + 3.5, txt, ha="center", va="bottom",
                fontsize=7.6, fontweight="bold" if idx >= 3 else "normal")

    # Panel B: 4x Contended A100 Full-Stack Ablation (4.17x)
    ax = axes[1]
    rows = d["contended_4xa100_ablation_100ep"]
    xs = np.arange(len(rows))
    vals = [r["makespan_s"] for r in rows]
    colors = [C_GRAY, C_BLUE, C_PURPLE, C_TEAL]
    bars = ax.bar(xs, vals, width=0.56, color=colors, edgecolor="white", linewidth=1.2)
    ax.set_xticks(xs)
    ax.set_xticklabels([r["label"] for r in rows], fontsize=8.5)
    ax.set_ylabel("Makespan (s)")
    ax.set_title("B. Shared Contended A100 Stack\n(4x A100 w/ 4.1x contention, 100 ep)", fontweight="bold", pad=10)
    ax.set_ylim(0, max(vals) * 1.24)
    for idx, (b, r) in enumerate(zip(bars, rows)):
        txt = f"{r['makespan_s']:.1f}s\n({r['speedup']:.2f}x)\nSR={r['sr_pct']:.0f}%"
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 7, txt, ha="center", va="bottom",
                fontsize=8.3, fontweight="bold" if idx == 3 else "normal", color=C_TEAL if idx == 3 else "#222")

    # Panel C: Speculative Selection-Bias Audit (4,000 stochastic trials)
    ax = axes[2]
    ba = d["selection_bias_audit_4000_trials"]
    labels = ["Ground-Truth\nNo Speculation", "LATE / Naive\nFirst-to-Finish", "RoboSched\nseed_coupled"]
    vals = [ba["true_sr_pct"], ba["late_unsafe_race_sr_pct"], ba["robosched_seed_coupled_sr_pct"]]
    colors = [C_SLATE, C_RED, C_TEAL]
    bars = ax.bar(np.arange(3), vals, width=0.50, color=colors, edgecolor="white", linewidth=1.2)
    ax.axhline(ba["true_sr_pct"], linestyle="--", color="#374151", linewidth=1.2, zorder=2)
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylabel("Reported Success Rate (%)")
    ax.set_title("C. Speculative Selection-Bias Audit\n(4,000 Stochastic Bimodal Trials)", fontweight="bold", pad=10)
    ax.set_ylim(0, 104)
    tags = [
        f"{vals[0]:.2f}%\n(true SR)",
        f"{vals[1]:.2f}%\n(inflated!)",
        f"{vals[2]:.2f}%\n(exact parity)",
    ]
    for idx, (b, t) in enumerate(zip(bars, tags)):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.2, t, ha="center", va="bottom",
                fontsize=8.6, fontweight="bold", color=colors[idx])
    # Draw clean double-headed arrow from true SR dashed line to LATE bar top
    ax.annotate(
        "",
        xy=(1.31, vals[1]),
        xytext=(1.31, vals[0]),
        arrowprops=dict(arrowstyle="<->", color=C_RED, lw=1.4),
    )
    ax.text(1.36, (vals[0] + vals[1]) / 2.0, "Selection\nbias", va="center", ha="left",
            fontsize=7.8, fontweight="bold", color=C_RED)

    fig.suptitle("Ablation Study (Mean ± Std), Contended-GPU Stack Gains & Zero-Bias Speculation Audit", fontsize=13.2, fontweight="bold", y=1.04)
    save_dual(fig, "fig3_ablation_and_bias_audit")


def fig4_microbatch_and_sweep(d: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6), gridspec_kw={"wspace": 0.32})

    # Panel A: Native act_batch throughput scaling (GR00T & Pi0.5)
    ax = axes[0]
    mb_pi = d["microbatch_curves"]["pi05_a100_80g"]
    mb_gr = d["microbatch_curves"]["groot_rtx4090"]
    bs = [r["batch_size"] for r in mb_pi]
    pi_sp = [r["steps_per_s"] / mb_pi[0]["steps_per_s"] for r in mb_pi]
    gr_sp = [r["steps_per_s"] / mb_gr[0]["steps_per_s"] for r in mb_gr]

    ax.plot(bs, gr_sp, "-o", color=C_BLUE, linewidth=2.4, markersize=7.5, label="GR00T-N1.7 (RTX 4090: 69 -> 269 st/s)")
    ax.plot(bs, pi_sp, "-s", color=C_TEAL, linewidth=2.4, markersize=7.5, label="3.64B Pi0.5 (A100-80G: 12.3 -> 44.0 st/s)")
    for b, g_y, p_y, p_row in zip(bs, gr_sp, pi_sp, mb_pi):
        if b == 1:
            ax.annotate(f"1.00x (B=1 base, {p_row['vram_gib']:.1f}G)", (b, p_y),
                        textcoords="offset points", xytext=(8, -16), ha="left", fontsize=8.0, color="#374151", fontweight="bold")
        elif b == 2:
            ax.annotate(f"{g_y:.2f}x", (b, g_y), textcoords="offset points", xytext=(-6, 10), ha="center", fontsize=8.4, fontweight="bold", color=C_BLUE)
            ax.annotate(f"{p_y:.2f}x ({p_row['vram_gib']:.1f}G)", (b, p_y), textcoords="offset points", xytext=(14, -18), ha="left", fontsize=8.0, color=C_TEAL)
        else:
            ax.annotate(f"{g_y:.2f}x", (b, g_y), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.4, fontweight="bold", color=C_BLUE)
            ax.annotate(f"{p_y:.2f}x\n({p_row['vram_gib']:.1f}G)", (b, p_y), textcoords="offset points", xytext=(0, -24), ha="center", fontsize=8.0, color=C_TEAL)
    ax.set_xticks(bs)
    ax.set_xticklabels([f"B={b}" for b in bs])
    ax.set_xlabel("Micro-Batch Size (B)")
    ax.set_ylabel("Single-GPU Throughput Speedup vs B=1")
    ax.set_title("A. Native act_batch GPU Efficiency\n(Minimal +1.4 GiB VRAM at B=8)", fontweight="bold", pad=10)
    ax.set_xlim(0.6, 8.7)
    ax.set_ylim(0.35, 4.75)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.0)

    # Panel B: Calibrated 6-Ckpt (3,000-ep) Sweep Comparison
    ax = axes[1]
    sw = d["sweep_calibrated_6ckpt_3000ep"]
    xs = np.arange(len(sw))
    vals = [r["time_s"] / 60.0 for r in sw]
    colors = [C_GRAY, C_SLATE, C_BLUE, C_TEAL]
    bars = ax.bar(xs, vals, width=0.56, color=colors, edgecolor="white", linewidth=1.2)
    ax.set_xticks(xs)
    ax.set_xticklabels([r["label"] for r in sw], fontsize=8.8)
    ax.set_ylabel("Total Sweep Wall Time (min)")
    ax.set_title("B. 6-Checkpoint Sweep (3,000 ep)\n(Barrier-Free Continuous + SAVI)", fontweight="bold", pad=10)
    ax.set_ylim(0, max(vals) * 1.24)
    for idx, (b, r, m) in enumerate(zip(bars, sw, vals)):
        extra = f"\n(-{100-r['ep_pct']:.0f}% ep)" if r["ep_pct"] < 100 else ""
        txt = f"{m:.1f} min\n({r['speedup']:.2f}x){extra}"
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 3, txt, ha="center", va="bottom",
                fontsize=8.3, fontweight="bold" if idx >= 2 else "normal", color=C_TEAL if idx == 3 else "#222")

    # Panel C: Real 4-Ckpt 3.64B Pi0.5 Sweep on 8x A100-80G
    ax = axes[2]
    p4 = d["pi05_real_4ckpt_sweep_8xa100"]
    xs = np.arange(len(p4))
    vals = [r["makespan_s"] for r in p4]
    colors = [C_BLUE if r["mode"] == "cold" else C_TEAL for r in p4]
    bars = ax.bar(xs, vals, width=0.54, color=colors, edgecolor="white", linewidth=1.2)
    ax.set_xticks(xs)
    ax.set_xticklabels([r["ckpt"] for r in p4], fontsize=8.6)
    ax.set_ylabel("Makespan per 100-ep Checkpoint (s)")
    ax.set_title("C. Real 4-Ckpt 3.64B Pi0.5 Sweep\n(8x A100, Ckpts 2-4 Warm pilot=0.0s)", fontweight="bold", pad=10)
    ax.set_ylim(0, 195)
    for b, r in zip(bars, p4):
        tag = f"{r['makespan_s']:.1f}s\nSR={r['sr_pct']:.0f}%\n({r['mode']})"
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 4, tag, ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    fig.suptitle("Micro-Batch Throughput Pareto & Multi-Checkpoint Sweep Acceleration", fontsize=13.2, fontweight="bold", y=1.04)
    save_dual(fig, "fig4_microbatch_and_sweep")


def fig5_cross_host_and_sr_parity(d: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.0), gridspec_kw={"wspace": 0.28, "width_ratios": [1.18, 1.0]})

    # Panel A: Exact Same-SHA256 Cross-Host 8x A100 Per-GPU Completion
    ax = axes[0]
    xh = d["cross_host_8xa100_same_sha256"]
    nodes_rs = xh["robosched_fast_500ep"]["per_node"]
    nodes_mod = xh["modulo_200ep"]["per_node"]
    ys = np.arange(len(nodes_rs))
    # Normalize as % of makespan so both 200ep modulo and 500ep RoboSched sit cleanly on [0, 100%]
    mod_mk = xh["modulo_200ep"]["makespan_s"]
    rs_mk = xh["robosched_fast_500ep"]["makespan_s"]
    mod_pct = [n["finish_s"] / mod_mk * 100.0 for n in nodes_mod]
    rs_pct = [n["finish_s"] / rs_mk * 100.0 for n in nodes_rs]

    h = 0.36
    b1 = ax.barh(ys + h / 2, mod_pct, height=h, color=C_GRAY, alpha=0.88, label=f"Cross-Host modulo (200 ep, tail_idle=11.9%)")
    b2 = ax.barh(ys - h / 2, rs_pct, height=h, color=C_TEAL, label=f"Cross-Host RoboSched (500 ep, tail_idle=1.04%, 17.5x vs serial)")
    ax.axvline(100.0, linestyle="--", color="#374151", linewidth=1.1)
    for bar, n in zip(b2, nodes_rs):
        ax.text(bar.get_width() + 1.2, bar.get_y() + bar.get_height() / 2,
                f"{n['finish_s']:.1f}s ({n['ep']} ep)", va="center", ha="left", fontsize=8.2, fontweight="bold", color=C_TEAL)
    for bar, n in zip(b1, nodes_mod):
        ax.text(bar.get_width() + 1.2, bar.get_y() + bar.get_height() / 2,
                f"{n['finish_s']:.1f}s ({n['ep']} ep)", va="center", ha="left", fontsize=7.9, color="#555")

    ax.set_yticks(ys)
    ax.set_yticklabels([n["node"] for n in nodes_rs], fontsize=9.0)
    ax.invert_yaxis()
    ax.set_xlabel("GPU Active Completion (% of Each Run's Makespan)")
    ax.set_xlim(0, 148)
    ax.set_title("A. Same-SHA256 Cross-Host 8x A100 (Site A + Site B)\n(Normalized Makespan, Dual SSH Tunnel, 0.44 ms RPC)", fontweight="bold", pad=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=1, frameon=True, framealpha=0.95, fontsize=8.4)

    # Panel B: Canonical SR Parity across 2,500+ Real Episodes with 95% Wilson CIs + z-test p-values
    ax = axes[1]
    groups = [
        (
            "GR00T-N1.7\nnative (500 ep)",
            "p = 0.24–0.90 (n.s.)",
            [
                ("Official Serial", 464, 500, C_GRAY),
                ("RoboSched 4xA100", 471, 500, C_BLUE),
                ("RoboSched 8xA100", 465, 500, C_PURPLE),
                ("Cross-Host 8xA100", 473, 500, C_TEAL),
            ],
        ),
        (
            "GR00T-N1.7\nsmooth (500 ep)",
            "p = 0.09 (n.s.)",
            [
                ("Official Serial", 382, 500, C_GRAY),
                ("RoboSched 8xA100", 404, 500, C_PURPLE),
            ],
        ),
        (
            "Pi0.5 3.64B\nLIBERO-Goal",
            "p = 0.96 (n.s.)",
            [
                ("Strict B=1 (n=60)", 44, 60, C_GRAY),
                ("Fast 4xA100 (n=60)", 45, 60, C_BLUE),
                ("Fast 8xA100 (n=500)", 368, 500, C_TEAL),
            ],
        ),
    ]
    x_centers = []
    cur_x = 0.0
    legend_seen = {}
    for g_label, p_note, entries in groups:
        xs = np.arange(len(entries)) * 0.90 + cur_x
        x_centers.append((float(np.mean(xs)), g_label))
        group_hi = 0.0
        for x, (lbl, succ, tot, col) in zip(xs, entries):
            pct, err_lo, err_hi = wilson_ci_pct(succ, tot)
            short_lbl = (
                "Serial / Strict B=1 Baseline" if col == C_GRAY
                else ("RoboSched 4x A100" if col == C_BLUE else ("RoboSched 8x A100" if col == C_PURPLE else "RoboSched Cross-Host / 8xA100 500ep"))
            )
            ax.bar(x, pct, width=0.72, color=col, edgecolor="white", linewidth=1.1,
                   yerr=[[err_lo], [err_hi]], capsize=3.2,
                   error_kw={"elinewidth": 1.1, "ecolor": "#1F2937"},
                   label=short_lbl if short_lbl not in legend_seen else None)
            legend_seen[short_lbl] = True
            top_y = pct + err_hi
            group_hi = max(group_hi, top_y)
            ax.text(x, top_y + 1.0, f"{pct:.1f}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold")
        ax.text(float(np.mean(xs)), group_hi + 4.8, p_note, ha="center", va="bottom",
                fontsize=7.8, style="italic", color="#374151",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#F3F4F6", edgecolor="#D1D5DB", lw=0.7))
        cur_x = xs[-1] + 1.65

    ax.set_xticks([c[0] for c in x_centers])
    ax.set_xticklabels([c[1] for c in x_centers], fontsize=8.8)
    ax.set_ylabel("Canonical Success Rate (% ± 95% Wilson CI)")
    ax.set_ylim(55, 110)
    ax.set_title("B. Canonical SR Parity Verification\n(95% Wilson CI & Two-Proportion z-Test)", fontweight="bold", pad=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=True, framealpha=0.95, fontsize=7.9)

    fig.suptitle("Exact Same-Checkpoint Cross-Cluster Balance & End-to-End Accuracy Parity", fontsize=13.2, fontweight="bold", y=1.03)
    save_dual(fig, "fig5_cross_host_and_sr_parity")


def fig6_wave2_systems_validation(d: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), gridspec_kw={"wspace": 0.34})

    # Panel A: Real 8x A100 3.64B Pi0.5 Continuous Sweep & SAVI v2 (800 planned ep)
    ax = axes[0]
    savi_d = d["real_8xa100_pi05_continuous_savi_800ep"]["methods"]
    xs = np.arange(len(savi_d))
    vals = [r["makespan_s"] / 60.0 for r in savi_d]
    base_s = savi_d[0]["makespan_s"]
    palette = [C_SLATE, C_AMBER, C_BLUE, C_TEAL][: len(savi_d)]
    bars = ax.bar(xs, vals, width=0.58, color=palette, edgecolor="white", linewidth=1.2)
    ax.set_xticks(xs)
    ax.set_xticklabels([r["label"] for r in savi_d], fontsize=7.9)
    ax.set_ylabel("Sweep Makespan (min)  [lower is better]")
    ax.set_title("A. Real 8x A100 3.64B Pi0.5 4-Ckpt Sweep\n(Warm Pool + Partitioned SAVI v2, alpha=0.05)", fontweight="bold", pad=10)
    ax.set_ylim(0, max(vals) * 1.32)
    for idx, (b, r, m) in enumerate(zip(bars, savi_d, vals)):
        sp = base_s / r["makespan_s"]
        pr_str = f"\n-{r['pruned_items']} ep" if r.get("pruned_items", 0) > 0 else "\n800 ep"
        txt = (
            f"{m:.1f}m\nsw={r['ckpt_switches']}{pr_str}"
            if idx == 0
            else f"{m:.1f}m\n({sp:.2f}x)\nsw={r['ckpt_switches']}{pr_str}"
        )
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.35, txt, ha="center", va="bottom",
                fontsize=7.5, fontweight="bold" if idx == len(savi_d) - 1 else "normal",
                color=palette[idx] if idx == len(savi_d) - 1 else "#1F2937")

    # Panel B: Real 4x A100 --elastic-gpu Closed-Loop NVML Telemetry Trace
    ax = axes[1]
    el = d["elastic_gpu_shared_cluster_4xa100_160ep"]
    tr = el["elastic_v2_g0_trace"]
    ts = [p["t_s"] for p in tr]
    ks = [p["k"] for p in tr]
    vram = [p["gpu_free_gib"] for p in tr]

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(C_RED)
    ax2.spines["right"].set_linewidth(0.9)

    # Shade OOM cliff (< 5 GiB free where static K=8 OOM'd)
    ax2.axhspan(0, 5.0, color=C_RED, alpha=0.10, zorder=0)
    ax2.text(3.0, 0.9, "Static K=8 OOM zone (<5 GiB)", fontsize=7.6, color=C_RED, fontweight="bold")

    l1 = ax.step(ts, ks, where="post", color=C_BLUE, linewidth=2.4, label="Active Concurrency K_0(t)", zorder=4)
    l2 = ax2.plot(ts, vram, "-o", color=C_RED, linewidth=1.8, markersize=4.2, alpha=0.90, label="GPU 0 Free VRAM (GiB)", zorder=3)

    ax.set_xlabel("Elapsed Time (s)")
    ax.set_ylabel("GPU 0 Active Concurrency K_0(t)", color=C_BLUE)
    ax2.set_ylabel("Measured Free VRAM (GiB)", color=C_RED)
    ax.tick_params(axis="y", colors=C_BLUE)
    ax2.tick_params(axis="y", colors=C_RED)
    ax.set_xlim(0, 118)
    ax.set_ylim(0, 9.8)
    ax.set_yticks([1, 2, 4, 6, 8])
    ax2.set_ylim(0, 26)
    ax.set_title("B. Real Shared-GPU --elastic-gpu Control\n(4x A100 Co-Tenant Hog, Zero OOM, 3.1% Idle)", fontweight="bold", pad=10)

    ax.text(
        0.50, 0.96,
        "Wall: 145.7s (fastest) | Idle: 3.1% vs FIFO 8.2% / mod 22.6%",
        transform=ax.transAxes, ha="center", va="top", fontsize=7.3, fontweight="bold",
        color="#1F2937",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0FDF4", edgecolor=C_TEAL, lw=0.8),
    )
    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc="upper center", bbox_to_anchor=(0.50, -0.16), ncol=2, frameon=True, framealpha=0.95, fontsize=7.6)

    # Panel C: Full LIBERO 4-Suite Scale (2,000 Real Episodes on 5x RTX 4090-48G)
    ax = axes[2]
    l4 = d["libero_4suites_full_2000ep_5x4090"]
    xs = np.arange(len(l4))
    mks = [r["makespan_s"] for r in l4]
    bars = ax.bar(xs, mks, width=0.54, color=[C_BLUE, C_BLUE, C_BLUE, C_TEAL], edgecolor="white", linewidth=1.2)
    ax.set_xticks(xs)
    ax.set_xticklabels([r["suite"].replace("libero_", "LIBERO\n") for r in l4], fontsize=8.8)
    ax.set_ylabel("500-Episode Suite Makespan (s)")
    ax.set_title("C. Full LIBERO 4-Suite Benchmark (2,000 ep)\n(5x RTX 4090-48G, 17.6 min Total, 1.3% Mean Idle)", fontweight="bold", pad=10)
    ax.set_ylim(0, max(mks) * 1.28)
    for b, r in zip(bars, l4):
        txt = f"{r['makespan_s']:.0f}s\nSR={r['sr_pct']:.1f}%\nidle={r['tail_idle_pct']:.1f}%"
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 8, txt, ha="center", va="bottom",
                fontsize=7.9, fontweight="bold", color="#1F2937")
    ax.text(
        0.04, 0.94,
        "2,000 / 2,000 verified\nAvg SR: 96.3% | 236–363 st/s",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.9, fontweight="bold",
        color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F0FDF4", edgecolor=C_TEAL, lw=0.8),
    )

    fig.suptitle("Wave 2 Real-Cluster Systems Validation: SAVI v2 Pruning, Elastic VRAM Control & 4-Suite Scale", fontsize=13.2, fontweight="bold", y=1.04)
    save_dual(fig, "fig6_wave2_systems_validation")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = load_data()
    fig1_multi_model_multi_sim(d)
    fig2_scaling_real_and_256gpu(d)
    fig3_ablation_and_bias_audit(d)
    fig4_microbatch_and_sweep(d)
    fig5_cross_host_and_sr_parity(d)
    fig6_wave2_systems_validation(d)
    print(f"Generated 6 publication figures (PNG + PDF) in {OUT_DIR}:")
    for p in sorted(OUT_DIR.glob("*.png")):
        print(f"  {p.name} ({p.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
