"""Publication-ready HTML/SVG Visual Report & LaTeX Booktabs Table Exporter.

Zero external dependencies: renders crisp standalone SVG Gantt timelines, active
concurrency / batch-collapse B(t) curves, per-task bimodal step-length histograms,
and multi-run comparison tables directly from RoboSched run directories.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_timeline(run_dir: Path) -> list[dict[str, Any]]:
    p = run_dir / "timeline.jsonl"
    if not p.is_file():
        return []
    events: list[dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            events.append(json.loads(s))
        except json.JSONDecodeError:
            continue
    return events


def _svg_gantt(summary: dict[str, Any]) -> str:
    per_node = sorted(summary.get("per_node", {}).items())
    mk = max(1e-6, float(summary.get("makespan_s", 1.0)))
    row_h = 30
    pad_l = 135
    pad_r = 140
    chart_w = 540
    total_w = pad_l + chart_w + pad_r
    total_h = 46 + max(1, len(per_node)) * row_h + 24

    parts = [
        f'<svg viewBox="0 0 {total_w} {total_h}" width="100%" style="max-width:{total_w}px;font-family:system-ui,sans-serif;">',
        '<rect x="0" y="0" width="100%" height="100%" fill="#ffffff" rx="6"/>',
        f'<text x="{pad_l}" y="22" font-size="13" font-weight="600" fill="#1f2937">'
        f'Node Execution Gantt — {html.escape(str(summary.get("policy")))} '
        f'(makespan={mk:.2f}s, tail idle={float(summary.get("tail_idle_ratio", 0.0))*100:.1f}%)</text>',
    ]

    for idx, (nid, info) in enumerate(per_node):
        y = 38 + idx * row_h
        fin = max(0.0, float(info.get("finish_s", 0.0)))
        w_active = max(2.0, min(chart_w, (fin / mk) * chart_w))
        w_idle = max(0.0, chart_w - w_active)
        status = str(info.get("status", "alive"))
        bar_color = "#2563eb" if status == "alive" else ("#d97706" if status == "draining" else "#dc2626")

        label = f"{nid} (K={info.get('concurrency', 1)})"
        parts.append(
            f'<text x="{pad_l - 8}" y="{y + 16}" font-size="11" text-anchor="end" fill="#374151">'
            f'{html.escape(label)}</text>'
        )
        parts.append(
            f'<rect x="{pad_l}" y="{y + 3}" width="{w_active:.1f}" height="18" rx="3" fill="{bar_color}"/>'
        )
        if w_idle > 1.0 and status != "dead":
            parts.append(
                f'<rect x="{pad_l + w_active:.1f}" y="{y + 3}" width="{w_idle:.1f}" height="18" '
                f'rx="2" fill="#fee2e2" stroke="#fca5a5" stroke-dasharray="3,2"/>'
            )
        meta = f"{fin:.1f}s | ep={info.get('completed_episodes', 0)} | st={info.get('steals_taken', 0)}"
        parts.append(
            f'<text x="{pad_l + chart_w + 8}" y="{y + 16}" font-size="10.5" fill="#4b5563">'
            f'{html.escape(meta)}</text>'
        )

    # Time axis ticks.
    axis_y = 38 + len(per_node) * row_h + 6
    parts.append(
        f'<line x1="{pad_l}" y1="{axis_y}" x2="{pad_l + chart_w}" y2="{axis_y}" stroke="#9ca3af" stroke-width="1"/>'
    )
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        tx = pad_l + frac * chart_w
        parts.append(
            f'<text x="{tx:.1f}" y="{axis_y + 14}" font-size="10" text-anchor="middle" fill="#6b7280">'
            f'{frac * mk:.1f}s</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_concurrency_curve(summary: dict[str, Any], events: list[dict[str, Any]]) -> str:
    """Plot total cluster active in-flight episodes over time (exposing tail batch collapse)."""
    mk = max(1e-6, float(summary.get("makespan_s", 1.0)))
    deltas: list[tuple[float, int]] = []
    for ev in events:
        et = ev.get("type")
        t = float(ev.get("t_s", 0.0))
        if et == "assign":
            cnt = int(ev.get("count", 1))
            deltas.append((t, cnt))
        elif et == "complete":
            deltas.append((t, -1))
    if not deltas:
        return "<p style='color:#6b7280;font-size:12px;'>No assign/complete timeline events recorded.</p>"

    deltas.sort(key=lambda pair: pair[0])
    pts: list[tuple[float, int]] = [(0.0, 0)]
    cur = 0
    for t, d in deltas:
        cur = max(0, cur + d)
        pts.append((min(mk, t), cur))
    pts.append((mk, 0))
    max_k = max(1, max(y for _, y in pts))

    w, h = 760, 200
    pad_l, pad_r, pad_t, pad_b = 54, 24, 30, 32
    cw = w - pad_l - pad_r
    ch = h - pad_t - pad_b

    poly: list[str] = []
    for t, y in pts:
        px = pad_l + (t / mk) * cw
        py = pad_t + ch - (y / max_k) * ch
        poly.append(f"{px:.1f},{py:.1f}")
    area_pts = f"{pad_l:.1f},{pad_t + ch:.1f} " + " ".join(poly) + f" {pad_l + cw:.1f},{pad_t + ch:.1f}"

    return "\n".join(
        [
            f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;font-family:system-ui,sans-serif;">',
            '<rect x="0" y="0" width="100%" height="100%" fill="#ffffff" rx="6"/>',
            f'<text x="{pad_l}" y="20" font-size="13" font-weight="600" fill="#1f2937">'
            f'Cluster Active In-Flight Concurrency / Effective Batch Occupancy (peak={max_k})</text>',
            f'<polygon points="{area_pts}" fill="#dbeafe" opacity="0.7"/>',
            f'<polyline points="{" ".join(poly)}" fill="none" stroke="#1d4ed8" stroke-width="2"/>',
            f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + ch}" stroke="#9ca3af"/>',
            f'<line x1="{pad_l}" y1="{pad_t + ch}" x2="{pad_l + cw}" y2="{pad_t + ch}" stroke="#9ca3af"/>',
            f'<text x="{pad_l - 8}" y="{pad_t + 6}" font-size="10" text-anchor="end" fill="#6b7280">{max_k}</text>',
            f'<text x="{pad_l - 8}" y="{pad_t + ch}" font-size="10" text-anchor="end" fill="#6b7280">0</text>',
            f'<text x="{pad_l}" y="{h - 8}" font-size="10" fill="#6b7280">0.0s</text>',
            f'<text x="{pad_l + cw}" y="{h - 8}" font-size="10" text-anchor="end" fill="#6b7280">{mk:.1f}s</text>',
            "</svg>",
        ]
    )


def _svg_step_histogram(records: list[dict[str, Any]]) -> str:
    """Plot bimodal episode step-length histogram (green=success, red=failure/timeout)."""
    if not records:
        return ""
    steps_all = [int(r.get("steps", 0)) for r in records]
    max_s = max(1, max(steps_all))
    bins = 16
    bin_w = max(1.0, max_s / bins)
    succ_bins = [0] * bins
    fail_bins = [0] * bins
    for r in records:
        st = int(r.get("steps", 0))
        b = min(bins - 1, int(st / bin_w))
        if r.get("success"):
            succ_bins[b] += 1
        else:
            fail_bins[b] += 1
    max_cnt = max(1, max(s + f for s, f in zip(succ_bins, fail_bins)))

    w, h = 760, 210
    pad_l, pad_r, pad_t, pad_b = 54, 24, 34, 34
    cw = w - pad_l - pad_r
    ch = h - pad_t - pad_b
    slot_w = cw / bins

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;font-family:system-ui,sans-serif;">',
        '<rect x="0" y="0" width="100%" height="100%" fill="#ffffff" rx="6"/>',
        f'<text x="{pad_l}" y="20" font-size="13" font-weight="600" fill="#1f2937">'
        f'Bimodal Rollout Step Distribution (Green = Success, Red = Timeout/Failure)</text>',
    ]
    for i in range(bins):
        x = pad_l + i * slot_w + 2
        bw = max(2.0, slot_w - 4)
        sh = (succ_bins[i] / max_cnt) * ch
        fh = (fail_bins[i] / max_cnt) * ch
        y_succ = pad_t + ch - sh
        y_fail = y_succ - fh
        if sh > 0:
            parts.append(f'<rect x="{x:.1f}" y="{y_succ:.1f}" width="{bw:.1f}" height="{sh:.1f}" fill="#16a34a" rx="1"/>')
        if fh > 0:
            parts.append(f'<rect x="{x:.1f}" y="{y_fail:.1f}" width="{bw:.1f}" height="{fh:.1f}" fill="#dc2626" rx="1"/>')
        if i % 3 == 0 or i == bins - 1:
            parts.append(
                f'<text x="{x + bw / 2:.1f}" y="{pad_t + ch + 15}" font-size="9.5" text-anchor="middle" fill="#6b7280">'
                f'{int(i * bin_w)}</text>'
            )
    parts.append(f'<line x1="{pad_l}" y1="{pad_t + ch}" x2="{pad_l + cw}" y2="{pad_t + ch}" stroke="#9ca3af"/>')
    parts.append(f'<text x="{pad_l - 8}" y="{pad_t + 8}" font-size="10" text-anchor="end" fill="#6b7280">{max_cnt}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def generate_html_report(
    run_dirs: list[Path],
    output_path: Path,
    *,
    baseline_dir: Path | None = None,
) -> Path:
    """Generate a standalone interactive HTML/SVG visual diagnostic report."""
    summaries: list[tuple[Path, dict[str, Any]]] = [
        (d, _load_json(Path(d) / "summary.json")) for d in run_dirs
    ]
    base_dir = baseline_dir or run_dirs[0]
    base_summary = _load_json(Path(base_dir) / "summary.json")
    base_mk = max(1e-6, float(base_summary.get("makespan_s", 1.0)))

    rows_html: list[str] = []
    sections_html: list[str] = []
    for d, s in summaries:
        mk = float(s.get("makespan_s", 0.0))
        sp = base_mk / max(1e-6, mk)
        ok = "PASS" if s.get("integrity", {}).get("coverage_verified") else "FAIL"
        rows_html.append(
            "<tr>"
            f"<td><b>{html.escape(d.name)}</b></td>"
            f"<td><code>{html.escape(str(s.get('policy')))}</code></td>"
            f"<td>{mk:.2f}s</td>"
            f"<td><b>{sp:.2f}&times;</b></td>"
            f"<td>{float(s.get('tail_idle_ratio', 0.0))*100:.1f}%</td>"
            f"<td>{float(s.get('load_imbalance_factor', 1.0)):.3f}&times;</td>"
            f"<td>{float(s.get('aggregate_steps_per_s', 0.0)):.1f}</td>"
            f"<td>{float(s.get('success_rate', 0.0))*100:.1f}%</td>"
            f"<td>{s.get('task_switches_total', 0)}</td>"
            f"<td>{s.get('pruned_items', 0)}</td>"
            f"<td>{ok}</td>"
            "</tr>"
        )
        events = _load_timeline(Path(d))
        rec_path = Path(d) / "records.json"
        records = _load_json(rec_path) if rec_path.is_file() else []
        sections_html.append(
            f"<div class='card'>"
            f"<h3>Run: {html.escape(d.name)} ({html.escape(str(s.get('policy')))} / "
            f"{html.escape(str(s.get('budget_mode', 'exact')))})</h3>"
            f"{_svg_gantt(s)}"
            f"<div style='height:12px;'></div>"
            f"{_svg_concurrency_curve(s, events)}"
            f"<div style='height:12px;'></div>"
            f"{_svg_step_histogram(records)}"
            f"</div>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>RoboSched Evaluation Diagnostic Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         background: #f3f4f6; color: #111827; margin: 0; padding: 24px; }}
  .wrap {{ max-width: 1080px; margin: 0 auto; }}
  h1 {{ font-size: 24px; margin: 0 0 8px 0; }}
  .sub {{ color: #4b5563; margin-bottom: 20px; font-size: 14px; }}
  .card {{ background: #ffffff; border-radius: 10px; padding: 18px 20px; margin-bottom: 18px;
           box-shadow: 0 1px 3px rgba(0,0,0,0.08); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #e5e7eb; }}
  th {{ background: #f9fafb; font-weight: 600; color: #374151; }}
  code {{ background: #f3f4f6; padding: 2px 5px; border-radius: 4px; font-size: 12px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>RoboSched Evaluation Report</h1>
  <div class="sub">Generated from {len(run_dirs)} run(s); speedup normalized to baseline <code>{html.escape(Path(base_dir).name)}</code>.</div>
  <div class="card">
    <h2>Summary Comparison</h2>
    <p>Success rates cover completed episodes. Compare speeds at equal budgets and check skipped counts.</p>
    <table>
      <thead>
        <tr>
          <th>Run</th><th>Policy</th><th>Makespan</th><th>Speedup</th><th>Tail Idle</th>
          <th>Imbalance</th><th>Steps/s</th><th>Success Rate</th><th>Switches</th><th>Skipped</th><th>Integrity</th>
        </tr>
      </thead>
      <tbody>
        {"".join(rows_html)}
      </tbody>
    </table>
  </div>
  {"".join(sections_html)}
</div>
</body>
</html>
"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(doc, encoding="utf-8")
    return output_path


def format_latex_table(
    run_dirs: list[Path],
    *,
    baseline_dir: Path | None = None,
    caption: str = "Distributed evaluation scheduling comparison.",
    label: str = "tab:robosched_main",
) -> str:
    """Export a publication-ready LaTeX booktabs table directly from RoboSched run directories."""
    summaries = [(Path(d), _load_json(Path(d) / "summary.json")) for d in run_dirs]
    base_dir = Path(baseline_dir) if baseline_dir else Path(run_dirs[0])
    base_mk = max(1e-6, float(_load_json(base_dir / "summary.json").get("makespan_s", 1.0)))
    best_mk = min(float(s.get("makespan_s", 1e9)) for _, s in summaries)

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Method & Makespan (s) $\downarrow$ & Speedup $\uparrow$ & Tail Idle (\%) $\downarrow$ & Imbal. $\downarrow$ & Steps/s $\uparrow$ & SR (\%) \\",
        r"\midrule",
    ]
    for d, s in summaries:
        name = str(d.name).replace("_", r"\_")
        mk = float(s.get("makespan_s", 0.0))
        sp = base_mk / max(1e-6, mk)
        idle = float(s.get("tail_idle_ratio", 0.0)) * 100.0
        imb = float(s.get("load_imbalance_factor", 1.0))
        rate = float(s.get("aggregate_steps_per_s", 0.0))
        sr = "--" if s.get("pruned_items") else f"{float(s.get('success_rate', 0.0))*100:.1f}"
        is_best = abs(mk - best_mk) <= 1e-6
        mk_s = rf"\textbf{{{mk:.1f}}}" if is_best else f"{mk:.1f}"
        sp_s = rf"\textbf{{{sp:.2f}$\times$}}" if is_best else f"{sp:.2f}$\\times$"
        lines.append(
            f"{name} & {mk_s} & {sp_s} & {idle:.1f} & {imb:.2f}$\\times$ & {rate:.1f} & {sr} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            rf"\caption{{{caption}}}",
            rf"\label{{{label}}}",
            r"\end{table}",
        ]
    )
    return "\n".join(lines)
