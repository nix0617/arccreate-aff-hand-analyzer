"""Zero-dependency static 2D SVG and standalone interactive HTML track handing visualizer."""

from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Literal

from aff_hand_analyzer.geometry import (
    BeatGrid,
    arc_xy_to_nxy,
    interpolate_arc_xy,
    tap_hold_to_nxy,
)
from aff_hand_analyzer.models import (
    AffChart,
    AnalysisReport,
    HandSide,
    IssueSeverity,
    NoteAssignment,
    SolvedPath,
)

# Visual constants
COL_WIDTH = 230
COL_HEIGHT = 540
COL_GAP = 28
PAD_LEFT = 28
PAD_RIGHT = 28
HEADER_HEIGHT = 64
PAD_BOTTOM = 30
NX_MIN = -2.2
NX_MAX = 2.2

COLOR_BG = "#020617"
COLOR_TRACK = "#0f172a"
COLOR_TRACK_LANE = "#1e293b"
COLOR_LEFT = "#0ea5e9"
COLOR_LEFT_LIGHT = "#38bdf8"
COLOR_RIGHT = "#fb7185"
COLOR_RIGHT_ARC = "#f43f5e"
COLOR_GREEN = "#22c55e"
COLOR_MF = "#f59e0b"
COLOR_TRACE = "#64748b"
COLOR_ERROR = "#ef4444"
COLOR_WARN = "#f59e0b"
COLOR_INFO = "#38bdf8"


def _esc(val: object) -> str:
    return html.escape(str(val), quote=True)


def _nx_to_x(nx: float, col_x0: float) -> float:
    ratio = (nx - NX_MIN) / (NX_MAX - NX_MIN)
    return col_x0 + 18.0 + ratio * (COL_WIDTH - 36.0)


def _t_to_y(t_ms: float, col_t0: int, ms_per_col: int) -> float:
    # Bottom-to-top time flow inside each column
    ratio = (t_ms - col_t0) / ms_per_col
    return HEADER_HEIGHT + COL_HEIGHT - ratio * COL_HEIGHT


def _finger_color(na: NoteAssignment) -> str:
    if na.is_multifinger:
        return COLOR_MF
    return COLOR_LEFT if na.hand == HandSide.L else COLOR_RIGHT


def _arc_stroke_color(color: int) -> str:
    if color == 0:
        return COLOR_LEFT_LIGHT
    if color == 1:
        return COLOR_RIGHT_ARC
    return COLOR_GREEN


def render_handing_svg(
    chart: AffChart,
    report: AnalysisReport,
    *,
    mode: Literal["charter", "player"] = "charter",
    ms_per_column: int = 4000,
) -> str:
    """Render a multi-column 2D track preview SVG with finger labels, trajectories, and issue bands."""
    if ms_per_column <= 0:
        ms_per_column = 4000

    path: SolvedPath | None = None
    if mode == "player" and report.player_paths:
        path = report.player_paths[0]
    elif report.charter_paths:
        path = report.charter_paths[0]
    elif report.player_paths:
        path = report.player_paths[0]

    ordered = path.ordered_assignments if path else []
    assign_by_id = path.assignments if path else {}
    beat_grid = BeatGrid(chart)

    # Determine timeline span
    timings: list[int] = [0]
    for na in ordered:
        timings.append(na.timing)
        timings.append(na.end_timing)
    for a in chart.arcs:
        timings.append(a.timing)
        timings.append(a.end_timing)
    t_min = min(timings) if timings else 0
    t_max = max(timings) if timings else ms_per_column
    start_col_t = (t_min // ms_per_column) * ms_per_column if t_min < 0 else 0
    end_col_t = max(start_col_t + ms_per_column, int(math.ceil((t_max + 250) / ms_per_column)) * ms_per_column)
    num_cols = max(1, (end_col_t - start_col_t) // ms_per_column)

    svg_w = PAD_LEFT + PAD_RIGHT + num_cols * COL_WIDTH + (num_cols - 1) * COL_GAP
    svg_h = HEADER_HEIGHT + COL_HEIGHT + PAD_BOTTOM

    mode_label = "譜師正攻 (Charter)" if (path and path.mode.value == "charter") else "玩家實戰 (Player)"
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{svg_w}" height="{svg_h}" '
        f'viewBox="0 0 {svg_w} {svg_h}" data-mode="{_esc(mode)}" '
        f'style="background:{COLOR_BG};font-family:system-ui,-apple-system,sans-serif;border-radius:10px;">',
        "<defs>",
        "  <style>",
        "    .lbl { font-size: 9px; font-weight: 700; text-anchor: middle; dominant-baseline: central; }",
        "    .bar-lbl { font-size: 9px; fill: #94a3b8; font-weight: 600; }",
        "    .iss-lbl { font-size: 8px; font-weight: 700; }",
        "    .legend-lbl { font-size: 11px; fill: #cbd5e1; }",
        "    @keyframes issuePulse { 0%,100% { opacity: 0.25; } 50% { opacity: 0.65; } }",
        "    .issue-pulse rect { animation: issuePulse 0.7s ease-in-out 3; stroke-width: 2 !important; }",
        "  </style>",
        "</defs>",
        # Legend header bar
        f'<rect x="0" y="0" width="{svg_w}" height="{HEADER_HEIGHT - 8}" fill="#0f172a" />',
        f'<text x="{PAD_LEFT}" y="22" fill="#f8fafc" font-size="13" font-weight="700">'
        f'{_esc(report.chart_id)} — {_esc(mode_label)} | 流暢評分 {report.summary.flow_quality_score:.1f}</text>',
        # Legend items
        f'<rect x="{PAD_LEFT}" y="35" width="12" height="10" rx="2" fill="{COLOR_LEFT}" />'
        f'<text x="{PAD_LEFT + 17}" y="44" class="legend-lbl">L1 左手</text>',
        f'<rect x="{PAD_LEFT + 80}" y="35" width="12" height="10" rx="2" fill="{COLOR_RIGHT}" />'
        f'<text x="{PAD_LEFT + 97}" y="44" class="legend-lbl">R1 右手</text>',
        f'<rect x="{PAD_LEFT + 160}" y="35" width="12" height="10" rx="2" fill="{COLOR_MF}" />'
        f'<text x="{PAD_LEFT + 177}" y="44" class="legend-lbl">L2/R2 多指例外</text>',
        f'<line x1="{PAD_LEFT + 280}" y1="40" x2="{PAD_LEFT + 300}" y2="40" stroke="{COLOR_LEFT_LIGHT}" stroke-width="3" />'
        f'<line x1="{PAD_LEFT + 304}" y1="40" x2="{PAD_LEFT + 324}" y2="40" stroke="{COLOR_RIGHT_ARC}" stroke-width="3" />'
        f'<line x1="{PAD_LEFT + 328}" y1="40" x2="{PAD_LEFT + 348}" y2="40" stroke="{COLOR_GREEN}" stroke-width="3" />'
        f'<text x="{PAD_LEFT + 354}" y="44" class="legend-lbl">藍/紅/綠蛇</text>',
        f'<rect x="{PAD_LEFT + 430}" y="35" width="12" height="10" rx="2" fill="{COLOR_ERROR}" fill-opacity="0.35" stroke="{COLOR_ERROR}" />'
        f'<text x="{PAD_LEFT + 447}" y="44" class="legend-lbl">警告/錯誤區間</text>',
    ]

    # Map holds and arcs by ID for quick lookup
    tgs = chart.timing_groups

    # Precompute column-wise beat lines
    # Generate beats roughly from start_col_t to end_col_t using BeatGrid
    beat_lines: list[tuple[int, bool, int]] = []  # (timing_ms, is_bar_start, bar_num)
    ev_sorted = sorted([ev for ev in chart.timings if ev.timing_group == 0], key=lambda e: e.timing)
    if not ev_sorted:
        ev_t_bpm = [(start_col_t, 120.0, 4.0, end_col_t)]
    else:
        ev_t_bpm = []
        for i, ev in enumerate(ev_sorted):
            nxt = ev_sorted[i + 1].timing if i + 1 < len(ev_sorted) else end_col_t
            ev_t_bpm.append((ev.timing, ev.bpm, ev.divisor if ev.divisor > 0 else 4.0, nxt))
    for seg_t0, seg_bpm, seg_div, seg_t1 in ev_t_bpm:
        if abs(seg_bpm) < 1e-3:
            continue
        beat_ms = 60000.0 / abs(seg_bpm)
        cur_t = float(seg_t0)
        b_idx = 0
        limit_t = min(float(seg_t1), float(end_col_t))
        while cur_t <= limit_t + 1.0 and len(beat_lines) < 5000:
            if cur_t >= start_col_t - 1.0:
                is_bar = abs((b_idx % seg_div)) < 1e-6 or (b_idx % max(1, int(round(seg_div)))) == 0
                bar_num, _, _ = beat_grid.time_to_bar_beat(int(round(cur_t)))
                beat_lines.append((int(round(cur_t)), is_bar, bar_num))
            b_idx += 1
            cur_t = seg_t0 + b_idx * beat_ms

    # Collect chain hand color lookup for arcs
    arc_chain_hand_map: dict[str, NoteAssignment] = {}
    for na in ordered:
        if na.note_kind == "arc_chain":
            arc_chain_hand_map[na.note_id] = na

    # Draw each column
    for c_idx in range(num_cols):
        col_t0 = start_col_t + c_idx * ms_per_column
        col_t1 = col_t0 + ms_per_column
        col_x0 = PAD_LEFT + c_idx * (COL_WIDTH + COL_GAP)
        clip_id = f"clip_{_esc(mode)}_{c_idx}"

        parts.append(f'<defs><clipPath id="{clip_id}"><rect x="{col_x0}" y="{HEADER_HEIGHT}" width="{COL_WIDTH}" height="{COL_HEIGHT}" /></clipPath></defs>')
        # Outer column track background
        parts.append(
            f'<rect x="{col_x0}" y="{HEADER_HEIGHT}" width="{COL_WIDTH}" height="{COL_HEIGHT}" '
            f'rx="6" fill="{COLOR_TRACK}" stroke="#1e293b" stroke-width="1" />'
        )
        # Inner 4-lane track box (nx in [-2.0, +2.0])
        tx_left = _nx_to_x(-2.0, col_x0)
        tx_right = _nx_to_x(2.0, col_x0)
        parts.append(
            f'<rect x="{tx_left:.1f}" y="{HEADER_HEIGHT}" width="{tx_right - tx_left:.1f}" height="{COL_HEIGHT}" '
            f'fill="#111827" stroke="#334155" stroke-width="1" />'
        )
        # Lane dividers at nx = -1.0, 0.0, +1.0
        for div_nx in (-1.0, 0.0, 1.0):
            dx = _nx_to_x(div_nx, col_x0)
            parts.append(
                f'<line x1="{dx:.1f}" y1="{HEADER_HEIGHT}" x2="{dx:.1f}" y2="{HEADER_HEIGHT + COL_HEIGHT}" '
                f'stroke="{COLOR_TRACK_LANE}" stroke-width="1" />'
            )

        # Column footer time label
        parts.append(
            f'<text x="{col_x0 + COL_WIDTH / 2:.1f}" y="{HEADER_HEIGHT + COL_HEIGHT + 16}" '
            f'fill="#64748b" font-size="10" text-anchor="middle">'
            f'{beat_grid.format_timestamp(col_t0)} – {beat_grid.format_timestamp(col_t1)}</text>'
        )

        # Clipped interior group
        parts.append(f'<g clip-path="url(#{clip_id})">')

        # 1. Beat / bar lines
        for bt, is_bar, bar_num in beat_lines:
            if col_t0 <= bt <= col_t1:
                by = _t_to_y(bt, col_t0, ms_per_column)
                stroke_c = "#475569" if is_bar else "#1e293b"
                stroke_w = "1.2" if is_bar else "0.7"
                parts.append(
                    f'<line x1="{tx_left:.1f}" y1="{by:.1f}" x2="{tx_right:.1f}" y2="{by:.1f}" '
                    f'stroke="{stroke_c}" stroke-width="{stroke_w}" />'
                )
                if is_bar:
                    parts.append(
                        f'<text x="{col_x0 + 4}" y="{by - 3:.1f}" class="bar-lbl">B{bar_num}</text>'
                    )

        # 2. Audit Issue Highlight Bands
        for iss in report.issues:
            if iss.severity == IssueSeverity.INFO and iss.category.value == "JUDGEMENT_MODIFIER_NOTICE":
                continue
            if iss.end_timing < col_t0 or iss.start_timing > col_t1:
                continue
            iy0 = _t_to_y(min(col_t1, max(col_t0, iss.end_timing + 40)), col_t0, ms_per_column)
            iy1 = _t_to_y(max(col_t0, min(col_t1, iss.start_timing - 40)), col_t0, ms_per_column)
            ih = max(12.0, iy1 - iy0)
            if iy0 + ih > HEADER_HEIGHT + COL_HEIGHT:
                iy0 = HEADER_HEIGHT + COL_HEIGHT - ih
            ic = COLOR_ERROR if iss.severity == IssueSeverity.ERROR else (COLOR_WARN if iss.severity == IssueSeverity.WARNING else COLOR_INFO)
            parts.append(
                f'<g data-issue-id="{_esc(iss.issue_id)}">'
                f'<rect x="{col_x0 + 2}" y="{iy0:.1f}" width="{COL_WIDTH - 4}" height="{ih:.1f}" '
                f'rx="3" fill="{ic}" fill-opacity="0.16" stroke="{ic}" stroke-opacity="0.7" stroke-width="1" />'
                f'<text x="{col_x0 + COL_WIDTH - 6}" y="{iy0 + 9:.1f}" fill="{ic}" class="iss-lbl" text-anchor="end">'
                f'{_esc(iss.category.value[:14])}</text></g>'
            )

        # 3. Hold bars
        for h in chart.holds:
            grp = tgs.get(h.timing_group)
            if grp is None or not grp.is_judged or grp.is_mine_group:
                continue
            if h.end_timing < col_t0 or h.timing > col_t1:
                continue
            nx, _ = tap_hold_to_nxy(h.lane, grp)
            hx = _nx_to_x(nx, col_x0)
            hy_top = _t_to_y(min(col_t1, h.end_timing), col_t0, ms_per_column)
            hy_bot = _t_to_y(max(col_t0, h.timing), col_t0, ms_per_column)
            na = assign_by_id.get(h.note_id)
            fc = _finger_color(na) if na else "#64748b"
            bar_w = 24.0
            parts.append(
                f'<rect x="{hx - bar_w / 2:.1f}" y="{hy_top:.1f}" width="{bar_w:.1f}" '
                f'height="{max(2.0, hy_bot - hy_top):.1f}" rx="3" fill="{fc}" fill-opacity="0.42" '
                f'stroke="{fc}" stroke-width="1.2" />'
            )

        # 4. Arcs & Traces
        for arc in chart.arcs:
            grp = tgs.get(arc.timing_group)
            if grp is None or not grp.is_judged or grp.is_mine_group:
                continue
            if arc.end_timing < col_t0 or arc.timing > col_t1:
                continue
            steps = 1 if (arc.line_type.lower() == "s" or arc.end_timing == arc.timing) else 4
            pts: list[str] = []
            avg_ny = 0.0
            for s in range(steps + 1):
                u = s / steps
                st = arc.timing + (arc.end_timing - arc.timing) * u
                ax, ay = interpolate_arc_xy(arc, st) if arc.end_timing > arc.timing else (arc.x_start if s == 0 else arc.x_end, arc.y_start if s == 0 else arc.y_end)
                nx, ny = arc_xy_to_nxy(ax, ay, grp)
                avg_ny += ny
                pts.append(f"{_nx_to_x(nx, col_x0):.1f},{_t_to_y(st, col_t0, ms_per_column):.1f}")
            avg_ny /= (steps + 1)
            if arc.is_trace:
                parts.append(
                    f'<polyline points="{" ".join(pts)}" fill="none" stroke="{COLOR_TRACE}" '
                    f'stroke-width="1.4" stroke-dasharray="4 3" stroke-opacity="0.65" />'
                )
            else:
                ac = _arc_stroke_color(arc.color)
                sw = 3.5 + min(avg_ny * 1.8, 3.0)
                parts.append(
                    f'<polyline points="{" ".join(pts)}" fill="none" stroke="{ac}" '
                    f'stroke-width="{sw + 3:.1f}" stroke-opacity="0.22" stroke-linecap="round" stroke-linejoin="round" />'
                )
                parts.append(
                    f'<polyline points="{" ".join(pts)}" fill="none" stroke="{ac}" '
                    f'stroke-width="{sw:.1f}" stroke-linecap="round" stroke-linejoin="round" />'
                )

        # 5. Hand trajectory curves for L1 and R1
        for primary_id, traj_col in (("L1", COLOR_LEFT_LIGHT), ("R1", COLOR_RIGHT)):
            traj_notes = [
                na for na in ordered if na.finger.value == primary_id and col_t0 <= na.timing <= col_t1
            ]
            for i in range(1, len(traj_notes)):
                prev_n, cur_n = traj_notes[i - 1], traj_notes[i]
                if cur_n.timing - prev_n.timing <= 600:
                    x1 = _nx_to_x(prev_n.end_nx if prev_n.end_timing <= cur_n.timing else prev_n.nx, col_x0)
                    y1 = _t_to_y(prev_n.timing, col_t0, ms_per_column)
                    x2 = _nx_to_x(cur_n.nx, col_x0)
                    y2 = _t_to_y(cur_n.timing, col_t0, ms_per_column)
                    parts.append(
                        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                        f'stroke="{traj_col}" stroke-width="1.2" stroke-dasharray="3 3" stroke-opacity="0.55" />'
                    )

        # 6. Note onset markers & crisp finger badges
        for na in ordered:
            if not (col_t0 <= na.timing <= col_t1):
                continue
            cx = _nx_to_x(na.nx, col_x0)
            cy = _t_to_y(na.timing, col_t0, ms_per_column)
            fc = _finger_color(na)
            border_c = COLOR_MF if na.is_multifinger else "#f8fafc"
            border_w = "2" if na.is_multifinger else "0.9"

            if na.note_kind == "tap":
                parts.append(
                    f'<rect x="{cx - 15:.1f}" y="{cy - 6:.1f}" width="30" height="12" rx="3" '
                    f'fill="{fc}" stroke="{border_c}" stroke-width="{border_w}" />'
                )
            elif na.note_kind == "arctap":
                parts.append(
                    f'<rect x="{cx - 14:.1f}" y="{cy - 7:.1f}" width="28" height="14" rx="7" '
                    f'fill="#1e293b" stroke="{fc}" stroke-width="{border_w if na.is_multifinger else 1.8}" />'
                )
            else:
                # Hold / ArcChain onset diamond
                parts.append(
                    f'<polygon points="{cx:.1f},{cy - 10:.1f} {cx + 12:.1f},{cy:.1f} {cx:.1f},{cy + 10:.1f} {cx - 12:.1f},{cy:.1f}" '
                    f'fill="{fc}" stroke="{border_c}" stroke-width="{border_w}" />'
                )

            txt_fill = "#020617" if na.note_kind != "arctap" else "#f8fafc"
            parts.append(
                f'<text x="{cx:.1f}" y="{cy:.1f}" class="lbl" fill="{txt_fill}">{_esc(na.finger.value)}</text>'
            )
            if na.is_crosshand:
                parts.append(
                    f'<text x="{cx + 16:.1f}" y="{cy - 6:.1f}" font-size="9" font-weight="800" fill="{COLOR_WARN}">✕</text>'
                )

        parts.append("</g>")

    parts.append("</svg>")
    return "\n".join(parts)


def render_handing_html(
    chart: AffChart,
    report: AnalysisReport,
    *,
    ms_per_column: int = 4000,
) -> str:
    """Render a self-contained offline interactive HTML5 visualizer with Charter/Player toggle and issue jumper."""
    s = report.summary
    two_finger_pct = (1.0 - s.multifinger_ratio) * 100.0
    align_str = (
        f"{s.charter_player_alignment_rate * 100.0:.1f}%"
        if s.charter_player_alignment_rate is not None
        else "N/A"
    )

    charter_svg = (
        render_handing_svg(chart, report, mode="charter", ms_per_column=ms_per_column)
        if report.charter_paths
        else ""
    )
    player_svg = (
        render_handing_svg(chart, report, mode="player", ms_per_column=ms_per_column)
        if report.player_paths
        else ""
    )
    has_both = bool(charter_svg and player_svg)
    default_mode = "charter" if charter_svg else "player"

    issues_html_parts: list[str] = []
    if not report.issues:
        issues_html_parts.append('<div class="empty">未發現明顯手序異常或正攻衝突。</div>')
    else:
        for iss in report.issues:
            sev_cls = iss.severity.value
            line_txt = ",".join(str(x) for x in iss.line_numbers) if iss.line_numbers else "-"
            sug_parts: list[str] = []
            for sug in iss.suggestions:
                tag = "譜師改譜" if sug.target == "charter" else "玩家拆譜"
                snippet_html = ""
                if sug.original_aff_snippet and sug.suggested_aff_snippet:
                    snippet_html = (
                        f'<pre class="snippet">- {_esc(sug.original_aff_snippet)}\n+ {_esc(sug.suggested_aff_snippet)}</pre>'
                    )
                sug_parts.append(
                    f'<div class="sug"><span class="tag">{tag}</span> {_esc(sug.summary_zh)}{snippet_html}</div>'
                )
            issues_html_parts.append(
                f'<button type="button" class="issue-card sev-{sev_cls}" onclick="jumpToIssue(\'{_esc(iss.issue_id)}\')">'
                f'<div class="iss-head"><span class="badge badge-{sev_cls}">{_esc(iss.severity.value.upper())}</span>'
                f'<span class="iss-cat">{_esc(iss.category.value)}</span></div>'
                f'<div class="iss-meta">{_esc(iss.bar_beat_label)} | 行: {_esc(line_txt)}</div>'
                f'<div class="iss-msg">{_esc(iss.message_zh)}</div>'
                f'{"".join(sug_parts)}</button>'
            )

    toggle_html = ""
    if has_both:
        toggle_html = (
            '<div class="tabs">'
            '<button id="btn-charter" class="tab active" onclick="switchMode(\'charter\')">譜師正攻 (Charter)</button>'
            '<button id="btn-player" class="tab" onclick="switchMode(\'player\')">玩家實戰 (Player)</button>'
            "</div>"
        )

    return f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>ArcCreate 手序分析視覺化 — {_esc(report.chart_id)}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: #020617; color: #e2e8f0; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }}
  header {{ padding: 16px 24px; background: #0f172a; border-bottom: 1px solid #1e293b; display: flex; flex-wrap: wrap; gap: 16px; align-items: center; justify-content: space-between; }}
  h1 {{ margin: 0; font-size: 18px; color: #f8fafc; }}
  .stats {{ display: flex; flex-wrap: wrap; gap: 10px; font-size: 12px; }}
  .stat {{ background: #1e293b; padding: 6px 10px; border-radius: 6px; color: #cbd5e1; }}
  .stat b {{ color: #38bdf8; margin-left: 4px; }}
  .tabs {{ display: flex; gap: 8px; }}
  .tab {{ padding: 8px 14px; border-radius: 6px; border: 1px solid #334155; background: #1e293b; color: #cbd5e1; cursor: pointer; font-weight: 600; }}
  .tab.active {{ background: #0ea5e9; border-color: #0ea5e9; color: #020617; }}
  main {{ display: grid; grid-template-columns: 1fr 370px; min-height: calc(100vh - 76px); }}
  .canvas-wrap {{ padding: 18px; overflow-x: auto; overflow-y: auto; }}
  .sidebar {{ background: #0f172a; border-left: 1px solid #1e293b; padding: 16px; overflow-y: auto; max-height: calc(100vh - 76px); }}
  .sidebar h2 {{ margin: 0 0 12px 0; font-size: 14px; color: #f1f5f9; }}
  .issue-card {{ display: block; width: 100%; text-align: left; background: #1e293b; border: 1px solid #334155; border-left: 4px solid #38bdf8; border-radius: 8px; padding: 10px; margin-bottom: 10px; color: #e2e8f0; cursor: pointer; }}
  .issue-card:hover {{ border-color: #64748b; background: #263349; }}
  .issue-card.sev-error {{ border-left-color: #ef4444; }}
  .issue-card.sev-warning {{ border-left-color: #f59e0b; }}
  .iss-head {{ display: flex; align-items: center; gap: 6px; margin-bottom: 4px; }}
  .badge {{ font-size: 10px; font-weight: 700; padding: 2px 6px; border-radius: 4px; }}
  .badge-error {{ background: #7f1d1d; color: #fecaca; }}
  .badge-warning {{ background: #78350f; color: #fde68a; }}
  .badge-info {{ background: #0c4a6e; color: #bae6fd; }}
  .iss-cat {{ font-size: 12px; font-weight: 700; }}
  .iss-meta {{ font-size: 11px; color: #94a3b8; margin-bottom: 4px; }}
  .iss-msg {{ font-size: 12px; line-height: 1.45; }}
  .sug {{ margin-top: 6px; padding-top: 6px; border-top: 1px solid #334155; font-size: 11px; color: #cbd5e1; }}
  .tag {{ display: inline-block; background: #0284c7; color: #f8fafc; padding: 1px 5px; border-radius: 4px; font-size: 10px; margin-right: 4px; }}
  .snippet {{ background: #020617; padding: 6px; border-radius: 4px; font-size: 10px; overflow-x: auto; margin: 4px 0 0 0; color: #93c5fd; }}
  .hidden {{ display: none; }}
  .empty {{ color: #94a3b8; font-size: 13px; }}
  @media (max-width: 960px) {{ main {{ grid-template-columns: 1fr; }} .sidebar {{ max-height: none; border-left: none; border-top: 1px solid #1e293b; }} }}
</style>
</head>
<body>
<header>
  <div>
    <h1>ArcCreate .aff 手序審譜視覺化 — {_esc(report.chart_id)}</h1>
    <div class="stats" style="margin-top:8px;">
      <span class="stat">流暢評分<b>{s.flow_quality_score:.1f}</b></span>
      <span class="stat">雙指覆蓋率<b>{two_finger_pct:.1f}%</b></span>
      <span class="stat">交互交替率<b>{s.alternation_ratio * 100.0:.1f}%</b></span>
      <span class="stat">反手比例<b>{s.crosshand_ratio * 100.0:.1f}%</b></span>
      <span class="stat">蛇色合規率<b>{s.arc_color_compliance_rate * 100.0:.1f}%</b></span>
      <span class="stat">正攻/實戰一致<b>{_esc(align_str)}</b></span>
    </div>
  </div>
  {toggle_html}
</header>
<main>
  <div class="canvas-wrap" id="canvas-wrap">
    <div id="view-charter" class="{'' if default_mode == 'charter' else 'hidden'}">{charter_svg}</div>
    <div id="view-player" class="{'' if default_mode == 'player' else 'hidden'}">{player_svg}</div>
  </div>
  <aside class="sidebar">
    <h2>審譜問題與建議 ({len(report.issues)} 筆)</h2>
    {"".join(issues_html_parts)}
  </aside>
</main>
<script>
  let activeMode = '{default_mode}';
  function switchMode(mode) {{
    activeMode = mode;
    const vc = document.getElementById('view-charter');
    const vp = document.getElementById('view-player');
    const bc = document.getElementById('btn-charter');
    const bp = document.getElementById('btn-player');
    if (vc && vp) {{
      vc.classList.toggle('hidden', mode !== 'charter');
      vp.classList.toggle('hidden', mode !== 'player');
    }}
    if (bc && bp) {{
      bc.classList.toggle('active', mode === 'charter');
      bp.classList.toggle('active', mode === 'player');
    }}
  }}
  function jumpToIssue(issueId) {{
    const container = document.getElementById('view-' + activeMode);
    if (!container) return;
    container.querySelectorAll('.issue-pulse').forEach(el => el.classList.remove('issue-pulse'));
    const targets = container.querySelectorAll('[data-issue-id="' + issueId + '"]');
    if (targets.length > 0) {{
      targets[0].scrollIntoView({{ behavior: 'smooth', block: 'center', inline: 'center' }});
      targets.forEach(el => el.classList.add('issue-pulse'));
    }}
  }}
</script>
</body>
</html>
"""


def write_visualization(
    chart: AffChart,
    report: AnalysisReport,
    output_path: Path,
    *,
    mode: Literal["charter", "player"] = "charter",
    ms_per_column: int = 4000,
) -> None:
    """Write an .svg or self-contained .html visualization file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".svg":
        content = render_handing_svg(chart, report, mode=mode, ms_per_column=ms_per_column)
    else:
        content = render_handing_html(chart, report, ms_per_column=ms_per_column)
    output_path.write_text(content, encoding="utf-8")
