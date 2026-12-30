"""Zero-dependency static 2D SVG and standalone offline 3D interactive HTML track handing visualizer."""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Literal

from aff_hand_analyzer.geometry import (
    BeatGrid,
    arc_xy_to_nxy,
    build_arc_chains,
    chain_position_at,
    compute_combo_events,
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


_FINGER_HEX: dict[str, str] = {
    "L0": "#2dd4bf",
    "R0": "#fbbf24",
    "L1": COLOR_LEFT_LIGHT,
    "R1": COLOR_RIGHT,
    "L2": "#818cf8",
    "R2": "#fb923c",
    "L3": "#c084fc",
    "R3": "#e879f9",
}


def _finger_color(na: NoteAssignment) -> str:
    return _FINGER_HEX.get(na.finger.value, COLOR_LEFT_LIGHT if na.hand == HandSide.L else COLOR_RIGHT)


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
        '  <linearGradient id="grad-rb" x1="0%" y1="0%" x2="100%" y2="0%"><stop offset="50%" stop-color="#38bdf8"/><stop offset="50%" stop-color="#fb7185"/></linearGradient>',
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
        # Legend items (8-finger palette)
        f'<rect x="{PAD_LEFT}" y="35" width="10" height="10" rx="2" fill="#2dd4bf" />'
        f'<rect x="{PAD_LEFT + 12}" y="35" width="10" height="10" rx="2" fill="#fbbf24" />'
        f'<text x="{PAD_LEFT + 26}" y="44" class="legend-lbl">L0/R0 拇指</text>',
        f'<rect x="{PAD_LEFT + 100}" y="35" width="10" height="10" rx="2" fill="#38bdf8" />'
        f'<rect x="{PAD_LEFT + 112}" y="35" width="10" height="10" rx="2" fill="#fb7185" />'
        f'<text x="{PAD_LEFT + 126}" y="44" class="legend-lbl">L1/R1 食指</text>',
        f'<rect x="{PAD_LEFT + 200}" y="35" width="10" height="10" rx="2" fill="#818cf8" />'
        f'<rect x="{PAD_LEFT + 212}" y="35" width="10" height="10" rx="2" fill="#fb923c" />'
        f'<text x="{PAD_LEFT + 226}" y="44" class="legend-lbl">L2/R2 中指</text>',
        f'<rect x="{PAD_LEFT + 300}" y="35" width="10" height="10" rx="2" fill="#c084fc" />'
        f'<rect x="{PAD_LEFT + 312}" y="35" width="10" height="10" rx="2" fill="#e879f9" />'
        f'<text x="{PAD_LEFT + 326}" y="44" class="legend-lbl">L3/R3 無名</text>',
        f'<rect x="{PAD_LEFT + 402}" y="35" width="12" height="10" rx="2" fill="url(#grad-rb)" />'
        f'<text x="{PAD_LEFT + 418}" y="44" class="legend-lbl">紅藍鍵</text>',
        f'<line x1="{PAD_LEFT + 464}" y1="40" x2="{PAD_LEFT + 482}" y2="40" stroke="{COLOR_LEFT_LIGHT}" stroke-width="3" />'
        f'<line x1="{PAD_LEFT + 485}" y1="40" x2="{PAD_LEFT + 503}" y2="40" stroke="{COLOR_RIGHT_ARC}" stroke-width="3" />'
        f'<line x1="{PAD_LEFT + 506}" y1="40" x2="{PAD_LEFT + 524}" y2="40" stroke="{COLOR_GREEN}" stroke-width="3" />'
        f'<text x="{PAD_LEFT + 530}" y="44" class="legend-lbl">藍/紅/綠蛇</text>',
        f'<rect x="{PAD_LEFT + 602}" y="35" width="12" height="10" rx="2" fill="{COLOR_ERROR}" fill-opacity="0.35" stroke="{COLOR_ERROR}" />'
        f'<text x="{PAD_LEFT + 618}" y="44" class="legend-lbl">警告/錯誤</text>',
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
            is_rb = mode == "charter" and na.is_ambiguous
            fc = "url(#grad-rb)" if is_rb else _finger_color(na)
            border_c = COLOR_MF if na.is_multifinger else "#f8fafc"
            border_w = "2" if na.is_multifinger else "0.9"
            lbl_txt = "L/R" if is_rb else na.finger.value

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
                f'<text x="{cx:.1f}" y="{cy:.1f}" class="lbl" fill="{txt_fill}">{_esc(lbl_txt)}</text>'
            )
            if na.is_crosshand:
                parts.append(
                    f'<text x="{cx + 16:.1f}" y="{cy - 6:.1f}" font-size="9" font-weight="800" fill="{COLOR_WARN}">✕</text>'
                )

        parts.append("</g>")

    parts.append("</svg>")
    return "\n".join(parts)


def _build_3d_payload(chart: AffChart, report: AnalysisReport) -> dict:
    cp = report.charter_paths[0] if report.charter_paths else (report.player_paths[0] if report.player_paths else None)
    pp = report.player_paths[0] if report.player_paths else cp
    kind_map = {"tap": 0, "hold": 1, "arc_chain": 2, "arctap": 3}
    finger_map = {"L0": 0, "R0": 1, "L1": 2, "R1": 3, "L2": 4, "R2": 5, "L3": 6, "R3": 7}
    tgs = chart.timing_groups
    chains_by_id = {c.chain_id: c for c in build_arc_chains(chart)}

    notes = []
    cpts: dict[str, list[float]] = {}
    if cp is not None:
        for idx, na in enumerate(cp.ordered_assignments):
            p_na = pp.assignments.get(na.note_id) if pp is not None else None
            pf = finger_map[p_na.finger.value] if p_na else finger_map[na.finger.value]
            col = -1 if na.arc_color is None else na.arc_color
            notes.append([
                na.timing,
                na.end_timing,
                kind_map.get(na.note_kind, 0),
                round(na.nx, 2),
                round(na.ny, 2),
                round(na.end_nx, 2),
                round(na.end_ny, 2),
                finger_map[na.finger.value],
                pf,
                col,
                round(na.cost.total, 1),
                1 if na.is_crosshand else 0,
                1 if na.is_multifinger else 0,
                na.source_line,
                1 if na.is_ambiguous else 0,
                finger_map[na.handover_finger.value] if na.handover_finger else -1,
                na.handover_timing or 0,
                finger_map[p_na.handover_finger.value] if (p_na and p_na.handover_finger) else -1,
                (p_na.handover_timing or 0) if p_na else 0,
            ])
            if na.note_kind == "arc_chain" and na.chain_id and na.chain_id in chains_by_id:
                ch = chains_by_id[na.chain_id]
                ts_set: set[int] = {int(ch.start_timing), int(ch.end_timing)}
                segs = ch.segments
                for si, seg in enumerate(segs):
                    s0, s1 = int(seg.timing), int(seg.end_timing)
                    ts_set.add(s0)
                    ts_set.add(s1)
                    if s1 - s0 > 55:
                        step_t = s0 + 50
                        while step_t < s1 - 10:
                            ts_set.add(step_t)
                            step_t += 50
                    if si + 1 < len(segs):
                        g0, g1 = int(seg.end_timing), int(segs[si + 1].timing)
                        if g1 - g0 > 55:
                            step_t = g0 + 50
                            while step_t < g1 - 10:
                                ts_set.add(step_t)
                                step_t += 50
                sampled: list[float] = []
                for st in sorted(ts_set):
                    sx, sy = chain_position_at(ch, float(st), tgs)
                    sampled.extend([int(round(st)), round(sx, 2), round(sy, 2)])
                cpts[str(idx)] = sampled

    arcs = []
    traces = []
    inbounds_traces = []
    for arc in chart.arcs:
        grp = tgs.get(arc.timing_group)
        if grp is None or not grp.is_judged or grp.is_mine_group:
            continue
        if arc.is_trace:
            if arc.end_timing == arc.timing:
                nx0, ny0 = arc_xy_to_nxy(arc.x_start, arc.y_start, grp)
                nx1, ny1 = arc_xy_to_nxy(arc.x_end, arc.y_end, grp)
            else:
                nx0, ny0 = arc_xy_to_nxy(*interpolate_arc_xy(arc, arc.timing), grp)
                nx1, ny1 = arc_xy_to_nxy(*interpolate_arc_xy(arc, arc.end_timing), grp)
            rec = [arc.timing, round(nx0, 2), round(ny0, 2), arc.end_timing, round(nx1, 2), round(ny1, 2)]
            if arc.arctaps:
                traces.append(rec)
            elif -0.3 <= arc.x_start <= 1.3 and -0.3 <= arc.x_end <= 1.3:
                inbounds_traces.append(rec)
            continue
        steps = 1 if (arc.line_type.lower() == "s" or arc.end_timing == arc.timing) else 3
        pts = []
        for s in range(steps + 1):
            u = s / steps
            st = arc.timing + (arc.end_timing - arc.timing) * u
            ax, ay = interpolate_arc_xy(arc, st) if arc.end_timing > arc.timing else ((arc.x_start, arc.y_start) if s == 0 else (arc.x_end, arc.y_end))
            nx, ny = arc_xy_to_nxy(ax, ay, grp)
            pts.extend([round(st), round(nx, 2), round(ny, 2)])
        arcs.append([arc.color, pts])

    traces.extend(inbounds_traces[:max(0, 450 - len(traces))])

    issues = []
    for iss in report.issues:
        issues.append({
            "id": iss.issue_id,
            "sev": iss.severity.value,
            "cat": iss.category.value,
            "t0": iss.start_timing,
            "t1": iss.end_timing,
            "bb": iss.bar_beat_label,
            "ln": iss.line_numbers,
            "msg": iss.message_zh,
            "sugs": [
                {"t": sg.target, "m": sg.summary_zh, "o": sg.original_aff_snippet, "s": sg.suggested_aff_snippet}
                for sg in iss.suggestions
            ],
        })

    dur = max(report.summary.duration_ms, 1000)
    max_note_end = max((n[1] for n in notes), default=0)
    max_arc_end = max((a[1][-3] for a in arcs if a[1]), default=0)
    max_trace_end = max((tr[3] for tr in traces), default=0)
    end_ms = max(dur, max_note_end, max_arc_end, max_trace_end) + 800
    n_bins = max(1, int(math.ceil((end_ms + 500) / 500)))
    bins_c = [0.0] * n_bins
    bins_p = [0.0] * n_bins
    if cp is not None:
        for na in cp.ordered_assignments:
            bi = max(0, min(n_bins - 1, na.timing // 500))
            bins_c[bi] += na.cost.ergonomic_total
    if pp is not None:
        for na in pp.ordered_assignments:
            bi = max(0, min(n_bins - 1, na.timing // 500))
            bins_p[bi] += na.cost.ergonomic_total

    p_strats: dict[str, dict] = {}
    if cp is not None and report.player_strategy_paths:
        for st_key, st_paths in report.player_strategy_paths.items():
            if not st_paths:
                continue
            sp = st_paths[0]
            f_arr: list[int] = []
            ho_f_arr: list[int] = []
            ho_t_arr: list[int] = []
            st_bins = [0.0] * n_bins
            for na in cp.ordered_assignments:
                s_na = sp.assignments.get(na.note_id)
                if s_na is not None:
                    f_arr.append(finger_map[s_na.finger.value])
                    ho_f_arr.append(finger_map[s_na.handover_finger.value] if s_na.handover_finger else -1)
                    ho_t_arr.append(s_na.handover_timing or 0)
                    bi = max(0, min(n_bins - 1, s_na.timing // 500))
                    st_bins[bi] += s_na.cost.ergonomic_total
                else:
                    f_arr.append(finger_map[na.finger.value])
                    ho_f_arr.append(-1)
                    ho_t_arr.append(0)
            p_strats[st_key] = {
                "f": f_arr,
                "ho_f": ho_f_arr,
                "ho_t": ho_t_arr,
                "bins": [round(x, 1) for x in st_bins],
            }

    default_strat = (
        pp.player_strategy.value
        if (pp is not None and pp.player_strategy is not None)
        else (next(iter(p_strats.keys()), "balanced"))
    )

    base_bpm = 120.0
    for ev in sorted(chart.timings, key=lambda e: e.timing):
        if ev.timing_group == 0 and abs(ev.bpm) > 1e-3:
            base_bpm = abs(ev.bpm)
            break

    s = report.summary
    two_finger_pct = (1.0 - s.multifinger_ratio) * 100.0
    align_str = (
        f"{s.charter_player_alignment_rate * 100.0:.1f}%"
        if s.charter_player_alignment_rate is not None
        else "N/A"
    )

    return {
        "chart_id": report.chart_id,
        "base_bpm": round(base_bpm, 2),
        "audio_offset": int(chart.audio_offset),
        "duration_ms": dur,
        "end_ms": end_ms,
        "has_charter": bool(report.charter_paths),
        "has_player": bool(report.player_paths),
        "default_strat": default_strat,
        "stats": {
            "score": f"{s.flow_quality_score:.1f}",
            "twof": f"{two_finger_pct:.1f}%",
            "alt": f"{s.alternation_ratio * 100.0:.1f}%",
            "cross": f"{s.crosshand_ratio * 100.0:.1f}%",
            "comply": f"{s.arc_color_compliance_rate * 100.0:.1f}%",
            "align": align_str,
        },
        "notes": notes,
        "arcs": arcs,
        "traces": traces,
        "cpts": cpts,
        "p_strats": p_strats,
        "issues": issues,
        "combo_times": compute_combo_events(chart),
        "bc": [round(x, 1) for x in bins_c],
        "bp": [round(x, 1) for x in bins_p],
    }


def _empty_3d_payload() -> dict:
    return {
        "chart_id": "等待載入譜面",
        "base_bpm": 120.0,
        "audio_offset": 0,
        "duration_ms": 1000,
        "end_ms": 1000,
        "has_charter": True,
        "has_player": True,
        "default_strat": "balanced",
        "stats": {
            "score": "-",
            "twof": "-",
            "alt": "-",
            "cross": "-",
            "comply": "-",
            "align": "-",
        },
        "notes": [],
        "arcs": [],
        "traces": [],
        "cpts": {},
        "p_strats": {},
        "issues": [],
        "combo_times": [],
        "bc": [0.0],
        "bp": [0.0],
    }


_HTML_3D_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>ArcCreate 3D 手序分析視覺化 — __TITLE__</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; background: #020617; color: #e2e8f0; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }
  header { padding: 14px 20px; background: #0f172a; border-bottom: 1px solid #1e293b; display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between; }
  h1 { margin: 0; font-size: 17px; color: #f8fafc; }
  .stats { display: flex; flex-wrap: wrap; gap: 8px; font-size: 12px; margin-top: 6px; }
  .stat { background: #1e293b; padding: 4px 9px; border-radius: 6px; color: #cbd5e1; }
  .stat b { color: #38bdf8; margin-left: 4px; }
  .tabs, .toolbar { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  button, select { padding: 6px 11px; border-radius: 6px; border: 1px solid #334155; background: #1e293b; color: #e2e8f0; cursor: pointer; font-size: 12px; font-weight: 600; }
  button.active { background: #0ea5e9; border-color: #0ea5e9; color: #020617; }
  .strat-btn.active { background: #22c55e; border-color: #22c55e; color: #020617; }
  .io-bar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; justify-content: space-between; padding: 8px 10px; margin-bottom: 8px; background: #020617; border: 1px dashed #334155; border-radius: 8px; }
  .io-group { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  .num-input { width: 68px; background: #1e293b; color: #e2e8f0; border: 1px solid #334155; border-radius: 5px; padding: 4px 6px; font-size: 12px; font-family: ui-monospace, monospace; }
  .drop-overlay { position: fixed; inset: 0; background: rgba(2, 6, 23, 0.82); border: 3px dashed #38bdf8; display: flex; align-items: center; justify-content: center; font-size: 20px; font-weight: 700; color: #e0f2fe; z-index: 999; pointer-events: none; }
  main { display: grid; grid-template-columns: 1fr 370px; gap: 14px; padding: 14px 20px; align-items: start; }
  .panel { background: #0f172a; border: 1px solid #1e293b; border-radius: 10px; padding: 12px; }
  .scrubber-wrap { margin-bottom: 10px; }
  .scrubber-wrap input[type=range] { width: 100%; accent-color: #0ea5e9; cursor: pointer; }
  canvas { display: block; width: 100%; border-radius: 8px; background: #020617; border: 1px solid #1e293b; touch-action: none; outline: none; }
  canvas:focus { border-color: #38bdf8; }
  #canvas-heatmap { height: 64px; margin-bottom: 6px; cursor: pointer; touch-action: auto; }
  #canvas-3d { height: 500px; cursor: grab; }
  .sidebar { max-height: 710px; overflow-y: auto; }
  .sidebar h2 { margin: 0 0 10px 0; font-size: 14px; color: #f1f5f9; }
  .issue-card { display: block; width: 100%; text-align: left; background: #1e293b; border: 1px solid #334155; border-left: 4px solid #38bdf8; border-radius: 8px; padding: 9px; margin-bottom: 8px; color: #e2e8f0; cursor: pointer; font-weight: 400; }
  .issue-card.sev-error { border-left-color: #ef4444; }
  .issue-card.sev-warning { border-left-color: #f59e0b; }
  .issue-card.selected { border-color: #38bdf8; }
  .badge { font-size: 10px; font-weight: 700; padding: 2px 6px; border-radius: 4px; margin-right: 6px; }
  .badge-error { background: #7f1d1d; color: #fecaca; }
  .badge-warning { background: #78350f; color: #fde68a; }
  .badge-info { background: #0c4a6e; color: #bae6fd; }
  .meta { font-size: 11px; color: #94a3b8; margin: 4px 0; font-family: ui-monospace, monospace; }
  .msg { font-size: 12px; line-height: 1.45; }
  .sug { margin-top: 6px; padding-top: 6px; border-top: 1px solid #334155; font-size: 11px; color: #cbd5e1; }
  .snippet { background: #020617; padding: 5px; border-radius: 4px; font-size: 10px; overflow-x: auto; margin: 4px 0 0 0; color: #93c5fd; }
  .legend { display: flex; flex-wrap: wrap; gap: 10px; font-size: 12px; color: #94a3b8; margin-top: 8px; align-items: center; }
  .dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 2px; vertical-align: middle; }
  .hidden { display: none; }
  .mono { font-family: ui-monospace, monospace; font-size: 12px; color: #cbd5e1; }
  @media (max-width: 960px) { main { grid-template-columns: 1fr; } .sidebar { max-height: none; } }
</style>
</head>
<body>
<div id="drop-overlay" class="drop-overlay hidden">放開以載入 .aff 譜面或 .ogg / .mp3 / .wav 音訊</div>
<header>
  <div>
    <h1 id="app-title">ArcCreate 3D 手序審譜視覺化 — __TITLE__</h1>
    <div class="stats">
      <span class="stat">流暢評分<b id="stat-score">__SCORE__</b></span>
      <span class="stat">雙指覆蓋率<b id="stat-twof">__TWOF__</b></span>
      <span class="stat">交互交替率<b id="stat-alt">__ALT__</b></span>
      <span class="stat">反手比例<b id="stat-cross">__CROSS__</b></span>
      <span class="stat">蛇色合規率<b id="stat-comply">__COMPLY__</b></span>
      <span class="stat">正攻/實戰一致<b id="stat-align">__ALIGN__</b></span>
    </div>
  </div>
  <div id="mode-toggle-wrap">__TOGGLE__</div>
</header>
<main>
  <section class="panel">
    <div class="io-bar">
      <div class="io-group">
        <input id="file-aff" type="file" accept=".aff,.txt" class="hidden" />
        <button id="btn-load-aff" type="button">📂 載入 .aff</button>
        <select id="sel-device" title="設備模型">
          <option value="tablet_index" selected>平板多指</option>
          <option value="phone_thumb">手機拇指</option>
        </select>
        <button id="btn-download-html" type="button" title="下載離線單檔 HTML 預覽">💾 下載 HTML</button>
        <button id="btn-download-json" type="button" title="匯出目前分析 JSON 資料">⬇ 匯出 JSON</button>
        <span id="upload-status" class="mono" style="color:#94a3b8;">可拖曳 .aff / .ogg 至頁面</span>
      </div>
      <div class="io-group">
        <input id="file-audio" type="file" accept="audio/*,.ogg,.mp3,.wav,.m4a" class="hidden" />
        <button id="btn-load-audio" type="button">🎵 載入音訊</button>
        <span id="audio-name" class="mono" style="color:#94a3b8;max-width:140px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;"></span>
        <label class="mono" style="display:inline-flex;align-items:center;gap:4px;">Offset(ms)<input id="num-offset" class="num-input" type="number" step="5" value="0" /></label>
        <label class="mono" style="display:inline-flex;align-items:center;gap:4px;">音量<input id="rng-vol" type="range" min="0" max="1" step="0.05" value="0.7" style="width:60px;accent-color:#22c55e;" /></label>
        <audio id="audio-el" preload="auto"></audio>
      </div>
    </div>
    <div class="toolbar" style="justify-content:space-between;margin-bottom:8px;">
      <div class="toolbar">
        <button id="btn-play" type="button" class="active">▶ 播放</button>
        <button id="btn-prev" type="button">◀ -1/4拍</button>
        <button id="btn-next" type="button">+1/4拍 ▶</button>
        <select id="sel-speed"><option value="1">播放 1.0x</option><option value="0.5" selected>播放 0.5x</option><option value="0.25">播放 0.25x</option></select>
        <select id="sel-ns"><option value="1">流速 1.0x</option><option value="1.5" selected>流速 1.5x</option><option value="2">流速 2.0x</option></select>
        <span id="strat-bar" class="toolbar hidden" style="margin-left:4px;">
          <button type="button" class="strat-btn active" data-strat="balanced">整體最好</button>
          <button type="button" class="strat-btn" data-strat="min_movement">最少位移</button>
          <button type="button" class="strat-btn" data-strat="min_jack">最少爆發</button>
          <button type="button" class="strat-btn" data-strat="min_crosshand">最少反手</button>
        </span>
      </div>
      <div class="mono"><span id="readout-time">00:00.000</span> · <span id="readout-cross">正常手位</span> · Combo <b id="readout-combo" style="color:#38bdf8;">0 / 0</b></div>
    </div>
    <div class="scrubber-wrap">
      <canvas id="canvas-heatmap" tabindex="0"></canvas>
      <input id="scrubber" type="range" min="0" max="1000" step="10" value="0" />
    </div>
    <div class="toolbar" style="justify-content:space-between;margin-bottom:8px;">
      <div class="toolbar">
        <button type="button" class="cam-btn active" data-cam="orbit">📐 3D 斜側審譜</button>
        <button type="button" class="cam-btn" data-cam="gameplay">🎮 遊玩正視</button>
        <button type="button" class="cam-btn" data-cam="top">⬆️ 俯視</button>
        <button type="button" id="btn-cam-reset">重置視角</button>
        <select id="sel-labels"><option value="off" selected>標籤: 隱藏</option><option value="special">標籤: 僅多指/分歧</option><option value="all">標籤: 顯示全部指</option></select>
        <button type="button" id="btn-rb" class="active">◐ 紅藍鍵</button>
        <label class="mono" style="display:inline-flex;align-items:center;gap:4px;">手大小<input id="rng-hand-size" type="range" min="0.4" max="1.6" step="0.1" value="1.0" style="width:64px;accent-color:#0ea5e9;" /></label>
        <label class="mono" style="display:inline-flex;align-items:center;gap:4px;">手透明<input id="rng-hand-alpha" type="range" min="0" max="1" step="0.05" value="0.85" style="width:64px;accent-color:#0ea5e9;" /></label>
      </div>
      <span id="cam-readout" class="mono">Space 播放/暫停 · ←/→ 1/4拍 (Shift 整拍 / Alt 20ms) · 拖拽旋轉 · 滾輪縮放</span>
    </div>
    <div id="view-charter" class="__CLS_C__"></div>
    <div id="view-player" class="__CLS_P__"></div>
    <canvas id="canvas-3d" tabindex="0"></canvas>
    <div class="legend">
      <span><i class="dot" style="background:#2dd4bf"></i>L0 / <i class="dot" style="background:#fbbf24"></i>R0 大拇指</span>
      <span><i class="dot" style="background:#38bdf8"></i>L1 / <i class="dot" style="background:#fb7185"></i>R1 食指</span>
      <span><i class="dot" style="background:#818cf8"></i>L2 / <i class="dot" style="background:#fb923c"></i>R2 中指</span>
      <span><i class="dot" style="background:#c084fc"></i>L3 / <i class="dot" style="background:#e879f9"></i>R3 無名指</span>
      <span>L1→L0 / R1→L1 Hold 中途換指／換手接替</span>
      <span>◐ 紅藍鍵（正攻左右手皆可）</span>
      <span>⚡ 正攻/實戰分歧</span>
    </div>
  </section>
  <aside class="panel sidebar">
    <h2 id="issue-heading">審譜問題與建議 (__ISSUE_COUNT__ 筆)</h2>
    <div id="issues-list">__ISSUES__</div>
  </aside>
</main>
<script>
let CHART_DATA = /*__CHART_DATA_START__*/__PAYLOAD__/*__CHART_DATA_END__*/;
const FINGERS = ['L0', 'R0', 'L1', 'R1', 'L2', 'R2', 'L3', 'R3'];
const FINGER_ROLE = ['左大拇指', '右大拇指', '左食指', '右食指', '左中指', '右中指', '左無名指', '右無名指'];
const FINGER_COLORS = ['#2dd4bf', '#fbbf24', '#38bdf8', '#fb7185', '#818cf8', '#fb923c', '#c084fc', '#e879f9'];
const CAM_PRESETS = {
  orbit: { yaw: -24 * Math.PI / 180, pitch: 25 * Math.PI / 180, dist: 31 },
  gameplay: { yaw: 0, pitch: 22 * Math.PI / 180, dist: 28 },
  top: { yaw: 0, pitch: 58 * Math.PI / 180, dist: 36 },
};
const LANE_W = 4.25, NEAR_Z = 1.2, TARGET = { x: 0, y: 2.3, z: 14.0 };
let maxT = Math.max(CHART_DATA.end_ms || CHART_DATA.duration_ms || 1000, 1000);
let baseBeatMs = 60000 / (CHART_DATA.base_bpm || 120);
let connPairs = [];
let _edgeOffCache = {};
let audioUrl = null;
let audioLoaded = false;
let audioOffsetMs = CHART_DATA.audio_offset || 0;
const audioEl = document.getElementById('audio-el');
audioEl.volume = 0.7;
const state = {
  mode: '__DEFAULT_MODE__',
  playerStrategy: CHART_DATA.default_strat || 'balanced',
  t: 0, playing: false, speed: 0.5, noteSpeed: 1.5, labelMode: 'off', showRedBlue: true, handSize: 1.0, handOpacity: 0.85,
  selectedIssueId: null, lastFrameTs: 0,
  yaw: CAM_PRESETS.orbit.yaw, pitch: CAM_PRESETS.orbit.pitch, dist: CAM_PRESETS.orbit.dist,
  dragging: false, dragX: 0, dragY: 0,
};
const scrubber = document.getElementById('scrubber');
scrubber.max = String(maxT);
const numOffset = document.getElementById('num-offset');
numOffset.value = String(audioOffsetMs);
const uploadStatus = document.getElementById('upload-status');
const audioNameEl = document.getElementById('audio-name');
const stratBar = document.getElementById('strat-bar');
function escHtml(s) {
  return String(s == null ? '' : s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}
function rebuildConnPairs() {
  connPairs = [];
  const onsets = (CHART_DATA.notes || []).filter(n => n[2] === 0 || n[2] === 3).sort((a, b) => a[0] - b[0]);
  for (let i = 0; i < onsets.length; i++) {
    for (let j = i + 1; j < onsets.length; j++) {
      if (onsets[j][0] - onsets[i][0] > 5) break;
      connPairs.push([onsets[i][0], onsets[i][3], onsets[i][4], onsets[j][3], onsets[j][4]]);
    }
  }
}
function updateStratBar() {
  const hasMulti = CHART_DATA.p_strats && Object.keys(CHART_DATA.p_strats).length > 1;
  stratBar.classList.toggle('hidden', !(state.mode === 'player' && hasMulti));
  document.querySelectorAll('.strat-btn').forEach(b => b.classList.toggle('active', b.dataset.strat === state.playerStrategy));
}
rebuildConnPairs();
function fmtTime(ms) {
  const s = Math.max(0, Math.round(ms));
  return String(Math.floor(s / 60000)).padStart(2, '0') + ':' +
    String(Math.floor((s % 60000) / 1000)).padStart(2, '0') + '.' + String(s % 1000).padStart(3, '0');
}
function isLeftFinger(fid) { return (fid % 2) === 0; }
function isPrimaryFinger(fid) { return fid === 2 || fid === 3; }
function activeStratData() {
  if (state.mode !== 'player' || !CHART_DATA.p_strats) return null;
  return CHART_DATA.p_strats[state.playerStrategy] || null;
}
function noteFingerIdx(n, idx) {
  if (state.mode === 'charter') return n[7];
  const sd = activeStratData();
  return (sd && sd.f && idx < sd.f.length) ? sd.f[idx] : n[8];
}
function noteHandover(n, idx) {
  if (state.mode === 'charter') return { f: n[15] == null ? -1 : n[15], t: n[16] || 0 };
  const sd = activeStratData();
  if (sd && sd.ho_f && idx < sd.ho_f.length) return { f: sd.ho_f[idx], t: sd.ho_t[idx] || 0 };
  return { f: n[17] == null ? -1 : n[17], t: n[18] || 0 };
}
function fingerColor(fid) { return FINGER_COLORS[fid] || '#38bdf8'; }
const smooth01 = u => { const c = Math.max(0, Math.min(1, u)); return c * c * (3 - 2 * c); };
function prepCanvas(canvas) {
  const r = canvas.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  const w = Math.max(10, Math.round(r.width)), h = Math.max(10, Math.round(r.height));
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}
function buildCamera(w, h) {
  const cp = Math.cos(state.pitch), sp = Math.sin(state.pitch);
  const sy = Math.sin(state.yaw), cy = Math.cos(state.yaw);
  const cam = { x: TARGET.x + state.dist * cp * sy, y: TARGET.y + state.dist * sp, z: TARGET.z - state.dist * cp * cy };
  const fx = TARGET.x - cam.x, fy = TARGET.y - cam.y, fz = TARGET.z - cam.z;
  const fl = Math.hypot(fx, fy, fz) || 1;
  const fwd = { x: fx / fl, y: fy / fl, z: fz / fl };
  const rl = Math.hypot(fwd.z, -fwd.x) || 1;
  const right = { x: fwd.z / rl, y: 0, z: -fwd.x / rl };
  const up = { x: fwd.y * right.z - fwd.z * right.y, y: fwd.z * right.x - fwd.x * right.z, z: fwd.x * right.y - fwd.y * right.x };
  const focal = Math.min(w, h) * 0.92, cx0 = w * 0.5, cy0 = h * 0.56;
  const toCam = (wx, wy, wz) => {
    const vx = wx - cam.x, vy = wy - cam.y, vz = wz - cam.z;
    return { x: vx * right.x + vy * right.y + vz * right.z, y: vx * up.x + vy * up.y + vz * up.z, z: vx * fwd.x + vy * fwd.y + vz * fwd.z };
  };
  const projectCam = p => ({ x: cx0 + (p.x * focal) / p.z, y: cy0 - (p.y * focal) / p.z, z: p.z });
  const clipSeg = (a, b) => {
    if (a.z < NEAR_Z && b.z < NEAR_Z) return null;
    if (a.z < NEAR_Z) { const u = (NEAR_Z - a.z) / (b.z - a.z); return [{ x: a.x + (b.x - a.x) * u, y: a.y + (b.y - a.y) * u, z: NEAR_Z }, b]; }
    if (b.z < NEAR_Z) { const u = (NEAR_Z - b.z) / (a.z - b.z); return [a, { x: b.x + (a.x - b.x) * u, y: b.y + (a.y - b.y) * u, z: NEAR_Z }]; }
    return [a, b];
  };
  const clipPoly = pts => {
    const out = [], n = pts.length;
    for (let i = 0; i < n; i++) {
      const cur = pts[i], prev = pts[(i + n - 1) % n], ci = cur.z >= NEAR_Z, pi = prev.z >= NEAR_Z;
      if (ci) {
        if (!pi) { const u = (NEAR_Z - prev.z) / (cur.z - prev.z); out.push({ x: prev.x + (cur.x - prev.x) * u, y: prev.y + (cur.y - prev.y) * u, z: NEAR_Z }); }
        out.push(cur);
      } else if (pi) {
        const u = (NEAR_Z - prev.z) / (cur.z - prev.z);
        out.push({ x: prev.x + (cur.x - prev.x) * u, y: prev.y + (cur.y - prev.y) * u, z: NEAR_Z });
      }
    }
    return out;
  };
  return { toCam, projectCam, clipSeg, clipPoly };
}
function sampleChainPts(pts, tMs) {
  if (!pts || pts.length < 3) return null;
  if (tMs <= pts[0]) return { nx: pts[1], ny: pts[2] };
  const last = pts.length - 3;
  if (tMs >= pts[last]) return { nx: pts[last + 1], ny: pts[last + 2] };
  for (let i = 0; i < last; i += 3) {
    const t0 = pts[i], t1 = pts[i + 3];
    if (t0 <= tMs && tMs <= t1) {
      const u = t1 > t0 ? (tMs - t0) / (t1 - t0) : 0;
      return { nx: pts[i + 1] + (pts[i + 4] - pts[i + 1]) * u, ny: pts[i + 2] + (pts[i + 5] - pts[i + 2]) * u };
    }
  }
  return { nx: pts[last + 1], ny: pts[last + 2] };
}
function computeEdgeOffsets() {
  const key = state.mode + ':' + state.playerStrategy;
  if (_edgeOffCache[key]) return _edgeOffCache[key];
  const notes = CHART_DATA.notes;
  const off = new Array(notes.length).fill(0);
  const _pairOff = (fi, fj) => {
    const li = isLeftFinger(fi), lj = isLeftFinger(fj);
    if (li !== lj) return li ? -0.28 : 0.28;
    if (fi !== fj) {
      // Same-hand alternating trill edge offset (e.g. R1 left / R2 right, L1 right / L2 left)
      const ri = Math.floor(fi / 2), rj = Math.floor(fj / 2);
      if (ri !== rj) {
        if (li) return ri < rj ? 0.26 : -0.26;
        return ri < rj ? -0.26 : 0.26;
      }
    }
    return 0;
  };
  for (let i = 0; i < notes.length; i++) {
    const n = notes[i];
    if (n[2] === 2) continue;
    const fi = noteFingerIdx(n, i);
    for (let j = i - 1; j >= 0; j--) {
      const o = notes[j];
      if (n[0] - o[0] > 165) break;
      if (o[2] === 2) continue;
      if (Math.abs(o[3] - n[3]) <= 0.20 && Math.abs(o[4] - n[4]) <= 0.20) {
        const d = _pairOff(fi, noteFingerIdx(o, j));
        if (d !== 0) { off[i] = d; break; }
      }
    }
    if (off[i] !== 0) continue;
    for (let j = i + 1; j < notes.length; j++) {
      const o = notes[j];
      if (o[0] - n[0] > 165) break;
      if (o[2] === 2) continue;
      if (Math.abs(o[3] - n[3]) <= 0.20 && Math.abs(o[4] - n[4]) <= 0.20) {
        const d = _pairOff(fi, noteFingerIdx(o, j));
        if (d !== 0) { off[i] = d; break; }
      }
    }
  }
  _edgeOffCache[key] = off;
  return off;
}
function interpHandAt(fid, tMs) {
  const notes = CHART_DATA.notes;
  const cpts = CHART_DATA.cpts || null;
  const edgeOff = computeEdgeOffsets();
  for (let idx = 0; idx < notes.length; idx++) {
    const n = notes[idx];
    const nf = noteFingerIdx(n, idx);
    const eo = edgeOff[idx] || 0;
    const ho = noteHandover(n, idx);
    if (ho.f >= 0 && ho.t > n[0]) {
      if (nf === fid && n[0] <= tMs && tMs <= ho.t) return { nx: n[3] + eo, ny: n[4], active: true };
      if (ho.f === fid && ho.t - 35 <= tMs && tMs <= n[1]) return { nx: n[3] + eo, ny: n[4], active: true };
      continue;
    }
    if (nf !== fid) continue;
    if (n[0] <= tMs && tMs <= n[1] && n[1] > n[0]) {
      if (n[2] === 2 && cpts && cpts[idx]) {
        const sp = sampleChainPts(cpts[idx], tMs);
        if (sp) return { nx: sp.nx, ny: sp.ny, active: true };
      }
      return { nx: n[3] + eo, ny: n[4], active: true };
    }
  }
  let prev = null, prevIdx = -1, prevEnd = -1, next = null, nextIdx = -1, nextStart = 1e12;
  for (let idx = 0; idx < notes.length; idx++) {
    const n = notes[idx];
    const nf = noteFingerIdx(n, idx);
    const ho = noteHandover(n, idx);
    if (nf === fid) {
      const effEnd = (ho.f >= 0 && ho.t > n[0]) ? ho.t : n[1];
      if (effEnd <= tMs) {
        if (!prev || effEnd > prevEnd || (effEnd === prevEnd && n[0] > prev[0])) { prev = n; prevIdx = idx; prevEnd = effEnd; }
      } else if (n[0] > tMs && n[0] < nextStart) {
        next = n; nextIdx = idx; nextStart = n[0];
      }
    } else if (ho.f === fid && ho.t > n[0]) {
      if (n[1] <= tMs) {
        if (!prev || n[1] > prevEnd || (n[1] === prevEnd && ho.t > prev[0])) { prev = n; prevIdx = idx; prevEnd = n[1]; }
      } else if (ho.t - 35 > tMs && ho.t - 35 < nextStart) {
        next = n; nextIdx = idx; nextStart = ho.t - 35;
      }
    }
  }
  const isLeft = isLeftFinger(fid);
  const isPrim = isPrimaryFinger(fid);
  const homeX = isLeft ? -0.85 : 0.85, homeY = 0.22;
  if (prev && next) {
    const pEnd = prevEnd, peo = prev[2] === 2 ? 0 : (edgeOff[prevIdx] || 0), neo = next[2] === 2 ? 0 : (edgeOff[nextIdx] || 0);
    const px = prev[5] + peo, py = prev[6], nx = next[3] + neo, ny = next[4];
    const gap = Math.max(1, nextStart - pEnd);
    const active = Math.abs(tMs - pEnd) <= 55 || Math.abs(nextStart - tMs) <= 55;
    if (gap <= 220) {
      const u = smooth01((tMs - pEnd) / gap);
      return { nx: px + (nx - px) * u, ny: py + (ny - py) * u, active };
    }
    if (gap <= 950) {
      const leadStart = nextStart - 170;
      if (tMs <= leadStart) return { nx: px, ny: py, active };
      const u = smooth01((tMs - leadStart) / 170);
      return { nx: px + (nx - px) * u, ny: py + (ny - py) * u, active };
    }
    if (!isPrim && tMs - pEnd > 260 && nextStart - tMs > 200) return null;
    if (tMs - pEnd <= 260) return { nx: px, ny: py, active: tMs - pEnd <= 55 };
    if (tMs - pEnd <= 600) {
      const u = smooth01((tMs - pEnd - 260) / 340);
      return { nx: px + (homeX - px) * u, ny: py + (homeY - py) * u, active: false };
    }
    if (tMs >= nextStart - 170) {
      const u = smooth01((tMs - (nextStart - 170)) / 170);
      return { nx: homeX + (nx - homeX) * u, ny: homeY + (ny - homeY) * u, active };
    }
    return { nx: homeX, ny: homeY, active: false };
  }
  if (prev) {
    const pEnd = prevEnd, peo = prev[2] === 2 ? 0 : (edgeOff[prevIdx] || 0);
    const px = prev[5] + peo, py = prev[6];
    if (!isPrim && tMs - pEnd > 260) return null;
    if (tMs - pEnd <= 260) return { nx: px, ny: py, active: tMs - pEnd <= 55 };
    const u = smooth01((tMs - pEnd - 260) / 340);
    return { nx: px + (homeX - px) * u, ny: py + (homeY - py) * u, active: false };
  }
  if (next) {
    const neo = next[2] === 2 ? 0 : (edgeOff[nextIdx] || 0);
    if (!isPrim && nextStart - tMs > 200) return null;
    if (tMs >= nextStart - 170) {
      const u = smooth01((tMs - (nextStart - 170)) / 170);
      return { nx: homeX + (next[3] + neo - homeX) * u, ny: homeY + (next[4] - homeY) * u, active: nextStart - tMs <= 55 };
    }
    return !isPrim ? null : { nx: homeX, ny: homeY, active: false };
  }
  return !isPrim ? null : { nx: homeX, ny: homeY, active: false };
}
function drawHeatmap() {
  const { ctx, w, h } = prepCanvas(document.getElementById('canvas-heatmap'));
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = '#020617'; ctx.fillRect(0, 0, w, h);
  const sd = activeStratData();
  const bins = state.mode === 'charter' ? CHART_DATA.bc : ((sd && sd.bins) ? sd.bins : CHART_DATA.bp);
  const cap = Math.min(Math.max(...CHART_DATA.bc, ...CHART_DATA.bp, 10), 260);
  const bw = w / bins.length;
  CHART_DATA.issues.forEach(i => {
    ctx.fillStyle = i.sev === 'error' ? '#ef4444' : (i.sev === 'warning' ? '#f59e0b' : '#38bdf8');
    ctx.fillRect((i.t0 / maxT) * w - 1, 2, 2.5, 6);
  });
  bins.forEach((v, idx) => {
    const r = Math.min(1, v / cap), bh = Math.max(2, r * (h - 22));
    ctx.fillStyle = v > 100 ? '#ef4444' : (v > 35 ? '#f59e0b' : (state.mode === 'charter' ? '#38bdf8' : '#22c55e'));
    ctx.globalAlpha = 0.25 + 0.65 * r;
    ctx.fillRect(idx * bw, h - 10 - bh, Math.max(1, bw - 0.5), bh);
  });
  ctx.globalAlpha = 1;
  ctx.strokeStyle = '#f8fafc'; ctx.lineWidth = 2;
  const cx = (state.t / maxT) * w;
  ctx.beginPath(); ctx.moveTo(cx, 0); ctx.lineTo(cx, h); ctx.stroke();
}
function draw3D() {
  const { ctx, w, h } = prepCanvas(document.getElementById('canvas-3d'));
  const cam = buildCamera(w, h);
  const g = ctx.createLinearGradient(0, 0, 0, h);
  g.addColorStop(0, '#0f172a'); g.addColorStop(1, '#020617');
  ctx.fillStyle = g; ctx.fillRect(0, 0, w, h);
  const zScale = 0.045 * state.noteSpeed, aheadMs = 2200 / state.noteSpeed;
  const tLo = state.t - 180, tHi = state.t + aheadMs, zBack = -7.0, zFar = aheadMs * zScale;
  const tToZ = t => (t - state.t) * zScale;
  const quad = (pts, fill, alpha, stroke, lw) => {
    const cp = cam.clipPoly(pts.map(p => cam.toCam(p[0], p[1], p[2])));
    if (cp.length < 3) return;
    ctx.save(); ctx.globalAlpha = alpha; ctx.beginPath();
    cp.forEach((p, i) => { const s = cam.projectCam(p); if (i === 0) ctx.moveTo(s.x, s.y); else ctx.lineTo(s.x, s.y); });
    ctx.closePath();
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw || 1; ctx.stroke(); }
    ctx.restore();
  };
  const line = (a, b, stroke, lw, alpha, dash) => {
    const seg = cam.clipSeg(cam.toCam(a[0], a[1], a[2]), cam.toCam(b[0], b[1], b[2]));
    if (!seg) return;
    const p0 = cam.projectCam(seg[0]), p1 = cam.projectCam(seg[1]);
    ctx.save(); ctx.globalAlpha = alpha == null ? 1 : alpha; ctx.strokeStyle = stroke; ctx.lineWidth = lw || 1;
    if (dash) ctx.setLineDash(dash);
    ctx.beginPath(); ctx.moveTo(p0.x, p0.y); ctx.lineTo(p1.x, p1.y); ctx.stroke(); ctx.restore();
  };
  quad([[-8.5, 0, zBack], [8.5, 0, zBack], [8.5, 0, zFar], [-8.5, 0, zFar]], '#0f172a', 0.85, '#334155', 1.4);
  for (let d = -2; d <= 2; d++) {
    line([d * LANE_W, 0, zBack], [d * LANE_W, 0, zFar], Math.abs(d) === 2 ? '#38bdf8' : '#1e293b', Math.abs(d) === 2 ? 1.8 : 1.0, 0.75);
  }
  const beatMs = 60000 / (CHART_DATA.base_bpm || 120);
  for (let b = Math.max(0, Math.floor(tLo / beatMs)); b <= Math.ceil(tHi / beatMs); b++) {
    const wz = tToZ(b * beatMs);
    if (wz < zBack || wz > zFar) continue;
    const isBar = b % 4 === 0;
    line([-8.5, 0.01, wz], [8.5, 0.01, wz], isBar ? '#64748b' : '#1e293b', isBar ? 1.5 : 0.8, isBar ? 0.65 : 0.45);
  }
  CHART_DATA.issues.forEach(i => {
    if (i.t1 < tLo || i.t0 > tHi) return;
    const sel = i.id === state.selectedIssueId;
    const z0 = Math.max(zBack, tToZ(i.t0 - 30)), z1 = Math.min(zFar, tToZ(i.t1 + 30));
    if (z1 <= z0) return;
    const col = i.sev === 'error' ? '#ef4444' : (i.sev === 'warning' ? '#f59e0b' : '#38bdf8');
    quad([[-8.5, 0.015, z0], [8.5, 0.015, z0], [8.5, 0.015, z1], [-8.5, 0.015, z1]], col, sel ? 0.28 : 0.08, sel ? col : null, 1.8);
  });
  const list = [];
  CHART_DATA.notes.forEach((n, idx) => {
    if (n[2] !== 1 || n[1] < tLo || n[0] > tHi) return;
    const isRB = state.mode === 'charter' && state.showRedBlue && n[14] === 1;
    const fc = fingerColor(noteFingerIdx(n, idx)), wx = n[3] * LANE_W, z0 = Math.max(0, tToZ(n[0])), z1 = Math.min(zFar, tToZ(n[1]));
    if (z1 <= z0) return;
    const ha = (n[0] <= state.t && state.t <= n[1]) ? 0.65 : 0.42;
    list.push({ z: cam.toCam(wx, 0.03, (z0 + z1) * 0.5).z, draw: () => {
      if (isRB) {
        quad([[wx - 1.65, 0.03, z0], [wx, 0.03, z0], [wx, 0.03, z1], [wx - 1.65, 0.03, z1]], '#38bdf8', ha, '#38bdf8', 1.2);
        quad([[wx, 0.03, z0], [wx + 1.65, 0.03, z0], [wx + 1.65, 0.03, z1], [wx, 0.03, z1]], '#fb7185', ha, '#fb7185', 1.2);
      } else {
        quad([[wx - 1.65, 0.03, z0], [wx + 1.65, 0.03, z0], [wx + 1.65, 0.03, z1], [wx - 1.65, 0.03, z1]], fc, ha, fc, 1.4);
      }
    } });
  });
  (CHART_DATA.traces || []).forEach(tr => {
    if (tr[3] < tLo || tr[0] > tHi) return;
    const p0 = [tr[1] * LANE_W, tr[2] * LANE_W, tToZ(tr[0])], p1 = [tr[4] * LANE_W, tr[5] * LANE_W, tToZ(tr[3])];
    list.push({ z: cam.toCam((p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5, (p0[2] + p1[2]) * 0.5).z, draw: () => line(p0, p1, '#64748b', 1.3, 0.45, [4, 4]) });
  });
  connPairs.forEach(cp => {
    if (cp[0] < tLo || cp[0] > tHi) return;
    const wz = tToZ(cp[0]), p0 = [cp[1] * LANE_W, cp[2] * LANE_W, wz], p1 = [cp[3] * LANE_W, cp[4] * LANE_W, wz];
    list.push({ z: cam.toCam((p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5, wz).z, draw: () => line(p0, p1, '#e2e8f0', 1.3, 0.35) });
  });
  CHART_DATA.arcs.forEach(a => {
    const pts = a[1], ac = a[0] === 0 ? '#38bdf8' : (a[0] === 1 ? '#f43f5e' : '#22c55e');
    if (pts[pts.length - 3] < tLo || pts[0] > tHi) return;
    for (let i = 0; i < pts.length - 3; i += 3) {
      let st0 = pts[i], nx0 = pts[i + 1], ny0 = pts[i + 2], st1 = pts[i + 3], nx1 = pts[i + 4], ny1 = pts[i + 5];
      if (st1 < tLo || st0 > tHi) continue;
      if (st1 > st0) {
        if (st0 < tLo) { const u = (tLo - st0) / (st1 - st0); nx0 += (nx1 - nx0) * u; ny0 += (ny1 - ny0) * u; st0 = tLo; }
        if (st1 > tHi) { const u = (tHi - st0) / (st1 - st0); nx1 = nx0 + (nx1 - nx0) * u; ny1 = ny0 + (ny1 - ny0) * u; st1 = tHi; }
      }
      const x0 = nx0 * LANE_W, y0 = ny0 * LANE_W, z0 = tToZ(st0), x1 = nx1 * LANE_W, y1 = ny1 * LANE_W, z1 = tToZ(st1);
      const mz = cam.toCam((x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5).z;
      list.push({ z: mz + 2, draw: () => quad([[x0 - 0.58, 0.02, z0], [x0 + 0.58, 0.02, z0], [x1 + 0.58, 0.02, z1], [x1 - 0.58, 0.02, z1]], ac, 0.16, null, 0) });
      list.push({ z: mz, draw: () => { quad([[x0 - 0.72, y0, z0], [x0 + 0.72, y0, z0], [x1 + 0.72, y1, z1], [x1 - 0.72, y1, z1]], ac, 0.72, '#f8fafc', 0.4); line([x0, y0, z0], [x1, y1, z1], ac, 2.2, 0.95); } });
      if (st0 <= state.t && state.t <= st1) {
        const u = st1 > st0 ? (state.t - st0) / (st1 - st0) : 0, bx = x0 + (x1 - x0) * u, by = y0 + (y1 - y0) * u;
        list.push({ z: cam.toCam(bx, by * 0.5, 0).z - 0.1, draw: () => line([bx, 0, 0], [bx, by, 0], ac, 2.4, 0.85) });
      }
    }
  });
  const badges = [];
  CHART_DATA.notes.forEach((n, idx) => {
    if (n[0] < tLo || n[0] > tHi) return;
    const isRB = state.mode === 'charter' && state.showRedBlue && n[14] === 1;
    const fid = noteFingerIdx(n, idx), fc = fingerColor(fid), wx = n[3] * LANE_W, wy = n[4] * LANE_W, wz = tToZ(n[0]);
    const isAux = !isPrimaryFinger(fid);
    const mc = cam.toCam(wx, wy, wz);
    if (mc.z < NEAR_Z) return;
    list.push({ z: mc.z, draw: () => {
      if (n[2] === 0) {
        if (isRB) {
          quad([[wx - 1.7, 0.08, wz - 0.5], [wx, 0.08, wz - 0.5], [wx, 0.08, wz + 0.5], [wx - 1.7, 0.08, wz + 0.5]], '#38bdf8', 0.94, '#f8fafc', 1.0);
          quad([[wx, 0.08, wz - 0.5], [wx + 1.7, 0.08, wz - 0.5], [wx + 1.7, 0.08, wz + 0.5], [wx, 0.08, wz + 0.5]], '#fb7185', 0.94, '#f8fafc', 1.0);
        } else {
          quad([[wx - 1.7, 0.08, wz - 0.5], [wx + 1.7, 0.08, wz - 0.5], [wx + 1.7, 0.08, wz + 0.5], [wx - 1.7, 0.08, wz + 0.5]], fc, 0.92, isAux ? '#fef08a' : '#f8fafc', isAux ? 1.8 : 1.1);
        }
      } else if (n[2] === 3) {
        line([wx, 0, wz], [wx, wy, wz], isRB ? '#94a3b8' : fc, 1, 0.25, [3, 3]);
        const aq = [[wx - 1.6, wy - 0.4, wz], [wx + 1.6, wy - 0.4, wz], [wx + 1.6, wy + 0.4, wz], [wx - 1.6, wy + 0.4, wz]];
        quad(aq, '#0f172a', 0.92, null, 0);
        if (isRB) {
          quad([[wx - 1.6, wy - 0.4, wz], [wx, wy - 0.4, wz], [wx, wy + 0.4, wz], [wx - 1.6, wy + 0.4, wz]], '#38bdf8', 0.46, '#38bdf8', 2.2);
          quad([[wx, wy - 0.4, wz], [wx + 1.6, wy - 0.4, wz], [wx + 1.6, wy + 0.4, wz], [wx, wy + 0.4, wz]], '#fb7185', 0.46, '#fb7185', 2.2);
        } else {
          quad(aq, fc, 0.35, fc, 2.4);
        }
      } else {
        if (isRB) {
          quad([[wx, wy + 0.5, wz], [wx, wy - 0.5, wz], [wx - 1.0, wy, wz]], '#38bdf8', 0.92, '#f8fafc', 1.2);
          quad([[wx, wy + 0.5, wz], [wx + 1.0, wy, wz], [wx, wy - 0.5, wz]], '#fb7185', 0.92, '#f8fafc', 1.2);
        } else {
          quad([[wx, wy + 0.5, wz], [wx + 1.0, wy, wz], [wx, wy - 0.5, wz], [wx - 1.0, wy, wz]], fc, 0.92, '#f8fafc', 1.4);
        }
      }
      const cFid = n[7], pFid = activeStratData() ? noteFingerIdx(n, idx) : n[8];
      const div = cFid !== pFid;
      const ho = noteHandover(n, idx);
      const showLbl = state.labelMode === 'all' || (state.labelMode === 'special' && (isAux || div || isRB || ho.f >= 0));
      if (showLbl && mc.z < 58) badges.push({ p: cam.projectCam(mc), fid, fc, div, isRB, hoFid: ho.f, kind: n[2] });
    } });
  });
  list.sort((a, b) => b.z - a.z); list.forEach(item => item.draw());
  quad([[-8.5, 0, 0], [8.5, 0, 0], [8.5, 5.5, 0], [-8.5, 5.5, 0]], '#38bdf8', 0.05, '#38bdf8', 1.0);
  line([-8.7, 0.04, 0], [8.7, 0.04, 0], '#f8fafc', 3.0, 0.9);
  line([-8.7, 5.5, 0], [8.7, 5.5, 0], '#38bdf8', 2.2, 0.8);
  badges.sort((a, b) => b.p.z - a.p.z);
  ctx.font = 'bold 12px ui-monospace, monospace'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  badges.forEach(b => {
    const baseTxt = b.isRB ? (b.fid < 2 ? 'L0/R0' : (b.fid < 4 ? 'L/R' : FINGERS[b.fid])) : (b.hoFid >= 0 ? (FINGERS[b.fid] + '→' + FINGERS[b.hoFid]) : FINGERS[b.fid]);
    const txt = baseTxt + (b.div ? '⚡' : ''), tw = ctx.measureText(txt).width + 8, by = b.p.y - (b.kind === 3 ? 14 : 11);
    if (b.isRB) {
      ctx.fillStyle = '#38bdf8'; ctx.beginPath(); ctx.roundRect(b.p.x - tw / 2, by - 9, tw / 2, 18, [5, 0, 0, 5]); ctx.fill();
      ctx.fillStyle = '#fb7185'; ctx.beginPath(); ctx.roundRect(b.p.x, by - 9, tw / 2, 18, [0, 5, 5, 0]); ctx.fill();
    } else {
      ctx.fillStyle = b.fc; ctx.beginPath(); ctx.roundRect(b.p.x - tw / 2, by - 9, tw, 18, 5); ctx.fill();
    }
    ctx.fillStyle = '#020617'; ctx.fillText(txt, b.p.x, by + 0.5);
  });
  const hands = [];
  for (let fid = 0; fid < 8; fid++) { const hp = interpHandAt(fid, state.t); if (hp) hands.push({ fid, ...hp }); }
  const l1 = hands.find(h => h.fid === 2), r1 = hands.find(h => h.fid === 3);
  const crossEl = document.getElementById('readout-cross');
  if (l1 && r1 && l1.nx > r1.nx + 0.05) {
    crossEl.textContent = '反手深度 ' + (l1.nx - r1.nx).toFixed(2) + ' 軌寬';
    line([l1.nx * LANE_W, l1.ny * LANE_W, 0], [r1.nx * LANE_W, r1.ny * LANE_W, 0], '#f59e0b', 2.5, 0.9, [6, 4]);
  } else { crossEl.textContent = '正常手位'; }
  if (state.handOpacity > 0.01) {
    // Draw subtle same-hand skeleton connector lines between simultaneously active fingers
    for (const isL of [true, false]) {
      const grp = hands.filter(hd => isLeftFinger(hd.fid) === isL && (hd.active || !isPrimaryFinger(hd.fid)));
      if (grp.length >= 2) {
        const anchor = grp.find(hd => isPrimaryFinger(hd.fid)) || grp[0];
        grp.forEach(hd => {
          if (hd === anchor) return;
          line([anchor.nx * LANE_W, anchor.ny * LANE_W, 0], [hd.nx * LANE_W, hd.ny * LANE_W, 0], isL ? '#7dd3fc' : '#fda4af', 1.8, 0.55 * state.handOpacity, [4, 3]);
        });
      }
    }
    hands.forEach(hd => {
      const wx = hd.nx * LANE_W, wy = hd.ny * LANE_W, cp = cam.toCam(wx, wy, 0);
      if (cp.z < NEAR_Z) return;
      if (wy > 0.25) line([wx, 0, 0], [wx, wy, 0], fingerColor(hd.fid), 1.4, 0.45 * state.handOpacity, [3, 3]);
      const sp = cam.projectCam(cp), fc = fingerColor(hd.fid), rad = (hd.active ? 18 : 14) * state.handSize;
      ctx.save();
      ctx.globalAlpha = (hd.active ? 0.95 : 0.78) * state.handOpacity;
      ctx.fillStyle = fc;
      ctx.beginPath(); ctx.arc(sp.x, sp.y, rad, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = '#f8fafc'; ctx.lineWidth = Math.max(1, 2 * state.handSize); ctx.stroke();
      if (rad >= 8) {
        ctx.font = 'bold ' + Math.max(10, Math.round(12 * state.handSize)) + 'px ui-monospace, monospace';
        ctx.fillStyle = '#020617'; ctx.fillText(FINGERS[hd.fid], sp.x, sp.y + 0.5);
      }
      ctx.restore();
    });
  }
  const comboNow = comboAt(state.t);
  const comboMax = (CHART_DATA.combo_times || []).length;
  if (comboMax > 0) {
    ctx.save();
    ctx.textAlign = 'right';
    ctx.textBaseline = 'top';
    ctx.font = '800 32px ui-monospace, system-ui, sans-serif';
    ctx.fillStyle = 'rgba(248, 250, 252, 0.88)';
    ctx.fillText(String(comboNow), w - 20, 14);
    ctx.font = '700 11px ui-monospace, system-ui, sans-serif';
    ctx.fillStyle = 'rgba(56, 189, 248, 0.90)';
    ctx.fillText('COMBO / ' + comboMax, w - 20, 48);
    ctx.restore();
  }
  ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic';
}
function comboAt(tMs) {
  const arr = CHART_DATA.combo_times;
  if (!arr || !arr.length) return 0;
  let lo = 0, hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid] <= tMs) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}
function drawAll() {
  document.getElementById('readout-time').textContent = fmtTime(state.t);
  const cEl = document.getElementById('readout-combo');
  if (cEl) {
    const arr = CHART_DATA.combo_times || [];
    cEl.textContent = comboAt(state.t) + ' / ' + arr.length;
  }
  drawHeatmap(); draw3D();
}
function switchMode(mode) {
  state.mode = mode;
  const bc = document.getElementById('btn-charter'), bp = document.getElementById('btn-player');
  if (bc) bc.classList.toggle('active', mode === 'charter');
  if (bp) bp.classList.toggle('active', mode === 'player');
  const vc = document.getElementById('view-charter'), vp = document.getElementById('view-player');
  if (vc) vc.classList.toggle('hidden', mode !== 'charter');
  if (vp) vp.classList.toggle('hidden', mode !== 'player');
  updateStratBar();
  drawAll();
}
function switchStrategy(strat) {
  if (!CHART_DATA.p_strats || !CHART_DATA.p_strats[strat]) return;
  state.playerStrategy = strat;
  updateStratBar();
  drawAll();
}
function syncAudioToChart(autoPlay) {
  if (!audioLoaded) return;
  const targetSec = (state.t + audioOffsetMs) / 1000;
  const dur = Number.isFinite(audioEl.duration) ? audioEl.duration : 1e9;
  audioEl.playbackRate = state.speed;
  if (targetSec >= 0 && targetSec < dur) {
    if (Math.abs(audioEl.currentTime - targetSec) > 0.04) {
      try { audioEl.currentTime = targetSec; } catch (_) {}
    }
    if (autoPlay && state.playing && audioEl.paused) {
      audioEl.play().catch(() => {});
    }
  } else {
    if (!audioEl.paused) audioEl.pause();
  }
}
function togglePlay() {
  state.playing = !state.playing;
  const btn = document.getElementById('btn-play');
  if (btn) btn.textContent = state.playing ? '⏸ 暫停' : '▶ 播放';
  if (state.playing) {
    state.lastFrameTs = 0;
    syncAudioToChart(true);
    requestAnimationFrame(tick);
  } else if (audioLoaded && !audioEl.paused) {
    audioEl.pause();
  }
}
function stepTime(deltaMs) {
  state.t = Math.max(0, Math.min(maxT, state.t + deltaMs));
  scrubber.value = String(Math.round(state.t));
  syncAudioToChart(state.playing);
  drawAll();
}
function jumpToIssue(issueId) {
  const iss = (CHART_DATA.issues || []).find(x => x.id === issueId);
  if (!iss) return;
  state.selectedIssueId = issueId; state.t = iss.t0; state.playing = false;
  document.getElementById('btn-play').textContent = '▶ 播放';
  if (audioLoaded && !audioEl.paused) audioEl.pause();
  syncAudioToChart(false);
  scrubber.value = String(iss.t0);
  document.querySelectorAll('.issue-card').forEach(el => el.classList.toggle('selected', el.dataset.id === issueId));
  drawAll();
}
function tick(ts) {
  if (!state.playing) return;
  if (!state.lastFrameTs) state.lastFrameTs = ts;
  const dt = (ts - state.lastFrameTs) * state.speed;
  state.lastFrameTs = ts;
  if (audioLoaded) {
    const targetSec = (state.t + audioOffsetMs) / 1000;
    const dur = Number.isFinite(audioEl.duration) ? audioEl.duration : 1e9;
    if (targetSec >= 0 && targetSec < dur && !audioEl.paused && !audioEl.ended) {
      state.t = Math.max(0, audioEl.currentTime * 1000 - audioOffsetMs);
    } else {
      state.t += dt;
      if (state.t + audioOffsetMs >= 0 && (state.t + audioOffsetMs) / 1000 < dur && audioEl.paused) {
        syncAudioToChart(true);
      }
    }
  } else {
    state.t += dt;
  }
  if (state.t > maxT) {
    state.t = 0;
    syncAudioToChart(state.playing);
  }
  scrubber.value = String(Math.round(state.t));
  drawAll();
  requestAnimationFrame(tick);
}
function renderIssuesSidebar(issues) {
  document.getElementById('issue-heading').textContent = '審譜問題與建議 (' + issues.length + ' 筆)';
  const wrap = document.getElementById('issues-list');
  if (!issues.length) {
    wrap.innerHTML = '<div class="mono">未發現明顯手序異常或正攻衝突。</div>';
    return;
  }
  wrap.innerHTML = issues.map(iss => {
    const lineTxt = (iss.ln && iss.ln.length) ? iss.ln.join(',') : '-';
    const sugs = (iss.sugs || []).map(sg => {
      const tag = sg.t === 'charter' ? '譜師改譜' : '玩家拆譜';
      const sn = (sg.o && sg.s) ? ('<pre class="snippet">- ' + escHtml(sg.o) + '\\n+ ' + escHtml(sg.s) + '</pre>') : '';
      return '<div class="sug"><b>[' + tag + ']</b> ' + escHtml(sg.m) + sn + '</div>';
    }).join('');
    return '<button type="button" class="issue-card sev-' + escHtml(iss.sev) + '" data-id="' + escHtml(iss.id) + '">' +
      '<div><span class="badge badge-' + escHtml(iss.sev) + '">' + escHtml((iss.sev || '').toUpperCase()) + '</span>' +
      '<b>' + escHtml(iss.cat) + '</b></div>' +
      '<div class="meta">' + escHtml(iss.bb) + ' | 行: ' + escHtml(lineTxt) + '</div>' +
      '<div class="msg">' + escHtml(iss.msg) + '</div>' + sugs + '</button>';
  }).join('');
  wrap.querySelectorAll('.issue-card').forEach(btn => {
    btn.addEventListener('click', () => jumpToIssue(btn.dataset.id));
  });
}
function loadChartData(payload) {
  CHART_DATA = payload;
  _edgeOffCache = {};
  maxT = Math.max(CHART_DATA.end_ms || CHART_DATA.duration_ms || 1000, 1000);
  baseBeatMs = 60000 / (CHART_DATA.base_bpm || 120);
  audioOffsetMs = parseInt(CHART_DATA.audio_offset || 0, 10) || 0;
  numOffset.value = String(audioOffsetMs);
  state.t = 0; state.playing = false; state.selectedIssueId = null;
  document.getElementById('btn-play').textContent = '▶ 播放';
  if (audioLoaded && !audioEl.paused) audioEl.pause();
  scrubber.max = String(maxT);
  scrubber.value = '0';
  if (CHART_DATA.default_strat) state.playerStrategy = CHART_DATA.default_strat;
  const titleEl = document.getElementById('app-title');
  if (titleEl) titleEl.textContent = 'ArcCreate 3D 手序審譜視覺化 — ' + (CHART_DATA.chart_id || 'untitled');
  const st = CHART_DATA.stats || {};
  [['stat-score', st.score], ['stat-twof', st.twof], ['stat-alt', st.alt],
   ['stat-cross', st.cross], ['stat-comply', st.comply], ['stat-align', st.align]].forEach(([id, val]) => {
    const el = document.getElementById(id);
    if (el && val != null) el.textContent = String(val);
  });
  const mWrap = document.getElementById('mode-toggle-wrap');
  if (mWrap && CHART_DATA.has_charter && CHART_DATA.has_player) {
    mWrap.innerHTML = '<div class="tabs">' +
      '<button id="btn-charter" class="' + (state.mode === 'charter' ? 'active' : '') + '" onclick="switchMode(\\'charter\\')">譜師正攻 (Charter)</button>' +
      '<button id="btn-player" class="' + (state.mode === 'player' ? 'active' : '') + '" onclick="switchMode(\\'player\\')">玩家實戰 (Player)</button>' +
      '</div>';
  }
  rebuildConnPairs();
  renderIssuesSidebar(CHART_DATA.issues || []);
  updateStratBar();
  drawAll();
}
async function analyzeUploadedAff(file) {
  if (!file) return;
  const device = document.getElementById('sel-device').value || 'tablet_index';
  uploadStatus.textContent = '分析中：' + file.name + ' ...';
  let affText = '';
  try {
    affText = await file.text();
  } catch (err) {
    uploadStatus.textContent = '讀取檔案失敗';
    return;
  }
  const endpoints = location.protocol.startsWith('http')
    ? ['/api/analyze']
    : ['http://127.0.0.1:8765/api/analyze'];
  let lastErr = null;
  for (const url of endpoints) {
    try {
      const resp = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ aff_text: affText, filename: file.name, device, enable_suggestions: true }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || ('HTTP ' + resp.status));
      loadChartData(data);
      uploadStatus.textContent = '已載入：' + file.name + ' (' + ((data.notes || []).length) + ' 音符)';
      return;
    } catch (err) {
      lastErr = err;
    }
  }
  if (!location.protocol.startsWith('http')) {
    uploadStatus.textContent = '需先啟動本機服務：PYTHONPATH=src python3 -m aff_hand_analyzer serve';
  } else {
    uploadStatus.textContent = '分析失敗：' + (lastErr ? lastErr.message : '未知錯誤');
  }
}
function loadAudioFile(file) {
  if (!file) return;
  if (audioUrl) { try { URL.revokeObjectURL(audioUrl); } catch (_) {} }
  audioUrl = URL.createObjectURL(file);
  audioEl.src = audioUrl;
  audioEl.load();
  audioLoaded = true;
  audioNameEl.textContent = file.name;
  audioNameEl.title = file.name;
  uploadStatus.textContent = '已載入音訊：' + file.name;
  syncAudioToChart(state.playing);
}
function handleDroppedFiles(fileList) {
  for (const f of Array.from(fileList || [])) {
    const nm = (f.name || '').toLowerCase();
    if (nm.endsWith('.aff')) analyzeUploadedAff(f);
    else if (nm.endsWith('.ogg') || nm.endsWith('.mp3') || nm.endsWith('.wav') || nm.endsWith('.m4a') || (f.type || '').startsWith('audio/')) loadAudioFile(f);
  }
}
function applyPreset(name) {
  const p = CAM_PRESETS[name]; if (!p) return;
  state.yaw = p.yaw; state.pitch = p.pitch; state.dist = p.dist;
  document.querySelectorAll('.cam-btn').forEach(b => b.classList.toggle('active', b.dataset.cam === name));
  drawAll();
}
function triggerFileDownload(filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => { try { URL.revokeObjectURL(url); } catch (_) {} }, 1000);
}
function downloadCurrentHtml() {
  const safeJson = JSON.stringify(CHART_DATA).replace(/<\\//g, '<\\\\/');
  const startMark = '/*__CHART_DATA_START__*/';
  const endMark = '/*__CHART_DATA_END__*/';
  let fullHtml = '<!DOCTYPE html>\\n' + document.documentElement.outerHTML;
  const sIdx = fullHtml.indexOf(startMark);
  const eIdx = fullHtml.indexOf(endMark);
  if (sIdx !== -1 && eIdx !== -1 && eIdx > sIdx) {
    fullHtml = fullHtml.slice(0, sIdx + startMark.length) + safeJson + fullHtml.slice(eIdx);
  }
  const fname = (CHART_DATA.chart_id || 'chart') + '_hand_preview.html';
  triggerFileDownload(fname, fullHtml, 'text/html;charset=utf-8');
  uploadStatus.textContent = '已匯出：' + fname;
}
function downloadCurrentJson() {
  const fname = (CHART_DATA.chart_id || 'chart') + '_analysis.json';
  triggerFileDownload(fname, JSON.stringify(CHART_DATA, null, 2), 'application/json;charset=utf-8');
  uploadStatus.textContent = '已匯出：' + fname;
}
document.getElementById('btn-load-aff').addEventListener('click', () => document.getElementById('file-aff').click());
document.getElementById('file-aff').addEventListener('change', e => { if (e.target.files && e.target.files[0]) analyzeUploadedAff(e.target.files[0]); e.target.value = ''; });
document.getElementById('btn-download-html').addEventListener('click', downloadCurrentHtml);
document.getElementById('btn-download-json').addEventListener('click', downloadCurrentJson);
document.getElementById('btn-load-audio').addEventListener('click', () => document.getElementById('file-audio').click());
document.getElementById('file-audio').addEventListener('change', e => { if (e.target.files && e.target.files[0]) loadAudioFile(e.target.files[0]); e.target.value = ''; });
numOffset.addEventListener('change', () => { audioOffsetMs = parseInt(numOffset.value, 10) || 0; syncAudioToChart(state.playing); });
document.getElementById('rng-vol').addEventListener('input', e => { const v = parseFloat(e.target.value); audioEl.volume = Number.isNaN(v) ? 0.7 : v; });
const dropOverlay = document.getElementById('drop-overlay');
let dragDepth = 0;
window.addEventListener('dragenter', e => { e.preventDefault(); dragDepth++; dropOverlay.classList.remove('hidden'); });
window.addEventListener('dragover', e => { e.preventDefault(); });
window.addEventListener('dragleave', () => { dragDepth = Math.max(0, dragDepth - 1); if (!dragDepth) dropOverlay.classList.add('hidden'); });
window.addEventListener('drop', e => { e.preventDefault(); dragDepth = 0; dropOverlay.classList.add('hidden'); handleDroppedFiles(e.dataTransfer && e.dataTransfer.files); });
document.getElementById('btn-play').addEventListener('click', togglePlay);
document.getElementById('btn-prev').addEventListener('click', () => stepTime(-Math.max(10, Math.round(baseBeatMs / 4))));
document.getElementById('btn-next').addEventListener('click', () => stepTime(Math.max(10, Math.round(baseBeatMs / 4))));
document.getElementById('sel-speed').addEventListener('change', e => {
  state.speed = parseFloat(e.target.value) || 0.5;
  if (audioLoaded) audioEl.playbackRate = state.speed;
});
document.getElementById('sel-ns').addEventListener('change', e => { state.noteSpeed = parseFloat(e.target.value) || 1.5; drawAll(); });
scrubber.addEventListener('input', e => {
  state.t = parseInt(e.target.value, 10) || 0;
  syncAudioToChart(state.playing);
  drawAll();
});
document.getElementById('canvas-heatmap').addEventListener('click', e => {
  e.target.focus({ preventScroll: true });
  const r = e.target.getBoundingClientRect();
  state.t = Math.round(Math.max(0, Math.min(1, (e.clientX - r.left) / Math.max(1, r.width))) * maxT);
  scrubber.value = String(state.t);
  syncAudioToChart(state.playing);
  drawAll();
});
document.querySelectorAll('.cam-btn').forEach(b => b.addEventListener('click', () => applyPreset(b.dataset.cam)));
document.querySelectorAll('.strat-btn').forEach(b => b.addEventListener('click', () => switchStrategy(b.dataset.strat)));
document.getElementById('btn-cam-reset').addEventListener('click', () => applyPreset('orbit'));
document.getElementById('sel-labels').addEventListener('change', e => { state.labelMode = e.target.value || 'off'; draw3D(); });
document.getElementById('btn-rb').addEventListener('click', e => { state.showRedBlue = !state.showRedBlue; e.currentTarget.classList.toggle('active', state.showRedBlue); draw3D(); });
document.getElementById('rng-hand-size').addEventListener('input', e => { state.handSize = parseFloat(e.target.value) || 1.0; draw3D(); });
document.getElementById('rng-hand-alpha').addEventListener('input', e => { state.handOpacity = parseFloat(e.target.value); if (Number.isNaN(state.handOpacity)) state.handOpacity = 0.85; draw3D(); });
const c3d = document.getElementById('canvas-3d');
c3d.addEventListener('pointerdown', e => {
  c3d.focus({ preventScroll: true });
  state.dragging = true; state.dragX = e.clientX; state.dragY = e.clientY; c3d.style.cursor = 'grabbing'; c3d.setPointerCapture(e.pointerId);
});
c3d.addEventListener('pointermove', e => {
  if (!state.dragging) return;
  const dx = e.clientX - state.dragX, dy = e.clientY - state.dragY;
  state.dragX = e.clientX; state.dragY = e.clientY;
  state.yaw = Math.max(-65 * Math.PI / 180, Math.min(65 * Math.PI / 180, state.yaw - dx * 0.0065));
  state.pitch = Math.max(8 * Math.PI / 180, Math.min(62 * Math.PI / 180, state.pitch + dy * 0.0055));
  document.querySelectorAll('.cam-btn').forEach(b => b.classList.remove('active'));
  draw3D();
});
const endDrag = () => { state.dragging = false; c3d.style.cursor = 'grab'; };
c3d.addEventListener('pointerup', endDrag); c3d.addEventListener('pointercancel', endDrag);
c3d.addEventListener('wheel', e => { e.preventDefault(); state.dist = Math.max(18, Math.min(52, state.dist + e.deltaY * 0.025)); draw3D(); }, { passive: false });
window.addEventListener('keydown', e => {
  const tg = e.target;
  if (tg && (tg.isContentEditable || tg.tagName === 'TEXTAREA' || (tg.tagName === 'INPUT' && /^(text|search|number|email|url|password)$/i.test(tg.type || 'text')))) return;
  if (e.code === 'Space' || e.key === ' ') {
    e.preventDefault(); e.stopPropagation();
    if (document.activeElement && document.activeElement.tagName === 'BUTTON') document.activeElement.blur();
    togglePlay();
    return;
  }
  if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
    const ae = document.activeElement;
    if (ae && (ae.id === 'rng-hand-size' || ae.id === 'rng-hand-alpha' || ae.id === 'rng-vol')) return;
    e.preventDefault(); e.stopPropagation();
    const step = e.shiftKey ? baseBeatMs : ((e.altKey || e.ctrlKey) ? 20 : (baseBeatMs / 4));
    stepTime((e.key === 'ArrowRight' ? 1 : -1) * Math.max(10, Math.round(step)));
  }
});
window.addEventListener('keyup', e => {
  if ((e.code === 'Space' || e.key === ' ') && document.activeElement && document.activeElement.tagName === 'BUTTON') {
    e.preventDefault();
  }
});
window.addEventListener('resize', drawAll);
updateStratBar();
drawAll();
</script>
</body>
</html>
"""


def _render_template_from_payload(
    payload: dict,
    *,
    default_mode: str = "charter",
    has_both: bool = True,
    issues_html: str = '<div class="mono">請載入或拖曳 .aff 譜面檔案以開始分析。</div>',
    issue_count: int = 0,
) -> str:
    st = payload.get("stats") or {}
    toggle_html = ""
    if has_both:
        toggle_html = (
            '<div class="tabs">'
            f'<button id="btn-charter" class="{"active" if default_mode == "charter" else ""}" onclick="switchMode(\'charter\')">譜師正攻 (Charter)</button>'
            f'<button id="btn-player" class="{"active" if default_mode == "player" else ""}" onclick="switchMode(\'player\')">玩家實戰 (Player)</button>'
            "</div>"
        )
    payload_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", r"<\/")
    out = _HTML_3D_TEMPLATE
    replacements = {
        "__TITLE__": _esc(payload.get("chart_id", "preview")),
        "__SCORE__": _esc(str(st.get("score", "-"))),
        "__TWOF__": _esc(str(st.get("twof", "-"))),
        "__ALT__": _esc(str(st.get("alt", "-"))),
        "__CROSS__": _esc(str(st.get("cross", "-"))),
        "__COMPLY__": _esc(str(st.get("comply", "-"))),
        "__ALIGN__": _esc(str(st.get("align", "-"))),
        "__TOGGLE__": toggle_html,
        "__CLS_C__": "" if default_mode == "charter" else "hidden",
        "__CLS_P__": "" if default_mode == "player" else "hidden",
        "__ISSUE_COUNT__": str(issue_count),
        "__ISSUES__": issues_html,
        "__DEFAULT_MODE__": default_mode,
        "__PAYLOAD__": payload_json,
    }
    for key, val in replacements.items():
        out = out.replace(key, val)
    return out


def render_handing_html(
    chart: AffChart,
    report: AnalysisReport,
    *,
    ms_per_column: int = 4000,
) -> str:
    """Render a self-contained offline interactive 3D HTML5 highway handing viewer."""
    del ms_per_column  # Kept for signature compatibility with static SVG API
    has_both = bool(report.charter_paths and report.player_paths)
    default_mode = "charter" if report.charter_paths else "player"

    issues_html_parts: list[str] = []
    if not report.issues:
        issues_html_parts.append('<div class="mono">未發現明顯手序異常或正攻衝突。</div>')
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
                    f'<div class="sug"><b>[{tag}]</b> {_esc(sug.summary_zh)}{snippet_html}</div>'
                )
            issues_html_parts.append(
                f'<button type="button" class="issue-card sev-{sev_cls}" data-id="{_esc(iss.issue_id)}" '
                f'onclick="jumpToIssue(\'{_esc(iss.issue_id)}\')">'
                f'<div><span class="badge badge-{sev_cls}">{_esc(iss.severity.value.upper())}</span>'
                f'<b>{_esc(iss.category.value)}</b></div>'
                f'<div class="meta">{_esc(iss.bar_beat_label)} | 行: {_esc(line_txt)}</div>'
                f'<div class="msg">{_esc(iss.message_zh)}</div>'
                f'{"".join(sug_parts)}</button>'
            )

    payload = _build_3d_payload(chart, report)
    return _render_template_from_payload(
        payload,
        default_mode=default_mode,
        has_both=has_both,
        issues_html="".join(issues_html_parts),
        issue_count=len(report.issues),
    )


def render_preview_app_html(
    chart: AffChart | None = None,
    report: AnalysisReport | None = None,
) -> str:
    """Render the interactive web preview app (empty ready-to-drop state or preloaded chart)."""
    if chart is not None and report is not None:
        return render_handing_html(chart, report)
    return _render_template_from_payload(_empty_3d_payload())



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
