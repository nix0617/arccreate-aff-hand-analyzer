"""ML-ready per-note feature extraction, chart quality summary, and JSONL export."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

from aff_hand_analyzer.geometry import BeatGrid
from aff_hand_analyzer.models import (
    AffChart,
    AnalysisReport,
    AuditIssue,
    DeviceProfile,
    HandSide,
    MLChartSummary,
    MLNoteRecord,
    NoteAssignment,
    SolvedPath,
)
from aff_hand_analyzer.solver import ChartPlayableData


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] + (s[c] - s[f]) * (k - f)


def _compute_nps_metrics(ordered: list[NoteAssignment]) -> tuple[float, float, float, int]:
    if not ordered:
        return (0.0, 0.0, 0.0, 0)
    t_start = min(n.timing for n in ordered)
    t_end = max(n.end_timing for n in ordered)
    dur_ms = max(t_end - t_start, 0)
    if dur_ms <= 0:
        cnt = float(len(ordered))
        return (cnt, cnt, cnt, 0)
    nps_mean = len(ordered) / (dur_ms / 1000.0)

    # Sliding 1-second window counts sampled at each note onset
    times = sorted(n.timing for n in ordered)
    window_counts: list[float] = []
    j = 0
    for i, t in enumerate(times):
        while j < len(times) and times[j] < t + 1000:
            j += 1
        window_counts.append(float(j - i))
    nps_p95 = _percentile(window_counts, 95.0)
    nps_peak = max(window_counts) if window_counts else 0.0
    return (round(nps_mean, 3), round(nps_p95, 3), round(nps_peak, 3), dur_ms)


def compute_chart_summary(
    chart: AffChart,
    data: ChartPlayableData,
    charter_path: SolvedPath,
    player_path: SolvedPath | None,
    issues: list[AuditIssue],
    chart_id: str,
    device_profile: DeviceProfile,
) -> MLChartSummary:
    ordered = charter_path.ordered_assignments
    total_raw_arctaps = sum(len(a.arctaps) for a in chart.arcs)
    nps_mean, nps_p95, nps_peak, dur_ms = _compute_nps_metrics(ordered)

    # Alternation ratio across consecutive single-note onsets
    alt_candidates = 0
    alt_hits = 0
    for i in range(1, len(ordered)):
        if ordered[i].timing - ordered[i - 1].timing > 5:
            alt_candidates += 1
            if ordered[i].is_alternating:
                alt_hits += 1
    alt_ratio = (alt_hits / alt_candidates) if alt_candidates > 0 else 1.0

    cross_ratio = (
        sum(1 for n in ordered if n.is_crosshand) / len(ordered) if ordered else 0.0
    )
    mf_ratio = (
        sum(1 for n in ordered if n.is_multifinger) / len(ordered) if ordered else 0.0
    )

    colored_arcs = [n for n in ordered if n.note_kind == "arc_chain" and n.arc_color in (0, 1)]
    if colored_arcs:
        compliant = sum(
            1
            for n in colored_arcs
            if (n.arc_color == 0 and n.hand == HandSide.L)
            or (n.arc_color == 1 and n.hand == HandSide.R)
        )
        arc_compliance = compliant / len(colored_arcs)
    else:
        arc_compliance = 1.0

    ambig_ratio = (
        sum(1 for n in ordered if n.is_ambiguous) / len(ordered) if ordered else 0.0
    )

    alignment: float | None = None
    if player_path is not None and ordered:
        matched = sum(
            1
            for n in ordered
            if (pn := player_path.assignments.get(n.note_id)) is not None
            and (pn.hand == n.hand or (n.is_ambiguous and not pn.is_multifinger))
        )
        alignment = round(matched / len(ordered), 4)

    ergo_costs = [n.cost.ergonomic_total for n in ordered]
    ergo_mean = sum(ergo_costs) / len(ergo_costs) if ergo_costs else 0.0
    ergo_p95 = _percentile(ergo_costs, 95.0)
    ergo_max = max(ergo_costs) if ergo_costs else 0.0

    issue_counts = dict(Counter(iss.category.value for iss in issues))

    # Calibrated 0..100 flow quality score (length-normalized for full-length charts)
    penalty = 0.0
    penalty += (1.0 - arc_compliance) * 30.0
    penalty += min(ergo_p95 * 1.15, 35.0)
    penalty += min(ergo_max * 0.25, 15.0)
    issue_pts = sum(
        8.0 if iss.severity.value == "error" else (3.0 if iss.severity.value == "warning" else 0.0)
        for iss in issues
    )
    norm_factor = max(len(ordered) / 40.0, 1.0)
    penalty += min((issue_pts / norm_factor) * 1.5, 45.0)
    if alignment is not None:
        penalty += (1.0 - alignment) * 12.0
    flow_score = round(max(0.0, min(100.0, 100.0 - penalty)), 1)

    return MLChartSummary(
        chart_id=chart_id,
        device_profile=device_profile,
        total_raw_taps=len(chart.taps),
        total_raw_holds=len(chart.holds),
        total_raw_arcs=len(chart.arcs),
        total_raw_arctaps=total_raw_arctaps,
        total_playable_objects=len(ordered),
        excluded_noinput_notes=data.excluded_noinput_count,
        mine_notes=len(data.mines),
        duration_ms=dur_ms,
        nps_mean=nps_mean,
        nps_p95=nps_p95,
        nps_peak_1s=nps_peak,
        alternation_ratio=round(alt_ratio, 4),
        crosshand_ratio=round(cross_ratio, 4),
        multifinger_ratio=round(mf_ratio, 4),
        arc_color_compliance_rate=round(arc_compliance, 4),
        ambiguous_note_ratio=round(ambig_ratio, 4),
        charter_player_alignment_rate=alignment,
        ergonomic_cost_mean=round(ergo_mean, 4),
        ergonomic_cost_p95=round(ergo_p95, 4),
        ergonomic_cost_max=round(ergo_max, 4),
        issue_counts_by_category=issue_counts,
        flow_quality_score=flow_score,
    )


def extract_ml_records(
    chart: AffChart,
    report: AnalysisReport,
    beat_grid: BeatGrid | None = None,
    data: ChartPlayableData | None = None,
) -> list[MLNoteRecord]:
    """Emit one normalized MLNoteRecord per playable note object in the chart."""
    if beat_grid is None:
        beat_grid = BeatGrid(chart)
    if not report.charter_paths:
        return []

    charter_path = report.charter_paths[0]
    player_path = report.player_paths[0] if report.player_paths else None
    ordered = charter_path.ordered_assignments

    # Map note_id -> timing_group & lane from chart objects
    meta_by_id: dict[str, tuple[int, float | None]] = {}
    if data is not None:
        for obj in data.playables:
            meta_by_id[obj.obj_id] = (obj.timing_group, obj.lane)
    else:
        for t in chart.taps:
            meta_by_id[t.note_id] = (t.timing_group, t.lane)
        for h in chart.holds:
            meta_by_id[h.note_id] = (h.timing_group, h.lane)
        for a in chart.arcs:
            if a.chain_id:
                meta_by_id.setdefault(a.chain_id, (a.timing_group, None))
            for at in a.arctaps:
                meta_by_id[at.note_id] = (at.timing_group, None)

    # Map note_id -> issue category flags
    flags_by_note: dict[str, set[str]] = {}
    for iss in report.issues:
        for nid in iss.note_ids:
            flags_by_note.setdefault(nid, set()).add(iss.category.value)

    records: list[MLNoteRecord] = []
    prev_any_t: int | None = None
    prev_by_finger: dict[str, int] = {}
    prev_by_hand: dict[HandSide, int] = {}

    for idx, na in enumerate(ordered):
        tg_id, lane = meta_by_id.get(na.note_id, (0, None))
        bpm = beat_grid.active_bpm(na.timing, tg_id)
        eff_bpm = beat_grid.effective_scroll_bpm(na.timing, tg_id)
        bar_idx, beat_in_bar, cum_beat = beat_grid.time_to_bar_beat(na.timing)
        phase = (beat_in_bar - 1.0) % 1.0
        phase_rad = 2.0 * math.pi * phase

        dt_prev_any = (na.timing - prev_any_t) if prev_any_t is not None else None
        f_key = na.finger.value
        dt_same_finger = (na.timing - prev_by_finger[f_key]) if f_key in prev_by_finger else None
        other_hand = HandSide.R if na.hand == HandSide.L else HandSide.L
        dt_other_hand = (na.timing - prev_by_hand[other_hand]) if other_hand in prev_by_hand else None

        p_na = player_path.assignments.get(na.note_id) if player_path else None
        p_finger = p_na.finger if p_na else None
        matches_player = (p_na.hand == na.hand) if p_na else None

        cb = na.cost
        records.append(
            MLNoteRecord(
                chart_id=report.chart_id,
                note_index=idx,
                note_id=na.note_id,
                note_kind=na.note_kind,
                timing_group=tg_id,
                timing=na.timing,
                end_timing=na.end_timing,
                duration_ms=max(0, na.end_timing - na.timing),
                nx=round(na.nx, 4),
                ny=round(na.ny, 4),
                end_nx=round(na.end_nx, 4),
                end_ny=round(na.end_ny, 4),
                lane=lane,
                arc_color=na.arc_color,
                chain_id=na.chain_id,
                source_line=na.source_line,
                bpm=round(bpm, 3),
                effective_scroll_bpm=round(eff_bpm, 3),
                bar_index=bar_idx,
                beat=cum_beat,
                beat_phase_sin=round(math.sin(phase_rad), 5),
                beat_phase_cos=round(math.cos(phase_rad), 5),
                dt_prev_any_ms=dt_prev_any,
                dt_prev_same_finger_ms=dt_same_finger,
                dt_prev_other_hand_ms=dt_other_hand,
                assigned_finger=na.finger,
                assigned_hand=na.hand,
                is_multifinger=na.is_multifinger,
                concurrent_fingers=na.concurrent_fingers,
                is_crosshand=na.is_crosshand,
                crosshand_depth=na.crosshand_depth,
                finger_velocity=na.finger_velocity,
                is_alternating=na.is_alternating,
                is_ambiguous=na.is_ambiguous,
                handover_finger=na.handover_finger,
                handover_timing=na.handover_timing,
                cost_movement=round(cb.movement, 4),
                cost_jack=round(cb.jack, 4),
                cost_crosshand=round(cb.crosshand, 4),
                cost_hand_span=round(cb.hand_span, 4),
                cost_multifinger=round(cb.multifinger, 4),
                cost_arc_color=round(cb.arc_color, 4),
                cost_arc_lock=round(cb.arc_lock, 4),
                cost_mine_proximity=round(cb.mine_proximity, 4),
                cost_home_bias=round(cb.home_bias, 4),
                cost_total=round(cb.total, 4),
                cost_ergonomic=round(cb.ergonomic_total, 4),
                player_optimal_finger=p_finger,
                matches_player_optimal=matches_player,
                issue_flags=sorted(flags_by_note.get(na.note_id, set())),
            )
        )

        prev_any_t = na.timing
        prev_by_finger[f_key] = na.timing
        prev_by_hand[na.hand] = na.timing

    return records


def write_jsonl(records: list[MLNoteRecord], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec.model_dump(mode="json"), ensure_ascii=False) + "\n")
