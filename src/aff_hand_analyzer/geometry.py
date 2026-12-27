"""Exact ArcCreate coordinate transforms, easing formulas, beat grid, and arc-chain builder."""

from __future__ import annotations

import math
from dataclasses import dataclass

from aff_hand_analyzer.models import (
    AffChart,
    ArcChain,
    ArcNote,
    TimingEvent,
    TimingGroupProperties,
)

# Exact constants from Arcthesia/ArcCreate Assets/Scripts/Gameplay/Utility/Values.cs
LANE_WIDTH = 4.25
ARC_Y0 = 1.0
ARC_Y1 = 5.5
HALF_PI = 1.5707963267948966

# Minimum effective impulse window for 0ms right-angle slam arcs (ms)
SLAM_EFFECTIVE_MS = 95.0


# ---------------------------------------------------------------------------
# Easing formulas (exact match with Arcthesia/ArcCreate ArcFormula.cs)
# ---------------------------------------------------------------------------


def ease_s(start: float, end: float, t: float) -> float:
    return ((1.0 - t) * start) + (end * t)


def ease_o(start: float, end: float, t: float) -> float:
    return start + ((end - start) * (1.0 - math.cos(HALF_PI * t)))


def ease_i(start: float, end: float, t: float) -> float:
    return start + ((end - start) * math.sin(HALF_PI * t))


def ease_b(start: float, end: float, t: float) -> float:
    o = 1.0 - t
    return (
        (o**3) * start
        + 3.0 * (o**2) * t * start
        + 3.0 * o * (t**2) * end
        + (t**3) * end
    )


def arc_easing_x(start: float, end: float, u: float, line_type: str) -> float:
    lt = line_type.lower()
    if lt == "b":
        return ease_b(start, end, u)
    if lt in ("si", "sisi", "siso"):
        return ease_i(start, end, u)
    if lt in ("so", "sosi", "soso"):
        return ease_o(start, end, u)
    return ease_s(start, end, u)


def arc_easing_y(start: float, end: float, u: float, line_type: str) -> float:
    lt = line_type.lower()
    if lt == "b":
        return ease_b(start, end, u)
    if lt in ("sisi", "sosi"):
        return ease_i(start, end, u)
    if lt in ("siso", "soso"):
        return ease_o(start, end, u)
    return ease_s(start, end, u)


def interpolate_arc_xy(arc: ArcNote, t_ms: float) -> tuple[float, float]:
    """Interpolate raw AFF (arc_x, arc_y) along a single arc segment at time t_ms."""
    duration = arc.end_timing - arc.timing
    if duration <= 0:
        # For a 0ms slam segment, evaluate midpoint as visual average unless exactly at start/end.
        if t_ms <= arc.timing:
            return (arc.x_start, arc.y_start)
        return (arc.x_end, arc.y_end)
    u = max(0.0, min(1.0, (t_ms - arc.timing) / duration))
    x = arc_easing_x(arc.x_start, arc.x_end, u, arc.line_type)
    y = arc_easing_y(arc.y_start, arc.y_end, u, arc.line_type)
    return (x, y)


# ---------------------------------------------------------------------------
# Coordinate transforms (Left -> Right isotropic lane-width units)
# ---------------------------------------------------------------------------


def lane_to_arc_x(lane: float) -> float:
    return (0.5 * lane) - 0.75


def arc_x_to_lane(arc_x: float) -> float:
    return (arc_x + 0.75) / 0.5


def lane_to_nx(lane: float) -> float:
    return lane - 2.5


def arc_xy_to_nxy(
    arc_x: float,
    arc_y: float,
    group: TimingGroupProperties | None = None,
) -> tuple[float, float]:
    offset_x = (group.judgeoffsetx / LANE_WIDTH) if group else 0.0
    offset_y = group.judgeoffsety if group else 0.0
    nx = 2.0 * (arc_x - 0.5) - offset_x
    ny = (ARC_Y0 + ((ARC_Y1 - ARC_Y0) * arc_y) + offset_y) / LANE_WIDTH
    return (nx, ny)


def tap_hold_to_nxy(
    lane: float,
    group: TimingGroupProperties | None = None,
) -> tuple[float, float]:
    offset_x = (group.judgeoffsetx / LANE_WIDTH) if group else 0.0
    offset_y = (group.judgeoffsety / LANE_WIDTH) if group else 0.0
    nx = lane_to_nx(lane) - offset_x
    ny = offset_y
    return (nx, ny)


# ---------------------------------------------------------------------------
# Beat Grid / Musical Timeline
# ---------------------------------------------------------------------------


@dataclass
class _BeatSegment:
    start_ms: int
    end_ms: float
    bpm: float
    divisor: float
    start_beat: float
    start_bar: int  # 0-based bar index at segment start


class BeatGrid:
    """Maps millisecond timings to bars, beats, BPM, and effective scroll BPM."""

    def __init__(self, chart: AffChart) -> None:
        self._group_timings: dict[int, list[TimingEvent]] = {}
        for ev in chart.timings:
            self._group_timings.setdefault(ev.timing_group, []).append(ev)
        for evs in self._group_timings.values():
            evs.sort(key=lambda e: (e.timing, e.line))

        base_events = list(self._group_timings.get(0, []))
        if not base_events:
            base_events = [TimingEvent(timing=0, bpm=120.0, divisor=4.0, timing_group=0, line=0)]

        # Base reference BPM at timing 0 of group 0 (fallback to first non-zero BPM)
        ref_bpm = 0.0
        for ev in base_events:
            if ev.timing <= 0 and abs(ev.bpm) > 1e-6:
                ref_bpm = abs(ev.bpm)
        if ref_bpm <= 1e-6:
            for ev in base_events:
                if abs(ev.bpm) > 1e-6:
                    ref_bpm = abs(ev.bpm)
                    break
        self.base_bpm: float = ref_bpm if ref_bpm > 1e-6 else 120.0

        self._segments: list[_BeatSegment] = []
        cum_beats = 0.0
        cum_bars = 0
        for i, ev in enumerate(base_events):
            next_ms = float(base_events[i + 1].timing) if i + 1 < len(base_events) else math.inf
            bpm = ev.bpm
            divisor = ev.divisor if ev.divisor > 0.0 else 4.0
            self._segments.append(
                _BeatSegment(
                    start_ms=ev.timing,
                    end_ms=next_ms,
                    bpm=bpm,
                    divisor=divisor,
                    start_beat=cum_beats,
                    start_bar=cum_bars,
                )
            )
            if math.isfinite(next_ms) and next_ms > ev.timing and abs(bpm) > 1e-6:
                delta_beats = (next_ms - ev.timing) * abs(bpm) / 60000.0
                cum_beats += delta_beats
                cum_bars += int(math.floor((delta_beats + 1e-9) / divisor))

    def _find_base_segment(self, t_ms: float) -> _BeatSegment:
        segs = self._segments
        if t_ms <= segs[0].start_ms:
            return segs[0]
        # Binary search
        lo, hi = 0, len(segs) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            s = segs[mid]
            if t_ms < s.start_ms:
                hi = mid - 1
            elif t_ms >= s.end_ms:
                lo = mid + 1
            else:
                return s
        return segs[-1]

    def active_bpm(self, t_ms: float, timing_group: int = 0) -> float:
        evs = self._group_timings.get(timing_group)
        if not evs:
            evs = self._group_timings.get(0)
        if not evs:
            return self.base_bpm
        chosen = evs[0]
        for ev in evs:
            if ev.timing <= t_ms:
                chosen = ev
            else:
                break
        return chosen.bpm

    def effective_scroll_bpm(self, t_ms: float, timing_group: int = 0) -> float:
        bpm = self.active_bpm(t_ms, timing_group)
        # Scroll speed is proportional to current_bpm * base_bpm / group0_t0_bpm;
        # normalized with base_bpm == group0_t0_bpm this simplifies directly to abs(bpm).
        return bpm

    def time_to_bar_beat(self, t_ms: int) -> tuple[int, float, float]:
        """Return (bar_index_1based, beat_in_bar_1based, cumulative_beats)."""
        seg = self._find_base_segment(t_ms)
        if abs(seg.bpm) <= 1e-6:
            delta_beats = 0.0
        else:
            delta_beats = (t_ms - seg.start_ms) * abs(seg.bpm) / 60000.0
        cum_beats = seg.start_beat + delta_beats
        divisor = seg.divisor if seg.divisor > 0.0 else 4.0
        if delta_beats >= 0.0:
            bars_in_seg = int(math.floor((delta_beats + 1e-9) / divisor))
            bar_1based = seg.start_bar + bars_in_seg + 1
            beat_in_bar = (delta_beats - bars_in_seg * divisor) + 1.0
        else:
            bars_in_seg = int(math.floor(delta_beats / divisor))
            bar_1based = max(1, seg.start_bar + bars_in_seg + 1)
            beat_in_bar = (delta_beats - bars_in_seg * divisor) + 1.0
        if beat_in_bar >= divisor + 1.0 - 0.005:
            bar_1based += 1
            beat_in_bar = 1.0
        return (bar_1based, round(beat_in_bar, 3), round(cum_beats, 4))

    def format_timestamp(self, t_ms: int) -> str:
        sign = "-" if t_ms < 0 else ""
        abs_ms = abs(int(t_ms))
        minutes = abs_ms // 60000
        seconds = (abs_ms % 60000) // 1000
        millis = abs_ms % 1000
        return f"{sign}{minutes:02d}:{seconds:02d}.{millis:03d}"

    def format_bar_beat(self, t_ms: int) -> str:
        bar, beat_in_bar, _ = self.time_to_bar_beat(t_ms)
        return f"{self.format_timestamp(t_ms)} (Bar {bar}, Beat {beat_in_bar:.2f})"


# ---------------------------------------------------------------------------
# Connected ArcChain Builder
# ---------------------------------------------------------------------------


def build_arc_chains(
    chart: AffChart,
    *,
    time_tol_ms: int = 2,
    coord_tol: float = 0.025,
    broken_gap_ms: int = 75,
    broken_coord_tol: float = 0.35,
) -> list[ArcChain]:
    """Link consecutive solid Arc segments of the same color into continuous ArcChains."""
    solid_arcs: list[ArcNote] = []
    for arc in chart.arcs:
        group = chart.timing_groups.get(arc.timing_group)
        if group is None:
            continue
        if not group.is_judged or group.is_mine_group:
            continue
        if arc.is_trace:
            continue
        solid_arcs.append(arc)

    # Process 0ms slam segments before positive-duration segments at the same timestamp
    solid_arcs.sort(
        key=lambda a: (a.timing, 0 if a.end_timing == a.timing else 1, a.end_timing, a.line, a.note_id)
    )

    chains: list[ArcChain] = []
    for arc in solid_arcs:
        best_chain: ArcChain | None = None
        best_key: tuple[int, int, float] | None = None  # (cross_tg_flag, dt, spatial_err)
        for chain in reversed(chains):
            if chain.color != arc.color:
                continue
            tail = chain.segments[-1]
            dt = arc.timing - tail.end_timing
            if dt > time_tol_ms or dt < -time_tol_ms:
                continue
            dx = abs(arc.x_start - tail.x_end)
            dy = abs(arc.y_start - tail.y_end)
            if dx <= coord_tol and dy <= coord_tol:
                cross_tg = 0 if chain.timing_group == arc.timing_group else 1
                spatial_err = dx + dy
                cand_key = (cross_tg, abs(dt), spatial_err)
                if best_key is None or cand_key < best_key:
                    best_key = cand_key
                    best_chain = chain
                if cross_tg == 0 and abs(dt) == 0 and spatial_err < 1e-4:
                    break

        if best_chain is not None:
            best_chain.segments.append(arc)
            best_chain.segment_ids.append(arc.note_id)
            best_chain.lines.append(arc.line)
            if arc.end_timing > best_chain.end_timing:
                best_chain.end_timing = arc.end_timing
            arc.chain_id = best_chain.chain_id
        else:
            chain_id = f"chain_{len(chains)}_{arc.color}_{arc.timing}"
            arc.chain_id = chain_id
            chains.append(
                ArcChain(
                    chain_id=chain_id,
                    color=arc.color,
                    timing_group=arc.timing_group,
                    start_timing=arc.timing,
                    end_timing=arc.end_timing,
                    segment_ids=[arc.note_id],
                    segments=[arc],
                    lines=[arc.line],
                )
            )

    # Post-pass stitching to absorb 1ms integer rounding around 0ms slams (e.g. 35417 -> 35416)
    merged = True
    while merged:
        merged = False
        chains.sort(key=lambda c: (c.start_timing, c.end_timing, c.chain_id))
        i = 0
        while i < len(chains):
            a = chains[i]
            tail_a = a.segments[-1]
            j = i + 1
            while j < len(chains):
                b = chains[j]
                if b.start_timing > a.end_timing + time_tol_ms:
                    break
                if (
                    a.color == b.color
                    and abs(b.start_timing - a.end_timing) <= time_tol_ms
                    and abs(b.segments[0].x_start - tail_a.x_end) <= coord_tol
                    and abs(b.segments[0].y_start - tail_a.y_end) <= coord_tol
                ):
                    a.segments.extend(b.segments)
                    a.segment_ids.extend(b.segment_ids)
                    a.lines.extend(b.lines)
                    a.end_timing = max(a.end_timing, b.end_timing)
                    for seg in b.segments:
                        seg.chain_id = a.chain_id
                    chains.pop(j)
                    merged = True
                    tail_a = a.segments[-1]
                    continue
                j += 1
            i += 1

    # Second post-pass: stitch hold-through broken arcs (斷arc) of the same color & timinggroup
    # when a single finger can stay pressed and slide across a short gap without conflicting arcs.
    if broken_gap_ms > time_tol_ms:
        merged = True
        while merged:
            merged = False
            chains.sort(key=lambda c: (c.start_timing, c.end_timing, c.chain_id))
            i = 0
            while i < len(chains):
                a = chains[i]
                tail_a = a.segments[-1]
                best_j: int | None = None
                best_key_gap: tuple[float, int] | None = None
                j = i + 1
                while j < len(chains):
                    b = chains[j]
                    gap = b.start_timing - a.end_timing
                    if gap > broken_gap_ms:
                        break
                    if (
                        a.color == b.color
                        and a.timing_group == b.timing_group
                        and gap > time_tol_ms
                    ):
                        dx = abs(b.segments[0].x_start - tail_a.x_end)
                        dy = abs(b.segments[0].y_start - tail_a.y_end)
                        if dx <= broken_coord_tol and dy <= broken_coord_tol:
                            has_overlap = any(
                                other is not a
                                and other is not b
                                and other.color == a.color
                                and other.timing_group == a.timing_group
                                and other.start_timing < b.start_timing
                                and other.end_timing > a.end_timing
                                for other in chains
                            )
                            if not has_overlap:
                                cand_key_gap = (math.hypot(dx, dy), gap)
                                if best_key_gap is None or cand_key_gap < best_key_gap:
                                    best_key_gap = cand_key_gap
                                    best_j = j
                    j += 1
                if best_j is not None:
                    b = chains.pop(best_j)
                    a.segments.extend(b.segments)
                    a.segment_ids.extend(b.segment_ids)
                    a.lines.extend(b.lines)
                    a.end_timing = max(a.end_timing, b.end_timing)
                    for seg in b.segments:
                        seg.chain_id = a.chain_id
                    merged = True
                    continue
                i += 1

    chains.sort(key=lambda c: (c.start_timing, c.end_timing, c.chain_id))
    return chains


def chain_position_at(
    chain: ArcChain,
    t_ms: float,
    timing_groups: dict[int, TimingGroupProperties],
) -> tuple[float, float]:
    """Return normalized (nx, ny) position along an ArcChain at time t_ms."""
    segs = chain.segments
    if not segs:
        return (0.0, 0.0)

    if t_ms <= segs[0].timing:
        seg = segs[0]
        grp = timing_groups.get(seg.timing_group)
        return arc_xy_to_nxy(seg.x_start, seg.y_start, grp)

    chosen = segs[-1]
    for idx, seg in enumerate(segs):
        if seg.timing <= t_ms <= seg.end_timing:
            chosen = seg
            # If this is a 0ms slam segment, keep scanning to prefer the outgoing segment at exact t_ms
            if seg.end_timing > seg.timing:
                break
        elif seg.timing > t_ms:
            if idx > 0 and segs[idx - 1].end_timing < t_ms:
                prev_seg = segs[idx - 1]
                p0 = arc_xy_to_nxy(prev_seg.x_end, prev_seg.y_end, timing_groups.get(prev_seg.timing_group))
                p1 = arc_xy_to_nxy(seg.x_start, seg.y_start, timing_groups.get(seg.timing_group))
                u = (t_ms - prev_seg.end_timing) / (seg.timing - prev_seg.end_timing)
                return (p0[0] + (p1[0] - p0[0]) * u, p0[1] + (p1[1] - p0[1]) * u)
            break
        else:
            chosen = seg

    grp = timing_groups.get(chosen.timing_group)
    if t_ms >= chosen.end_timing:
        return arc_xy_to_nxy(chosen.x_end, chosen.y_end, grp)
    ax, ay = interpolate_arc_xy(chosen, t_ms)
    return arc_xy_to_nxy(ax, ay, grp)


def chain_segment_travel(
    chain: ArcChain,
    t0_ms: float,
    t1_ms: float,
    timing_groups: dict[int, TimingGroupProperties],
) -> tuple[float, float]:
    """Return (total_distance_lanes, peak_velocity_lanes_per_s) along chain in [t0_ms, t1_ms]."""
    if t1_ms < t0_ms:
        t0_ms, t1_ms = t1_ms, t0_ms

    total_dist = 0.0
    peak_vel = 0.0

    for seg in chain.segments:
        if seg.end_timing < t0_ms or seg.timing > t1_ms:
            continue
        grp = timing_groups.get(seg.timing_group)
        dur = seg.end_timing - seg.timing
        if dur <= 0:
            # 0ms right-angle slam arc
            p0 = arc_xy_to_nxy(seg.x_start, seg.y_start, grp)
            p1 = arc_xy_to_nxy(seg.x_end, seg.y_end, grp)
            d = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            total_dist += d
            v = d / (SLAM_EFFECTIVE_MS / 1000.0)
            if v > peak_vel:
                peak_vel = v
        else:
            a_t = max(float(seg.timing), float(t0_ms))
            b_t = min(float(seg.end_timing), float(t1_ms))
            if b_t <= a_t:
                continue
            # Sample sub-interval for curved segments (si/so/b)
            steps = 1 if seg.line_type.lower() == "s" else 4
            prev_xy = arc_xy_to_nxy(*interpolate_arc_xy(seg, a_t), grp)
            seg_dt = (b_t - a_t) / steps
            for s in range(1, steps + 1):
                cur_t = a_t + seg_dt * s
                cur_xy = arc_xy_to_nxy(*interpolate_arc_xy(seg, cur_t), grp)
                d = math.hypot(cur_xy[0] - prev_xy[0], cur_xy[1] - prev_xy[1])
                total_dist += d
                v = d / (max(seg_dt, 5.0) / 1000.0)
                if v > peak_vel:
                    peak_vel = v
                prev_xy = cur_xy

    segs = chain.segments
    for idx in range(len(segs) - 1):
        sa, sb = segs[idx], segs[idx + 1]
        if sb.timing <= sa.end_timing:
            continue
        g0, g1 = float(sa.end_timing), float(sb.timing)
        if g1 < t0_ms or g0 > t1_ms:
            continue
        a_t = max(g0, float(t0_ms))
        b_t = min(g1, float(t1_ms))
        if b_t <= a_t:
            continue
        p0 = arc_xy_to_nxy(sa.x_end, sa.y_end, timing_groups.get(sa.timing_group))
        p1 = arc_xy_to_nxy(sb.x_start, sb.y_start, timing_groups.get(sb.timing_group))
        frac = (b_t - a_t) / (g1 - g0)
        d = math.hypot(p1[0] - p0[0], p1[1] - p0[1]) * frac
        total_dist += d
        v = d / (max(b_t - a_t, 5.0) / 1000.0)
        if v > peak_vel:
            peak_vel = v

    return (total_dist, peak_vel)
