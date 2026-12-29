"""Dual-mode Beam Search handing solver (2-finger default + dynamic multi-finger fallback)."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

from aff_hand_analyzer.geometry import (
    arc_xy_to_nxy,
    build_arc_chains,
    chain_position_at,
    chain_segment_travel,
    tap_hold_to_nxy,
)
from aff_hand_analyzer.models import (
    AffChart,
    ArcChain,
    CostBreakdown,
    DeviceProfile,
    FingerId,
    HandSide,
    MineZone,
    NoteAssignment,
    PlayableObject,
    SolvedPath,
    SolverMode,
)

PRIMARY_FINGERS: tuple[FingerId, ...] = (FingerId.L1, FingerId.R1)
AUX_FINGERS_2: tuple[FingerId, ...] = (FingerId.L2, FingerId.R2)
AUX_FINGERS_ALL: tuple[FingerId, ...] = (FingerId.L2, FingerId.R2, FingerId.L3, FingerId.R3)

HOME_POS: dict[HandSide, tuple[float, float]] = {
    HandSide.L: (-0.8, 0.2),
    HandSide.R: (0.8, 0.2),
}

_FINGER_HAND: dict[FingerId, HandSide] = {f: f.hand for f in FingerId}
_FINGER_IS_PRIMARY: dict[FingerId, bool] = {f: f.is_primary for f in FingerId}
_EMPTY_FROZENSET: frozenset[FingerId] = frozenset()


@dataclass(frozen=True)
class SolverWeights:
    arc_color_penalty: float
    same_hand_stream_penalty: float
    crosshand_weight: float
    movement_weight: float
    jack_weight: float
    displacement_jack_extra: float
    multifinger_base: float
    hand_span_weight: float
    arc_lock_weight: float
    mine_penalty: float
    home_bias_weight: float
    sky_ground_y_scale: float
    early_release_penalty: float = 2.0


def get_solver_weights(mode: SolverMode, device: DeviceProfile) -> SolverWeights:
    if mode == SolverMode.CHARTER:
        return SolverWeights(
            arc_color_penalty=220.0,
            same_hand_stream_penalty=4.5,
            crosshand_weight=3.2 if device == DeviceProfile.TABLET_INDEX else 4.8,
            movement_weight=1.0,
            jack_weight=5.5,
            displacement_jack_extra=7.0,
            multifinger_base=18.0,
            hand_span_weight=3.5,
            arc_lock_weight=10.0,
            mine_penalty=25.0,
            home_bias_weight=0.35,
            sky_ground_y_scale=0.80 if device == DeviceProfile.TABLET_INDEX else 1.25,
        )
    # PLAYER mode: ergonomics first, arc color is only a mild visual preference
    if device == DeviceProfile.PHONE_THUMB:
        return SolverWeights(
            arc_color_penalty=6.0,
            same_hand_stream_penalty=2.5,
            crosshand_weight=5.5,
            movement_weight=1.15,
            jack_weight=5.8,
            displacement_jack_extra=7.5,
            multifinger_base=22.0,
            hand_span_weight=4.5,
            arc_lock_weight=9.0,
            mine_penalty=25.0,
            home_bias_weight=0.45,
            sky_ground_y_scale=1.35,
            early_release_penalty=9.0,
        )
    return SolverWeights(
        arc_color_penalty=6.0,
        same_hand_stream_penalty=2.5,
        crosshand_weight=2.4,
        movement_weight=1.0,
        jack_weight=5.5,
        displacement_jack_extra=7.0,
        multifinger_base=8.8,
        hand_span_weight=3.5,
        arc_lock_weight=9.0,
        mine_penalty=25.0,
        home_bias_weight=0.35,
        sky_ground_y_scale=0.80,
        early_release_penalty=9.0,
    )


@dataclass
class TimeSlice:
    timing: int
    new_items: list[PlayableObject] = field(default_factory=list)
    is_checkpoint: bool = False


@dataclass
class ChartPlayableData:
    playables: list[PlayableObject]
    chains: dict[str, ArcChain]
    mines: list[MineZone]
    excluded_noinput_count: int
    slices: list[TimeSlice]
    isolated_2hit_ground_second: set[str] = field(default_factory=set)
    stationary_trill_map: dict[str, int] = field(default_factory=dict)
    trace_hand_hints: dict[str, HandSide] = field(default_factory=dict)


def _compute_pattern_and_trace_hints(
    chart: AffChart,
    playables: list[PlayableObject],
    slices: list[TimeSlice],
) -> tuple[set[str], dict[str, int], dict[str, HandSide]]:
    """Precompute stationary 2-hit ground motifs, >=3-hit/double-staircase trills, and dual-trace solid-arc bridges."""
    onset_slices = [sl for sl in slices if sl.new_items]
    runs: list[list[PlayableObject]] = []
    cur_run: list[PlayableObject] = []
    for sl in onset_slices:
        if len(sl.new_items) == 1 and sl.new_items[0].kind != "arc_chain":
            o = sl.new_items[0]
            if cur_run:
                prev_o = cur_run[-1]
                if (o.timing - prev_o.timing) <= 125 and abs(o.nx - prev_o.nx) <= 0.10 and abs(o.ny - prev_o.ny) <= 0.15:
                    cur_run.append(o)
                    continue
            if len(cur_run) >= 2:
                runs.append(cur_run)
            cur_run = [o]
        else:
            if len(cur_run) >= 2:
                runs.append(cur_run)
            cur_run = []
    if len(cur_run) >= 2:
        runs.append(cur_run)

    isolated_2hit_ground_second: set[str] = set()
    stationary_trill_map: dict[str, int] = {}
    for idx, r in enumerate(runs):
        prev_stair = (
            idx > 0
            and (r[0].timing - runs[idx - 1][-1].timing) <= 125
            and 0.20 <= abs(r[0].nx - runs[idx - 1][-1].nx) <= 1.15
            and abs(r[0].ny - runs[idx - 1][-1].ny) <= 0.15
        )
        next_stair = (
            idx + 1 < len(runs)
            and (runs[idx + 1][0].timing - r[-1].timing) <= 125
            and 0.20 <= abs(runs[idx + 1][0].nx - r[-1].nx) <= 1.15
            and abs(runs[idx + 1][0].ny - r[-1].ny) <= 0.15
        )
        if len(r) >= 3:
            for k, o in enumerate(r):
                stationary_trill_map[o.obj_id] = 1 if k == 0 else 2
        elif prev_stair or next_stair:
            for o in r:
                stationary_trill_map[o.obj_id] = 3
        elif len(r) == 2 and r[0].kind == "tap" and r[1].kind == "tap" and r[1].ny < 0.15:
            isolated_2hit_ground_second.add(r[1].obj_id)

    # Dual-trace solid-arc-bridged hand continuity hints
    tgs = chart.timing_groups
    traces = [
        a
        for a in chart.arcs
        if a.is_trace and (grp := tgs.get(a.timing_group)) is not None and grp.is_judged and not grp.is_mine_group
    ]
    solids = [
        a
        for a in chart.arcs
        if not a.is_trace
        and a.color in (0, 1)
        and (grp := tgs.get(a.timing_group)) is not None
        and grp.is_judged
        and not grp.is_mine_group
    ]
    trace_hand_hints: dict[str, HandSide] = {}
    if traces and solids:
        fwd_color: dict[int, set[int]] = {}
        bwd_color: dict[int, set[int]] = {}
        for s in solids:
            frontier = [
                tr
                for tr in traces
                if tr.timing_group == s.timing_group
                and abs(tr.timing - s.end_timing) <= 3
                and abs(tr.x_start - s.x_end) <= 0.02
                and abs(tr.y_start - s.y_end) <= 0.02
            ]
            if len(frontier) == 1:
                cur = frontier[0]
                vis: set[int] = set()
                while cur is not None and id(cur) not in vis and cur.end_timing - s.end_timing <= 2000:
                    vis.add(id(cur))
                    fwd_color.setdefault(id(cur), set()).add(s.color)
                    nxt = [
                        tr
                        for tr in traces
                        if tr.timing_group == cur.timing_group
                        and tr is not cur
                        and abs(tr.timing - cur.end_timing) <= 3
                        and abs(tr.x_start - cur.x_end) <= 0.02
                        and abs(tr.y_start - cur.y_end) <= 0.02
                    ]
                    cur = nxt[0] if len(nxt) == 1 else None

            b_frontier = [
                tr
                for tr in traces
                if tr.timing_group == s.timing_group
                and abs(s.timing - tr.end_timing) <= 3
                and abs(s.x_start - tr.x_end) <= 0.02
                and abs(s.y_start - tr.y_end) <= 0.02
            ]
            if len(b_frontier) == 1:
                cur = b_frontier[0]
                vis = set()
                while cur is not None and id(cur) not in vis and s.timing - cur.timing <= 2000:
                    vis.add(id(cur))
                    bwd_color.setdefault(id(cur), set()).add(s.color)
                    prv = [
                        tr
                        for tr in traces
                        if tr.timing_group == cur.timing_group
                        and tr is not cur
                        and abs(cur.timing - tr.end_timing) <= 3
                        and abs(cur.x_start - tr.x_end) <= 0.02
                        and abs(cur.y_start - tr.y_end) <= 0.02
                    ]
                    cur = prv[0] if len(prv) == 1 else None

        colored_traces = []
        for tr in traces:
            fc = fwd_color.get(id(tr), set())
            bc = bwd_color.get(id(tr), set())
            cols = fc | bc
            if len(cols) == 1:
                colored_traces.append((tr, next(iter(cols)), bool(fc), bool(bc)))

        for tr, col, has_f, has_b in colored_traces:
            if not (has_f and has_b and tr.arctaps):
                continue
            for at in tr.arctaps:
                tm = at.timing
                if any(s.color == col and s.timing <= tm - 3 and s.end_timing >= tm + 3 for s in solids):
                    continue
                opp_trace_with_at = any(
                    otr is not tr
                    and ocol == (1 - col)
                    and otr.arctaps
                    and otr.timing <= tm + 3
                    and otr.end_timing >= tm - 3
                    for otr, ocol, _, _ in colored_traces
                )
                if opp_trace_with_at:
                    trace_hand_hints[at.note_id] = HandSide.L if col == 0 else HandSide.R

    return isolated_2hit_ground_second, stationary_trill_map, trace_hand_hints


def extract_playable_data(
    chart: AffChart,
    *,
    chord_window_ms: int = 5,
    checkpoint_interval_ms: int = 120,
    existing_chains: list[ArcChain] | None = None,
) -> ChartPlayableData:
    """Build normalized playable objects, mine zones, arc chains, and time slices."""
    tgs = chart.timing_groups
    chains_list = existing_chains if existing_chains is not None else build_arc_chains(chart)
    chains_map = {c.chain_id: c for c in chains_list}

    playables: list[PlayableObject] = []
    mines: list[MineZone] = []
    excluded_noinput = 0

    for tap in chart.taps:
        grp = tgs.get(tap.timing_group)
        if grp is None or not grp.is_judged:
            excluded_noinput += 1
            continue
        nx, ny = tap_hold_to_nxy(tap.lane, grp)
        if grp.is_mine_group:
            mines.append(
                MineZone(
                    mine_id=tap.note_id,
                    kind="tap",
                    timing=tap.timing,
                    end_timing=tap.timing,
                    nx=nx,
                    ny=ny,
                    timing_group=tap.timing_group,
                    source_line=tap.line,
                )
            )
            continue
        playables.append(
            PlayableObject(
                obj_id=tap.note_id,
                kind="tap",
                timing=tap.timing,
                end_timing=tap.timing,
                nx=nx,
                ny=ny,
                end_nx=nx,
                end_ny=ny,
                timing_group=tap.timing_group,
                source_line=tap.line,
                lane=tap.lane,
                is_long=False,
            )
        )

    for hold in chart.holds:
        grp = tgs.get(hold.timing_group)
        if grp is None or not grp.is_judged:
            excluded_noinput += 1
            continue
        nx, ny = tap_hold_to_nxy(hold.lane, grp)
        if grp.is_mine_group:
            mines.append(
                MineZone(
                    mine_id=hold.note_id,
                    kind="hold",
                    timing=hold.timing,
                    end_timing=hold.end_timing,
                    nx=nx,
                    ny=ny,
                    timing_group=hold.timing_group,
                    source_line=hold.line,
                )
            )
            continue
        playables.append(
            PlayableObject(
                obj_id=hold.note_id,
                kind="hold",
                timing=hold.timing,
                end_timing=hold.end_timing,
                nx=nx,
                ny=ny,
                end_nx=nx,
                end_ny=ny,
                timing_group=hold.timing_group,
                source_line=hold.line,
                lane=hold.lane,
                is_long=True,
            )
        )

    for arc in chart.arcs:
        grp = tgs.get(arc.timing_group)
        if grp is None or not grp.is_judged:
            excluded_noinput += (0 if arc.is_trace else 1) + len(arc.arctaps)
            continue
        if grp.is_mine_group:
            if not arc.is_trace:
                ax, ay = arc_xy_to_nxy(arc.x_start, arc.y_start, grp)
                mines.append(
                    MineZone(
                        mine_id=arc.note_id,
                        kind="arc",
                        timing=arc.timing,
                        end_timing=arc.end_timing,
                        nx=ax,
                        ny=ay,
                        timing_group=arc.timing_group,
                        source_line=arc.line,
                    )
                )
            for at in arc.arctaps:
                ax, ay = arc_xy_to_nxy(at.arc_x, at.arc_y, grp)
                mines.append(
                    MineZone(
                        mine_id=at.note_id,
                        kind="arctap",
                        timing=at.timing,
                        end_timing=at.timing,
                        nx=ax,
                        ny=ay,
                        timing_group=at.timing_group,
                        source_line=at.line,
                    )
                )
            continue

        for at in arc.arctaps:
            nx, ny = arc_xy_to_nxy(at.arc_x, at.arc_y, grp)
            playables.append(
                PlayableObject(
                    obj_id=at.note_id,
                    kind="arctap",
                    timing=at.timing,
                    end_timing=at.timing,
                    nx=nx,
                    ny=ny,
                    end_nx=nx,
                    end_ny=ny,
                    timing_group=at.timing_group,
                    source_line=at.line,
                    is_long=False,
                    width=at.width,
                )
            )

    for chain in chains_list:
        sx, sy = chain_position_at(chain, chain.start_timing, tgs)
        ex, ey = chain_position_at(chain, chain.end_timing, tgs)
        playables.append(
            PlayableObject(
                obj_id=chain.chain_id,
                kind="arc_chain",
                timing=chain.start_timing,
                end_timing=chain.end_timing,
                nx=sx,
                ny=sy,
                end_nx=ex,
                end_ny=ey,
                timing_group=chain.timing_group,
                source_line=chain.lines[0] if chain.lines else 0,
                arc_color=chain.color,
                chain_id=chain.chain_id,
                is_long=(chain.end_timing > chain.start_timing),
            )
        )

    playables.sort(key=lambda o: (o.timing, o.nx, o.obj_id))
    mines.sort(key=lambda m: (m.timing, m.nx, m.mine_id))

    slices = build_time_slices(
        playables,
        chains_list,
        chord_window_ms=chord_window_ms,
        checkpoint_interval_ms=checkpoint_interval_ms,
    )
    iso_ground_2nd, trill_map, trace_hints = _compute_pattern_and_trace_hints(chart, playables, slices)
    return ChartPlayableData(
        playables=playables,
        chains=chains_map,
        mines=mines,
        excluded_noinput_count=excluded_noinput,
        slices=slices,
        isolated_2hit_ground_second=iso_ground_2nd,
        stationary_trill_map=trill_map,
        trace_hand_hints=trace_hints,
    )


def build_time_slices(
    playables: list[PlayableObject],
    chains: list[ArcChain],
    *,
    chord_window_ms: int = 5,
    checkpoint_interval_ms: int = 120,
) -> list[TimeSlice]:
    """Cluster onsets within chord_window_ms and inject checkpoint slices along active arcs/overlaps."""
    if not playables:
        return []

    onset_slices: list[TimeSlice] = []
    for obj in playables:
        if onset_slices and obj.timing - onset_slices[-1].timing <= chord_window_ms:
            onset_slices[-1].new_items.append(obj)
        else:
            onset_slices.append(TimeSlice(timing=obj.timing, new_items=[obj]))

    for sl in onset_slices:
        sl.new_items.sort(key=lambda o: (o.nx, o.ny, o.obj_id))

    onset_times = {sl.timing for sl in onset_slices}
    checkpoint_times: set[int] = set()

    # Add segment boundary checkpoints for multi-segment arcs and periodic checkpoints for moving arcs
    for ch in chains:
        is_moving = False
        for seg in ch.segments:
            if seg.timing not in onset_times and ch.start_timing < seg.timing < ch.end_timing:
                checkpoint_times.add(seg.timing)
            if abs(seg.x_end - seg.x_start) > 0.02 or abs(seg.y_end - seg.y_start) > 0.02 or seg.end_timing == seg.timing:
                is_moving = True
        if is_moving and ch.end_timing - ch.start_timing > checkpoint_interval_ms:
            t = ch.start_timing + checkpoint_interval_ms
            while t < ch.end_timing - 15:
                checkpoint_times.add(t)
                t += checkpoint_interval_ms

    # Also add checkpoints when >= 2 long notes overlap
    long_objs = [o for o in playables if o.is_long and o.end_timing - o.timing > checkpoint_interval_ms]
    for i in range(len(long_objs)):
        a = long_objs[i]
        for j in range(i + 1, len(long_objs)):
            b = long_objs[j]
            if b.timing >= a.end_timing:
                break
            ov_start = max(a.timing, b.timing)
            ov_end = min(a.end_timing, b.end_timing)
            if ov_end - ov_start >= checkpoint_interval_ms:
                t = ov_start + checkpoint_interval_ms
                while t < ov_end - 15:
                    checkpoint_times.add(t)
                    t += checkpoint_interval_ms

    # Filter checkpoints too close to onset slices
    all_slices = list(onset_slices)
    sorted_onsets = [sl.timing for sl in onset_slices]
    import bisect

    for ct in sorted(checkpoint_times):
        idx = bisect.bisect_left(sorted_onsets, ct)
        too_close = False
        if idx < len(sorted_onsets) and abs(sorted_onsets[idx] - ct) <= 20:
            too_close = True
        if idx > 0 and abs(sorted_onsets[idx - 1] - ct) <= 20:
            too_close = True
        if not too_close:
            all_slices.append(TimeSlice(timing=ct, new_items=[], is_checkpoint=True))

    all_slices.sort(key=lambda s: (s.timing, 1 if s.is_checkpoint else 0))
    return all_slices


# ---------------------------------------------------------------------------
# Internal lightweight solver state
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _FingerSlot:
    nx: float
    ny: float
    last_time: int
    last_onset: int
    released_kind: str | None  # "hold" | "arc_chain" | None
    holding_id: str | None
    holding_start: int
    holding_end: int
    holding_kind: str | None  # "hold" | "arc_chain"
    holding_color: int | None


@dataclass(slots=True)
class _RawCost:
    movement: float = 0.0
    jack: float = 0.0
    crosshand: float = 0.0
    hand_span: float = 0.0
    multifinger: float = 0.0
    arc_color: float = 0.0
    arc_lock: float = 0.0
    mine_proximity: float = 0.0
    home_bias: float = 0.0

    def to_model(self) -> CostBreakdown:
        return CostBreakdown.model_construct(
            movement=self.movement,
            jack=self.jack,
            crosshand=self.crosshand,
            hand_span=self.hand_span,
            multifinger=self.multifinger,
            arc_color=self.arc_color,
            arc_lock=self.arc_lock,
            mine_proximity=self.mine_proximity,
            home_bias=self.home_bias,
        )


@dataclass(slots=True)
class _HistoryNode:
    parent: _HistoryNode | None
    timing: int
    assignments: tuple[tuple[PlayableObject, FingerId, _RawCost, float, bool, float, bool, int], ...]
    slice_cost: float
    slice_ergonomic_cost: float
    checkpoint_carries: tuple[tuple[str, float, float, float, float, float, bool, float], ...] = ()
    handovers: tuple[tuple[str, FingerId, int], ...] = ()


@dataclass(slots=True)
class _BeamState:
    fingers: dict[FingerId, _FingerSlot]
    total_cost: float
    ergonomic_cost: float
    last_onset_time: int
    prev_onset_gap: int
    last_onset_hand: HandSide | None
    same_hand_streak: int
    last_hands_window: tuple[HandSide, ...]
    recent_arc_color_hand: tuple[tuple[int, HandSide, int], ...]  # (color, hand, end_time)
    node: _HistoryNode | None
    hand_history_sig: int  # lightweight rolling hash of hand assignments for diversity


def _make_initial_state() -> _BeamState:
    fingers: dict[FingerId, _FingerSlot] = {
        FingerId.L1: _FingerSlot(-0.8, 0.2, -10000, -10000, None, None, -10000, -10000, None, None),
        FingerId.R1: _FingerSlot(0.8, 0.2, -10000, -10000, None, None, -10000, -10000, None, None),
    }
    return _BeamState(
        fingers=fingers,
        total_cost=0.0,
        ergonomic_cost=0.0,
        last_onset_time=-10000,
        prev_onset_gap=10000,
        last_onset_hand=None,
        same_hand_streak=0,
        last_hands_window=(),
        recent_arc_color_hand=(),
        node=None,
        hand_history_sig=0,
    )


_L1 = FingerId.L1
_R1 = FingerId.R1
_HL = HandSide.L
_HR = HandSide.R
_hypot = math.hypot
_floor = math.floor


def _dist_scaled(x1: float, y1: float, x2: float, y2: float, y_scale: float) -> float:
    return _hypot(x2 - x1, (y2 - y1) * y_scale)


def _movement_penalty(dist: float, dt_ms: int, weight: float) -> tuple[float, float]:
    eff_dt = dt_ms if dt_ms > 25 else 25
    vel = dist / (eff_dt * 0.001)
    if vel <= 8.0:
        return (weight * 0.08 * vel, vel)
    excess = vel - 8.0
    return (weight * (0.64 + 0.35 * excess + 0.055 * (excess * excess)), vel)


def _mine_hits_at(
    mines: list[MineZone],
    mine_cursor: int,
    t: int,
    positions: list[tuple[float, float]],
) -> float:
    count = 0
    n = len(mines)
    i = mine_cursor
    while i < n and mines[i].timing <= t + 60:
        m = mines[i]
        if m.end_timing + 60 >= t:
            for fx, fy in positions:
                if abs(fx - m.nx) < 0.45 and abs(fy - m.ny) < 0.50:
                    count += 1
                    break
        i += 1
    return float(count)


def _score_single_free_note(
    state: _BeamState,
    t: int,
    obj: PlayableObject,
    fid: FingerId,
    data: ChartPlayableData,
    weights: SolverWeights,
    mode: SolverMode,
) -> _BeamState:
    state_fingers = state.fingers
    s_l1 = state_fingers[_L1]
    s_r1 = state_fingers[_R1]
    if fid == _L1:
        slot = s_l1
        hand = _HL
    else:
        slot = s_r1
        hand = _HR

    prev_nx = slot.nx
    prev_ny = slot.ny
    prev_t = slot.last_time
    f_last_onset = slot.last_onset
    rel_kind = slot.released_kind

    dt_ms = t - prev_t
    if rel_kind is not None and f_last_onset > -5000:
        note_dur = prev_t - f_last_onset
        if note_dur < 0:
            note_dur = 0
        grace = (
            min(155, int(note_dur * 0.65))
            if rel_kind == "hold"
            else (min(20, int(note_dur * 0.15)) if mode == SolverMode.CHARTER else min(55, int(note_dur * 0.25)))
        )
        tot_dt = t - f_last_onset
        dt_ms = dt_ms + grace
        if tot_dt < dt_ms:
            dt_ms = tot_dt

    obj_nx = obj.nx
    obj_ny = obj.ny
    obj_kind = obj.kind
    y_scale = weights.sky_ground_y_scale
    trill_role = data.stationary_trill_map.get(obj.obj_id, 0)
    is_iso_ground_2nd = obj.obj_id in data.isolated_2hit_ground_second
    active_trill = trill_role > 0

    if prev_t <= -5000:
        vel = 0.0
        cb_move = 0.0
    else:
        if dt_ms > 650:
            blend = (dt_ms - 650) / 400.0
            if blend > 1.0:
                blend = 1.0
            hx = -0.8 if hand == _HL else 0.8
            eff_px = prev_nx + (hx - prev_nx) * blend
            eff_py = prev_ny + (0.2 - prev_ny) * blend
        else:
            eff_px = prev_nx
            eff_py = prev_ny
        dist = _hypot(obj_nx - eff_px, (obj_ny - eff_py) * y_scale)
        move_dt = dt_ms + 75 if obj_kind == "hold" else dt_ms
        eff_dt = move_dt if move_dt > 25 else 25
        vel = dist / (eff_dt * 0.001)
        if vel <= 8.0:
            cb_move = weights.movement_weight * 0.08 * vel
        else:
            ex = vel - 8.0
            cb_move = weights.movement_weight * (0.64 + 0.35 * ex + 0.055 * ex * ex)

    prev_onset_hand = state.last_onset_hand
    prev_onset_time = state.last_onset_time
    onset_gap_now = (t - prev_onset_time) if prev_onset_time > -5000 else 10000

    cb_jack = 0.0
    cb_extra_cross = 0.0
    is_alt = False
    if prev_onset_time > -5000:
        if prev_onset_hand is not None and prev_onset_hand != hand:
            is_alt = True
            if is_iso_ground_2nd:
                cb_extra_cross = 12.5
        elif obj_kind != "arc_chain" and f_last_onset > -5000:
            f_odt = t - f_last_onset
            dx_j = abs(obj_nx - prev_nx)
            dy_j = abs(obj_ny - prev_ny) * y_scale
            raw_dist = _hypot(dx_j, dy_j)
            lateral_jack_dist = _hypot(dx_j, dy_j * 0.25)
            on_own_side = (hand == _HL and obj_nx <= -0.25) or (hand == _HR and obj_nx >= 0.25)
            if f_odt < 125:
                eff_odt = f_odt if f_odt > 30 else 30
                ratio = 125.0 / eff_odt
                base_fast = weights.jack_weight * (ratio * ratio)
                streak = state.same_hand_streak
                if active_trill:
                    s_scale = 1.0 + 0.85 * (streak if streak < 4 else 4)
                    cb_jack = s_scale * base_fast * (0.95 + 1.25 * lateral_jack_dist)
                elif raw_dist <= 0.06 and (streak == 0 or is_iso_ground_2nd) and prev_onset_hand == hand:
                    cb_jack = base_fast * (0.12 if (on_own_side or is_iso_ground_2nd) else 0.20)
                elif lateral_jack_dist <= 0.36 and dy_j >= 0.70 and streak == 0 and prev_onset_hand == hand:
                    cb_jack = base_fast * (0.22 + 0.32 * lateral_jack_dist)
                elif (
                    raw_dist <= 0.25
                    and streak == 0
                    and prev_onset_hand == hand
                    and state.prev_onset_gap >= 190
                    and on_own_side
                ):
                    cb_jack = 1.6 + 0.40 * ratio + 1.0 * raw_dist
                elif (
                    100 <= f_odt < 125
                    and dx_j <= 0.10
                    and raw_dist <= 0.25
                    and prev_onset_hand == hand
                ):
                    u_fast = (125.0 - f_odt) / 25.0
                    at_125 = 1.55 + 0.85 * lateral_jack_dist
                    at_100 = base_fast * (0.40 + 0.50 * lateral_jack_dist)
                    cb_jack = (at_125 + u_fast * (at_100 - at_125)) * (1.0 + 0.35 * (streak if streak < 4 else 4))
                elif 100 <= f_odt < 125 and raw_dist <= 0.45 and streak == 0 and prev_onset_hand == hand:
                    u_fast = (125.0 - f_odt) / 25.0
                    at_125 = 1.55 + 0.85 * lateral_jack_dist
                    at_100 = base_fast * (0.40 + 0.50 * lateral_jack_dist)
                    cb_jack = at_125 + u_fast * (at_100 - at_125)
                elif (
                    100 <= f_odt < 125
                    and on_own_side
                    and ((hand == _HL and prev_nx <= -0.25) or (hand == _HR and prev_nx >= 0.25))
                    and obj_ny < 0.15
                    and abs(prev_ny) < 0.15
                    and dx_j <= 1.05
                    and streak <= 1
                    and prev_onset_hand == hand
                ):
                    u_fast = (125.0 - f_odt) / 25.0
                    at_125 = 1.55 + 0.85 * lateral_jack_dist
                    at_100 = base_fast * (0.34 + 0.24 * lateral_jack_dist)
                    step_pen = at_125 + u_fast * (at_100 - at_125)
                    cb_jack = step_pen * (1.20 if streak == 1 else 1.0)
                elif raw_dist <= 0.25 and streak == 0 and prev_onset_hand == hand:
                    outward = (hand == _HL and obj_nx < prev_nx - 0.04) or (hand == _HR and obj_nx > prev_nx + 0.04)
                    cb_jack = base_fast * ((0.68 if outward else 0.58) + 0.70 * raw_dist)
                else:
                    s_scale = 1.0 + 0.85 * (streak if streak < 4 else 4)
                    ex_lat = lateral_jack_dist - 0.25
                    cb_jack = s_scale * (
                        base_fast * (0.85 + 1.35 * lateral_jack_dist)
                        + (weights.displacement_jack_extra * ex_lat if ex_lat > 0.0 else 0.0)
                    )
            elif f_odt < 190:
                tf = (190.0 - f_odt) / 65.0
                if prev_onset_hand == hand:
                    if on_own_side and f_odt >= 162:
                        cb_jack = 0.0
                    else:
                        streak = state.same_hand_streak
                        s_mult = 1.0 + 0.35 * (streak if streak < 4 else 4)
                        cb_jack = tf * (1.55 + 0.85 * lateral_jack_dist) * s_mult
                else:
                    cb_jack = 0.35 * tf * lateral_jack_dist

    if (hand == _HL and obj_nx > 0.12) or (hand == _HR and obj_nx < -0.12):
        ax = -obj_nx if obj_nx < 0.0 else obj_nx
        outer = ax - 0.75 if ax > 0.75 else 0.0
        if obj_kind == "arc_chain":
            mult = 1.0
        else:
            mult = 3.96 if obj_kind == "hold" else 2.2
            if (prev_onset_hand is None or onset_gap_now >= 170) and ax >= 0.55 and trill_role != 3:
                mult *= 4.2
        if obj_ny < 0.15 and onset_gap_now < 125 and not is_iso_ground_2nd and not active_trill:
            prev_is_ground = (
                (s_l1.last_time == prev_onset_time and s_l1.ny < 0.15)
                or (s_r1.last_time == prev_onset_time and s_r1.ny < 0.15)
            )
            if prev_is_ground:
                mult *= 2.4
        cb_home = weights.home_bias_weight * mult * (ax + 3.0 * outer * outer)
    else:
        hx = -0.8 if hand == _HL else 0.8
        cb_home = 0.05 * abs(obj_nx - hx)

    if active_trill and trill_role == 1 and (prev_onset_hand is None or onset_gap_now >= 125):
        if (obj_nx >= 0.25 and hand == _HL) or (obj_nx <= -0.25 and hand == _HR):
            cb_home += 7.5

    cb_color = 0.0
    cb_lock = 0.0
    if data.trace_hand_hints:
        hint_h = data.trace_hand_hints.get(obj.obj_id)
        if hint_h is not None and hand != hint_h:
            cb_lock += 8.5 if mode == SolverMode.CHARTER else 3.5
    if state.recent_arc_color_hand:
        recent_colors: list[tuple[int, HandSide, int]] | None = [
            rec for rec in state.recent_arc_color_hand if t - rec[2] <= 500
        ]
    else:
        recent_colors = None

    if obj_kind == "arc_chain" and obj.arc_color in (0, 1):
        expected_hand = _HL if obj.arc_color == 0 else _HR
        if hand != expected_hand:
            cb_color = weights.arc_color_penalty
        if recent_colors:
            for col, prev_h, prev_end in recent_colors:
                if col == obj.arc_color and prev_h != hand and t - prev_end <= 450:
                    gap = t - prev_end
                    if gap < 0:
                        gap = 0
                    cb_lock += weights.arc_lock_weight * (1.5 - gap / 500.0)
                    break
        if recent_colors is None:
            recent_colors = [(obj.arc_color, hand, obj.end_timing)]
        else:
            recent_colors.append((obj.arc_color, hand, obj.end_timing))
            if len(recent_colors) > 4:
                recent_colors = recent_colors[-4:]

    if obj.is_long:
        new_slot = _FingerSlot(
            obj_nx, obj_ny, t, t, None, obj.obj_id, obj.timing, obj.end_timing, obj_kind, obj.arc_color
        )
    else:
        new_slot = _FingerSlot(obj_nx, obj_ny, t, t, None, None, -10000, -10000, None, None)

    if fid == _L1:
        l1 = new_slot
        r1 = s_r1
    else:
        l1 = s_l1
        r1 = new_slot
    new_fingers = {_L1: l1, _R1: r1}

    global_cross = cb_extra_cross
    cross_depth = 0.0
    is_cross = False
    dy_lr = abs(l1.ny - r1.ny)
    separate_sky_ground = (l1.ny < 0.15) != (r1.ny < 0.15)
    same_plane = (dy_lr < 0.35) and not separate_sky_ground
    linger_cap = 165 if same_plane else 135
    linger_div = 175.0 if same_plane else 145.0

    if l1.holding_id is not None or l1.last_time == t:
        wl = 1.0
    elif 0 < t - l1.last_time <= linger_cap and l1.last_time > -5000:
        wl = 1.0 - (t - l1.last_time) / linger_div
        if l1.released_kind == "arc_chain":
            wl *= 0.20
    else:
        wl = 0.0

    if r1.holding_id is not None or r1.last_time == t:
        wr = 1.0
    elif 0 < t - r1.last_time <= linger_cap and r1.last_time > -5000:
        wr = 1.0 - (t - r1.last_time) / linger_div
        if r1.released_kind == "arc_chain":
            wr *= 0.20
    else:
        wr = 0.0

    linger = wl * wr
    if linger > 0.0:
        if l1.nx > r1.nx + 0.04:
            cross_depth = l1.nx - r1.nx
            if l1.holding_id is None and r1.holding_id is None and l1.last_time != r1.last_time and separate_sky_ground:
                linger_eff = linger * (0.20 if dy_lr >= 0.80 else 0.28)
                collision_mult = 1.0 + 0.55 * (1.0 - dy_lr / 0.55 if dy_lr < 0.55 else 0.0)
            elif (
                l1.holding_id is None
                and r1.holding_id is None
                and l1.last_time != r1.last_time
                and l1.ny >= 0.15
                and r1.ny >= 0.15
                and (active_trill or abs(l1.last_time - r1.last_time) >= 120)
            ):
                linger_eff = linger * (0.16 if cross_depth <= 0.60 else 0.45)
                collision_mult = 1.0 + 0.45 * (1.0 - dy_lr / 0.55 if dy_lr < 0.55 else 0.0)
            else:
                linger_eff = linger * (
                    0.20
                    if (l1.holding_id is None and r1.holding_id is None and l1.last_time != r1.last_time and dy_lr >= 0.80)
                    else 1.0
                )
                collision_mult = 1.0 + 2.4 * (1.0 - dy_lr / 0.55 if dy_lr < 0.55 else 0.0)
            global_cross += linger_eff * weights.crosshand_weight * (0.65 + (cross_depth ** 1.25)) * collision_mult
            if linger_eff >= 0.35:
                is_cross = True
        elif (
            (not active_trill)
            and obj_kind != "hold"
            and same_plane
            and dy_lr < 0.20
            and l1.nx > r1.nx - 0.16
            and (abs(l1.nx) >= 0.45 or abs(r1.nx) >= 0.45)
        ):
            crowd = 0.16 - (r1.nx - l1.nx)
            crowd_mult = 0.28 if (l1.ny >= 0.15 and r1.ny >= 0.15) else 2.2
            global_cross += linger * weights.crosshand_weight * (crowd_mult * crowd / 0.16)

    cb = _RawCost(
        movement=cb_move,
        jack=cb_jack,
        crosshand=global_cross,
        arc_color=cb_color,
        arc_lock=cb_lock,
        home_bias=cb_home,
    )
    ergo_total = cb_move + cb_jack + global_cross + cb_lock + cb_home
    cost_total = ergo_total + cb_color

    new_streak = (
        0
        if obj_kind == "arc_chain"
        else (state.same_hand_streak + 1 if (prev_onset_hand == hand and onset_gap_now < 250) else 0)
    )
    prev_win = state.last_hands_window
    merged_window = (prev_win[-1], hand) if prev_win else (hand,)
    val = 1 if hand == _HL else 2
    h_sig = ((state.hand_history_sig * 1315423911) ^ (hash(obj.obj_id) + val)) & 0xFFFFFFFFFFFFFFFF

    new_node = _HistoryNode(
        parent=state.node,
        timing=t,
        assignments=((obj, fid, cb, vel, is_alt, cross_depth, is_cross, 1),),
        slice_cost=cost_total,
        slice_ergonomic_cost=ergo_total,
        checkpoint_carries=(),
    )
    return _BeamState(
        fingers=new_fingers,
        total_cost=state.total_cost + cost_total,
        ergonomic_cost=state.ergonomic_cost + ergo_total,
        last_onset_time=t,
        prev_onset_gap=onset_gap_now,
        last_onset_hand=hand,
        same_hand_streak=new_streak,
        last_hands_window=merged_window,
        recent_arc_color_hand=tuple(recent_colors) if recent_colors else (),
        node=new_node,
        hand_history_sig=h_sig,
    )


def _score_and_advance(
    state: _BeamState,
    sl: TimeSlice,
    combo: tuple[tuple[PlayableObject, FingerId], ...],
    released_early: frozenset[FingerId],
    data: ChartPlayableData,
    chart: AffChart,
    weights: SolverWeights,
    mode: SolverMode,
    used_multifinger: bool,
    concurrent_count: int,
    prev_slice_t: int,
    thumb_takeovers: tuple[tuple[FingerId, FingerId], ...] = (),
) -> _BeamState:
    t = sl.timing
    tgs = chart.timing_groups
    state_fingers = state.fingers
    new_fingers = state_fingers.copy()
    slice_move_carry = 0.0
    slice_peak_vel = 0.0
    early_rel_extra = 0.0

    s_l1 = state_fingers[_L1]
    s_r1 = state_fingers[_R1]
    if len(state_fingers) == 2 and s_l1.holding_id is None and s_r1.holding_id is None:
        both_primary_free = True
        node_handovers: tuple[tuple[str, FingerId, int], ...] = ()
    else:
        for fid, slot in state_fingers.items():
            if slot.holding_id is not None:
                is_early = bool(released_early and fid in released_early)
                if slot.holding_end <= t + 3 or is_early:
                    end_nx, end_ny = slot.nx, slot.ny
                    rel_t = slot.holding_end if slot.holding_end <= t + 3 else t
                    if is_early:
                        rem_ms = max(0, slot.holding_end - t)
                        early_rel_extra += weights.early_release_penalty + 0.05 * rem_ms
                    if slot.holding_kind == "arc_chain":
                        chain = data.chains.get(slot.holding_id)
                        if chain is not None:
                            prev_t = slot.last_time if slot.last_time > chain.start_timing else chain.start_timing
                            end_nx, end_ny = chain_position_at(chain, rel_t, tgs)
                            if rel_t > prev_t:
                                _td, peak_vel = chain_segment_travel(chain, prev_t, rel_t, tgs)
                                if peak_vel > slice_peak_vel:
                                    slice_peak_vel = peak_vel
                                if peak_vel > 12.0:
                                    excess = peak_vel - 12.0
                                    slice_move_carry += weights.movement_weight * (0.20 * excess + 0.015 * excess * excess)
                    new_fingers[fid] = _FingerSlot(
                        end_nx, end_ny, rel_t, slot.last_onset, slot.holding_kind, None, -10000, -10000, None, None
                    )
                else:
                    cp_slot = _FingerSlot(
                        slot.nx,
                        slot.ny,
                        slot.last_time,
                        slot.last_onset,
                        slot.released_kind,
                        slot.holding_id,
                        slot.holding_start,
                        slot.holding_end,
                        slot.holding_kind,
                        slot.holding_color,
                    )
                    if cp_slot.holding_kind == "arc_chain":
                        chain = data.chains.get(cp_slot.holding_id)
                        if chain is not None:
                            prev_t = cp_slot.last_time if cp_slot.last_time > chain.start_timing else chain.start_timing
                            cur_nx, cur_ny = chain_position_at(chain, t, tgs)
                            travel_dist, peak_vel = chain_segment_travel(chain, prev_t, t, tgs)
                            if peak_vel > slice_peak_vel:
                                slice_peak_vel = peak_vel
                            if peak_vel > 12.0:
                                excess = peak_vel - 12.0
                                slice_move_carry += weights.movement_weight * (0.20 * excess + 0.015 * excess * excess)
                            elif travel_dist > 0.25 and t > prev_t:
                                eff_dt = t - prev_t
                                if eff_dt < 25:
                                    eff_dt = 25
                                eff_vel = travel_dist / (eff_dt * 0.001)
                                if eff_vel > slice_peak_vel:
                                    slice_peak_vel = eff_vel
                                if eff_vel > 8.0:
                                    excess = eff_vel - 8.0
                                    slice_move_carry += weights.movement_weight * (0.15 * excess + 0.02 * excess * excess)
                            cp_slot.nx = cur_nx
                            cp_slot.ny = cur_ny
                            cp_slot.last_time = t
                    new_fingers[fid] = cp_slot

        if thumb_takeovers:
            node_handovers_list: list[tuple[str, FingerId, int]] = []
            for prim_f, aux_f in thumb_takeovers:
                pslot = new_fingers.get(prim_f)
                if pslot is not None and pslot.holding_id is not None:
                    if _FINGER_IS_PRIMARY[aux_f]:
                        ho_t = max(pslot.holding_start + 120, t - 200)
                        early_rel_extra += 2.5
                    else:
                        ho_t = max(pslot.holding_start + 80, t - 200)
                    new_fingers[aux_f] = _FingerSlot(
                        pslot.nx,
                        pslot.ny,
                        ho_t,
                        pslot.holding_start,
                        None,
                        pslot.holding_id,
                        pslot.holding_start,
                        pslot.holding_end,
                        pslot.holding_kind,
                        pslot.holding_color,
                    )
                    new_fingers[prim_f] = _FingerSlot(
                        pslot.nx,
                        pslot.ny,
                        ho_t,
                        pslot.last_onset,
                        "hold",
                        None,
                        -10000,
                        -10000,
                        None,
                        None,
                    )
                    node_handovers_list.append((pslot.holding_id, aux_f, ho_t))
            node_handovers = tuple(node_handovers_list)
        else:
            node_handovers = ()

        both_primary_free = (
            new_fingers[_L1].holding_id is None
            and new_fingers[_R1].holding_id is None
        )

    # Track active recent arc colors for swap risk
    if state.recent_arc_color_hand:
        recent_colors = [
            rec
            for rec in state.recent_arc_color_hand
            if t - rec[2] <= 500
        ]
    else:
        recent_colors = []

    prev_onset_hand = state.last_onset_hand
    prev_onset_time = state.last_onset_time
    onset_gap_now = (t - prev_onset_time) if prev_onset_time > -5000 else 10000
    new_hands_this_slice: list[HandSide] = []
    n_combo = len(combo)
    any_active_trill = False
    raw_items: list[tuple[PlayableObject, FingerId, _RawCost, float, bool]] = []

    for obj, fid in combo:
        slot = new_fingers.get(fid)
        hand = _FINGER_HAND[fid]
        new_hands_this_slice.append(hand)
        cb = _RawCost()
        if early_rel_extra > 0.0:
            cb.movement += early_rel_extra
            early_rel_extra = 0.0
        if (not _FINGER_IS_PRIMARY[fid]) and obj.kind == "arc_chain" and obj.ny >= 0.60:
            cb.hand_span += 5.5

        trill_role = data.stationary_trill_map.get(obj.obj_id, 0)
        is_iso_ground_2nd = obj.obj_id in data.isolated_2hit_ground_second
        active_trill = (trill_role > 0) and both_primary_free
        if active_trill:
            any_active_trill = True

        if slot is None:
            # First time activating this auxiliary finger: initialize near sibling primary finger
            sibling = FingerId.L1 if hand == HandSide.L else FingerId.R1
            sib_slot = new_fingers.get(sibling)
            if sib_slot is not None:
                prev_nx, prev_ny, prev_t, f_last_onset, rel_kind = sib_slot.nx, sib_slot.ny, t - 250, -10000, None
            else:
                prev_nx, prev_ny = HOME_POS[hand]
                prev_t, f_last_onset, rel_kind = -10000, -10000, None
        else:
            prev_nx, prev_ny, prev_t, f_last_onset, rel_kind = (
                slot.nx,
                slot.ny,
                slot.last_time,
                slot.last_onset,
                slot.released_kind,
            )

        dt_ms = t - prev_t
        if rel_kind is not None and f_last_onset > -5000:
            # Arcaea hold/arc tail-release leniency window scaled proportionally to note duration
            note_dur = max(0, prev_t - f_last_onset)
            grace = (
                min(155, int(note_dur * 0.65))
                if rel_kind == "hold"
                else (min(20, int(note_dur * 0.15)) if mode == SolverMode.CHARTER else min(55, int(note_dur * 0.25)))
            )
            dt_ms = min(t - f_last_onset, dt_ms + grace)

        if prev_t <= -5000:
            vel = 0.0
        else:
            # Idle decay toward hand's neutral home position
            if dt_ms > 650:
                blend = (dt_ms - 650) / 400.0
                if blend > 1.0:
                    blend = 1.0
                hx, hy = HOME_POS[hand]
                eff_px = prev_nx + (hx - prev_nx) * blend
                eff_py = prev_ny + (hy - prev_ny) * blend
            else:
                eff_px, eff_py = prev_nx, prev_ny
            dist = _dist_scaled(eff_px, eff_py, obj.nx, obj.ny, weights.sky_ground_y_scale)
            move_dt = dt_ms + 75 if obj.kind == "hold" else dt_ms
            move_cost, vel = _movement_penalty(dist, move_dt, weights.movement_weight)
            cb.movement += move_cost

        # Single-finger repeat & <= 8 NPS (125ms) burst calibration
        is_alt = False
        if n_combo == 1 and prev_onset_time > -5000:
            if prev_onset_hand is not None and prev_onset_hand != hand:
                is_alt = True
                if is_iso_ground_2nd:
                    cb.crosshand += 12.5
            elif obj.kind != "arc_chain" and f_last_onset > -5000:
                f_odt = t - f_last_onset
                dx_j = abs(obj.nx - prev_nx)
                dy_j = abs(obj.ny - prev_ny) * weights.sky_ground_y_scale
                raw_dist = _hypot(dx_j, dy_j)
                lateral_jack_dist = _hypot(dx_j, dy_j * 0.25)
                on_own_side = (hand == HandSide.L and obj.nx <= -0.25) or (
                    hand == HandSide.R and obj.nx >= 0.25
                )
                if f_odt < 125:
                    eff_odt = f_odt if f_odt > 30 else 30
                    ratio = 125.0 / eff_odt
                    base_fast = weights.jack_weight * (ratio * ratio)
                    if active_trill:
                        s_scale = 1.0 + 0.85 * min(state.same_hand_streak, 4)
                        cb.jack += s_scale * base_fast * (0.95 + 1.25 * lateral_jack_dist)
                    elif raw_dist <= 0.06 and (state.same_hand_streak == 0 or is_iso_ground_2nd) and prev_onset_hand == hand:
                        # Exact same-spot 2-hit double-tap (cheaper on own side / isolated 2-hit ground to avoid pad-eating split)
                        cb.jack += base_fast * (0.12 if (on_own_side or is_iso_ground_2nd) else 0.20)
                    elif lateral_jack_dist <= 0.36 and dy_j >= 0.70 and state.same_hand_streak == 0 and prev_onset_hand == hand:
                        # Vertical sky-to-ground 2-hit wrist drop at phrase transition
                        cb.jack += base_fast * (0.22 + 0.32 * lateral_jack_dist)
                    elif (
                        raw_dist <= 0.25
                        and state.same_hand_streak == 0
                        and prev_onset_hand == hand
                        and state.prev_onset_gap >= 190
                        and on_own_side
                    ):
                        # Sparse/simple section own-side 2-hit tap (hands stay on their own side)
                        cb.jack += 1.6 + 0.40 * ratio + 1.0 * raw_dist
                    elif (
                        100 <= f_odt < 125
                        and dx_j <= 0.10
                        and raw_dist <= 0.25
                        and prev_onset_hand == hand
                    ):
                        u_fast = (125.0 - f_odt) / 25.0
                        at_125 = 1.55 + 0.85 * lateral_jack_dist
                        at_100 = base_fast * (0.40 + 0.50 * lateral_jack_dist)
                        cb.jack += (at_125 + u_fast * (at_100 - at_125)) * (
                            1.0 + 0.35 * min(state.same_hand_streak, 4)
                        )
                    elif 100 <= f_odt < 125 and raw_dist <= 0.45 and state.same_hand_streak == 0 and prev_onset_hand == hand:
                        u_fast = (125.0 - f_odt) / 25.0
                        at_125 = 1.55 + 0.85 * lateral_jack_dist
                        at_100 = base_fast * (0.40 + 0.50 * lateral_jack_dist)
                        cb.jack += at_125 + u_fast * (at_100 - at_125)
                    elif (
                        100 <= f_odt < 125
                        and on_own_side
                        and ((hand == _HL and prev_nx <= -0.25) or (hand == _HR and prev_nx >= 0.25))
                        and obj.ny < 0.15
                        and abs(prev_ny) < 0.15
                        and dx_j <= 1.05
                        and state.same_hand_streak <= 1
                        and prev_onset_hand == hand
                    ):
                        u_fast = (125.0 - f_odt) / 25.0
                        at_125 = 1.55 + 0.85 * lateral_jack_dist
                        at_100 = base_fast * (0.34 + 0.24 * lateral_jack_dist)
                        step_pen = at_125 + u_fast * (at_100 - at_125)
                        cb.jack += step_pen * (1.20 if state.same_hand_streak == 1 else 1.0)
                    elif raw_dist <= 0.25 and state.same_hand_streak == 0 and prev_onset_hand == hand:
                        outward = (hand == HandSide.L and obj.nx < prev_nx - 0.04) or (
                            hand == HandSide.R and obj.nx > prev_nx + 0.04
                        )
                        cb.jack += base_fast * ((0.68 if outward else 0.58) + 0.70 * raw_dist)
                    else:
                        s_scale = 1.0 + 0.85 * min(state.same_hand_streak, 4)
                        cb.jack += s_scale * (
                            base_fast * (0.85 + 1.35 * lateral_jack_dist)
                            + weights.displacement_jack_extra * max(0.0, lateral_jack_dist - 0.25)
                        )
                elif f_odt < 190:
                    tf = (190.0 - f_odt) / 65.0
                    if prev_onset_hand == hand:
                        if on_own_side and f_odt >= 162:
                            cb.jack += 0.0
                        else:
                            s_mult = 1.0 + 0.35 * min(state.same_hand_streak, 4)
                            cb.jack += tf * (1.55 + 0.85 * lateral_jack_dist) * s_mult
                    else:
                        # Post-chord follow-up within 125..190ms: light distance tie-breaker only
                        cb.jack += 0.35 * tf * lateral_jack_dist
        elif n_combo >= 2 and obj.kind != "arc_chain" and obj.ny < 0.15 and f_last_onset > -5000 and abs(prev_ny) < 0.15:
            f_odt = t - f_last_onset
            dx_j = abs(obj.nx - prev_nx)
            if f_odt < 125 and dx_j >= 0.45:
                eff_odt = f_odt if f_odt > 30 else 30
                cb.jack += weights.jack_weight * ((125.0 / eff_odt) ** 2) * (0.45 + 0.55 * dx_j)

        # Home bias (keeps L on left, R on right; stronger penalty for outer-lane cross-side reach/holds & phrase openings)
        if (hand == HandSide.L and obj.nx > 0.12) or (hand == HandSide.R and obj.nx < -0.12):
            ax = abs(obj.nx)
            outer = ax - 0.75 if ax > 0.75 else 0.0
            hold_mult = 1.8 if obj.kind == "hold" else 1.0
            free_zone_mult = 2.2 if (both_primary_free and n_combo == 1 and obj.kind != "arc_chain") else 1.0
            is_phrase_open = prev_onset_hand is None or onset_gap_now >= 170
            rest_open_mult = (
                4.2
                if (
                    both_primary_free
                    and n_combo == 1
                    and is_phrase_open
                    and ax >= 0.55
                    and obj.kind != "arc_chain"
                    and trill_role != 3
                )
                else 1.0
            )
            prev_is_ground = (
                (s_l1.last_time == prev_onset_time and s_l1.ny < 0.15)
                or (s_r1.last_time == prev_onset_time and s_r1.ny < 0.15)
            )
            fast_ground_mult = (
                2.4
                if (
                    both_primary_free
                    and n_combo == 1
                    and obj.ny < 0.15
                    and prev_is_ground
                    and onset_gap_now < 125
                    and not is_iso_ground_2nd
                    and not active_trill
                )
                else 1.0
            )
            cb.home_bias += (
                weights.home_bias_weight
                * hold_mult
                * free_zone_mult
                * rest_open_mult
                * fast_ground_mult
                * (ax + 3.0 * outer * outer)
            )
        else:
            hx = -0.8 if hand == HandSide.L else 0.8
            cb.home_bias += 0.05 * abs(obj.nx - hx)

        if active_trill and trill_role == 1 and n_combo == 1 and (prev_onset_hand is None or onset_gap_now >= 125):
            if (obj.nx >= 0.25 and hand == _HL) or (obj.nx <= -0.25 and hand == _HR):
                cb.home_bias += 7.5

        if n_combo == 1 and data.trace_hand_hints:
            hint_h = data.trace_hand_hints.get(obj.obj_id)
            if hint_h is not None and hand != hint_h:
                cb.arc_lock += 8.5 if mode == SolverMode.CHARTER else 3.5

        # Arc color preference (high penalty in charter mode, soft in player mode)
        if obj.kind == "arc_chain" and obj.arc_color in (0, 1):
            expected_hand = HandSide.L if obj.arc_color == 0 else HandSide.R
            if hand != expected_hand:
                cb.arc_color += weights.arc_color_penalty
            # Arc swap risk: same-color arc switches hand within 450ms
            for col, prev_h, prev_end in recent_colors:
                if col == obj.arc_color and prev_h != hand and t - prev_end <= 450:
                    gap = t - prev_end
                    if gap < 0:
                        gap = 0
                    cb.arc_lock += weights.arc_lock_weight * (1.5 - gap / 500.0)
                    break

        # Update finger slot
        if obj.is_long:
            new_fingers[fid] = _FingerSlot(
                nx=obj.nx,
                ny=obj.ny,
                last_time=t,
                last_onset=t,
                released_kind=None,
                holding_id=obj.obj_id,
                holding_start=obj.timing,
                holding_end=obj.end_timing,
                holding_kind=obj.kind,
                holding_color=obj.arc_color,
            )
            if obj.kind == "arc_chain" and obj.arc_color in (0, 1):
                recent_colors.append((obj.arc_color, hand, obj.end_timing))
        else:
            new_fingers[fid] = _FingerSlot(
                nx=obj.nx,
                ny=obj.ny,
                last_time=t,
                last_onset=t,
                released_kind=None,
                holding_id=None,
                holding_start=-10000,
                holding_end=-10000,
                holding_kind=None,
                holding_color=None,
            )
            if obj.kind == "arc_chain" and obj.arc_color in (0, 1):
                recent_colors.append((obj.arc_color, hand, obj.end_timing))

        raw_items.append((obj, fid, cb, vel, is_alt))

    # Prune inactive auxiliary fingers older than 300ms so they stay dormant
    if len(new_fingers) > 2:
        for aux_id in AUX_FINGERS_ALL:
            slot = new_fingers.get(aux_id)
            if slot is not None and slot.holding_id is None and t - slot.last_time > 300:
                del new_fingers[aux_id]

    # Compute slice-level global costs: chord sightreading rule, crosshand, hand span, multifinger, arc collision, mine proximity
    l1 = new_fingers[FingerId.L1]
    r1 = new_fingers[FingerId.R1]
    global_cross = 0.0
    cross_depth = 0.0
    is_cross = False

    # Trapezoid simultaneous 2-note chord sightreading rule (sl.new_items sorted left -> right by nx)
    if n_combo == 2:
        (o0, f0), (o1, f1) = combo[0], combo[1]
        is_vertical = abs(o1.ny - o0.ny) >= 0.65 and abs(o1.nx - o0.nx) <= 0.35
        if is_vertical:
            low_obj, low_fid = (o0, f0) if o0.ny <= o1.ny else (o1, f1)
            high_obj, high_fid = (o1, f1) if o0.ny <= o1.ny else (o0, f0)
            color_forced_v = (low_obj.kind == "arc_chain" and low_obj.arc_color in (0, 1)) or (
                high_obj.kind == "arc_chain" and high_obj.arc_color in (0, 1)
            )
            prev_l1 = state_fingers[_L1]
            prev_r1 = state_fingers[_R1]
            l_was_sky_here = (
                t - prev_l1.last_time <= 220
                and prev_l1.ny >= 0.60
                and abs(prev_l1.nx - high_obj.nx) <= 0.45
                and abs(prev_l1.ny - high_obj.ny) <= 0.45
                and t - prev_r1.last_time <= 220
                and prev_r1.ny <= 0.35
            )
            r_was_sky_here = (
                t - prev_r1.last_time <= 220
                and prev_r1.ny >= 0.60
                and abs(prev_r1.nx - high_obj.nx) <= 0.45
                and abs(prev_r1.ny - high_obj.ny) <= 0.45
                and t - prev_l1.last_time <= 220
                and prev_l1.ny <= 0.35
            )
            continued_sky_fid = (
                _L1
                if (l_was_sky_here and not r_was_sky_here)
                else (_R1 if (r_was_sky_here and not l_was_sky_here) else None)
            )
            if not color_forced_v and continued_sky_fid is not None:
                if high_fid != continued_sky_fid:
                    global_cross += 8.0
            elif abs(o1.nx - o0.nx) <= 0.20 and not color_forced_v:
                avg_x = 0.5 * (low_obj.nx + high_obj.nx)
                if avg_x >= 0.22 and _FINGER_HAND[low_fid] == _HL:
                    global_cross += 16.0 * avg_x
                elif avg_x <= -0.22 and _FINGER_HAND[low_fid] == _HR:
                    global_cross += 16.0 * (-avg_x)
        elif f0 == FingerId.R1 and f1 == FingerId.L1 and (o1.nx - o0.nx) > 0.02:
            is_cross = True
            cross_depth = o1.nx - o0.nx
            color_forced = (o0.kind == "arc_chain" and o0.arc_color == 1) or (
                o1.kind == "arc_chain" and o1.arc_color == 0
            )
            if not color_forced:
                global_cross += 160.0 if mode == SolverMode.CHARTER else 95.0

    # Physical crosshand barrier with free-finger linger decay
    dy_lr = abs(l1.ny - r1.ny)
    separate_sky_ground = (l1.ny < 0.15) != (r1.ny < 0.15)
    same_plane = (dy_lr < 0.35) and not separate_sky_ground
    linger_cap = 165 if same_plane else 135
    linger_div = 175.0 if same_plane else 145.0

    if l1.holding_id is not None or l1.last_time == t:
        wl = 1.0
    elif 0 < t - l1.last_time <= linger_cap and l1.last_time > -5000:
        wl = 1.0 - (t - l1.last_time) / linger_div
        if l1.released_kind == "arc_chain":
            wl *= 0.20
    else:
        wl = 0.0

    if r1.holding_id is not None or r1.last_time == t:
        wr = 1.0
    elif 0 < t - r1.last_time <= linger_cap and r1.last_time > -5000:
        wr = 1.0 - (t - r1.last_time) / linger_div
        if r1.released_kind == "arc_chain":
            wr *= 0.20
    else:
        wr = 0.0

    linger = wl * wr
    if linger > 0.0:
        if l1.nx > r1.nx + 0.04:
            dy = dy_lr
            cross_depth = l1.nx - r1.nx
            if l1.holding_id is None and r1.holding_id is None and l1.last_time != r1.last_time and separate_sky_ground:
                # Sequential free sky ArcTap (even arc_y=0 -> ny=0.24) vs ground Tap sits on separate screen Y planes
                linger_eff = linger * (0.20 if dy >= 0.80 else 0.28)
                collision_mult = 1.0 + 0.55 * (1.0 - dy / 0.55 if dy < 0.55 else 0.0)
            elif (
                l1.holding_id is None
                and r1.holding_id is None
                and l1.last_time != r1.last_time
                and l1.ny >= 0.15
                and r1.ny >= 0.15
                and (any_active_trill or abs(l1.last_time - r1.last_time) >= 120)
            ):
                # ArcCreate sky hitbox is large; small sequential sky crossovers rarely collide
                linger_eff = linger * (0.16 if cross_depth <= 0.60 else 0.45)
                collision_mult = 1.0 + 0.45 * (1.0 - dy / 0.55 if dy < 0.55 else 0.0)
            else:
                linger_eff = linger * (
                    0.20
                    if (l1.holding_id is None and r1.holding_id is None and l1.last_time != r1.last_time and dy >= 0.80)
                    else 1.0
                )
                collision_mult = 1.0 + 2.4 * (1.0 - dy / 0.55 if dy < 0.55 else 0.0)
            global_cross += linger_eff * weights.crosshand_weight * (0.65 + (cross_depth ** 1.25)) * collision_mult
            if linger_eff >= 0.35:
                is_cross = True
        elif (
            (not (n_combo == 1 and any_active_trill))
            and l1.holding_id is None
            and r1.holding_id is None
            and any(o.kind == "tap" or o.kind == "arctap" for o, _ in combo)
            and same_plane
            and dy_lr < 0.20
            and l1.nx > r1.nx - 0.16
            and (abs(l1.nx) >= 0.45 or abs(r1.nx) >= 0.45)
        ):
            # Physical finger crowding when both hands tap the exact same off-center brick within ~120ms
            crowd = 0.16 - (r1.nx - l1.nx)
            crowd_mult = 0.28 if (l1.ny >= 0.15 and r1.ny >= 0.15) else 2.2
            global_cross += linger * weights.crosshand_weight * (crowd_mult * crowd / 0.16)

    # Active arc-arc collision proximity
    global_arc_lock = 0.0
    if len(new_fingers) == 2:
        if (
            l1.holding_id is not None
            and r1.holding_id is not None
            and l1.holding_kind == "arc_chain"
            and r1.holding_kind == "arc_chain"
        ):
            dx = abs(l1.nx - r1.nx)
            dy = abs(l1.ny - r1.ny)
            if dx < 0.40 and dy < 0.48:
                closeness = (1.0 - dx / 0.40) * (1.0 - dy / 0.48)
                global_arc_lock += weights.arc_lock_weight * (0.8 + closeness)
    elif len(new_fingers) > 2:
        active_arcs = [
            (fid, slot)
            for fid, slot in new_fingers.items()
            if slot.holding_id is not None and slot.holding_kind == "arc_chain"
        ]
        n_aa = len(active_arcs)
        if n_aa >= 2:
            for i in range(n_aa):
                fid_a, sa = active_arcs[i]
                for j in range(i + 1, n_aa):
                    fid_b, sb = active_arcs[j]
                    if _FINGER_HAND[fid_a] != _FINGER_HAND[fid_b]:
                        dx = abs(sa.nx - sb.nx)
                        dy = abs(sa.ny - sb.ny)
                        if dx < 0.40 and dy < 0.48:
                            closeness = (1.0 - dx / 0.40) * (1.0 - dy / 0.48)
                            global_arc_lock += weights.arc_lock_weight * (0.8 + closeness)

    # Scale continuous crosshand & arc-lock costs proportionally to elapsed time on checkpoint slices
    if not combo:
        eff_dt = t - prev_slice_t
        if eff_dt < 20:
            eff_dt = 20
        dt_scale = eff_dt / 250.0
        if dt_scale > 0.6:
            dt_scale = 0.6
        global_cross *= dt_scale
        global_arc_lock *= dt_scale

    # Same-hand anatomical span & multi-finger penalty
    global_mf = weights.multifinger_base * max(1, concurrent_count - 2) if used_multifinger else 0.0
    global_span = 0.0
    if len(new_fingers) > 2:
        for prim, aux in ((_L1, FingerId.L2), (_R1, FingerId.R2)):
            aslot = new_fingers.get(aux)
            if aslot is not None and (aslot.holding_id is not None or aslot.last_time == t):
                ps = new_fingers[prim]
                sdist = _hypot(ps.nx - aslot.nx, ps.ny - aslot.ny)
                if sdist > 1.75:
                    global_span += weights.hand_span_weight * ((sdist - 1.75) ** 2 + 0.5)
                elif sdist < 0.22 and (ps.holding_id is not None or ps.last_time == t):
                    global_span += weights.hand_span_weight * ((0.22 - sdist) * 8.0 + 0.4)
                if prim == _L1 and aslot.nx > ps.nx + 0.25:
                    global_span += weights.hand_span_weight * (aslot.nx - ps.nx) * 1.8
                elif prim == _R1 and aslot.nx < ps.nx - 0.25:
                    global_span += weights.hand_span_weight * (ps.nx - aslot.nx) * 1.8
                if (ps.holding_id is not None or ps.last_time == t) and aslot.ny > ps.ny + 0.12:
                    # Index fingers take sky/high arcs; thumbs take ground/holds/low notes
                    global_span += weights.hand_span_weight * (aslot.ny - ps.ny) * 6.5

    # Mine proximity check
    global_mine = 0.0
    if data.mines:
        active_positions = [
            (slot.nx, slot.ny)
            for slot in new_fingers.values()
            if slot.holding_id is not None or slot.last_time == t
        ]
        if active_positions:
            hits = 0
            for m in data.mines:
                if m.timing > t + 60:
                    break
                if m.end_timing + 60 >= t:
                    for fx, fy in active_positions:
                        if abs(fx - m.nx) < 0.45 and abs(fy - m.ny) < 0.50:
                            hits += 1
                            break
            if hits:
                global_mine = weights.mine_penalty * hits

    # Distribute global costs cleanly to the new items (or record checkpoint carries onto active holds)
    slice_cost_total = slice_move_carry + global_cross + global_arc_lock + global_mf + global_span + global_mine
    slice_ergo_total = slice_cost_total

    node_entries = []
    checkpoint_carries: tuple[tuple[str, float, float, float, float, float, bool, float], ...] = ()

    if combo:
        share_move = slice_move_carry / n_combo
        share_cross = global_cross / n_combo
        share_lock = global_arc_lock / n_combo
        share_mf = global_mf / n_combo
        share_span = global_span / n_combo
        share_mine = global_mine / n_combo
        for obj, fid, cb, vel, is_alt in raw_items:
            item_move = cb.movement
            item_lock = cb.arc_lock
            cb.movement = item_move + share_move
            cb.crosshand += share_cross
            cb.arc_lock = item_lock + share_lock
            cb.multifinger += share_mf
            cb.hand_span += share_span
            cb.mine_proximity += share_mine
            ergo_part = item_move + cb.jack + item_lock + cb.home_bias
            slice_ergo_total += ergo_part
            slice_cost_total += ergo_part + cb.arc_color
            eff_vel = vel if vel >= slice_peak_vel else slice_peak_vel
            node_entries.append(
                (obj, fid, cb, eff_vel, is_alt, cross_depth, is_cross, concurrent_count)
            )
        new_last_onset_time = t
        new_prev_onset_gap = onset_gap_now
        if n_combo == 1:
            only_h = new_hands_this_slice[0]
            new_streak = (
                0
                if combo[0][0].kind == "arc_chain"
                else (
                    state.same_hand_streak + 1
                    if (prev_onset_hand == only_h and (t - prev_onset_time) < 250)
                    else 0
                )
            )
            new_last_onset_hand = only_h
            prev_win = state.last_hands_window
            merged_window = (prev_win[-1], only_h) if prev_win else (only_h,)
        elif len(set(new_hands_this_slice)) >= 2:
            new_last_onset_hand = None
            new_streak = 0
            merged_window = (state.last_hands_window + tuple(new_hands_this_slice))[-2:]
        else:
            only_h = new_hands_this_slice[-1]
            all_arc_chain = True
            for _o, _ in combo:
                if _o.kind != "arc_chain":
                    all_arc_chain = False
                    break
            new_streak = (
                0
                if all_arc_chain
                else (
                    state.same_hand_streak + 1
                    if (prev_onset_hand == only_h and (t - prev_onset_time) < 250)
                    else 0
                )
            )
            new_last_onset_hand = only_h
            merged_window = (state.last_hands_window + tuple(new_hands_this_slice))[-2:]
    else:
        if slice_move_carry + global_cross + global_arc_lock + global_mine > 0.0 or is_cross or slice_peak_vel > 0.0:
            held_ids = [
                slot.holding_id
                for slot in new_fingers.values()
                if slot.holding_id is not None
            ]
            if held_ids:
                n_held = len(held_ids)
                sm = slice_move_carry / n_held
                sc = global_cross / n_held
                slk = global_arc_lock / n_held
                smn = global_mine / n_held
                checkpoint_carries = tuple(
                    (hid, sm, sc, slk, smn, cross_depth, is_cross, slice_peak_vel)
                    for hid in held_ids
                )
        new_last_onset_time = state.last_onset_time
        new_prev_onset_gap = state.prev_onset_gap
        new_last_onset_hand = state.last_onset_hand
        new_streak = state.same_hand_streak
        merged_window = state.last_hands_window

    # Keep only most recent 4 color records
    if len(recent_colors) > 4:
        recent_colors = recent_colors[-4:]

    # Lightweight rolling hash of hand choices for distinguishing Top-K paths
    h_sig = state.hand_history_sig
    for obj, fid in combo:
        val = 1 if _FINGER_HAND[fid] == HandSide.L else 2
        h_sig = ((h_sig * 1315423911) ^ (hash(obj.obj_id) + val)) & 0xFFFFFFFFFFFFFFFF

    new_node = _HistoryNode(
        parent=state.node,
        timing=t,
        assignments=tuple(node_entries),
        slice_cost=slice_cost_total,
        slice_ergonomic_cost=slice_ergo_total,
        checkpoint_carries=checkpoint_carries,
        handovers=node_handovers,
    )

    return _BeamState(
        fingers=new_fingers,
        total_cost=state.total_cost + slice_cost_total,
        ergonomic_cost=state.ergonomic_cost + slice_ergo_total,
        last_onset_time=new_last_onset_time,
        prev_onset_gap=new_prev_onset_gap,
        last_onset_hand=new_last_onset_hand,
        same_hand_streak=new_streak,
        last_hands_window=merged_window,
        recent_arc_color_hand=tuple(recent_colors),
        node=new_node,
        hand_history_sig=h_sig,
    )


def _dedup_key(state: _BeamState, t: int) -> tuple:
    fingers = state.fingers
    l1 = fingers[_L1]
    r1 = fingers[_R1]
    if len(fingers) == 2 and l1.holding_id is None and r1.holding_id is None:
        return (state.last_hands_window, (), _floor(l1.nx * 2.0), _floor(r1.nx * 2.0))
    active_holds = tuple(
        sorted(
            (fid.value, slot.holding_id)
            for fid, slot in fingers.items()
            if slot.holding_id is not None and slot.holding_end > t + 3
        )
    )
    return (state.last_hands_window, active_holds, _floor(l1.nx * 2.0), _floor(r1.nx * 2.0))


def _reconstruct_path(
    state: _BeamState,
    mode: SolverMode,
    rank: int,
    data: ChartPlayableData,
) -> SolvedPath:
    nodes: list[_HistoryNode] = []
    cur = state.node
    while cur is not None:
        nodes.append(cur)
        cur = cur.parent
    nodes.reverse()

    assignments: dict[str, NoteAssignment] = {}
    ordered: list[NoteAssignment] = []
    slice_costs: list[tuple[int, float]] = []

    for node in nodes:
        if node.slice_cost > 0.0:
            slice_costs.append((node.timing, round(node.slice_cost, 4)))
        if node.checkpoint_carries:
            for hid, sm, sc, slk, smn, c_depth, c_flag, c_vel in node.checkpoint_carries:
                target_na = assignments.get(hid)
                if target_na is not None:
                    target_na.cost.movement += sm
                    target_na.cost.crosshand += sc
                    target_na.cost.arc_lock += slk
                    target_na.cost.mine_proximity += smn
                    if c_vel > target_na.finger_velocity:
                        target_na.finger_velocity = round(c_vel, 3)
                    if c_flag:
                        target_na.is_crosshand = True
                        if c_depth > target_na.crosshand_depth:
                            target_na.crosshand_depth = round(c_depth, 4)
        if node.handovers:
            takeover_primaries = {
                _L1 if aux_f == FingerId.L2 else _R1
                for _, aux_f, _ in node.handovers
                if not _FINGER_IS_PRIMARY[aux_f]
            }
            for hid, aux_f, ho_t in node.handovers:
                target_na = assignments.get(hid)
                if target_na is not None:
                    target_na.handover_finger = aux_f
                    target_na.handover_timing = ho_t
        else:
            takeover_primaries = set()
        for obj, fid, raw_cb, vel, is_alt, cross_depth, is_cross, concurrent in node.assignments:
            used_mf = (not _FINGER_IS_PRIMARY[fid]) or (fid in takeover_primaries)
            if used_mf and concurrent < 3:
                concurrent = 3
            na = NoteAssignment(
                note_id=obj.obj_id,
                note_kind=obj.kind,
                source_line=obj.source_line,
                timing=obj.timing,
                end_timing=obj.end_timing,
                nx=obj.nx,
                ny=obj.ny,
                end_nx=obj.end_nx,
                end_ny=obj.end_ny,
                finger=fid,
                hand=_FINGER_HAND[fid],
                is_multifinger=used_mf,
                concurrent_fingers=concurrent,
                is_crosshand=is_cross,
                crosshand_depth=round(cross_depth, 4),
                finger_velocity=round(vel, 3),
                is_alternating=is_alt,
                arc_color=obj.arc_color,
                chain_id=obj.chain_id,
                cost=raw_cb.to_model(),
            )
            assignments[obj.obj_id] = na
            ordered.append(na)

    return SolvedPath(
        mode=mode,
        rank=rank,
        total_cost=round(state.total_cost, 4),
        ergonomic_cost=round(state.ergonomic_cost, 4),
        assignments=assignments,
        ordered_assignments=ordered,
        slice_costs=slice_costs,
    )


def _annotate_charter_ambiguous_notes(
    results: list[SolvedPath],
    data: ChartPlayableData,
    chart: AffChart,
    device: DeviceProfile,
) -> None:
    """Mark equally valid L/R Charter notes (紅藍鍵) via Top-K ties, center stacked chords, and local counterfactuals."""
    if not results or not results[0].ordered_assignments:
        return
    p1 = results[0]
    ordered = p1.ordered_assignments

    slices: list[list[NoteAssignment]] = []
    for na in ordered:
        if slices and na.timing - slices[-1][0].timing <= 5:
            slices[-1].append(na)
        else:
            slices.append([na])

    longs = [na for na in ordered if na.end_timing > na.timing]

    def _has_active_lock(t: int, cur_ids: set[str]) -> bool:
        for L in longs:
            if L.note_id in cur_ids:
                continue
            if L.timing <= t + 3 and L.end_timing >= t - 3:
                return True
        return False

    def _is_color_locked(na: NoteAssignment) -> bool:
        return na.note_kind == "arc_chain" and na.arc_color in (0, 1)

    rb_ids: set[str] = set()

    # 1. Near-equal Top-K Charter paths (zero extra arc-color violations)
    p1_color_pen = sum(x.cost.arc_color for x in ordered)
    for p_alt in results[1:]:
        diffs = [
            na for na in ordered
            if (ana := p_alt.assignments.get(na.note_id)) is not None
            and ana.hand != na.hand
            and (not na.is_multifinger or abs(na.nx) <= 0.22)
            and not _is_color_locked(na)
        ]
        if diffs:
            alt_color_pen = sum(x.cost.arc_color for x in p_alt.ordered_assignments)
            if alt_color_pen <= p1_color_pen + 1e-6 and (p_alt.total_cost - p1.total_cost) <= 1.0 + 0.30 * len(diffs):
                for d in diffs:
                    rb_ids.add(d.note_id)

    # 2. Vertically stacked same-X 2-note chords near center when both hands are free
    for sl in slices:
        t = sl[0].timing
        cur_ids = {x.note_id for x in sl}
        if len(sl) == 2 and not _has_active_lock(t, cur_ids):
            a, b = sl[0], sl[1]
            if (
                abs(a.nx - b.nx) <= 0.02
                and abs(0.5 * (a.nx + b.nx)) <= 0.18
                and not a.is_multifinger
                and not b.is_multifinger
                and not _is_color_locked(a)
                and not _is_color_locked(b)
            ):
                rb_ids.add(a.note_id)
                rb_ids.add(b.note_id)

    # 2b. Symmetric dual high arcs (L1 left, R1 right) + centered low thumb note (L2/R2 either hand valid)
    for sl in slices:
        t = sl[0].timing
        active_high_l = False
        active_high_r = False
        for L in longs:
            if L.timing <= t + 3 and L.end_timing >= t - 3 and L.ny >= 0.60:
                if L.finger == _L1 and L.nx <= -0.15:
                    active_high_l = True
                elif L.finger == _R1 and L.nx >= 0.15:
                    active_high_r = True
        if active_high_l and active_high_r:
            for na in sl:
                if (
                    na.finger in (FingerId.L2, FingerId.R2)
                    and abs(na.nx) <= 0.18
                    and na.ny <= 0.45
                    and not _is_color_locked(na)
                ):
                    rb_ids.add(na.note_id)

    # 3. Counterfactually verified free-hand centered notes / sub-phrases (|nx| <= 0.22)
    n_sl = len(slices)
    i = 0
    while i < n_sl:
        sl = slices[i]
        t = sl[0].timing
        cur_ids = {x.note_id for x in sl}
        if (
            len(sl) == 1
            and not _has_active_lock(t, cur_ids)
            and abs(sl[0].nx) <= 0.22
            and not _is_color_locked(sl[0])
            and not sl[0].is_multifinger
        ):
            if i == 0:
                entry_ok = True
            else:
                prev_sl = slices[i - 1]
                prev_end = max(x.end_timing for x in prev_sl)
                dt_in = t - prev_end
                entry_ok = (dt_in >= 200) or (
                    len(prev_sl) >= 2
                    and (dt_in >= 165 or abs(prev_sl[0].nx + prev_sl[-1].nx) <= 0.30)
                )

            if entry_ok:
                j = i
                while j + 1 < n_sl:
                    nsl = slices[j + 1]
                    nt = nsl[0].timing
                    ncur = {x.note_id for x in nsl}
                    if (
                        len(nsl) == 1
                        and not _has_active_lock(nt, ncur)
                        and abs(nsl[0].nx) <= 0.22
                        and not _is_color_locked(nsl[0])
                        and not nsl[0].is_multifinger
                    ):
                        j += 1
                    else:
                        break
                run_notes = [slices[k][0] for k in range(i, j + 1)]
                run_ids = [x.note_id for x in run_notes]
                if not all(rid in rb_ids for rid in run_ids):
                    w0 = run_notes[0].timing - 900
                    w1 = run_notes[-1].end_timing + 900
                    sub_playables = [o for o in data.playables if o.end_timing >= w0 and o.timing <= w1]
                    sub_ids = {o.obj_id for o in sub_playables}
                    sub_chains = {
                        o.chain_id: data.chains[o.chain_id]
                        for o in sub_playables
                        if o.chain_id and o.chain_id in data.chains
                    }
                    sub_mines = [m for m in data.mines if m.end_timing >= w0 and m.timing <= w1]
                    sub_slices = build_time_slices(sub_playables, list(sub_chains.values()))
                    sub_data = ChartPlayableData(
                        playables=sub_playables,
                        chains=sub_chains,
                        mines=sub_mines,
                        excluded_noinput_count=0,
                        slices=sub_slices,
                        isolated_2hit_ground_second=data.isolated_2hit_ground_second & sub_ids,
                        stationary_trill_map={
                            k: v for k, v in data.stationary_trill_map.items() if k in sub_ids
                        },
                        trace_hand_hints={
                            k: v for k, v in data.trace_hand_hints.items() if k in sub_ids
                        },
                    )
                    base_sub = solve_handing(
                        chart,
                        mode=SolverMode.CHARTER,
                        device=device,
                        top_k=1,
                        beam_width=16,
                        data=sub_data,
                        _annotate_ambiguous=False,
                    )
                    if base_sub:
                        bp = base_sub[0]
                        flip_map: dict[str, FingerId] = {}
                        for rid in run_ids:
                            bna = bp.assignments.get(rid)
                            if bna is not None and bna.finger in (FingerId.L1, FingerId.R1):
                                flip_map[rid] = FingerId.R1 if bna.finger == FingerId.L1 else FingerId.L1
                        if len(flip_map) == len(run_ids):
                            flip_sub = solve_handing(
                                chart,
                                mode=SolverMode.CHARTER,
                                device=device,
                                top_k=1,
                                beam_width=16,
                                data=sub_data,
                                forced_assignments=flip_map,
                                _annotate_ambiguous=False,
                            )
                            if flip_sub and abs(flip_sub[0].total_cost - bp.total_cost) <= 1.5 + 0.35 * len(run_ids):
                                rb_ids.update(run_ids)
                i = j + 1
                continue
        i += 1

    if rb_ids:
        for path in results:
            for na in path.ordered_assignments:
                if na.note_id in rb_ids:
                    na.is_ambiguous = True


def solve_handing(
    chart: AffChart,
    *,
    mode: SolverMode = SolverMode.CHARTER,
    device: DeviceProfile = DeviceProfile.TABLET_INDEX,
    top_k: int = 3,
    beam_width: int = 24,
    data: ChartPlayableData | None = None,
    forced_assignments: dict[str, FingerId] | None = None,
    _annotate_ambiguous: bool = True,
) -> list[SolvedPath]:
    """Run Beam Search handing solver on chart and return up to top_k distinct SolvedPaths."""
    if data is None:
        data = extract_playable_data(chart)
    if not data.slices:
        return [SolvedPath(mode=mode, rank=1, total_cost=0.0, ergonomic_cost=0.0)]

    weights = get_solver_weights(mode, device)
    beam: list[_BeamState] = [_make_initial_state()]
    forced = forced_assignments or {}
    prev_slice_t = data.slices[0].timing - 120
    max_per_key = 2 if top_k > 1 else 1
    allow_tactical_mf = mode == SolverMode.PLAYER and device == DeviceProfile.TABLET_INDEX and not forced
    has_mines = bool(data.mines)

    for sl in data.slices:
        t = sl.timing
        next_states: list[_BeamState] = []

        if not sl.new_items:
            # Checkpoint slice
            for state in beam:
                busy_count = sum(
                    1
                    for slot in state.fingers.values()
                    if slot.holding_id is not None and slot.holding_end > t + 3
                )
                next_states.append(
                    _score_and_advance(
                        state,
                        sl,
                        (),
                        _EMPTY_FROZENSET,
                        data,
                        chart,
                        weights,
                        mode,
                        used_multifinger=False,
                        concurrent_count=busy_count,
                        prev_slice_t=prev_slice_t,
                    )
                )
        else:
            new_items = sl.new_items
            n_new = len(new_items)
            has_tap_onset_item: bool | None = None
            for state in beam:
                if n_new == 1 and not forced and len(state.fingers) == 2:
                    s_l1 = state.fingers[_L1]
                    s_r1 = state.fingers[_R1]
                    if s_l1.holding_id is None and s_r1.holding_id is None:
                        item0 = new_items[0]
                        if not has_mines:
                            next_states.append(_score_single_free_note(state, t, item0, _L1, data, weights, mode))
                            next_states.append(_score_single_free_note(state, t, item0, _R1, data, weights, mode))
                        else:
                            next_states.append(
                                _score_and_advance(
                                    state,
                                    sl,
                                    ((item0, _L1),),
                                    _EMPTY_FROZENSET,
                                    data,
                                    chart,
                                    weights,
                                    mode,
                                    used_multifinger=False,
                                    concurrent_count=1,
                                    prev_slice_t=prev_slice_t,
                                )
                            )
                            next_states.append(
                                _score_and_advance(
                                    state,
                                    sl,
                                    ((item0, _R1),),
                                    _EMPTY_FROZENSET,
                                    data,
                                    chart,
                                    weights,
                                    mode,
                                    used_multifinger=False,
                                    concurrent_count=1,
                                    prev_slice_t=prev_slice_t,
                                )
                            )
                        if (
                            allow_tactical_mf
                            and item0.kind != "arc_chain"
                            and (t - state.last_onset_time) < 130
                        ):
                            for aux_f in AUX_FINGERS_2:
                                if (aux_f == FingerId.L2 and item0.nx <= 0.35) or (
                                    aux_f == FingerId.R2 and item0.nx >= -0.35
                                ):
                                    next_states.append(
                                        _score_and_advance(
                                            state,
                                            sl,
                                            ((item0, aux_f),),
                                            _EMPTY_FROZENSET,
                                            data,
                                            chart,
                                            weights,
                                            mode,
                                            used_multifinger=True,
                                            concurrent_count=3,
                                            prev_slice_t=prev_slice_t,
                                        )
                                    )
                        continue
                if has_tap_onset_item is None:
                    has_tap_onset_item = any(o.kind != "arc_chain" for o in new_items)
                busy_fingers: set[FingerId] = set()
                tail_locked_fingers: set[FingerId] = set()
                early_releasable: list[FingerId] = []
                for fid, slot in state.fingers.items():
                    if slot.holding_id is not None:
                        if slot.holding_end > t + 3:
                            busy_fingers.add(fid)
                            if mode == SolverMode.PLAYER and (slot.holding_end - slot.holding_start >= 130):
                                rem = slot.holding_end - t
                                if slot.holding_kind == "hold" and rem <= 85:
                                    early_releasable.append(fid)
                                elif slot.holding_kind == "arc_chain" and rem <= 55:
                                    ch = data.chains.get(slot.holding_id)
                                    has_tail_slam = ch is not None and any(
                                        seg.end_timing == seg.timing and seg.timing >= t
                                        for seg in ch.segments
                                    )
                                    if not has_tail_slam:
                                        early_releasable.append(fid)
                        elif slot.holding_end >= t - 3 and has_tap_onset_item:
                            # Official tail-overlap rule: blocks tap/hold/arctap while allowing tapless arc_chain continuation
                            tail_locked_fingers.add(fid)
                            if mode == SolverMode.PLAYER:
                                early_releasable.append(fid)

                all_busy = busy_fingers | tail_locked_fingers if tail_locked_fingers else busy_fingers
                release_options: list[frozenset[FingerId]] = [_EMPTY_FROZENSET]
                if early_releasable:
                    for ef in early_releasable:
                        release_options.append(frozenset((ef,)))
                    if len(early_releasable) > 1 and n_new > 1:
                        release_options.append(frozenset(early_releasable))

                for rel_set in release_options:
                    eff_busy = all_busy - rel_set if rel_set else all_busy
                    eff_strict_busy = busy_fingers - rel_set if rel_set else busy_fingers
                    free_primary = [f for f in PRIMARY_FINGERS if f not in eff_busy]
                    concurrent = len(eff_busy) + n_new

                    if n_new <= len(free_primary):
                        # Fast path: single-note 2-finger case without forced overrides
                        if n_new == 1 and not forced:
                            item0 = new_items[0]
                            for fid in free_primary:
                                next_states.append(
                                    _score_and_advance(
                                        state,
                                        sl,
                                        ((item0, fid),),
                                        rel_set,
                                        data,
                                        chart,
                                        weights,
                                        mode,
                                        used_multifinger=False,
                                        concurrent_count=concurrent,
                                        prev_slice_t=prev_slice_t,
                                    )
                                )
                            if len(eff_strict_busy) == 1 and len(free_primary) == 1 and not rel_set:
                                busy_prim = next(iter(eff_strict_busy))
                                free_prim = free_primary[0]
                                if busy_prim in (_L1, _R1):
                                    bslot = state.fingers[busy_prim]
                                    fslot = state.fingers[free_prim]
                                    if (
                                        bslot.holding_kind == "hold"
                                        and bslot.ny < 0.15
                                        and (t - bslot.holding_start) >= 220
                                        and (bslot.holding_end - t) >= 250
                                        and (t - fslot.last_time) >= 200
                                        and item0.is_long
                                        and (item0.end_timing - item0.timing) >= 300
                                        and (
                                            (busy_prim == _R1 and item0.nx > bslot.nx + 0.25)
                                            or (busy_prim == _L1 and item0.nx < bslot.nx - 0.25)
                                        )
                                    ):
                                        next_states.append(
                                            _score_and_advance(
                                                state,
                                                sl,
                                                ((item0, busy_prim),),
                                                rel_set,
                                                data,
                                                chart,
                                                weights,
                                                mode,
                                                used_multifinger=False,
                                                concurrent_count=concurrent,
                                                prev_slice_t=prev_slice_t,
                                                thumb_takeovers=((busy_prim, free_prim),),
                                            )
                                        )
                            if (
                                allow_tactical_mf
                                and not rel_set
                                and item0.kind != "arc_chain"
                                and ((len(eff_busy) >= 1 and (t - state.last_onset_time) < 135) or ((t - state.last_onset_time) < 130))
                            ):
                                for aux_f in AUX_FINGERS_2:
                                    if aux_f not in eff_busy and (
                                        (aux_f == FingerId.L2 and item0.nx <= 0.35)
                                        or (aux_f == FingerId.R2 and item0.nx >= -0.35)
                                    ):
                                        next_states.append(
                                            _score_and_advance(
                                                state,
                                                sl,
                                                ((item0, aux_f),),
                                                rel_set,
                                                data,
                                                chart,
                                                weights,
                                                mode,
                                                used_multifinger=True,
                                                concurrent_count=max(3, concurrent),
                                                prev_slice_t=prev_slice_t,
                                            )
                                        )
                            continue
                        used_mf = False
                        candidate_finger_sets: list[tuple[FingerId, ...]] = [tuple(free_primary)]
                    elif tail_locked_fingers and any(o.kind == "arc_chain" for o in new_items):
                        free_for_arc = [f for f in PRIMARY_FINGERS if f not in eff_strict_busy]
                        if n_new <= len(free_for_arc):
                            used_mf = False
                            candidate_finger_sets = [tuple(free_for_arc)]
                        else:
                            used_mf = True
                            deficit = n_new - len(free_for_arc)
                            free_aux = [
                                f
                                for f in (AUX_FINGERS_2 if deficit <= 2 else AUX_FINGERS_ALL)
                                if f not in eff_strict_busy
                            ]
                            candidate_finger_sets = [
                                tuple(free_for_arc) + aux_sub
                                for aux_sub in itertools.combinations(free_aux, min(deficit, len(free_aux)))
                            ]
                    else:
                        used_mf = True
                        deficit = n_new - len(free_primary)
                        free_aux = [
                            f
                            for f in (AUX_FINGERS_2 if deficit <= 2 else AUX_FINGERS_ALL)
                            if f not in eff_busy
                        ]
                        if len(free_aux) < deficit:
                            free_aux = [f for f in AUX_FINGERS_ALL if f not in eff_busy]
                        candidate_finger_sets = [
                            tuple(free_primary) + aux_sub
                            for aux_sub in itertools.combinations(free_aux, min(deficit, len(free_aux)))
                        ]

                    seen_combos: set[tuple[FingerId, ...]] = set()
                    for fset in candidate_finger_sets:
                        if len(fset) < n_new:
                            extra_needed = n_new - len(fset)
                            fset = fset + (FingerId.L2, FingerId.R2)[:extra_needed]
                        for perm in itertools.permutations(fset, n_new):
                            if tail_locked_fingers:
                                blocked = False
                                for obj, fid in zip(new_items, perm):
                                    if fid in tail_locked_fingers and fid not in rel_set and obj.kind != "arc_chain":
                                        blocked = True
                                        break
                                if blocked:
                                    continue
                            if forced:
                                ok = True
                                for obj, fid in zip(new_items, perm):
                                    req = forced.get(obj.obj_id)
                                    if req is not None and fid != req:
                                        ok = False
                                        break
                                if not ok:
                                    continue
                            if perm in seen_combos:
                                continue
                            seen_combos.add(perm)
                            combo = tuple(zip(new_items, perm))
                            next_states.append(
                                _score_and_advance(
                                    state,
                                    sl,
                                    combo,
                                    rel_set,
                                    data,
                                    chart,
                                    weights,
                                    mode,
                                    used_multifinger=used_mf,
                                    concurrent_count=concurrent,
                                    prev_slice_t=prev_slice_t,
                                )
                            )

                    if used_mf and n_new > len(free_primary) and any(o.ny >= 0.60 for o in new_items):
                        deficit_tk = n_new - len(free_primary)
                        eligible_takeovers: list[tuple[FingerId, FingerId]] = []
                        for prim_f, aux_f in ((_L1, FingerId.L2), (_R1, FingerId.R2)):
                            if prim_f in eff_strict_busy and aux_f not in eff_busy:
                                pslot = state.fingers.get(prim_f)
                                if (
                                    pslot is not None
                                    and pslot.holding_kind == "hold"
                                    and pslot.ny < 0.15
                                    and (t - pslot.holding_start) >= 120
                                ):
                                    eligible_takeovers.append((prim_f, aux_f))
                        if eligible_takeovers:
                            for tk_sub in itertools.combinations(
                                eligible_takeovers, min(deficit_tk, len(eligible_takeovers))
                            ):
                                freed_prims = tuple(p for p, _ in tk_sub)
                                used_aux = {a for _, a in tk_sub}
                                rem_deficit = n_new - (len(free_primary) + len(freed_prims))
                                if rem_deficit <= 0:
                                    tk_fsets: list[tuple[FingerId, ...]] = [tuple(free_primary) + freed_prims]
                                else:
                                    rem_aux = [
                                        f
                                        for f in (AUX_FINGERS_2 if rem_deficit <= 2 else AUX_FINGERS_ALL)
                                        if f not in eff_busy and f not in used_aux
                                    ]
                                    if len(rem_aux) < rem_deficit:
                                        rem_aux = [f for f in AUX_FINGERS_ALL if f not in eff_busy and f not in used_aux]
                                    tk_fsets = [
                                        tuple(free_primary) + freed_prims + aux_sub
                                        for aux_sub in itertools.combinations(rem_aux, min(rem_deficit, len(rem_aux)))
                                    ]
                                tk_seen: set[tuple[FingerId, ...]] = set()
                                for tfset in tk_fsets:
                                    if len(tfset) < n_new:
                                        continue
                                    for perm in itertools.permutations(tfset, n_new):
                                        if tail_locked_fingers:
                                            blocked = False
                                            for obj, fid in zip(new_items, perm):
                                                if (
                                                    fid in tail_locked_fingers
                                                    and fid not in rel_set
                                                    and fid not in freed_prims
                                                    and obj.kind != "arc_chain"
                                                ):
                                                    blocked = True
                                                    break
                                            if blocked:
                                                continue
                                        if forced:
                                            ok = True
                                            for obj, fid in zip(new_items, perm):
                                                req = forced.get(obj.obj_id)
                                                if req is not None and fid != req:
                                                    ok = False
                                                    break
                                            if not ok:
                                                continue
                                        if perm in tk_seen:
                                            continue
                                        tk_seen.add(perm)
                                        combo = tuple(zip(new_items, perm))
                                        next_states.append(
                                            _score_and_advance(
                                                state,
                                                sl,
                                                combo,
                                                rel_set,
                                                data,
                                                chart,
                                                weights,
                                                mode,
                                                used_multifinger=True,
                                                concurrent_count=concurrent,
                                                prev_slice_t=prev_slice_t,
                                                thumb_takeovers=tk_sub,
                                            )
                                        )

        if not next_states:
            for state in beam:
                busy_fingers = {
                    fid
                    for fid, slot in state.fingers.items()
                    if slot.holding_id is not None and slot.holding_end > t + 3
                }
                free_primary = [f for f in PRIMARY_FINGERS if f not in busy_fingers]
                pool = free_primary if len(sl.new_items) <= len(free_primary) else list(PRIMARY_FINGERS + AUX_FINGERS_ALL)
                pool = [f for f in pool if f not in busy_fingers][: len(sl.new_items)]
                combo = tuple(zip(sl.new_items, pool))
                next_states.append(
                    _score_and_advance(
                        state,
                        sl,
                        combo,
                        frozenset(),
                        data,
                        chart,
                        weights,
                        mode,
                        used_multifinger=any(not _FINGER_IS_PRIMARY[f] for f in pool),
                        concurrent_count=len(busy_fingers) + len(sl.new_items),
                        prev_slice_t=prev_slice_t,
                    )
                )

        # Beam pruning with signature dedup
        next_states.sort(key=lambda s: s.total_cost)
        pruned: list[_BeamState] = []
        key_counts: dict[tuple, int] = {}
        key_sigs: dict[tuple, set[int]] = {}

        for st in next_states:
            dk = _dedup_key(st, t)
            cnt = key_counts.get(dk, 0)
            if cnt >= max_per_key:
                continue
            sigs = key_sigs.setdefault(dk, set())
            if st.hand_history_sig in sigs:
                continue
            sigs.add(st.hand_history_sig)
            key_counts[dk] = cnt + 1
            pruned.append(st)
            if len(pruned) >= beam_width:
                break
        beam = pruned
        prev_slice_t = t

    # Extract up to top_k paths with distinct hand assignment sequences
    beam.sort(key=lambda s: s.total_cost)
    results: list[SolvedPath] = []
    seen_hand_tuples: set[tuple[tuple[str, HandSide], ...]] = set()
    for st in beam:
        path = _reconstruct_path(st, mode, len(results) + 1, data)
        hand_sig = tuple((na.note_id, na.hand) for na in path.ordered_assignments)
        if hand_sig in seen_hand_tuples:
            continue
        seen_hand_tuples.add(hand_sig)
        results.append(path)
        if len(results) >= top_k:
            break

    if mode == SolverMode.CHARTER and not forced and _annotate_ambiguous and results:
        _annotate_charter_ambiguous_notes(results, data, chart, device)

    return results
