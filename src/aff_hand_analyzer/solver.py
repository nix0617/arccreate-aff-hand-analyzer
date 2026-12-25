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
            sky_ground_y_scale=1.0 if device == DeviceProfile.TABLET_INDEX else 1.25,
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
        )
    return SolverWeights(
        arc_color_penalty=6.0,
        same_hand_stream_penalty=2.5,
        crosshand_weight=2.4,
        movement_weight=1.0,
        jack_weight=5.5,
        displacement_jack_extra=7.0,
        multifinger_base=18.0,
        hand_span_weight=3.5,
        arc_lock_weight=9.0,
        mine_penalty=25.0,
        home_bias_weight=0.35,
        sky_ground_y_scale=1.0,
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
    return ChartPlayableData(
        playables=playables,
        chains=chains_map,
        mines=mines,
        excluded_noinput_count=excluded_noinput,
        slices=slices,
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
        return CostBreakdown(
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
    checkpoint_carries: tuple[tuple[str, float, float, float, float, float, bool], ...] = ()


@dataclass(slots=True)
class _BeamState:
    fingers: dict[FingerId, _FingerSlot]
    total_cost: float
    ergonomic_cost: float
    last_onset_time: int
    last_onset_hand: HandSide | None
    last_hands_window: tuple[HandSide, ...]
    recent_arc_color_hand: tuple[tuple[int, HandSide, int], ...]  # (color, hand, end_time)
    node: _HistoryNode | None
    hand_history_sig: int  # lightweight rolling hash of hand assignments for diversity


def _make_initial_state() -> _BeamState:
    fingers: dict[FingerId, _FingerSlot] = {
        FingerId.L1: _FingerSlot(-0.8, 0.2, -10000, None, -10000, -10000, None, None),
        FingerId.R1: _FingerSlot(0.8, 0.2, -10000, None, -10000, -10000, None, None),
    }
    return _BeamState(
        fingers=fingers,
        total_cost=0.0,
        ergonomic_cost=0.0,
        last_onset_time=-10000,
        last_onset_hand=None,
        last_hands_window=(),
        recent_arc_color_hand=(),
        node=None,
        hand_history_sig=0,
    )


def _dist_scaled(x1: float, y1: float, x2: float, y2: float, y_scale: float) -> float:
    return math.hypot(x2 - x1, (y2 - y1) * y_scale)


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
) -> _BeamState:
    t = sl.timing
    tgs = chart.timing_groups
    new_fingers = state.fingers.copy()
    for fid, slot in state.fingers.items():
        if slot.holding_id is not None:
            if slot.holding_end <= t + 5 or (released_early and fid in released_early):
                new_fingers[fid] = _FingerSlot(
                    slot.nx, slot.ny, slot.last_time, None, -10000, -10000, None, None
                )
            else:
                new_fingers[fid] = _FingerSlot(
                    slot.nx,
                    slot.ny,
                    slot.last_time,
                    slot.holding_id,
                    slot.holding_start,
                    slot.holding_end,
                    slot.holding_kind,
                    slot.holding_color,
                )

    # Accumulate ongoing arc tracking movement & slam costs
    slice_move_carry = 0.0
    for slot in new_fingers.values():
        if slot.holding_id is not None:
            if slot.holding_kind == "arc_chain":
                chain = data.chains.get(slot.holding_id)
                if chain is not None:
                    prev_t = slot.last_time if slot.last_time > chain.start_timing else chain.start_timing
                    cur_nx, cur_ny = chain_position_at(chain, t, tgs)
                    travel_dist, peak_vel = chain_segment_travel(chain, prev_t, t, tgs)
                    if peak_vel > 12.0:
                        excess = peak_vel - 12.0
                        slice_move_carry += weights.movement_weight * (0.20 * excess + 0.015 * excess * excess)
                    elif travel_dist > 0.25 and t > prev_t:
                        eff_dt = t - prev_t
                        if eff_dt < 25:
                            eff_dt = 25
                        eff_vel = travel_dist / (eff_dt * 0.001)
                        if eff_vel > 8.0:
                            excess = eff_vel - 8.0
                            slice_move_carry += weights.movement_weight * (0.15 * excess + 0.02 * excess * excess)
                    slot.nx = cur_nx
                    slot.ny = cur_ny
                    slot.last_time = t
            elif slot.holding_kind == "hold":
                slot.last_time = t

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
    new_hands_this_slice: list[HandSide] = []
    slice_has_early_release = bool(released_early)
    n_combo = len(combo)
    raw_items: list[tuple[PlayableObject, FingerId, _RawCost, float, bool]] = []

    for obj, fid in combo:
        slot = new_fingers.get(fid)
        hand = _FINGER_HAND[fid]
        new_hands_this_slice.append(hand)
        cb = _RawCost()
        if slice_has_early_release:
            cb.movement += weights.early_release_penalty
            slice_has_early_release = False

        if slot is None:
            # First time activating this auxiliary finger: initialize near sibling primary finger
            sibling = FingerId.L1 if hand == HandSide.L else FingerId.R1
            sib_slot = new_fingers.get(sibling)
            if sib_slot is not None:
                prev_nx, prev_ny, prev_t = sib_slot.nx, sib_slot.ny, t - 250
            else:
                prev_nx, prev_ny = HOME_POS[hand]
                prev_t = -10000
        else:
            prev_nx, prev_ny, prev_t = slot.nx, slot.ny, slot.last_time

        dt_ms = t - prev_t
        if prev_t <= -5000:
            vel = 0.0
        else:
            # Idle decay toward hand's neutral home position
            if dt_ms > 450:
                blend = (dt_ms - 450) / 800.0
                if blend > 1.0:
                    blend = 1.0
                hx, hy = HOME_POS[hand]
                eff_px = prev_nx + (hx - prev_nx) * blend
                eff_py = prev_ny + (hy - prev_ny) * blend
            else:
                eff_px, eff_py = prev_nx, prev_ny
            dist = _dist_scaled(eff_px, eff_py, obj.nx, obj.ny, weights.sky_ground_y_scale)
            move_cost, vel = _movement_penalty(dist, dt_ms, weights.movement_weight)
            cb.movement += move_cost

        # Jack / same-hand stream alternation scoring
        is_alt = False
        if n_combo == 1 and prev_onset_hand is not None and prev_onset_time > -5000:
            onset_dt = t - prev_onset_time
            if prev_onset_hand != hand:
                is_alt = True
            elif onset_dt < 190:
                if slot is not None and slot.last_time == prev_onset_time:
                    raw_dist = _dist_scaled(prev_nx, prev_ny, obj.nx, obj.ny, weights.sky_ground_y_scale)
                    eff_odt = onset_dt if onset_dt > 30 else 30
                    ratio = 190.0 / eff_odt
                    base_jack = weights.jack_weight * ratio * ratio
                    if raw_dist > 0.25:
                        cb.jack += base_jack * (1.0 + 1.8 * raw_dist) + weights.displacement_jack_extra * raw_dist
                    else:
                        cb.jack += base_jack * 0.55
                else:
                    cb.jack += weights.same_hand_stream_penalty
            elif onset_dt < 220:
                cb.jack += weights.same_hand_stream_penalty

        # Mild home bias (keeps L on left, R on right when everything else ties)
        if (hand == HandSide.L and obj.nx > 0.15) or (hand == HandSide.R and obj.nx < -0.15):
            cb.home_bias += weights.home_bias_weight * abs(obj.nx)
        else:
            hx = -0.8 if hand == HandSide.L else 0.8
            cb.home_bias += 0.05 * abs(obj.nx - hx)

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

    # Compute slice-level global costs: crosshand, hand span, multifinger, arc collision, mine proximity
    l1 = new_fingers[FingerId.L1]
    r1 = new_fingers[FingerId.R1]
    global_cross = 0.0
    cross_depth = 0.0
    is_cross = False

    l_active = l1.holding_id is not None or (t - l1.last_time <= 200 and l1.last_time > -5000)
    r_active = r1.holding_id is not None or (t - r1.last_time <= 200 and r1.last_time > -5000)
    if l_active and r_active and l1.nx > r1.nx + 0.05:
        is_cross = True
        cross_depth = l1.nx - r1.nx
        dy = abs(l1.ny - r1.ny)
        collision_mult = 1.0 + 1.8 * (1.0 - dy / 0.55 if dy < 0.55 else 0.0)
        global_cross = weights.crosshand_weight * (cross_depth ** 1.35) * collision_mult

    # Active arc-arc collision proximity
    global_arc_lock = 0.0
    if len(new_fingers) >= 2:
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
        for prim, aux in ((FingerId.L1, FingerId.L2), (FingerId.R1, FingerId.R2)):
            aslot = new_fingers.get(aux)
            if aslot is not None and (aslot.holding_id is not None or aslot.last_time == t):
                ps = new_fingers[prim]
                sdist = math.hypot(ps.nx - aslot.nx, ps.ny - aslot.ny)
                if sdist > 1.75:
                    global_span += weights.hand_span_weight * ((sdist - 1.75) ** 2 + 0.5)
                elif sdist < 0.22:
                    global_span += weights.hand_span_weight * ((0.22 - sdist) * 8.0 + 0.4)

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
    checkpoint_carries: tuple[tuple[str, float, float, float, float, float, bool], ...] = ()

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
            node_entries.append(
                (obj, fid, cb, vel, is_alt, cross_depth, is_cross, concurrent_count)
            )
        new_last_onset_time = t
        new_last_onset_hand = new_hands_this_slice[-1]
        merged_window = (state.last_hands_window + tuple(new_hands_this_slice))[-2:]
    else:
        if slice_move_carry + global_cross + global_arc_lock + global_mine > 0.0 or is_cross:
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
                    (hid, sm, sc, slk, smn, cross_depth, is_cross)
                    for hid in held_ids
                )
        new_last_onset_time = state.last_onset_time
        new_last_onset_hand = state.last_onset_hand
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
    )

    return _BeamState(
        fingers=new_fingers,
        total_cost=state.total_cost + slice_cost_total,
        ergonomic_cost=state.ergonomic_cost + slice_ergo_total,
        last_onset_time=new_last_onset_time,
        last_onset_hand=new_last_onset_hand,
        last_hands_window=merged_window,
        recent_arc_color_hand=tuple(recent_colors),
        node=new_node,
        hand_history_sig=h_sig,
    )


def _dedup_key(state: _BeamState, t: int) -> tuple:
    fingers = state.fingers
    l1 = fingers[FingerId.L1]
    r1 = fingers[FingerId.R1]
    if len(fingers) == 2 and l1.holding_id is None and r1.holding_id is None:
        return (state.last_hands_window, (), int(l1.nx * 2.0), int(r1.nx * 2.0))
    active_holds = tuple(
        sorted(
            (fid.value, slot.holding_id)
            for fid, slot in fingers.items()
            if slot.holding_id is not None and slot.holding_end > t + 5
        )
    )
    return (state.last_hands_window, active_holds, int(l1.nx * 2.0), int(r1.nx * 2.0))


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
            for hid, sm, sc, slk, smn, c_depth, c_flag in node.checkpoint_carries:
                target_na = assignments.get(hid)
                if target_na is not None:
                    target_na.cost.movement += sm
                    target_na.cost.crosshand += sc
                    target_na.cost.arc_lock += slk
                    target_na.cost.mine_proximity += smn
                    if c_flag:
                        target_na.is_crosshand = True
                        if c_depth > target_na.crosshand_depth:
                            target_na.crosshand_depth = round(c_depth, 4)
        for obj, fid, raw_cb, vel, is_alt, cross_depth, is_cross, concurrent in node.assignments:
            used_mf = not _FINGER_IS_PRIMARY[fid]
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


def solve_handing(
    chart: AffChart,
    *,
    mode: SolverMode = SolverMode.CHARTER,
    device: DeviceProfile = DeviceProfile.TABLET_INDEX,
    top_k: int = 3,
    beam_width: int = 16,
    data: ChartPlayableData | None = None,
    forced_assignments: dict[str, FingerId] | None = None,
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

    for sl in data.slices:
        t = sl.timing
        next_states: list[_BeamState] = []

        if not sl.new_items:
            # Checkpoint slice
            for state in beam:
                busy_count = sum(
                    1
                    for slot in state.fingers.values()
                    if slot.holding_id is not None and slot.holding_end > t + 5
                )
                next_states.append(
                    _score_and_advance(
                        state,
                        sl,
                        (),
                        frozenset(),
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
            for state in beam:
                busy_fingers: set[FingerId] = set()
                early_releasable: list[FingerId] = []
                for fid, slot in state.fingers.items():
                    if slot.holding_id is not None and slot.holding_end > t + 5:
                        busy_fingers.add(fid)
                        if (
                            mode == SolverMode.PLAYER
                            and slot.holding_kind == "hold"
                            and slot.holding_end - t <= 35
                            and slot.holding_end - slot.holding_start > 120
                        ):
                            early_releasable.append(fid)

                release_options: list[frozenset[FingerId]] = [frozenset()]
                if early_releasable:
                    free_p_count = sum(1 for f in PRIMARY_FINGERS if f not in busy_fingers)
                    if n_new > free_p_count:
                        release_options.append(frozenset(early_releasable))

                for rel_set in release_options:
                    eff_busy = busy_fingers - rel_set if rel_set else busy_fingers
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
                            continue
                        used_mf = False
                        candidate_finger_sets: list[tuple[FingerId, ...]] = [tuple(free_primary)]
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

        if not next_states:
            for state in beam:
                busy_fingers = {
                    fid
                    for fid, slot in state.fingers.items()
                    if slot.holding_id is not None and slot.holding_end > t + 5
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
    return results
