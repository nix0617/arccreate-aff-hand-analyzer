"""Dual-mode Beam Search handing solver (2-finger default + dynamic multi-finger fallback)."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

from aff_hand_analyzer.biomechanics import (
    AUX_FINGERS_ALL,
    AUX_FINGERS_PRIMARY,
    PRIMARY_FINGERS,
    evaluate_same_hand_pair,
    is_valid_same_hand_pinch,
)
from aff_hand_analyzer.geometry import (
    arc_xy_to_nxy,
    build_arc_chains,
    chain_position_at,
    chain_segment_travel,
    is_oscillating_arc_chain,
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
    PlayerStrategy,
    SolvedPath,
    SolverMode,
    TimingGroupProperties,
)

HOME_POS: dict[HandSide, tuple[float, float]] = {
    HandSide.L: (-0.8, 0.2),
    HandSide.R: (0.8, 0.2),
}

_FINGER_HAND: dict[FingerId, HandSide] = {f: f.hand for f in FingerId}
_FINGER_IS_PRIMARY: dict[FingerId, bool] = {f: f.is_primary for f in FingerId}
_EMPTY_FROZENSET: frozenset[FingerId] = frozenset()
_L0 = FingerId.L0
_R0 = FingerId.R0
_L2 = FingerId.L2
_R2 = FingerId.R2
_L3 = FingerId.L3
_R3 = FingerId.R3
_RING_FINGERS = (_L3, _R3)
_THUMB_FINGERS = (_L0, _R0)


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
    chord_pinch_base: float = 18.0
    seq_thumb_index_penalty: float = 24.0
    thumb_idle_active_base: float = 18.0
    ring_extra_penalty: float = 5.0
    strict_crosshand: bool = False


def get_solver_weights(
    mode: SolverMode,
    device: DeviceProfile,
    player_strategy: PlayerStrategy = PlayerStrategy.BALANCED,
) -> SolverWeights:
    if mode == SolverMode.CHARTER:
        return SolverWeights(
            arc_color_penalty=220.0,
            same_hand_stream_penalty=4.5,
            crosshand_weight=3.2 if device == DeviceProfile.TABLET_INDEX else 4.8,
            movement_weight=1.0,
            jack_weight=9.2,
            displacement_jack_extra=7.0,
            multifinger_base=18.0,
            hand_span_weight=3.5,
            arc_lock_weight=10.0,
            mine_penalty=25.0,
            home_bias_weight=0.35,
            sky_ground_y_scale=0.80 if device == DeviceProfile.TABLET_INDEX else 1.25,
            chord_pinch_base=42.0,
            seq_thumb_index_penalty=24.0,
            thumb_idle_active_base=18.0,
            ring_extra_penalty=5.5,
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
            chord_pinch_base=22.0,
            seq_thumb_index_penalty=28.0,
            thumb_idle_active_base=22.0,
            ring_extra_penalty=8.0,
        )
    if player_strategy == PlayerStrategy.MIN_MOVEMENT:
        return SolverWeights(
            arc_color_penalty=4.5,
            same_hand_stream_penalty=2.2,
            crosshand_weight=2.8,
            movement_weight=3.8,
            jack_weight=6.0,
            displacement_jack_extra=12.0,
            multifinger_base=2.8,
            hand_span_weight=3.2,
            arc_lock_weight=9.0,
            mine_penalty=25.0,
            home_bias_weight=0.25,
            sky_ground_y_scale=0.85,
            early_release_penalty=7.5,
            chord_pinch_base=1.5,
            seq_thumb_index_penalty=7.5,
            thumb_idle_active_base=9.5,
            ring_extra_penalty=2.5,
        )
    if player_strategy == PlayerStrategy.MIN_JACK:
        return SolverWeights(
            arc_color_penalty=5.0,
            same_hand_stream_penalty=6.5,
            crosshand_weight=2.0,
            movement_weight=0.9,
            jack_weight=18.0,
            displacement_jack_extra=18.0,
            multifinger_base=3.8,
            hand_span_weight=3.2,
            arc_lock_weight=9.0,
            mine_penalty=25.0,
            home_bias_weight=0.32,
            sky_ground_y_scale=0.80,
            early_release_penalty=5.5,
            chord_pinch_base=1.5,
            seq_thumb_index_penalty=7.5,
            thumb_idle_active_base=10.0,
            ring_extra_penalty=2.5,
        )
    if player_strategy == PlayerStrategy.MIN_CROSSHAND:
        return SolverWeights(
            arc_color_penalty=4.5,
            same_hand_stream_penalty=2.5,
            crosshand_weight=18.0,
            movement_weight=1.0,
            jack_weight=6.5,
            displacement_jack_extra=8.0,
            multifinger_base=2.8,
            hand_span_weight=3.2,
            arc_lock_weight=9.0,
            mine_penalty=25.0,
            home_bias_weight=2.2,
            sky_ground_y_scale=0.80,
            early_release_penalty=8.5,
            chord_pinch_base=2.0,
            seq_thumb_index_penalty=6.5,
            thumb_idle_active_base=7.5,
            ring_extra_penalty=3.5,
            strict_crosshand=True,
        )
    return SolverWeights(
        arc_color_penalty=6.0,
        same_hand_stream_penalty=2.5,
        crosshand_weight=2.4,
        movement_weight=1.0,
        jack_weight=5.5,
        displacement_jack_extra=7.0,
        multifinger_base=11.5,
        hand_span_weight=3.5,
        arc_lock_weight=9.0,
        mine_penalty=25.0,
        home_bias_weight=0.35,
        sky_ground_y_scale=0.80,
        early_release_penalty=9.0,
        chord_pinch_base=6.5,
        seq_thumb_index_penalty=9.5,
        thumb_idle_active_base=11.5,
        ring_extra_penalty=5.5,
    )


@dataclass
class TimeSlice:
    timing: int
    new_items: list[PlayableObject] = field(default_factory=list)
    is_checkpoint: bool = False
    effective_items: list[PlayableObject] = field(default_factory=list)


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
    attached_children: dict[str, list[PlayableObject]] = field(default_factory=dict)
    child_to_head: dict[str, str] = field(default_factory=dict)
    dual_arc_pinch_ids: set[str] = field(default_factory=set)
    same_side_stacked_arc_pairs: dict[str, tuple[str, HandSide]] = field(default_factory=dict)
    pre_4key_ground_hold_ids: set[str] = field(default_factory=set)
    oscillating_arc_ids: set[str] = field(default_factory=set)
    four_key_pinch_slice_timings: set[int] = field(default_factory=set)
    moderate_jack_column_ids: set[str] = field(default_factory=set)
    anchored_jack_column_hand: dict[str, HandSide] = field(default_factory=dict)


def _compute_pattern_and_trace_hints(
    chart: AffChart,
    playables: list[PlayableObject],
    slices: list[TimeSlice],
) -> tuple[set[str], dict[str, int], dict[str, HandSide]]:
    """Precompute stationary 2-hit ground motifs, >=3-hit/double-staircase trills, and dual-trace solid-arc bridges."""
    onset_slices = [sl for sl in slices if sl.effective_items]
    runs: list[tuple[int, int, list[PlayableObject]]] = []  # (start_sl_idx, end_sl_idx, objs)
    cur_run: list[PlayableObject] = []
    cur_start_idx = 0
    for sl_idx, sl in enumerate(onset_slices):
        items = sl.effective_items
        if len(items) == 1 and items[0].kind != "arc_chain":
            o = items[0]
            if cur_run:
                prev_o = cur_run[-1]
                if (o.timing - prev_o.timing) <= 125 and abs(o.nx - prev_o.nx) <= 0.10 and abs(o.ny - prev_o.ny) <= 0.15:
                    cur_run.append(o)
                    continue
            if len(cur_run) >= 2:
                runs.append((cur_start_idx, sl_idx - 1, cur_run))
            cur_run = [o]
            cur_start_idx = sl_idx
        else:
            if len(cur_run) >= 2:
                runs.append((cur_start_idx, sl_idx - 1, cur_run))
            cur_run = []
    if len(cur_run) >= 2:
        runs.append((cur_start_idx, len(onset_slices) - 1, cur_run))

    isolated_2hit_ground_second: set[str] = set()
    stationary_trill_map: dict[str, int] = {}

    # Build maximal contiguous chains of len==2 runs with no intervening onset slice and gap <= 125ms
    run_chain_id: dict[int, int] = {}
    two_hit_chains: list[list[int]] = []
    for idx, (start_i, end_i, r) in enumerate(runs):
        if len(r) != 2:
            continue
        if (
            two_hit_chains
            and run_chain_id.get(idx - 1) == len(two_hit_chains) - 1
            and start_i == runs[idx - 1][1] + 1
            and (r[0].timing - runs[idx - 1][2][-1].timing) <= 125
        ):
            two_hit_chains[-1].append(idx)
            run_chain_id[idx] = len(two_hit_chains) - 1
        else:
            run_chain_id[idx] = len(two_hit_chains)
            two_hit_chains.append([idx])

    chain_is_monotonic_stair: list[bool] = []
    chain_has_opp_side_gnd: list[bool] = []
    for ch in two_hit_chains:
        is_mono = False
        if len(ch) >= 3:
            dxs = [runs[ch[k]][2][0].nx - runs[ch[k - 1]][2][0].nx for k in range(1, len(ch))]
            if all(0.20 <= abs(dx) <= 1.15 for dx in dxs) and (
                all(dx > 0 for dx in dxs) or all(dx < 0 for dx in dxs)
            ):
                is_mono = True
        chain_is_monotonic_stair.append(is_mono)
        opp_gnd = False
        gnd_xs = [
            runs[ri][2][0].nx
            for ri in ch
            if runs[ri][2][0].kind == "tap" and runs[ri][2][1].kind == "tap" and runs[ri][2][1].ny < 0.15
        ]
        if len(gnd_xs) >= 2:
            for k in range(1, len(gnd_xs)):
                if (gnd_xs[k - 1] < 0) != (gnd_xs[k] < 0) or abs(gnd_xs[k] - gnd_xs[k - 1]) >= 1.5:
                    opp_gnd = True
                    break
        chain_has_opp_side_gnd.append(opp_gnd)

    for idx, (start_i, end_i, r) in enumerate(runs):
        followed_by_chord_same_tap = False
        if len(r) == 2 and end_i + 1 < len(onset_slices):
            nsl = onset_slices[end_i + 1]
            nitems = nsl.effective_items
            if (nsl.timing - r[-1].timing) <= 125 and len(nitems) >= 2:
                if any(
                    o.kind == "tap" and abs(o.nx - r[-1].nx) <= 0.10 and abs(o.ny - r[-1].ny) <= 0.15
                    for o in nitems
                ):
                    followed_by_chord_same_tap = True

        # Rule A: >=3-hit run or 2-hit into same-lane chord
        if len(r) >= 3 or followed_by_chord_same_tap:
            for k, o in enumerate(r):
                stationary_trill_map[o.obj_id] = 1 if k == 0 else 2
            continue

        is_ground_pair = r[0].kind == "tap" and r[1].kind == "tap" and r[1].ny < 0.15
        cid = run_chain_id[idx]
        ch = two_hit_chains[cid]

        # Rule B: Part of a consecutive 2-hit chain of >= 2 runs
        if len(ch) >= 2:
            if chain_is_monotonic_stair[cid]:
                for o in r:
                    stationary_trill_map[o.obj_id] = 3
            elif is_ground_pair:
                # Check if a 2-pair ground chain sits inside a fast monotonic or sky-flanked single-note stream
                mono_embedded = False
                if len(ch) == 2:
                    r_first_i, _, r_first = runs[ch[0]]
                    _, r_last_end_i, r_last = runs[ch[-1]]
                    if (
                        r_first[0].kind == "tap"
                        and r_first[1].ny < 0.15
                        and r_last[0].kind == "tap"
                        and r_last[1].ny < 0.15
                        and abs(r_first[0].nx - r_last[0].nx) >= 0.50
                    ):
                        x0, x1 = r_first[0].nx, r_last[0].nx
                        prev_single: PlayableObject | None = None
                        next_single: PlayableObject | None = None
                        if r_first_i > 0:
                            p_sl = onset_slices[r_first_i - 1]
                            if (
                                0 < r_first[0].timing - p_sl.timing <= 125
                                and len(p_sl.effective_items) == 1
                                and p_sl.effective_items[0].kind in ("tap", "arctap")
                            ):
                                prev_single = p_sl.effective_items[0]
                        if r_last_end_i + 1 < len(onset_slices):
                            n_sl = onset_slices[r_last_end_i + 1]
                            if (
                                0 < n_sl.timing - r_last[-1].timing <= 125
                                and len(n_sl.effective_items) == 1
                                and n_sl.effective_items[0].kind in ("tap", "arctap")
                            ):
                                next_single = n_sl.effective_items[0]
                        if prev_single is not None:
                            px = prev_single.nx
                            if ((px < 0) == (x0 < 0)) and ((px < x0 < x1) or (px > x0 > x1)):
                                mono_embedded = True
                        if not mono_embedded and next_single is not None:
                            nx_val = next_single.nx
                            if ((nx_val < 0) == (x1 < 0)) and ((x0 < x1 < nx_val) or (x0 > x1 > nx_val)):
                                mono_embedded = True
                        if (
                            not mono_embedded
                            and prev_single is not None
                            and next_single is not None
                            and abs(prev_single.nx - x0) >= 0.35
                            and abs(next_single.nx - x1) >= 0.35
                        ):
                            mono_embedded = True
                if mono_embedded:
                    for o in r:
                        stationary_trill_map[o.obj_id] = 3
                    continue
                # Check if adjacent ground 2-hit pair in chain is on opposite side (or chain alternates sides)
                pos_in_ch = ch.index(idx)
                adj_opp = False
                for nb in (pos_in_ch - 1, pos_in_ch + 1):
                    if 0 <= nb < len(ch):
                        nr = runs[ch[nb]][2]
                        if nr[0].kind == "tap" and nr[1].kind == "tap" and nr[1].ny < 0.15:
                            if (r[0].nx < 0) != (nr[0].nx < 0) or abs(r[0].nx - nr[0].nx) >= 1.5:
                                adj_opp = True
                                break
                if adj_opp or chain_has_opp_side_gnd[cid]:
                    isolated_2hit_ground_second.add(r[1].obj_id)
                else:
                    for o in r:
                        stationary_trill_map[o.obj_id] = 3
            # Non-ground 2-hit pairs in a non-monotonic chain stay unmarked
            continue

        # Rule C: Standalone 2-hit tap/arctap pair
        if r[0].kind in ("tap", "arctap") and r[1].kind in ("tap", "arctap"):
            dt_before = (r[0].timing - onset_slices[start_i - 1].timing) if start_i > 0 else None
            dt_after = (onset_slices[end_i + 1].timing - r[-1].timing) if end_i + 1 < len(onset_slices) else None
            stream_embedded = False
            if (
                dt_before is not None
                and dt_before <= 130
                and dt_after is not None
                and dt_after <= 130
                and start_i > 0
                and end_i + 1 < len(onset_slices)
            ):
                pitems = onset_slices[start_i - 1].effective_items
                nitems = onset_slices[end_i + 1].effective_items
                if len(pitems) == 1 and 1 <= len(nitems) <= 2:
                    po = pitems[0]
                    diff_prev = abs(po.nx - r[0].nx) > 0.10 or abs(po.ny - r[0].ny) > 0.15
                    diff_next = all(
                        abs(no.nx - r[1].nx) > 0.10 or abs(no.ny - r[1].ny) > 0.15
                        for no in nitems
                    )
                    if diff_prev and diff_next:
                        stream_embedded = True
            if stream_embedded:
                stationary_trill_map[r[0].obj_id] = 3
                stationary_trill_map[r[1].obj_id] = 3
            elif is_ground_pair:
                pair_dt = r[1].timing - r[0].timing
                thresh = max(130, int(1.45 * pair_dt))
                next_is_fast_tap = False
                if end_i + 1 < len(onset_slices) and dt_after is not None and dt_after <= 125:
                    nitems = onset_slices[end_i + 1].effective_items
                    next_is_fast_tap = any(o.kind in ("tap", "arctap") for o in nitems)
                before_iso = (dt_before is None) or (dt_before >= thresh)
                after_iso = (dt_after is None) or (dt_after >= thresh)
                if (
                    (before_iso and not next_is_fast_tap)
                    or (before_iso and after_iso)
                    or (after_iso and not (dt_before is not None and dt_before <= 125))
                ):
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
    attached_children, child_to_head, dual_arc_pinch_ids = _compute_colocated_clusters(
        slices, chains_map, tgs
    )
    same_side_stacked = _detect_same_side_stacked_arcs(slices)
    oscillating_arc_ids = {
        cid for cid, ch in chains_map.items() if is_oscillating_arc_chain(ch, tgs)
    }
    pre_4key_ground_hold_ids: set[str] = set()
    active_longs = [o for o in playables if o.is_long]
    onset_slices_all = [sl for sl in slices if sl.effective_items]
    for h_obj in active_longs:
        if h_obj.kind == "hold":
            is_low_ground = h_obj.ny < 0.15
        elif h_obj.kind == "arc_chain":
            ch_obj = chains_map.get(h_obj.obj_id)
            is_low_ground = (
                ch_obj is not None
                and h_obj.ny <= 0.35
                and h_obj.end_ny <= 0.35
                and all(
                    arc_xy_to_nxy(seg.x_start, seg.y_start, tgs.get(seg.timing_group))[1] <= 0.45
                    and arc_xy_to_nxy(seg.x_end, seg.y_end, tgs.get(seg.timing_group))[1] <= 0.45
                    for seg in ch_obj.segments
                )
            )
        else:
            is_low_ground = False
        if not is_low_ground:
            continue
        limit_t = min(h_obj.end_timing - 3, h_obj.timing + 650)
        for sl in onset_slices_all:
            if sl.timing <= h_obj.timing:
                continue
            if sl.timing > limit_t:
                break
            has_sky_onset = any(max(x.ny, x.end_ny) >= 0.60 for x in sl.effective_items)
            if not has_sky_onset:
                continue
            sl_ids = {x.obj_id for x in sl.effective_items}
            conc_count = len(sl.effective_items) + sum(
                1 for lg in active_longs if lg.obj_id not in sl_ids and lg.timing < sl.timing < lg.end_timing - 3
            )
            if conc_count >= 4:
                pre_4key_ground_hold_ids.add(h_obj.obj_id)
                break
    four_key_pinch_slice_timings = _detect_four_key_pinch_slices(onset_slices_all, active_longs)
    moderate_jack_ids, anchored_jack_hand = _detect_moderate_jack_columns(onset_slices_all, active_longs)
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
        attached_children=attached_children,
        child_to_head=child_to_head,
        dual_arc_pinch_ids=dual_arc_pinch_ids,
        same_side_stacked_arc_pairs=same_side_stacked,
        pre_4key_ground_hold_ids=pre_4key_ground_hold_ids,
        oscillating_arc_ids=oscillating_arc_ids,
        four_key_pinch_slice_timings=four_key_pinch_slice_timings,
        moderate_jack_column_ids=moderate_jack_ids,
        anchored_jack_column_hand=anchored_jack_hand,
    )


def _detect_four_key_pinch_slices(
    onset_slices: list[TimeSlice],
    active_longs: list[PlayableObject],
) -> set[int]:
    """Identify 2-note vertical sky+ground chords belonging to a 4-key or rapid vertical-chord section."""
    if not onset_slices:
        return set()
    multi_raw: list[int] = []
    vertical_slices: list[tuple[int, float]] = []
    near_vertical_avg_x: dict[int, float] = {}
    for sl in onset_slices:
        items = sl.effective_items
        sl_ids = {x.obj_id for x in items}
        active_here = list(items)
        for lg in active_longs:
            if lg.obj_id not in sl_ids and lg.timing < sl.timing < lg.end_timing - 3:
                active_here.append(lg)
        conc_count = len(active_here)
        has_low = any(x.ny <= 0.35 for x in active_here)
        has_high = any(max(x.ny, x.end_ny) >= 0.60 for x in active_here)
        if conc_count >= 3 and has_low and has_high:
            multi_raw.append(sl.timing)
        if len(items) == 2 and abs(items[0].ny - items[1].ny) >= 0.70:
            dx_v = abs(items[0].nx - items[1].nx)
            avg_xv = 0.5 * (items[0].nx + items[1].nx)
            is_near_vert = dx_v <= 0.65
            is_diag_pinch = False
            if (not is_near_vert) and dx_v <= 1.45:
                lo_v, hi_v = (items[0], items[1]) if items[0].ny <= items[1].ny else (items[1], items[0])
                if items[0].nx <= 0.15 and items[1].nx <= 0.15:
                    is_diag_pinch = is_valid_same_hand_pinch(
                        _HL, (lo_v.nx, lo_v.ny), (hi_v.nx, hi_v.ny), "thumb_index"
                    )
                elif items[0].nx >= -0.15 and items[1].nx >= -0.15:
                    is_diag_pinch = is_valid_same_hand_pinch(
                        _HR, (lo_v.nx, lo_v.ny), (hi_v.nx, hi_v.ny), "thumb_index"
                    )
            if is_near_vert or is_diag_pinch:
                vertical_slices.append((sl.timing, avg_xv))
                if is_near_vert:
                    near_vertical_avg_x[sl.timing] = avg_xv

    # Keep only multi-key anchors clustered with at least one neighbor within 1600ms
    multi_anchors: list[int] = []
    for i, t in enumerate(multi_raw):
        has_prev = i > 0 and (t - multi_raw[i - 1]) <= 1600
        has_next = i + 1 < len(multi_raw) and (multi_raw[i + 1] - t) <= 1600
        if has_prev or has_next:
            multi_anchors.append(t)

    # Detect rapid alternating vertical-chord stream runs (e.g. >=3 chords, dt<=115ms, >=2 jumps >=1.5 lanes)
    stream_anchors: list[int] = []
    n_sl = len(onset_slices)
    vert_avg_x = near_vertical_avg_x
    i = 0
    while i < n_sl:
        t_i = onset_slices[i].timing
        if t_i not in vert_avg_x:
            i += 1
            continue
        run_ts = [t_i]
        run_xs = [vert_avg_x[t_i]]
        j = i + 1
        while j < n_sl:
            t_j = onset_slices[j].timing
            if t_j not in vert_avg_x or (t_j - run_ts[-1]) > 115:
                break
            run_ts.append(t_j)
            run_xs.append(vert_avg_x[t_j])
            j += 1
        if len(run_ts) >= 3:
            big_jumps = sum(
                1 for k in range(1, len(run_xs)) if abs(run_xs[k] - run_xs[k - 1]) >= 1.50
            )
            if big_jumps >= 2:
                stream_anchors.extend(run_ts)
        i = j

    anchors = sorted(set(multi_anchors) | set(stream_anchors))
    if not anchors:
        return set()

    result: set[int] = set()
    a_idx = 0
    n_a = len(anchors)
    for vt, _ in vertical_slices:
        while a_idx + 1 < n_a and anchors[a_idx + 1] < vt:
            a_idx += 1
        a_lo = anchors[a_idx]
        a_hi = anchors[a_idx + 1] if a_idx + 1 < n_a else None
        near_lo = abs(vt - a_lo) <= 600
        near_hi = a_hi is not None and abs(a_hi - vt) <= 600
        between = a_hi is not None and a_lo <= vt <= a_hi and (a_hi - a_lo) <= 1500
        if near_lo or near_hi or between:
            result.add(vt)
    return result


def _detect_moderate_jack_columns(
    onset_slices: list[TimeSlice],
    active_longs: list[PlayableObject],
) -> tuple[set[str], dict[str, HandSide]]:
    """Detect long moderate-speed stationary tap/arctap jack columns (135..215ms) and any locking anchor hand."""
    moderate_ids: set[str] = set()
    anchored_hand: dict[str, HandSide] = {}
    n_sl = len(onset_slices)
    if n_sl < 5:
        return moderate_ids, anchored_hand

    def _pick_col_note(
        items: list[PlayableObject],
        col_x: float,
        prev_ny: float,
    ) -> PlayableObject | None:
        if len(items) == 1:
            o = items[0]
            if o.kind in ("tap", "arctap") and abs(o.nx - col_x) <= 0.12 and abs(o.ny - prev_ny) <= 0.25:
                return o
            return None
        if len(items) == 2:
            o0, o1 = items[0], items[1]
            m0 = o0.kind in ("tap", "arctap") and abs(o0.nx - col_x) <= 0.12 and abs(o0.ny - prev_ny) <= 0.25
            m1 = o1.kind in ("tap", "arctap") and abs(o1.nx - col_x) <= 0.12 and abs(o1.ny - prev_ny) <= 0.25
            if m0 and (not m1) and abs(o1.nx - col_x) >= 0.80:
                return o0
            if m1 and (not m0) and abs(o0.nx - col_x) >= 0.80:
                return o1
        return None

    used_indices: set[int] = set()
    i = 0
    while i < n_sl:
        if i in used_indices:
            i += 1
            continue
        items_i = onset_slices[i].effective_items
        seeds = [o for o in items_i if o.kind in ("tap", "arctap")] if 1 <= len(items_i) <= 2 else []
        matched_run: list[tuple[int, PlayableObject, bool]] | None = None
        for seed in seeds:
            if len(items_i) == 2:
                other = items_i[1] if items_i[0] is seed else items_i[0]
                if abs(other.nx - seed.nx) < 0.80:
                    continue
            run: list[tuple[int, PlayableObject, bool]] = [(i, seed, len(items_i) == 2)]
            col_x = seed.nx
            prev_ny = seed.ny
            dts: list[int] = []
            j = i + 1
            while j < n_sl:
                dt = onset_slices[j].timing - run[-1][1].timing
                if dt > 215:
                    break
                if dt < 135:
                    break
                cand = _pick_col_note(onset_slices[j].effective_items, col_x, prev_ny)
                if cand is None:
                    break
                run.append((j, cand, len(onset_slices[j].effective_items) == 2))
                prev_ny = cand.ny
                dts.append(dt)
                j += 1
            if len(run) >= 5 and dts and max(dts) <= 1.35 * min(dts):
                matched_run = run
                break
        if matched_run is None:
            i += 1
            continue
        for idx_r, obj_r, _ in matched_run:
            used_indices.add(idx_r)
            moderate_ids.add(obj_r.obj_id)
        c0 = matched_run[0][1]
        col_x = c0.nx
        has_side_accent = any(has_acc for _, _, has_acc in matched_run)
        anchor: HandSide | None = None
        for lg in active_longs:
            if lg.timing < c0.timing and (c0.timing - 60) <= lg.end_timing <= (c0.timing + 180):
                if lg.kind == "arc_chain":
                    if lg.arc_color == 1:
                        anchor = _HL
                        break
                    if lg.arc_color == 0:
                        anchor = _HR
                        break
                elif lg.kind == "hold":
                    if lg.nx >= 0.25:
                        anchor = _HL
                        break
                    if lg.nx <= -0.25:
                        anchor = _HR
                        break
        if anchor is not None and (has_side_accent or abs(col_x) <= 0.25):
            for _, obj_r, _ in matched_run:
                anchored_hand[obj_r.obj_id] = anchor
        i = matched_run[-1][0] + 1
    return moderate_ids, anchored_hand


def _detect_same_side_stacked_arcs(
    slices: list[TimeSlice],
) -> dict[str, tuple[str, HandSide]]:
    """Detect same-side vertically stacked opposite-color arcs paired with opposite-side notes."""
    stacked: dict[str, tuple[str, HandSide]] = {}
    for sl in slices:
        eff = sl.effective_items
        if len(eff) < 3:
            continue
        arcs = [o for o in eff if o.kind == "arc_chain" and o.arc_color in (0, 1)]
        if len(arcs) < 2:
            continue
        for hi in arcs:
            if hi.ny < 0.70:
                continue
            for lo in arcs:
                if lo is hi or lo.arc_color == hi.arc_color or lo.ny > 0.35:
                    continue
                if abs(hi.nx - lo.nx) > 0.60:
                    continue
                if min(hi.end_timing, lo.end_timing) - max(hi.timing, lo.timing) < 300:
                    continue
                if hi.arc_color == 1 and hi.nx >= 0.40 and lo.nx >= 0.40:
                    if any(
                        oth.obj_id not in (hi.obj_id, lo.obj_id) and oth.nx <= 0.0
                        for oth in eff
                    ):
                        stacked[lo.obj_id] = (hi.obj_id, _HR)
                elif hi.arc_color == 0 and hi.nx <= -0.40 and lo.nx <= -0.40:
                    if any(
                        oth.obj_id not in (hi.obj_id, lo.obj_id) and oth.nx >= 0.0
                        for oth in eff
                    ):
                        stacked[lo.obj_id] = (hi.obj_id, _HL)
    return stacked


def _compute_colocated_clusters(
    slices: list[TimeSlice],
    chains: dict[str, ArcChain] | None = None,
    tgs: dict[int, TimingGroupProperties] | None = None,
) -> tuple[dict[str, list[PlayableObject]], dict[str, str], set[str]]:
    """Fuse co-located arc-head tap/hold/arctap, duplicate taps/arctaps, and subsumed same-color arcs."""
    attached_children: dict[str, list[PlayableObject]] = {}
    child_to_head: dict[str, str] = {}
    dual_arc_pinch_ids: set[str] = set()
    tg_map = tgs or {}

    for sl in slices:
        items = sl.new_items
        if not items:
            continue
        if len(items) == 1:
            sl.effective_items = list(items)
            continue

        arcs = [o for o in items if o.kind == "arc_chain"]
        attached_ids: set[str] = set()

        # 1. Attach arctaps, ground taps, and co-located ground holds directly on arc_chain heads
        if arcs:
            for o in items:
                if o.kind == "arctap":
                    matched = [
                        a for a in arcs if abs(o.nx - a.nx) <= 0.25 and abs(o.ny - a.ny) <= 0.25
                    ]
                    if len(matched) == 1:
                        head = matched[0]
                        attached_children.setdefault(head.obj_id, []).append(o)
                        child_to_head[o.obj_id] = head.obj_id
                        attached_ids.add(o.obj_id)
                    elif len(matched) >= 2:
                        colors = {a.arc_color for a in matched}
                        head = next((a for a in matched if a.arc_color == 0), matched[0])
                        attached_children.setdefault(head.obj_id, []).append(o)
                        child_to_head[o.obj_id] = head.obj_id
                        attached_ids.add(o.obj_id)
                        if 0 in colors and 1 in colors:
                            dual_arc_pinch_ids.add(o.obj_id)
                elif o.kind == "tap" and o.ny < 0.15:
                    matched = [
                        a
                        for a in arcs
                        if abs(o.nx - a.nx) <= 0.25 and a.ny <= 0.35
                    ]
                    if len(matched) == 1:
                        head = matched[0]
                        attached_children.setdefault(head.obj_id, []).append(o)
                        child_to_head[o.obj_id] = head.obj_id
                        attached_ids.add(o.obj_id)
                    elif len(matched) >= 2:
                        matched.sort(key=lambda a: (abs(o.nx - a.nx), a.arc_color if a.arc_color is not None else 9))
                        head = matched[0]
                        attached_children.setdefault(head.obj_id, []).append(o)
                        child_to_head[o.obj_id] = head.obj_id
                        attached_ids.add(o.obj_id)
                elif o.kind == "hold" and o.ny < 0.15:
                    matched = []
                    for a in arcs:
                        if a.ny > 0.35 or a.end_ny > 0.35 or abs(o.nx - a.nx) > 0.35 or o.end_timing > a.end_timing + 45:
                            continue
                        if chains and a.chain_id and a.chain_id in chains:
                            ch_a = chains[a.chain_id]
                            hi_t = min(o.end_timing, a.end_timing)
                            if hi_t <= o.timing:
                                samples = [float(o.timing)]
                            else:
                                samples = [o.timing + (hi_t - o.timing) * k / 4.0 for k in range(5)]
                            ok = True
                            for ts in samples:
                                cx, cy = chain_position_at(ch_a, ts, tg_map)
                                if abs(cx - o.nx) > 0.55 or cy > 0.35:
                                    ok = False
                                    break
                            if ok:
                                matched.append(a)
                        elif abs(a.end_nx - o.nx) <= 0.55:
                            matched.append(a)
                    if matched:
                        matched.sort(key=lambda a: (abs(o.nx - a.nx), a.arc_color if a.arc_color is not None else 9))
                        head = matched[0]
                        attached_children.setdefault(head.obj_id, []).append(o)
                        child_to_head[o.obj_id] = head.obj_id
                        attached_ids.add(o.obj_id)

        # 2. Fuse stacked duplicate taps / arctaps at identical (nx, ny)
        unattached = [o for o in items if o.obj_id not in attached_ids]
        heads: list[PlayableObject] = []
        for o in unattached:
            dup_head: PlayableObject | None = None
            if o.kind in ("tap", "arctap"):
                for h in heads:
                    if h.kind == o.kind and abs(o.nx - h.nx) <= 0.15 and abs(o.ny - h.ny) <= 0.15:
                        dup_head = h
                        break
            if dup_head is not None:
                attached_children.setdefault(dup_head.obj_id, []).append(o)
                child_to_head[o.obj_id] = dup_head.obj_id
                attached_ids.add(o.obj_id)
            else:
                heads.append(o)

        heads.sort(key=lambda o: (o.nx, o.ny, o.obj_id))
        sl.effective_items = heads

    # 3. Fuse subsumed/staggered same-color overlapping arc_chains onto their longer spanning carrier
    if chains:
        arc_locs: dict[str, tuple[TimeSlice, PlayableObject]] = {}
        arc_list: list[PlayableObject] = []
        for sl in slices:
            for o in sl.effective_items:
                if o.kind == "arc_chain" and o.arc_color in (0, 1) and o.chain_id in chains:
                    arc_locs[o.obj_id] = (sl, o)
                    arc_list.append(o)
        if len(arc_list) >= 2:
            arc_list.sort(
                key=lambda o: (
                    -(o.end_timing - o.timing),
                    -math.hypot(o.end_nx - o.nx, o.end_ny - o.ny),
                    o.timing,
                    o.obj_id,
                )
            )
            offsets = (-90, -70, -50, -30, -15, 0, 15, 30, 50, 70, 90)
            accepted: list[tuple[PlayableObject, int, float]] = []
            for sub in arc_list:
                s_dur = sub.end_timing - sub.timing
                s_span = math.hypot(sub.end_nx - sub.nx, sub.end_ny - sub.ny)
                s_chain = chains[sub.chain_id]
                matched_carrier: PlayableObject | None = None
                for carrier, c_dur, c_span in accepted:
                    if carrier.arc_color != sub.arc_color:
                        continue
                    if not (c_dur > s_dur or (c_dur == s_dur and c_span > s_span)):
                        continue
                    if sub.timing < carrier.timing - 75 or sub.end_timing > carrier.end_timing + 95:
                        continue
                    if min(sub.end_timing, carrier.end_timing) < max(sub.timing, carrier.timing) - 10:
                        continue
                    c_chain = chains[carrier.chain_id]
                    if s_dur <= 0:
                        s_times = [float(sub.timing)]
                    else:
                        s_times = [sub.timing + s_dur * k / 6.0 for k in range(7)]
                    contained = True
                    for tk in s_times:
                        sx, sy = chain_position_at(s_chain, tk, tg_map)
                        lo_tc = max(float(carrier.timing), tk - 95.0)
                        hi_tc = min(float(carrier.end_timing), tk + 95.0)
                        hit = False
                        if lo_tc <= hi_tc:
                            cand_tcs = [lo_tc, hi_tc]
                            for off in offsets:
                                tc = tk + off
                                if lo_tc <= tc <= hi_tc:
                                    cand_tcs.append(tc)
                            for tc in cand_tcs:
                                cx, cy = chain_position_at(c_chain, tc, tg_map)
                                if abs(cx - sx) <= 0.55 and abs(cy - sy) <= 0.40:
                                    hit = True
                                    break
                        if not hit:
                            contained = False
                            break
                    if contained:
                        matched_carrier = carrier
                        break
                if matched_carrier is not None:
                    sub_sl, _ = arc_locs[sub.obj_id]
                    sub_sl.effective_items = [x for x in sub_sl.effective_items if x.obj_id != sub.obj_id]
                    attached_children.setdefault(matched_carrier.obj_id, []).append(sub)
                    child_to_head[sub.obj_id] = matched_carrier.obj_id
                    prev_children = attached_children.pop(sub.obj_id, None)
                    if prev_children:
                        for ch in prev_children:
                            attached_children[matched_carrier.obj_id].append(ch)
                            child_to_head[ch.obj_id] = matched_carrier.obj_id
                else:
                    accepted.append((sub, s_dur, s_span))

    return attached_children, child_to_head, dual_arc_pinch_ids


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
    last_arc_color: int | None = None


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
    same_hand_seq_count: int = 0
    same_hand_used_thumb: bool = False


def _make_initial_state() -> _BeamState:
    fingers: dict[FingerId, _FingerSlot] = {
        FingerId.L1: _FingerSlot(-0.8, 0.2, -10000, -10000, None, None, -10000, -10000, None, None, None),
        FingerId.R1: _FingerSlot(0.8, 0.2, -10000, -10000, None, None, -10000, -10000, None, None, None),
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
        same_hand_seq_count=0,
        same_hand_used_thumb=False,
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
    if vel > 14.0:
        ex14 = vel - 14.0
        return (weight * (0.64 + 0.35 * excess + 0.055 * (excess * excess) + 0.04 * (ex14 * ex14)), vel)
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
            extra14 = 0.04 * (vel - 14.0) * (vel - 14.0) if vel > 14.0 else 0.0
            cb_move = weights.movement_weight * (0.64 + 0.35 * ex + 0.055 * ex * ex + extra14)

    prev_onset_hand = state.last_onset_hand
    prev_onset_time = state.last_onset_time
    onset_gap_now = (t - prev_onset_time) if prev_onset_time > -5000 else 10000

    cb_jack = 0.0
    cb_extra_cross = 0.0
    is_alt = False
    arc_footprint_stay = (
        obj_kind != "arc_chain"
        and rel_kind == "arc_chain"
        and 3 < (t - prev_t) <= 95
        and abs(prev_nx - obj_nx) <= 0.25
        and abs(prev_ny - obj_ny) <= 0.35
    )
    if obj_kind != "arc_chain":
        other_slot = s_r1 if hand == _HL else s_l1
        if (
            other_slot.holding_id is None
            and other_slot.released_kind == "arc_chain"
            and 3 < (t - other_slot.last_time) <= 95
            and abs(other_slot.nx - obj_nx) <= 0.25
            and abs(other_slot.ny - obj_ny) <= 0.35
        ):
            cb_extra_cross += 3.2 * (1.0 - (t - other_slot.last_time) / 105.0)
    if prev_onset_time > -5000:
        if mode == SolverMode.PLAYER and obj_kind != "arc_chain" and prev_onset_hand == hand and onset_gap_now < 200:
            seq_n = state.same_hand_seq_count + 1
            seq_th = state.same_hand_used_thumb
            if seq_n >= 3:
                cb_jack += 18.0 * (seq_n - 2)
            if seq_n >= 2 and seq_th:
                cb_extra_cross += 22.0
        if prev_onset_hand is not None and prev_onset_hand != hand:
            is_alt = True
            if is_iso_ground_2nd:
                cb_extra_cross = 12.5
        elif obj_kind != "arc_chain" and f_last_onset > -5000:
            f_odt = (t - f_last_onset) + (45 if obj_kind == "hold" else 0)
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
                    base_ref = base_fast if base_fast < 6.0 * (ratio * ratio) else 6.0 * (ratio * ratio)
                    cb_jack = base_ref * (0.12 if (on_own_side or is_iso_ground_2nd) else 0.45)
                elif (
                    lateral_jack_dist <= 0.36
                    and dy_j >= 0.70
                    and prev_ny >= 0.60
                    and obj_ny < 0.15
                    and streak == 0
                    and prev_onset_hand == hand
                ):
                    base_drop = (
                        base_fast
                        if (on_own_side or base_fast < 5.5 * (ratio * ratio))
                        else 5.5 * (ratio * ratio)
                    )
                    cb_jack = base_drop * (0.24 + 0.32 * lateral_jack_dist)
                elif (
                    raw_dist <= 0.25
                    and streak == 0
                    and prev_onset_hand == hand
                    and state.prev_onset_gap >= 190
                    and on_own_side
                ):
                    cb_jack = 0.55 + 0.25 * ratio + 0.60 * raw_dist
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
                    and (prev_onset_hand == hand or prev_onset_hand is None)
                ):
                    u_fast = (125.0 - f_odt) / 25.0
                    at_125 = 1.55 + 0.85 * lateral_jack_dist
                    base_step = base_fast if base_fast < 6.0 * (ratio * ratio) else 6.0 * (ratio * ratio)
                    at_100 = base_step * (0.34 + 0.24 * lateral_jack_dist)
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
                    if obj.obj_id in data.anchored_jack_column_hand or (on_own_side and f_odt >= 162):
                        cb_jack = 0.0
                    elif obj.obj_id in data.moderate_jack_column_ids:
                        cb_jack = 0.10
                    else:
                        streak = state.same_hand_streak
                        s_mult = 1.0 + 0.35 * (streak if streak < 4 else 4)
                        cb_jack = tf * (1.55 + 0.85 * lateral_jack_dist) * s_mult
                else:
                    cb_jack = 0.35 * tf * lateral_jack_dist

    anchor_col_h = data.anchored_jack_column_hand.get(obj.obj_id)
    if anchor_col_h is not None:
        if hand != anchor_col_h:
            cb_extra_cross += 18.0
    elif (
        obj.obj_id in data.moderate_jack_column_ids
        and 130 <= onset_gap_now <= 220
        and len(state.last_hands_window) == 2
    ):
        if state.last_hands_window[0] == state.last_hands_window[1] and hand != state.last_hands_window[1]:
            cb_extra_cross += 6.5
        elif state.last_hands_window[0] != state.last_hands_window[1] and hand == state.last_hands_window[1]:
            cb_extra_cross += 6.5

    both_already_here = (
        s_l1.last_time > -5000
        and t - s_l1.last_time <= 350
        and abs(s_l1.nx - obj_nx) <= 0.25
        and abs(s_l1.ny - obj_ny) <= 0.25
        and s_r1.last_time > -5000
        and t - s_r1.last_time <= 350
        and abs(s_r1.nx - obj_nx) <= 0.25
        and abs(s_r1.ny - obj_ny) <= 0.25
    )
    if not arc_footprint_stay and ((hand == _HL and obj_nx > 0.12) or (hand == _HR and obj_nx < -0.12)):
        ax = -obj_nx if obj_nx < 0.0 else obj_nx
        outer = ax - 0.75 if ax > 0.75 else 0.0
        if obj_kind == "arc_chain":
            mult = 1.0
        else:
            mult = 3.96 if obj_kind == "hold" else 2.2
            if (prev_onset_time <= -5000 or onset_gap_now >= 155) and (not both_already_here) and ax >= 0.55 and trill_role != 3:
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

    if active_trill and trill_role == 1 and (prev_onset_time <= -5000 or onset_gap_now >= 125) and (not both_already_here):
        if (obj_nx >= 0.25 and hand == _HL) or (obj_nx <= -0.25 and hand == _HR):
            cb_home += 16.0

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
        if rel_kind == "arc_chain" and slot.last_arc_color == (1 - obj.arc_color) and (t - prev_t) <= 30:
            cb_lock += weights.arc_lock_weight * 2.5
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
            obj_nx, obj_ny, t, t, None, obj.obj_id, obj.timing, obj.end_timing, obj_kind, obj.arc_color, obj.arc_color if obj_kind == "arc_chain" else None
        )
    else:
        new_slot = _FingerSlot(obj_nx, obj_ny, t, t, None, None, -10000, -10000, None, None, None)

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
            both_free_seq = (
                l1.holding_id is None
                and r1.holding_id is None
                and l1.last_time != r1.last_time
            )
            if both_free_seq and separate_sky_ground:
                linger_eff = linger * (0.75 if weights.strict_crosshand else (0.20 if dy_lr >= 0.80 else 0.28))
                collision_mult = 1.0 + 0.55 * (1.0 - dy_lr / 0.55 if dy_lr < 0.55 else 0.0)
            elif both_free_seq and l1.ny >= 0.15 and r1.ny >= 0.15 and (not weights.strict_crosshand):
                if cross_depth <= 0.60 and not active_trill and abs(l1.last_time - r1.last_time) < 120:
                    linger_eff = linger
                    collision_mult = 1.0 + 2.4 * (1.0 - dy_lr / 0.55 if dy_lr < 0.55 else 0.0)
                else:
                    linger_eff = linger * (0.16 if cross_depth <= 0.60 else 0.22)
                    collision_mult = 1.0 + 0.35 * (1.0 - dy_lr / 0.55 if dy_lr < 0.55 else 0.0)
            elif (
                both_free_seq
                and l1.ny < 0.15
                and r1.ny < 0.15
                and cross_depth >= 1.80
                and (not weights.strict_crosshand)
            ):
                linger_eff = linger * 0.42
                collision_mult = 1.0
            else:
                linger_eff = linger * (
                    0.20
                    if (both_free_seq and dy_lr >= 0.80)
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

    if obj_kind == "arc_chain":
        new_streak = 0
        new_seq_count = 0
        new_seq_thumb = False
    else:
        if prev_onset_hand == hand and onset_gap_now < 250:
            new_streak = state.same_hand_streak + 1
        elif prev_onset_hand is None and f_last_onset > -5000 and 0 < (t - f_last_onset) < 140:
            new_streak = 1
        else:
            new_streak = 0
        if prev_onset_hand == hand and onset_gap_now < 200:
            new_seq_count = state.same_hand_seq_count + 1
            new_seq_thumb = state.same_hand_used_thumb
        else:
            new_seq_count = 0
            new_seq_thumb = False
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
        same_hand_seq_count=new_seq_count,
        same_hand_used_thumb=new_seq_thumb,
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
    active_held_before = 0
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
                    rel_col = slot.holding_color if slot.holding_kind == "arc_chain" else None
                    new_fingers[fid] = _FingerSlot(
                        end_nx, end_ny, rel_t, slot.last_onset, slot.holding_kind, None, -10000, -10000, None, None, rel_col
                    )
                else:
                    active_held_before += 1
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
                        slot.last_arc_color,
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
                        if prim_f in _THUMB_FINGERS:
                            aux_last = state_fingers[aux_f].last_time if aux_f in state_fingers else -10000
                            ho_t = max(pslot.holding_start + 120, min(t - 80, max(t - 180, aux_last + 80)))
                        else:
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
                        pslot.last_arc_color,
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
    combo_fids: set[FingerId] = set()
    combo_fids_all: set[FingerId] = {f for _, f in combo}

    for obj, fid in combo:
        slot = new_fingers.get(fid)
        hand = _FINGER_HAND[fid]
        combo_fids.add(fid)
        new_hands_this_slice.append(hand)
        cb = _RawCost()
        if early_rel_extra > 0.0:
            cb.movement += early_rel_extra
            early_rel_extra = 0.0
        if (not _FINGER_IS_PRIMARY[fid]) and obj.kind == "arc_chain" and max(obj.ny, obj.end_ny) >= 0.60:
            ps_b = state_fingers.get(_L1 if hand == _HL else _R1)
            if ps_b is None or ps_b.holding_id is None or ps_b.holding_end < t - 3:
                cb.hand_span += 42.0 if mode == SolverMode.CHARTER else 18.0
            else:
                cb.hand_span += 5.5
        if obj.ny <= 0.35 and fid not in _THUMB_FINGERS:
            prim_slot = new_fingers.get(_L1 if hand == _HL else _R1)
            if (
                prim_slot is not None
                and prim_slot.holding_id is not None
                and prim_slot.holding_kind == "arc_chain"
                and prim_slot.ny >= 0.60
            ):
                cb.hand_span += 35.0 if mode == SolverMode.CHARTER else 20.0

        trill_role = data.stationary_trill_map.get(obj.obj_id, 0)
        is_iso_ground_2nd = obj.obj_id in data.isolated_2hit_ground_second
        active_trill = (trill_role > 0) and both_primary_free
        if active_trill:
            any_active_trill = True

        if slot is None:
            # First time activating this auxiliary finger: initialize at anatomical resting offset from sibling primary
            sibling = FingerId.L1 if hand == HandSide.L else FingerId.R1
            sib_slot = state_fingers.get(sibling)
            if sib_slot is not None and sibling not in combo_fids_all:
                s_dir = -1.0 if hand == _HL else 1.0
                lat_off = (0.0, 0.0, 0.65, 1.15)[fid.role_index]
                sib_t = max(sib_slot.last_time, t - 250) if sib_slot.last_time > -5000 else -10000
                init_x = sib_slot.nx + s_dir * lat_off
                init_y = max(0.0, sib_slot.ny - (0.80 if fid.role_index == 0 else 0.0))
                prev_nx, prev_ny, prev_t, f_last_onset, rel_kind, rel_arc_col = init_x, init_y, sib_t, -10000, None, None
            else:
                prev_nx, prev_ny = HOME_POS[hand]
                prev_t, f_last_onset, rel_kind, rel_arc_col = -10000, -10000, None, None
        else:
            prev_nx, prev_ny, prev_t, f_last_onset, rel_kind, rel_arc_col = (
                slot.nx,
                slot.ny,
                slot.last_time,
                slot.last_onset,
                slot.released_kind,
                slot.last_arc_color,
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
            s_dir = -1.0 if hand == _HL else 1.0
            lat_offs = (0.0, 0.0, 0.65, 1.15)
            my_lat = lat_offs[fid.role_index]
            my_yoff = -0.80 if fid.role_index == 0 else 0.0
            hand_group = (_L0, _L1, _L2, _L3) if hand == _HL else (_R0, _R1, _R2, _R3)
            best_carry_extra = 0.0
            for sib_f in hand_group:
                if sib_f == fid:
                    continue
                sib_s = state_fingers.get(sib_f)
                if (
                    sib_s is not None
                    and sib_s.holding_id is None
                    and sib_s.last_time > prev_t
                    and 0 < t - sib_s.last_time <= 260
                ):
                    est_x = sib_s.nx + s_dir * (my_lat - lat_offs[sib_f.role_index])
                    est_y = sib_s.ny + (my_yoff - (-0.80 if sib_f.role_index == 0 else 0.0))
                    est_dist = _dist_scaled(est_x, est_y, obj.nx, obj.ny, weights.sky_ground_y_scale)
                    thresh = 1.45 if (0 in (fid.role_index, sib_f.role_index)) else 0.85
                    if est_dist > thresh:
                        carry_cost, carry_vel = _movement_penalty(
                            est_dist, t - sib_s.last_time, weights.movement_weight
                        )
                        if carry_cost > move_cost and (carry_cost - move_cost) > best_carry_extra:
                            best_carry_extra = carry_cost - move_cost
                        if carry_vel > vel:
                            vel = carry_vel
            if best_carry_extra > 0.0:
                cb.movement += best_carry_extra

        # Single-finger repeat & <= 8 NPS (125ms) burst calibration
        is_alt = False
        arc_footprint_stay = (
            n_combo == 1
            and obj.kind != "arc_chain"
            and rel_kind == "arc_chain"
            and 3 < (t - prev_t) <= 95
            and abs(prev_nx - obj.nx) <= 0.25
            and abs(prev_ny - obj.ny) <= 0.35
        )
        if n_combo == 1 and obj.kind != "arc_chain":
            other_prim = _R1 if hand == _HL else _L1
            other_slot = new_fingers.get(other_prim)
            if (
                other_slot is not None
                and other_slot.holding_id is None
                and other_slot.released_kind == "arc_chain"
                and 3 < (t - other_slot.last_time) <= 95
                and abs(other_slot.nx - obj.nx) <= 0.25
                and abs(other_slot.ny - obj.ny) <= 0.35
            ):
                cb.crosshand += 3.2 * (1.0 - (t - other_slot.last_time) / 105.0)
        if n_combo == 1 and prev_onset_time > -5000:
            if (
                mode == SolverMode.PLAYER
                and active_held_before == 0
                and obj.kind != "arc_chain"
                and prev_onset_hand == hand
                and onset_gap_now < 200
            ):
                seq_n = state.same_hand_seq_count + 1
                seq_th = state.same_hand_used_thumb or (fid in _THUMB_FINGERS)
                if seq_n >= 3:
                    cb.jack += 18.0 * (seq_n - 2)
                if seq_n >= 2 and seq_th:
                    cb.hand_span += 22.0
            if prev_onset_hand is not None and prev_onset_hand != hand:
                is_alt = True
                if is_iso_ground_2nd:
                    cb.crosshand += 12.5
            elif obj.kind != "arc_chain" and f_last_onset > -5000:
                f_odt = (t - f_last_onset) + (45 if obj.kind == "hold" else 0)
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
                        # Exact same-spot 2-hit double-tap (cheaper on own side to avoid pad-eating split)
                        base_ref = base_fast if base_fast < 6.0 * (ratio * ratio) else 6.0 * (ratio * ratio)
                        cb.jack += base_ref * (0.12 if (on_own_side or is_iso_ground_2nd) else 0.45)
                    elif (
                        lateral_jack_dist <= 0.36
                        and dy_j >= 0.70
                        and prev_ny >= 0.60
                        and obj.ny < 0.15
                        and state.same_hand_streak == 0
                        and prev_onset_hand == hand
                    ):
                        # Downward sky-to-ground 2-hit wrist drop at phrase transition
                        base_drop = (
                            base_fast
                            if (on_own_side or base_fast < 5.5 * (ratio * ratio))
                            else 5.5 * (ratio * ratio)
                        )
                        cb.jack += base_drop * (0.24 + 0.32 * lateral_jack_dist)
                    elif (
                        raw_dist <= 0.25
                        and state.same_hand_streak == 0
                        and prev_onset_hand == hand
                        and state.prev_onset_gap >= 190
                        and on_own_side
                    ):
                        # Sparse/simple section own-side 2-hit tap (hands stay on their own side)
                        cb.jack += 0.55 + 0.25 * ratio + 0.60 * raw_dist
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
                        and (prev_onset_hand == hand or prev_onset_hand is None)
                    ):
                        u_fast = (125.0 - f_odt) / 25.0
                        at_125 = 1.55 + 0.85 * lateral_jack_dist
                        base_step = base_fast if base_fast < 6.0 * (ratio * ratio) else 6.0 * (ratio * ratio)
                        at_100 = base_step * (0.34 + 0.24 * lateral_jack_dist)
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
                        if obj.obj_id in data.anchored_jack_column_hand or (on_own_side and f_odt >= 162):
                            cb.jack += 0.0
                        elif obj.obj_id in data.moderate_jack_column_ids:
                            cb.jack += 0.10
                        else:
                            s_mult = 1.0 + 0.35 * min(state.same_hand_streak, 4)
                            cb.jack += tf * (1.55 + 0.85 * lateral_jack_dist) * s_mult
                    else:
                        # Post-chord follow-up within 125..190ms: light distance tie-breaker only
                        cb.jack += 0.35 * tf * lateral_jack_dist
        elif n_combo >= 2 and obj.kind != "arc_chain" and f_last_onset > -5000:
            f_odt = t - f_last_onset
            if f_odt < 125:
                dx_j = abs(obj.nx - prev_nx)
                dy_j = abs(obj.ny - prev_ny) * weights.sky_ground_y_scale
                raw_dist = _hypot(dx_j, dy_j)
                lateral_jack_dist = _hypot(dx_j, dy_j * 0.25)
                eff_odt = f_odt if f_odt > 30 else 30
                chord_jack_base = 0.0
                if obj.ny < 0.15 and abs(prev_ny) < 0.15 and dx_j >= 0.45:
                    chord_jack_base = weights.jack_weight * ((125.0 / eff_odt) ** 2) * (0.45 + 0.55 * dx_j)
                elif raw_dist <= 0.35:
                    mult = (0.95 + 1.10 * raw_dist) if f_odt < 100 else (0.42 + 0.45 * raw_dist)
                    chord_jack_base = weights.jack_weight * ((125.0 / eff_odt) ** 2) * mult
                elif f_odt < 100:
                    chord_jack_base = weights.jack_weight * ((125.0 / eff_odt) ** 2) * (0.85 + 0.90 * lateral_jack_dist)
                if chord_jack_base > 0.0 and state.same_hand_streak >= 1 and prev_onset_hand == hand:
                    chord_jack_base *= 1.0 + 1.5 * min(state.same_hand_streak, 4)
                    chord_jack_base += 28.0
                cb.jack += chord_jack_base

        anchor_col_h = data.anchored_jack_column_hand.get(obj.obj_id)
        if anchor_col_h is not None:
            if hand != anchor_col_h:
                cb.crosshand += 18.0
        elif (
            n_combo == 1
            and obj.obj_id in data.moderate_jack_column_ids
            and 130 <= onset_gap_now <= 220
            and len(state.last_hands_window) == 2
        ):
            if state.last_hands_window[0] == state.last_hands_window[1] and hand != state.last_hands_window[1]:
                cb.crosshand += 6.5
            elif state.last_hands_window[0] != state.last_hands_window[1] and hand == state.last_hands_window[1]:
                cb.crosshand += 6.5

        both_already_here = (
            s_l1.last_time > -5000
            and t - s_l1.last_time <= 350
            and abs(s_l1.nx - obj.nx) <= 0.25
            and abs(s_l1.ny - obj.ny) <= 0.25
            and s_r1.last_time > -5000
            and t - s_r1.last_time <= 350
            and abs(s_r1.nx - obj.nx) <= 0.25
            and abs(s_r1.ny - obj.ny) <= 0.25
        )
        # Home bias (keeps L on left, R on right; stronger penalty for outer-lane cross-side reach/holds & phrase openings)
        if not arc_footprint_stay and ((hand == HandSide.L and obj.nx > 0.12) or (hand == HandSide.R and obj.nx < -0.12)):
            ax = abs(obj.nx)
            outer = ax - 0.75 if ax > 0.75 else 0.0
            hold_mult = 1.8 if obj.kind == "hold" else 1.0
            free_zone_mult = 2.2 if (both_primary_free and n_combo == 1 and obj.kind != "arc_chain") else 1.0
            is_phrase_open = (prev_onset_time <= -5000 or onset_gap_now >= 155) and (not both_already_here)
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

        if active_trill and trill_role == 1 and n_combo == 1 and (prev_onset_time <= -5000 or onset_gap_now >= 125) and (not both_already_here):
            if (obj.nx >= 0.25 and hand == _HL) or (obj.nx <= -0.25 and hand == _HR):
                cb.home_bias += 16.0

        if n_combo == 1 and data.trace_hand_hints:
            hint_h = data.trace_hand_hints.get(obj.obj_id)
            if hint_h is not None and hand != hint_h:
                cb.arc_lock += 8.5 if mode == SolverMode.CHARTER else 3.5

        # Arc color preference (high penalty in charter mode, soft in player mode)
        stacked_info = data.same_side_stacked_arc_pairs.get(obj.obj_id)
        is_stacked_thumb_arc = False
        if stacked_info is not None:
            hi_id, sh = stacked_info
            exp_th = _R0 if sh == _HR else _L0
            exp_ix = _R1 if sh == _HR else _L1
            paired_hi = any(o2.obj_id == hi_id and f2 == exp_ix for o2, f2 in combo) or (
                (s_ix := new_fingers.get(exp_ix)) is not None and s_ix.holding_id == hi_id
            )
            if fid == exp_th and paired_hi:
                is_stacked_thumb_arc = True
        if obj.kind == "arc_chain" and obj.arc_color in (0, 1) and not is_stacked_thumb_arc:
            expected_hand = HandSide.L if obj.arc_color == 0 else HandSide.R
            if hand != expected_hand:
                cb.arc_color += weights.arc_color_penalty
            # Opposite-color arc hold-through swap lock
            if rel_kind == "arc_chain" and rel_arc_col == (1 - obj.arc_color) and (t - prev_t) <= 30:
                cb.arc_lock += weights.arc_lock_weight * 2.5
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
                last_arc_color=obj.arc_color if obj.kind == "arc_chain" else None,
            )
            if obj.kind == "arc_chain" and obj.arc_color in (0, 1) and not is_stacked_thumb_arc:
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
                last_arc_color=None,
            )
            if obj.kind == "arc_chain" and obj.arc_color in (0, 1):
                recent_colors.append((obj.arc_color, hand, obj.end_timing))

        raw_items.append((obj, fid, cb, vel, is_alt))

    # Prune inactive auxiliary fingers older than 350ms so they stay dormant
    if len(new_fingers) > 2:
        for aux_id in AUX_FINGERS_ALL:
            slot = new_fingers.get(aux_id)
            if slot is not None and slot.holding_id is None and t - slot.last_time > 350:
                del new_fingers[aux_id]

    # Compute slice-level global costs: chord sightreading rule, crosshand, hand span, multifinger, arc collision, mine proximity
    l1 = new_fingers[FingerId.L1]
    r1 = new_fingers[FingerId.R1]
    global_cross = 0.0
    cross_depth = 0.0
    is_cross = False

    # Trapezoid simultaneous 2-note chord sightreading rule (effective_items sorted left -> right by nx)
    arc_cross_continuation = False
    jack_col_anchored = False
    if n_combo == 2:
        (o0, f0), (o1, f1) = combo[0], combo[1]
        jack_col_anchored = (
            data.anchored_jack_column_hand.get(o1.obj_id) == _HL and f1 == _L1
        ) or (
            data.anchored_jack_column_hand.get(o0.obj_id) == _HR and f0 == _R1
        )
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
                and abs(prev_l1.nx - high_obj.nx) <= 1.15
                and abs(prev_l1.ny - high_obj.ny) <= 0.45
                and t - prev_r1.last_time <= 220
                and prev_r1.ny <= 0.35
            )
            r_was_sky_here = (
                t - prev_r1.last_time <= 220
                and prev_r1.ny >= 0.60
                and abs(prev_r1.nx - high_obj.nx) <= 1.15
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
            # Check if a hand just released a crossed arc directly onto this chord note and uncrossing requires extreme teleportation
            if not color_forced:
                for p_fid, stay_obj, other_obj in ((_R1, o0, o1), (_L1, o1, o0)):
                    ps = state_fingers[p_fid]
                    if ps.holding_kind == "arc_chain" and ps.holding_end <= t + 3:
                        rel_t = ps.holding_end
                        ch = data.chains.get(ps.holding_id) if ps.holding_id else None
                        arc_nx, arc_ny = chain_position_at(ch, rel_t, tgs) if ch is not None else (ps.nx, ps.ny)
                    elif ps.released_kind == "arc_chain" and ps.last_time > -5000:
                        rel_t = ps.last_time
                        arc_nx, arc_ny = ps.nx, ps.ny
                    else:
                        continue
                    dt_arc = t - rel_t
                    if 0 <= dt_arc <= 105 and abs(arc_nx - stay_obj.nx) <= 0.35 and abs(arc_ny - stay_obj.ny) <= 0.35:
                        vx_uncross = abs(other_obj.nx - arc_nx) / (max(dt_arc, 25) * 0.001)
                        if vx_uncross >= 10.5:
                            arc_cross_continuation = True
                            break
            if not color_forced and not arc_cross_continuation and not jack_col_anchored:
                global_cross += 160.0 if mode == SolverMode.CHARTER else 95.0
        elif f0 == FingerId.L1 and f1 == FingerId.R1 and (o1.nx - o0.nx) > 0.02:
            color_forced = (o0.kind == "arc_chain" and o0.arc_color == 0) or (
                o1.kind == "arc_chain" and o1.arc_color == 1
            )
            if not color_forced:
                for p_fid, stay_obj, other_obj, other_fid in (
                    (_R1, o0, o1, _L1),
                    (_L1, o1, o0, _R1),
                ):
                    ps = state_fingers[p_fid]
                    if ps.holding_kind == "arc_chain" and ps.holding_end <= t + 3:
                        rel_t = ps.holding_end
                        ch = data.chains.get(ps.holding_id) if ps.holding_id else None
                        arc_nx, arc_ny = chain_position_at(ch, rel_t, tgs) if ch is not None else (ps.nx, ps.ny)
                    elif ps.released_kind == "arc_chain" and ps.last_time > -5000:
                        rel_t = ps.last_time
                        arc_nx, arc_ny = ps.nx, ps.ny
                    else:
                        continue
                    dt_arc = t - rel_t
                    if 0 <= dt_arc <= 105 and abs(arc_nx - stay_obj.nx) <= 0.35 and abs(arc_ny - stay_obj.ny) <= 0.35:
                        other_s = state_fingers[other_fid]
                        was_crossed = (other_s.nx - arc_nx if p_fid == _R1 else arc_nx - other_s.nx) > 0.15
                        if was_crossed and (t - other_s.last_time <= 260) and abs(other_obj.nx - arc_nx) >= 0.85:
                            swap_vel = (abs(other_obj.nx - arc_nx) + abs(other_s.nx - stay_obj.nx)) / (
                                max(dt_arc, 25) * 0.001
                            )
                            if swap_vel >= 14.0:
                                ex_sw = swap_vel - 14.0
                                slice_move_carry += weights.movement_weight * (
                                    6.0 + 0.55 * ex_sw + 0.05 * ex_sw * ex_sw
                                )
                                break

    # Physical crosshand barrier with free-finger linger decay
    eff_l = l1
    eff_r = r1
    if len(new_fingers) > 2:
        if eff_l.holding_id is None and eff_l.last_time != t:
            for aux_f in (_L2, _L3, _L0):
                aux_s = new_fingers.get(aux_f)
                if aux_s is None:
                    continue
                if aux_s.holding_id is not None or aux_s.last_time == t:
                    eff_l = aux_s
                    break
                if aux_s.last_time > eff_l.last_time:
                    eff_l = aux_s
        if eff_r.holding_id is None and eff_r.last_time != t:
            for aux_f in (_R2, _R3, _R0):
                aux_s = new_fingers.get(aux_f)
                if aux_s is None:
                    continue
                if aux_s.holding_id is not None or aux_s.last_time == t:
                    eff_r = aux_s
                    break
                if aux_s.last_time > eff_r.last_time:
                    eff_r = aux_s

    dy_lr = abs(eff_l.ny - eff_r.ny)
    separate_sky_ground = (eff_l.ny < 0.15) != (eff_r.ny < 0.15)
    same_plane = (dy_lr < 0.35) and not separate_sky_ground
    linger_cap = 165 if same_plane else 135
    linger_div = 175.0 if same_plane else 145.0

    if eff_l.holding_id is not None or eff_l.last_time == t:
        wl = 1.0
    elif 0 < t - eff_l.last_time <= linger_cap and eff_l.last_time > -5000:
        wl = 1.0 - (t - eff_l.last_time) / linger_div
        if eff_l.released_kind == "arc_chain":
            wl *= 0.20
    else:
        wl = 0.0

    if eff_r.holding_id is not None or eff_r.last_time == t:
        wr = 1.0
    elif 0 < t - eff_r.last_time <= linger_cap and eff_r.last_time > -5000:
        wr = 1.0 - (t - eff_r.last_time) / linger_div
        if eff_r.released_kind == "arc_chain":
            wr *= 0.20
    else:
        wr = 0.0

    linger = wl * wr
    if linger > 0.0:
        if eff_l.nx > eff_r.nx + 0.04:
            dy = dy_lr
            cross_depth = eff_l.nx - eff_r.nx
            both_free_seq = (
                eff_l.holding_id is None
                and eff_r.holding_id is None
                and eff_l.last_time != eff_r.last_time
            )
            if both_free_seq and separate_sky_ground:
                # Sequential free sky ArcTap (even arc_y=0 -> ny=0.24) vs ground Tap sits on separate screen Y planes
                linger_eff = linger * (0.75 if weights.strict_crosshand else (0.20 if dy >= 0.80 else 0.28))
                collision_mult = 1.0 + 0.55 * (1.0 - dy / 0.55 if dy < 0.55 else 0.0)
            elif both_free_seq and eff_l.ny >= 0.15 and eff_r.ny >= 0.15 and (not weights.strict_crosshand):
                # ArcCreate sky hitbox is large; wide sky spirals rarely collide, while tight fast (<120ms) non-trill crossovers crowd
                if cross_depth <= 0.60 and not any_active_trill and abs(eff_l.last_time - eff_r.last_time) < 120:
                    linger_eff = linger
                    collision_mult = 1.0 + 2.4 * (1.0 - dy / 0.55 if dy < 0.55 else 0.0)
                else:
                    linger_eff = linger * (0.16 if cross_depth <= 0.60 else 0.22)
                    collision_mult = 1.0 + 0.35 * (1.0 - dy / 0.55 if dy < 0.55 else 0.0)
            elif (
                both_free_seq
                and eff_l.ny < 0.15
                and eff_r.ny < 0.15
                and cross_depth >= 1.80
                and (not weights.strict_crosshand)
            ):
                # Wide sequential free ground crossover (>=2 lanes apart): fingers do not collide
                linger_eff = linger * 0.42
                collision_mult = 1.0
            else:
                linger_eff = linger * (
                    0.20
                    if (both_free_seq and dy >= 0.80)
                    else 1.0
                )
                collision_mult = 1.0 + 2.4 * (1.0 - dy / 0.55 if dy < 0.55 else 0.0)
            cross_term = linger_eff * weights.crosshand_weight * (0.65 + (cross_depth ** 1.25)) * collision_mult
            cross_scale = 0.15 if arc_cross_continuation else (0.25 if (jack_col_anchored and separate_sky_ground) else 1.0)
            global_cross += cross_term * cross_scale
            if linger_eff >= 0.35:
                is_cross = True
        elif (
            (not (n_combo == 1 and any_active_trill))
            and not (mode == SolverMode.PLAYER and n_combo >= 2)
            and eff_l.holding_id is None
            and eff_r.holding_id is None
            and any(o.kind == "tap" or o.kind == "arctap" for o, _ in combo)
            and same_plane
            and dy_lr < 0.20
            and eff_l.nx > eff_r.nx - 0.16
            and (abs(eff_l.nx) >= 0.45 or abs(eff_r.nx) >= 0.45)
        ):
            # Physical finger crowding when both hands tap the exact same off-center brick within ~120ms
            crowd = 0.16 - (eff_r.nx - eff_l.nx)
            crowd_mult = 0.28 if (eff_l.ny >= 0.15 and eff_r.ny >= 0.15) else 2.2
            global_cross += linger * weights.crosshand_weight * (crowd_mult * crowd / 0.16)

    # Light thumb-thumb crosshand penalty (decoupled from L1/R1 index fingers)
    l0 = new_fingers.get(_L0)
    r0 = new_fingers.get(_R0)
    if (
        l0 is not None
        and r0 is not None
        and (l0.holding_id is not None or l0.last_time == t)
        and (r0.holding_id is not None or r0.last_time == t)
        and l0.nx > r0.nx + 0.08
    ):
        t_depth = l0.nx - r0.nx
        extra_wide = (t_depth - 1.2) * (t_depth - 1.2) * 3.5 if t_depth > 1.2 else 0.0
        arc_forced_thumb = (l0.holding_kind == "arc_chain") or (r0.holding_kind == "arc_chain")
        thumb_ch_mult = 0.25 if arc_forced_thumb else 1.5
        global_cross += weights.crosshand_weight * (thumb_ch_mult * (0.5 + t_depth) + extra_wide)
    if (
        l0 is not None
        and (l0.holding_id is not None or l0.last_time == t)
        and (r1.holding_id is not None or r1.last_time == t)
        and l0.ny < 0.15
        and r1.ny < 0.15
        and l0.nx > r1.nx + 0.08
    ):
        global_cross += weights.crosshand_weight * 2.5 * (0.5 + (l0.nx - r1.nx))
    if (
        r0 is not None
        and (r0.holding_id is not None or r0.last_time == t)
        and (l1.holding_id is not None or l1.last_time == t)
        and r0.ny < 0.15
        and l1.ny < 0.15
        and l1.nx > r0.nx + 0.08
    ):
        global_cross += weights.crosshand_weight * 2.5 * (0.5 + (l1.nx - r0.nx))

    # Active arc-arc collision proximity
    global_arc_lock = 0.0
    osc_ids = data.oscillating_arc_ids
    if len(new_fingers) == 2:
        if (
            l1.holding_id is not None
            and r1.holding_id is not None
            and l1.holding_kind == "arc_chain"
            and r1.holding_kind == "arc_chain"
            and l1.holding_id not in osc_ids
            and r1.holding_id not in osc_ids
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
                    if (
                        _FINGER_HAND[fid_a] != _FINGER_HAND[fid_b]
                        and sa.holding_id not in osc_ids
                        and sb.holding_id not in osc_ids
                    ):
                        dx = abs(sa.nx - sb.nx)
                        dy = abs(sa.ny - sb.ny)
                        if dx < 0.40 and dy < 0.48:
                            closeness = (1.0 - dx / 0.40) * (1.0 - dy / 0.48)
                            global_arc_lock += weights.arc_lock_weight * (0.8 + closeness)

    # Scale continuous crosshand & arc-lock costs proportionally to elapsed time on checkpoint slices
    dt_scale = 1.0
    if not combo:
        eff_dt = t - prev_slice_t
        if eff_dt < 20:
            eff_dt = 20
        dt_scale = eff_dt / 250.0
        if dt_scale > 0.6:
            dt_scale = 0.6
        global_cross *= dt_scale
        global_arc_lock *= dt_scale

    # Same-hand anatomical biomechanics & multi-finger penalty
    global_mf = 0.0
    pre_4k_ids = data.pre_4key_ground_hold_ids
    pre_4k_all_thumbs = bool(
        combo
        and pre_4k_ids
        and all(o.obj_id in pre_4k_ids for o, f in combo if f in _THUMB_FINGERS)
        and any(f in _THUMB_FINGERS for _, f in combo)
    )
    if combo and (used_multifinger or concurrent_count >= 3) and not pre_4k_all_thumbs:
        if n_combo == 2 and active_held_before == 0 and concurrent_count <= 2 and len(set(new_hands_this_slice)) == 1:
            (po0, pf0), (po1, pf1) = combo[0], combo[1]
            lo_o, hi_o = (po0, po1) if po0.ny <= po1.ny else (po1, po0)
            p_hand = _FINGER_HAND[pf0]
            avg_px = 0.5 * (po0.nx + po1.nx)
            is_thumb_idx = (pf0 in (_L0, _L1) and pf1 in (_L0, _L1)) or (
                pf0 in (_R0, _R1) and pf1 in (_R0, _R1)
            )
            in_4k_own_side = (
                t in data.four_key_pinch_slice_timings
                and is_thumb_idx
                and ((p_hand == _HL and avg_px <= 0.15) or (p_hand == _HR and avg_px >= -0.15))
            )
            if in_4k_own_side:
                global_mf = 1.5 if mode == SolverMode.CHARTER else 0.5
            else:
                global_mf = weights.chord_pinch_base
                if (
                    lo_o.ny <= 0.35
                    and hi_o.ny >= 0.60
                    and (pf0 in (_L2, _R2) or pf1 in (_L2, _R2))
                    and ((p_hand == _HR and lo_o.nx >= 0.25) or (p_hand == _HL and lo_o.nx <= -0.25))
                ):
                    global_mf += 0.6
                if (p_hand == _HL and avg_px >= 0.35) or (p_hand == _HR and avg_px <= -0.35):
                    global_mf += 22.0 * abs(avg_px)
        elif n_combo == 1 and not _FINGER_IS_PRIMARY[combo[0][1]]:
            only_obj, only_fid = combo[0]
            aux_hand = _FINGER_HAND[only_fid]
            sib_prim = _L1 if aux_hand == _HL else _R1
            sib_s = state_fingers.get(sib_prim)
            sib_prim_busy = sib_s is not None and sib_s.holding_id is not None and sib_s.holding_end > t + 3
            if sib_prim_busy:
                global_mf = weights.multifinger_base * max(1, concurrent_count - 2)
            elif only_fid in _THUMB_FINGERS:
                if sib_s is not None and sib_s.last_onset > -5000 and (t - sib_s.last_onset) <= 140:
                    global_mf = weights.seq_thumb_index_penalty
                else:
                    global_mf = weights.thumb_idle_active_base + (4.0 if only_obj.kind == "hold" else 0.0)
            else:
                is_same_hand_roll = (
                    prev_onset_hand == aux_hand
                    and onset_gap_now < 140
                    and sib_s is not None
                    and sib_s.last_onset > -5000
                    and (t - sib_s.last_onset) <= 140
                )
                if is_same_hand_roll:
                    global_mf = weights.multifinger_base
                else:
                    global_mf = weights.multifinger_base + (3.5 if weights.strict_crosshand else 5.5)
        else:
            global_mf = weights.multifinger_base * max(1, concurrent_count - 2)
    if combo and (n_combo >= 3 or concurrent_count >= 3):
        act_l = sum(
            1 for fg in (_L0, _L1, _L2, _L3)
            if (sf := new_fingers.get(fg)) is not None and (sf.holding_id is not None or sf.last_time == t)
        )
        act_r = sum(
            1 for fg in (_R0, _R1, _R2, _R3)
            if (sf := new_fingers.get(fg)) is not None and (sf.holding_id is not None or sf.last_time == t)
        )
        if (act_l >= 3 and act_r <= 1) or (act_r >= 3 and act_l <= 1):
            global_mf += 10.0 if mode == SolverMode.CHARTER else 4.0
    for _, fid in combo:
        if fid in _RING_FINGERS:
            global_mf += weights.ring_extra_penalty
    if mode == SolverMode.CHARTER and concurrent_count <= 4 and combo:
        slice_has_sky = any(max(o.ny, o.end_ny) >= 0.60 for o, _ in combo) or any(
            s.holding_id is not None and s.ny >= 0.60 for s in new_fingers.values()
        )
        if slice_has_sky:
            for _, fid in combo:
                if fid in (_L2, _R2):
                    global_mf += 45.0
                elif fid in (_L3, _R3):
                    global_mf += 65.0
    if not pre_4k_all_thumbs and (n_combo >= 2 or (active_held_before + n_combo >= 3)):
        for h_side, prim_f in ((_HL, _L1), (_HR, _R1)):
            if prim_f not in combo_fids and any(
                _FINGER_HAND[f] == h_side and not _FINGER_IS_PRIMARY[f] for f in combo_fids
            ):
                ps_before = state_fingers.get(prim_f)
                prim_was_free = ps_before is None or ps_before.holding_id is None or ps_before.holding_end < t - 3
                if mode == SolverMode.PLAYER and ps_before is not None and ps_before.last_onset > -5000 and 0 < t - ps_before.last_onset < 130:
                    prim_was_free = False
                if prim_was_free:
                    if mode == SolverMode.CHARTER:
                        global_mf += 14.0
                    elif weights.movement_weight >= 3.0:
                        global_mf += 1.5
                    else:
                        global_mf += 6.0
    if combo:
        for th_f, prim_f, outer_fs in ((_L0, _L1, (_L2, _L3)), (_R0, _R1, (_R2, _R3))):
            if th_f in combo_fids and prim_f not in combo_fids and any(of in combo_fids for of in outer_fs):
                ps_before = state_fingers.get(prim_f)
                prim_holding = ps_before is not None and ps_before.holding_id is not None and ps_before.holding_end > t + 3
                if not prim_holding:
                    global_mf += 90.0

    global_span = 0.0
    if len(new_fingers) > 2:
        combo_obj_by_fid = {f: o for o, f in combo} if combo else {}
        stacked_pairs = data.same_side_stacked_arc_pairs
        for h_side, f_group in (
            (_HL, (_L0, _L1, _L2, _L3)),
            (_HR, (_R0, _R1, _R2, _R3)),
        ):
            present: list[tuple[FingerId, _FingerSlot, bool]] = []
            for fg in f_group:
                sl_f = new_fingers.get(fg)
                if sl_f is None or sl_f.last_time <= -5000:
                    continue
                is_act = (sl_f.holding_id is not None) or (sl_f.last_time == t)
                if is_act or (t - sl_f.last_time <= 135):
                    present.append((fg, sl_f, is_act))
            n_p = len(present)
            if n_p >= 2:
                for i in range(n_p):
                    fa, sa, aa = present[i]
                    for j in range(i + 1, n_p):
                        fb, sb, ab = present[j]
                        if not (aa or ab):
                            continue
                        sim = aa and ab
                        if (
                            not sim
                            and sa.released_kind == "arc_chain"
                            and sb.released_kind == "arc_chain"
                            and sa.last_arc_color in (0, 1)
                            and sb.last_arc_color == (1 - sa.last_arc_color)
                        ):
                            continue
                        if sim:
                            dt_pair = 0
                        else:
                            dt_pair = abs(sa.last_time - sb.last_time)
                            if any(o.kind == "hold" and f in (fa, fb) for o, f in combo):
                                dt_pair += 45
                        ya, yb = sa.ny, sb.ny
                        if fa in _THUMB_FINGERS and _FINGER_IS_PRIMARY[fb] and sa.holding_kind == "hold" and sa.ny < 0.15 and sb.holding_kind == "arc_chain":
                            ya = -0.45
                        elif fb in _THUMB_FINGERS and _FINGER_IS_PRIMARY[fa] and sb.holding_kind == "hold" and sb.ny < 0.15 and sa.holding_kind == "arc_chain":
                            yb = -0.45
                        elif fa in _THUMB_FINGERS and _FINGER_IS_PRIMARY[fb] and sa.holding_kind == "arc_chain" and sa.ny <= 0.30 and sb.ny > sa.ny + 0.10:
                            ya = max(-0.45, min(sa.ny, sb.ny - 0.65))
                        elif fb in _THUMB_FINGERS and _FINGER_IS_PRIMARY[fa] and sb.holding_kind == "arc_chain" and sb.ny <= 0.30 and sa.ny > sb.ny + 0.10:
                            yb = max(-0.45, min(sb.ny, sa.ny - 0.65))
                        if _FINGER_IS_PRIMARY[fa] and fb in (_L2, _R2) and sa.holding_kind == "arc_chain" and sa.ny <= 0.45 and sb.holding_kind == "hold" and sb.ny < 0.15:
                            yb = min(sa.ny, 0.25)
                        elif _FINGER_IS_PRIMARY[fb] and fa in (_L2, _R2) and sb.holding_kind == "arc_chain" and sb.ny <= 0.45 and sa.holding_kind == "hold" and sa.ny < 0.15:
                            ya = min(sb.ny, 0.25)
                        if _FINGER_IS_PRIMARY[fa] and fb in _THUMB_FINGERS and sa.holding_kind == "arc_chain" and sa.ny < 0.60 and sa.holding_id:
                            oa = combo_obj_by_fid.get(fa)
                            if oa is not None:
                                end_y_a = oa.end_ny
                            else:
                                ch_a = data.chains.get(sa.holding_id)
                                end_y_a = chain_position_at(ch_a, ch_a.end_timing, tgs)[1] if ch_a is not None else sa.ny
                            if end_y_a >= 0.60:
                                ya = max(sa.ny, min(end_y_a, 1.05))
                        elif _FINGER_IS_PRIMARY[fb] and fa in _THUMB_FINGERS and sb.holding_kind == "arc_chain" and sb.ny < 0.60 and sb.holding_id:
                            ob = combo_obj_by_fid.get(fb)
                            if ob is not None:
                                end_y_b = ob.end_ny
                            else:
                                ch_b = data.chains.get(sb.holding_id)
                                end_y_b = chain_position_at(ch_b, ch_b.end_timing, tgs)[1] if ch_b is not None else sb.ny
                            if end_y_b >= 0.60:
                                yb = max(sb.ny, min(end_y_b, 1.05))
                        if (
                            sa.holding_id
                            and sb.holding_id
                            and (
                                stacked_pairs.get(sa.holding_id) == (sb.holding_id, h_side)
                                or stacked_pairs.get(sb.holding_id) == (sa.holding_id, h_side)
                            )
                        ):
                            pair_sp = 0.0
                        else:
                            pair_sp = evaluate_same_hand_pair(
                                h_side,
                                fa,
                                (sa.nx, ya),
                                fb,
                                (sb.nx, yb),
                                simultaneous=sim,
                                dt_ms=dt_pair,
                                weight=weights.hand_span_weight,
                            )
                        global_span += pair_sp
    if not combo:
        global_span *= dt_scale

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
            item_cross = cb.crosshand
            item_lock = cb.arc_lock
            cb.movement = item_move + share_move
            cb.crosshand = item_cross + share_cross
            cb.arc_lock = item_lock + share_lock
            cb.multifinger += share_mf
            cb.hand_span += share_span
            cb.mine_proximity += share_mine
            ergo_part = item_move + item_cross + cb.jack + item_lock + cb.home_bias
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
            only_obj, only_fid = combo[0]
            if only_obj.kind == "arc_chain":
                new_streak = 0
                new_seq_count = 0
                new_seq_thumb = False
            else:
                if prev_onset_hand == only_h and (t - prev_onset_time) < 250:
                    new_streak = state.same_hand_streak + 1
                else:
                    _prev_slot = state_fingers.get(only_fid)
                    if (
                        prev_onset_hand is None
                        and _prev_slot is not None
                        and _prev_slot.last_onset > -5000
                        and 0 < (t - _prev_slot.last_onset) < 140
                    ):
                        new_streak = 1
                    else:
                        new_streak = 0
                if prev_onset_hand == only_h and onset_gap_now < 200:
                    new_seq_count = state.same_hand_seq_count + 1
                    new_seq_thumb = state.same_hand_used_thumb or (only_fid in _THUMB_FINGERS)
                else:
                    new_seq_count = 0
                    new_seq_thumb = only_fid in _THUMB_FINGERS
            new_last_onset_hand = only_h
            prev_win = state.last_hands_window
            merged_window = (prev_win[-1], only_h) if prev_win else (only_h,)
        elif len(set(new_hands_this_slice)) >= 2:
            new_last_onset_hand = None
            new_streak = 0
            new_seq_count = 0
            new_seq_thumb = False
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
            if all_arc_chain:
                new_seq_count = 0
                new_seq_thumb = False
            elif n_combo == 2:
                new_seq_count = 0
                new_seq_thumb = any(f in _THUMB_FINGERS for _, f in combo)
            else:
                new_seq_count = 0
                new_seq_thumb = False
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
        new_seq_count = state.same_hand_seq_count
        new_seq_thumb = state.same_hand_used_thumb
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
        same_hand_seq_count=new_seq_count,
        same_hand_used_thumb=new_seq_thumb,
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
    active_aux = tuple(
        fid.value
        for fid in AUX_FINGERS_ALL
        if (slot := fingers.get(fid)) is not None and (slot.holding_id is not None or slot.last_time == t)
    )
    return (state.last_hands_window, active_holds, active_aux, _floor(l1.nx * 2.0), _floor(r1.nx * 2.0))


def _reconstruct_path(
    state: _BeamState,
    mode: SolverMode,
    rank: int,
    data: ChartPlayableData,
    player_strategy: PlayerStrategy | None = None,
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
    attached_map = data.attached_children
    dual_pinch_ids = data.dual_arc_pinch_ids

    has_cross_slice_child = False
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
                _L1 if aux_f == _L0 else _R1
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
            if used_mf and concurrent < 2:
                concurrent = 2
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
            children = attached_map.get(obj.obj_id)
            if children:
                for ch in children:
                    if ch.timing != obj.timing:
                        has_cross_slice_child = True
                    ch_na = NoteAssignment(
                        note_id=ch.obj_id,
                        note_kind=ch.kind,
                        source_line=ch.source_line,
                        timing=ch.timing,
                        end_timing=ch.end_timing,
                        nx=ch.nx,
                        ny=ch.ny,
                        end_nx=ch.end_nx,
                        end_ny=ch.end_ny,
                        finger=fid,
                        hand=_FINGER_HAND[fid],
                        is_multifinger=used_mf,
                        concurrent_fingers=concurrent,
                        is_crosshand=is_cross,
                        crosshand_depth=round(cross_depth, 4),
                        finger_velocity=round(vel, 3),
                        is_alternating=is_alt,
                        is_ambiguous=(mode == SolverMode.CHARTER and ch.obj_id in dual_pinch_ids),
                        arc_color=ch.arc_color,
                        chain_id=ch.chain_id,
                        cost=CostBreakdown(),
                    )
                    assignments[ch.obj_id] = ch_na
                    ordered.append(ch_na)

    if has_cross_slice_child:
        ordered.sort(key=lambda na: (na.timing, na.nx, na.ny, na.note_id))

    return SolvedPath(
        mode=mode,
        rank=rank,
        total_cost=round(state.total_cost, 4),
        ergonomic_cost=round(state.ergonomic_cost, 4),
        player_strategy=player_strategy,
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
    child_to_head = data.child_to_head
    attached_map = data.attached_children

    slices: list[list[NoteAssignment]] = []
    for na in ordered:
        if na.note_id in child_to_head:
            continue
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

    rb_ids: set[str] = set(data.dual_arc_pinch_ids)

    # 1. Near-equal Top-K Charter paths (zero extra arc-color violations)
    p1_color_pen = sum(x.cost.arc_color for x in ordered)
    for p_alt in results[1:]:
        diffs = [
            na for na in ordered
            if na.note_id not in child_to_head
            and (ana := p_alt.assignments.get(na.note_id)) is not None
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
    for idx, sl in enumerate(slices):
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
                lo, hi = (a, b) if a.ny <= b.ny else (b, a)
                posture_established = False
                if lo.ny <= 0.35 and hi.ny >= 0.60:
                    hi_prev: tuple[int, float] | None = None
                    lo_prev: tuple[int, float] | None = None
                    for prev_k in range(idx - 1, -1, -1):
                        psl = slices[prev_k]
                        if t - psl[0].timing > 900 and all(t - pna.end_timing > 220 for pna in psl):
                            if t - psl[0].timing > 4000:
                                break
                            continue
                        for pna in psl:
                            if pna.note_id in cur_ids or pna.end_timing > t or t - pna.end_timing > 220:
                                continue
                            if pna.hand == hi.hand and (hi_prev is None or pna.end_timing > hi_prev[0]):
                                hi_prev = (pna.end_timing, pna.end_ny)
                            elif pna.hand == lo.hand and (lo_prev is None or pna.end_timing > lo_prev[0]):
                                lo_prev = (pna.end_timing, pna.end_ny)
                    if (
                        hi_prev is not None
                        and hi_prev[1] >= 0.60
                        and lo_prev is not None
                        and lo_prev[1] <= 0.35
                    ):
                        posture_established = True
                    elif idx + 1 < len(slices):
                        nsl = slices[idx + 1]
                        if nsl[0].timing - t <= 220:
                            has_locked_sky = any(_is_color_locked(x) and x.ny >= 0.60 for x in nsl)
                            has_low = any(x.ny <= 0.35 for x in nsl)
                            if has_locked_sky and has_low:
                                posture_established = True
                if not posture_established:
                    rb_ids.add(a.note_id)
                    rb_ids.add(b.note_id)

    # 2b. Symmetric dual high arcs (L1 left, R1 right) + centered low thumb note (L0/R0 either hand valid)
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
                    na.finger in _THUMB_FINGERS
                    and abs(na.nx) <= 0.18
                    and na.ny <= 0.45
                    and not _is_color_locked(na)
                ):
                    rb_ids.add(na.note_id)

    # 2c. Symmetric equidistant 2-hit single notes sandwiched between 2-note chords
    n_sl = len(slices)
    for idx in range(1, n_sl - 2):
        prev_sl = slices[idx - 1]
        sl_a = slices[idx]
        sl_b = slices[idx + 1]
        next_sl = slices[idx + 2]
        if len(prev_sl) != 2 or len(sl_a) != 1 or len(sl_b) != 1 or len(next_sl) != 2:
            continue
        a, b = sl_a[0], sl_b[0]
        if a.hand == b.hand or a.is_multifinger or b.is_multifinger:
            continue
        if _is_color_locked(a) or _is_color_locked(b):
            continue
        if abs(a.nx - b.nx) > 0.05 or abs(a.ny - b.ny) > 0.15:
            continue
        if not (0 < b.timing - a.timing <= 140):
            continue
        if not (0 < a.timing - prev_sl[0].timing <= 140 and 0 < next_sl[0].timing - b.timing <= 140):
            continue
        if _has_active_lock(a.timing, {a.note_id}) or _has_active_lock(b.timing, {b.note_id}):
            continue
        p_lo, p_hi = min(x.nx for x in prev_sl), max(x.nx for x in prev_sl)
        n_lo, n_hi = min(x.nx for x in next_sl), max(x.nx for x in next_sl)
        if abs(abs(a.nx - p_lo) - abs(p_hi - a.nx)) <= 0.15 and abs(abs(b.nx - n_lo) - abs(n_hi - b.nx)) <= 0.15:
            rb_ids.add(a.note_id)
            rb_ids.add(b.note_id)

    # 3. Counterfactually verified free-hand centered notes / sub-phrases (|nx| <= 0.22)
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
                    sub_att, sub_c2h, sub_dual = _compute_colocated_clusters(
                        sub_slices, sub_chains, chart.timing_groups
                    )
                    sub_stacked = _detect_same_side_stacked_arcs(sub_slices)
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
                        attached_children=sub_att,
                        child_to_head=sub_c2h,
                        dual_arc_pinch_ids=sub_dual,
                        same_side_stacked_arc_pairs=sub_stacked,
                        pre_4key_ground_hold_ids=data.pre_4key_ground_hold_ids & sub_ids,
                        oscillating_arc_ids=data.oscillating_arc_ids & set(sub_chains.keys()),
                        four_key_pinch_slice_timings={
                            tt for tt in data.four_key_pinch_slice_timings if w0 <= tt <= w1
                        },
                        moderate_jack_column_ids=data.moderate_jack_column_ids & sub_ids,
                        anchored_jack_column_hand={
                            k: v for k, v in data.anchored_jack_column_hand.items() if k in sub_ids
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

    # Propagate head ambiguity to stacked non-dual-pinch duplicate children
    for head_id in list(rb_ids):
        for ch in attached_map.get(head_id, ()):
            if ch.kind == p1.assignments[head_id].note_kind:
                rb_ids.add(ch.obj_id)

    if rb_ids:
        for path in results:
            for na in path.ordered_assignments:
                if na.note_id in rb_ids:
                    na.is_ambiguous = True


def _generate_multifinger_combos(
    items: list[PlayableObject],
    available_fingers: list[FingerId],
    tail_locked: set[FingerId],
    rel_set: frozenset[FingerId],
    freed_prims: tuple[FingerId, ...],
    forced: dict[str, FingerId],
    mode: SolverMode,
    *,
    max_combos: int = 16,
    same_side_stacked_arc_pairs: dict[str, tuple[str, HandSide]] | None = None,
) -> list[tuple[FingerId, ...]]:
    """Anatomically pruned backtracking generator for 3+ note simultaneous chords."""
    n = len(items)
    eff_ys = [max(o.ny, o.end_ny) if o.kind == "arc_chain" else o.ny for o in items]
    has_sky = any(ey >= 0.60 for ey in eff_ys)
    dom_limit = 6 if n >= 4 else 8
    freed_set = set(freed_prims)

    domains: list[list[tuple[float, FingerId]]] = []
    for o, eff_y in zip(items, eff_ys):
        req = forced.get(o.obj_id)
        if req is not None:
            domains.append([(0.0, req)])
            continue
        stacked_info = same_side_stacked_arc_pairs.get(o.obj_id) if same_side_stacked_arc_pairs else None
        cands: list[tuple[float, FingerId]] = []
        for f in available_fingers:
            if f in tail_locked and f not in rel_set and f not in freed_set and o.kind != "arc_chain":
                continue
            r = f.role_index
            h = _FINGER_HAND[f]
            score = 0.0
            is_stacked_thumb = stacked_info is not None and f == (_R0 if stacked_info[1] == _HR else _L0)
            if o.kind == "arc_chain" and o.arc_color in (0, 1) and not is_stacked_thumb:
                exp_h = _HL if o.arc_color == 0 else _HR
                if h != exp_h:
                    score += 200.0 if mode == SolverMode.CHARTER else 6.0
            if is_stacked_thumb:
                score += 0.0
            elif eff_y >= 0.60:
                score += 0.0 if r == 1 else (2.5 if r == 2 else (6.5 if r == 3 else 10.0))
            elif eff_y <= 0.35:
                if has_sky:
                    score += 0.0 if r == 0 else (2.5 if r == 1 else (5.5 if r == 2 else 8.5))
                else:
                    score += 0.0 if r == 1 else (1.5 if r == 0 else (4.5 if r == 2 else 7.5))
            else:
                score += 0.0 if r == 1 else (2.0 if r == 2 else (3.5 if r == 0 else 7.0))
            if mode == SolverMode.CHARTER and has_sky and r in (2, 3):
                score += 25.0
            if (h == _HL and o.nx > 0.15) or (h == _HR and o.nx < -0.15):
                score += abs(o.nx) * 4.5
            if f in freed_set and eff_y >= 0.60:
                score -= 2.0
            cands.append((score, f))
        cands.sort(key=lambda x: x[0])
        domains.append(cands[:dom_limit])

    def _run_search(prune_thresh: float | None) -> list[tuple[float, tuple[FingerId, ...]]]:
        found: list[tuple[float, tuple[FingerId, ...]]] = []
        used: set[FingerId] = set()
        chosen: list[FingerId] = [FingerId.L1] * n
        order = sorted(range(n), key=lambda idx: len(domains[idx]))
        visits = 0
        max_visits = 600 if n >= 4 else 1200

        def dfs(pos: int, acc_cost: float) -> None:
            nonlocal visits
            if visits >= max_visits:
                return
            if pos == n:
                found.append((acc_cost, tuple(chosen)))
                return
            oi = order[pos]
            obj_i = items[oi]
            for base_sc, f in domains[oi]:
                if f in used:
                    continue
                visits += 1
                pair_pen = 0.0
                hf = _FINGER_HAND[f]
                pruned = False
                for p_pos in range(pos):
                    oj = order[p_pos]
                    fj = chosen[oj]
                    if _FINGER_HAND[fj] == hf:
                        obj_j = items[oj]
                        yi = obj_i.ny
                        yj = obj_j.ny
                        if _FINGER_IS_PRIMARY[f] and fj in _THUMB_FINGERS and obj_i.kind == "arc_chain" and obj_i.ny < 0.60 and obj_i.end_ny >= 0.60:
                            yi = max(obj_i.ny, min(obj_i.end_ny, 1.05))
                        if _FINGER_IS_PRIMARY[fj] and f in _THUMB_FINGERS and obj_j.kind == "arc_chain" and obj_j.ny < 0.60 and obj_j.end_ny >= 0.60:
                            yj = max(obj_j.ny, min(obj_j.end_ny, 1.05))
                        sc = evaluate_same_hand_pair(
                            hf,
                            f,
                            (obj_i.nx, yi),
                            fj,
                            (obj_j.nx, yj),
                            simultaneous=True,
                            dt_ms=0,
                            weight=1.0,
                        )
                        pair_pen += sc
                        if prune_thresh is not None and pair_pen > prune_thresh:
                            pruned = True
                            break
                if pruned:
                    continue
                used.add(f)
                chosen[oi] = f
                dfs(pos + 1, acc_cost + base_sc + pair_pen)
                used.remove(f)
                if visits >= max_visits:
                    return

        dfs(0, 0.0)
        return found

    results = _run_search(30.0)
    if not results:
        results = _run_search(None)
    results.sort(key=lambda x: x[0])
    out: list[tuple[FingerId, ...]] = []
    seen: set[tuple[FingerId, ...]] = set()
    for _, perm in results:
        if perm in seen:
            continue
        seen.add(perm)
        out.append(perm)
        if len(out) >= max_combos:
            break
    return out


def solve_handing(
    chart: AffChart,
    *,
    mode: SolverMode = SolverMode.CHARTER,
    device: DeviceProfile = DeviceProfile.TABLET_INDEX,
    player_strategy: PlayerStrategy = PlayerStrategy.BALANCED,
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
        return [
            SolvedPath(
                mode=mode,
                rank=1,
                total_cost=0.0,
                ergonomic_cost=0.0,
                player_strategy=(player_strategy if mode == SolverMode.PLAYER else None),
            )
        ]

    eff_strategy = player_strategy if mode == SolverMode.PLAYER else None
    weights = get_solver_weights(mode, device, player_strategy)
    beam: list[_BeamState] = [_make_initial_state()]
    forced: dict[str, FingerId] = {}
    if forced_assignments:
        for oid, fid in forced_assignments.items():
            forced[data.child_to_head.get(oid, oid)] = fid
    prev_slice_t = data.slices[0].timing - 120
    max_per_key = 2 if top_k > 1 else 1
    allow_tactical_mf = mode == SolverMode.PLAYER and device == DeviceProfile.TABLET_INDEX and not forced
    has_mines = bool(data.mines)

    for sl in data.slices:
        t = sl.timing
        next_states: list[_BeamState] = []

        effective_new = sl.effective_items if sl.new_items else []
        if not effective_new:
            # Checkpoint slice (or slice whose items were all attached to an earlier active carrier)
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
            new_items = effective_new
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
                        is_pre_4k = item0.obj_id in data.pre_4key_ground_hold_ids
                        if (item0.kind != "arc_chain" or is_pre_4k) and item0.ny <= 0.35:
                            s_l1_bf = state.fingers[_L1]
                            s_r1_bf = state.fingers[_R1]
                            l_sky_recent = s_l1_bf.last_onset > -5000 and 0 < (t - s_l1_bf.last_onset) < 140 and s_l1_bf.ny >= 0.60
                            r_sky_recent = s_r1_bf.last_onset > -5000 and 0 < (t - s_r1_bf.last_onset) < 140 and s_r1_bf.ny >= 0.60
                            if is_pre_4k or allow_tactical_mf:
                                allow_l0 = (
                                    (item0.arc_color != 1)
                                    if (is_pre_4k and item0.kind == "arc_chain")
                                    else ((item0.nx <= 0.15 if is_pre_4k else item0.nx <= 0.50) and (is_pre_4k or l_sky_recent))
                                )
                                allow_r0 = (
                                    (item0.arc_color != 0)
                                    if (is_pre_4k and item0.kind == "arc_chain")
                                    else ((item0.nx >= -0.15 if is_pre_4k else item0.nx >= -0.50) and (is_pre_4k or r_sky_recent))
                                )
                                if allow_l0:
                                    next_states.append(
                                        _score_and_advance(
                                            state,
                                            sl,
                                            ((item0, _L0),),
                                            _EMPTY_FROZENSET,
                                            data,
                                            chart,
                                            weights,
                                            mode,
                                            used_multifinger=not is_pre_4k,
                                            concurrent_count=1 if is_pre_4k else 2,
                                            prev_slice_t=prev_slice_t,
                                        )
                                    )
                                if allow_r0:
                                    next_states.append(
                                        _score_and_advance(
                                            state,
                                            sl,
                                            ((item0, _R0),),
                                            _EMPTY_FROZENSET,
                                            data,
                                            chart,
                                            weights,
                                            mode,
                                            used_multifinger=not is_pre_4k,
                                            concurrent_count=1 if is_pre_4k else 2,
                                            prev_slice_t=prev_slice_t,
                                        )
                                    )
                        if allow_tactical_mf and item0.kind != "arc_chain":
                            if (t - state.last_onset_time) < 135:
                                if item0.nx <= 0.35:
                                    next_states.append(
                                        _score_and_advance(
                                            state,
                                            sl,
                                            ((item0, _L2),),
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
                                if item0.nx >= -0.35:
                                    next_states.append(
                                        _score_and_advance(
                                            state,
                                            sl,
                                            ((item0, _R2),),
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

                    if n_new == 1 and not forced and len(free_primary) >= 1:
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
                        if (
                            mode == SolverMode.PLAYER
                            and weights.strict_crosshand
                            and len(eff_strict_busy) == 1
                            and len(free_primary) == 1
                            and not rel_set
                        ):
                            busy_prim = next(iter(eff_strict_busy))
                            free_prim = free_primary[0]
                            if busy_prim in (_L1, _R1):
                                bslot = state.fingers[busy_prim]
                                fslot = state.fingers[free_prim]
                                if (
                                    bslot.holding_kind == "hold"
                                    and bslot.ny < 0.15
                                    and (t - bslot.holding_start) >= 500
                                    and (bslot.holding_end - t) >= 800
                                    and (t - fslot.last_time) >= 450
                                    and item0.is_long
                                    and (item0.end_timing - item0.timing) >= 800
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
                        if len(free_primary) == 1 and not rel_set and max(item0.ny, item0.end_ny) >= 0.60:
                            busy_prim = _R1 if free_primary[0] == _L1 else _L1
                            aux_th = _R0 if busy_prim == _R1 else _L0
                            if busy_prim in eff_strict_busy and aux_th not in eff_busy:
                                bslot = state.fingers.get(busy_prim)
                                if (
                                    bslot is not None
                                    and bslot.holding_kind == "hold"
                                    and bslot.ny < 0.15
                                    and (t - bslot.holding_start) >= 120
                                    and abs(item0.nx - bslot.nx) <= 1.65
                                    and ((busy_prim == _L1 and item0.nx <= 0.35) or (busy_prim == _R1 and item0.nx >= -0.35))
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
                                            used_multifinger=True,
                                            concurrent_count=concurrent,
                                            prev_slice_t=prev_slice_t,
                                            thumb_takeovers=((busy_prim, aux_th),),
                                        )
                                    )
                        is_pre_4k = item0.obj_id in data.pre_4key_ground_hold_ids
                        if not rel_set and (item0.kind != "arc_chain" or is_pre_4k) and item0.ny <= 0.35:
                            if is_pre_4k or allow_tactical_mf:
                                for aux_f, sib_prim in ((_L0, _L1), (_R0, _R1)):
                                    if aux_f in eff_busy:
                                        continue
                                    if is_pre_4k and item0.kind == "arc_chain":
                                        in_zone = (
                                            (aux_f == _L0 and item0.arc_color != 1)
                                            or (aux_f == _R0 and item0.arc_color != 0)
                                        )
                                    else:
                                        in_zone = (
                                            (aux_f == _L0 and (item0.nx <= 0.15 if is_pre_4k else item0.nx <= 0.50))
                                            or (aux_f == _R0 and (item0.nx >= -0.15 if is_pre_4k else item0.nx >= -0.50))
                                        )
                                    if not in_zone:
                                        continue
                                    sib_s = state.fingers.get(sib_prim)
                                    sib_sky_ctx = sib_s is not None and (
                                        (sib_s.holding_id is not None and sib_s.holding_end > t + 3 and sib_s.ny >= 0.60)
                                        or (sib_s.last_onset > -5000 and 0 < (t - sib_s.last_onset) < 140 and sib_s.ny >= 0.60)
                                    )
                                    if is_pre_4k or sib_sky_ctx:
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
                                                used_multifinger=not is_pre_4k,
                                                concurrent_count=concurrent if is_pre_4k else max(2, concurrent),
                                                prev_slice_t=prev_slice_t,
                                            )
                                        )
                        if allow_tactical_mf and not rel_set and item0.kind != "arc_chain":
                            if (t - state.last_onset_time) < 135:
                                for aux_f in (_L2, _R2):
                                    if aux_f not in eff_busy and (
                                        (aux_f == _L2 and item0.nx <= 0.35)
                                        or (aux_f == _R2 and item0.nx >= -0.35)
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

                    seen_combos: set[tuple[FingerId, ...]] = set()
                    combo_tasks: list[tuple[tuple[FingerId, ...], bool]] = []

                    def _add_combo(perm: tuple[FingerId, ...], is_mf: bool) -> None:
                        if perm in seen_combos:
                            return
                        if tail_locked_fingers:
                            for obj, fid in zip(new_items, perm):
                                if fid in tail_locked_fingers and fid not in rel_set and obj.kind != "arc_chain":
                                    return
                        if forced:
                            for obj, fid in zip(new_items, perm):
                                req = forced.get(obj.obj_id)
                                if req is not None and fid != req:
                                    return
                        seen_combos.add(perm)
                        combo_tasks.append((perm, is_mf))

                    if n_new <= len(free_primary):
                        for perm in itertools.permutations(free_primary, n_new):
                            _add_combo(perm, False)
                        # Anatomically valid same-hand 2-finger pinch options for 2-note chords
                        if n_new == 2:
                            o0, o1 = new_items[0], new_items[1]
                            low_i, high_i = (0, 1) if o0.ny <= o1.ny else (1, 0)
                            lo_o, hi_o = new_items[low_i], new_items[high_i]
                            has_ground_arc = (
                                (lo_o.kind == "arc_chain" and lo_o.arc_color in (0, 1) and lo_o.ny <= 0.35)
                            )
                            # 1. Thumb + Index (L0+L1 or R0+R1)
                            if (
                                lo_o.ny <= 0.35
                                and hi_o.ny >= 0.60
                                and (
                                    allow_tactical_mf
                                    or device == DeviceProfile.TABLET_INDEX
                                    or len(eff_busy) >= 1
                                    or has_ground_arc
                                )
                            ):
                                for h_side, f_th, f_ix in ((_HL, _L0, _L1), (_HR, _R0, _R1)):
                                    if f_th not in eff_busy and f_ix not in eff_busy:
                                        if is_valid_same_hand_pinch(h_side, (lo_o.nx, lo_o.ny), (hi_o.nx, hi_o.ny), "thumb_index"):
                                            p_arr = [f_ix, f_ix]
                                            p_arr[low_i] = f_th
                                            p_arr[high_i] = f_ix
                                            _add_combo((p_arr[0], p_arr[1]), True)
                            # 1b. Direct thumb start on pre-4-key ground holds or ground-plane arcs
                            if (
                                not rel_set
                                and o0.ny <= 0.35
                                and o1.ny <= 0.35
                                and o0.obj_id in data.pre_4key_ground_hold_ids
                                and o1.obj_id in data.pre_4key_ground_hold_ids
                                and _L0 not in eff_busy
                                and _R0 not in eff_busy
                            ):
                                if o0.kind == "arc_chain" or o1.kind == "arc_chain":
                                    if o0.arc_color != 1 and o1.arc_color != 0:
                                        _add_combo((_L0, _R0), False)
                                    if o0.arc_color != 0 and o1.arc_color != 1:
                                        _add_combo((_R0, _L0), False)
                                elif o0.ny < 0.15 and o1.ny < 0.15 and o0.nx < 0.0 and o1.nx > 0.0:
                                    _add_combo((_L0, _R0), False)
                            # 1c. All-ground 4-hold outer lanes using middle fingers (L2/R2) when thumbs hold inner lanes
                            if (
                                len(eff_busy) >= 2
                                and all(o.ny <= 0.35 for o in new_items)
                                and (_L0 in eff_busy or _R0 in eff_busy)
                            ):
                                if _L2 not in eff_busy and _R2 not in eff_busy:
                                    _add_combo((_L2, _R2), True)
                                if _L2 not in eff_busy and _R1 not in eff_busy:
                                    _add_combo((_L2, _R1), True)
                                if _L1 not in eff_busy and _R2 not in eff_busy:
                                    _add_combo((_L1, _R2), True)
                                # Also allow L0->L1 / R0->R1 thumb-to-index handover on inner holds to free L2/R2 for outer holds
                                if not rel_set and not forced and _L2 not in eff_busy and _R2 not in eff_busy:
                                    th_to_ix: list[tuple[FingerId, FingerId]] = []
                                    for th_f, ix_f in ((_L0, _L1), (_R0, _R1)):
                                        if th_f in eff_strict_busy and ix_f not in eff_busy:
                                            th_s = state.fingers.get(th_f)
                                            ix_s = state.fingers.get(ix_f)
                                            if (
                                                th_s is not None
                                                and th_s.holding_kind == "hold"
                                                and th_s.ny < 0.15
                                                and (t - th_s.holding_start) >= 120
                                                and (ix_s is None or (t - ix_s.last_time) >= 100)
                                            ):
                                                th_to_ix.append((th_f, ix_f))
                                    if th_to_ix:
                                        next_states.append(
                                            _score_and_advance(
                                                state,
                                                sl,
                                                ((o0, _L2), (o1, _R2)),
                                                rel_set,
                                                data,
                                                chart,
                                                weights,
                                                mode,
                                                used_multifinger=True,
                                                concurrent_count=concurrent,
                                                prev_slice_t=prev_slice_t,
                                                thumb_takeovers=tuple(th_to_ix),
                                            )
                                        )
                            # 2. Index + Middle (L1+L2 or R1+R2) in Player mode
                            if allow_tactical_mf and abs(o1.ny - o0.ny) >= 0.50:
                                for h_side, f_ix, f_md in ((_HL, _L1, _L2), (_HR, _R1, _R2)):
                                    if f_ix not in eff_busy and f_md not in eff_busy:
                                        if is_valid_same_hand_pinch(h_side, (lo_o.nx, lo_o.ny), (hi_o.nx, hi_o.ny), "index_middle"):
                                            p_arr = [f_ix, f_ix]
                                            p_arr[low_i] = f_ix
                                            p_arr[high_i] = f_md
                                            _add_combo((p_arr[0], p_arr[1]), True)
                            # 3. Same-plane side-by-side Index + Middle in Player mode
                            elif allow_tactical_mf and 0.50 <= (o1.nx - o0.nx) <= 1.55:
                                if _L2 not in eff_busy and _L1 not in eff_busy and o1.nx <= 0.25:
                                    _add_combo((_L2, _L1), True)
                                if _R1 not in eff_busy and _R2 not in eff_busy and o0.nx >= -0.25:
                                    _add_combo((_R1, _R2), True)
                            # 3b. Outer middle-finger & same-hand index+ring ground chords in Player mode
                            if allow_tactical_mf and all(o.ny <= 0.35 for o in new_items):
                                if (o1.nx - o0.nx) >= 1.50:
                                    if _L2 not in eff_busy and _R2 not in eff_busy:
                                        _add_combo((_L2, _R2), True)
                                    if _L2 not in eff_busy and _R1 not in eff_busy:
                                        _add_combo((_L2, _R1), True)
                                    if _L1 not in eff_busy and _R2 not in eff_busy:
                                        _add_combo((_L1, _R2), True)
                                if 1.70 <= (o1.nx - o0.nx) <= 2.20 and abs(o1.ny - o0.ny) <= 0.25:
                                    if _L3 not in eff_busy and _L1 not in eff_busy and o1.nx <= 0.60:
                                        _add_combo((_L3, _L1), True)
                                    if _R1 not in eff_busy and _R3 not in eff_busy and o0.nx >= -0.60:
                                        _add_combo((_R1, _R3), True)
                            # 4. Two-note chord continuing an Index -> Middle roll (e.g. R1 -> (L1, R2))
                            if allow_tactical_mf:
                                s_r1_now = state.fingers.get(_R1)
                                if (
                                    _L1 not in eff_busy
                                    and _R2 not in eff_busy
                                    and s_r1_now is not None
                                    and s_r1_now.last_onset > -5000
                                    and 0 < (t - s_r1_now.last_onset) < 130
                                ):
                                    if 0.35 <= (o1.nx - s_r1_now.nx) <= 1.65:
                                        _add_combo((_L1, _R2), True)
                                    if 0.35 <= (o0.nx - s_r1_now.nx) <= 1.65:
                                        _add_combo((_R2, _L1), True)
                                s_l1_now = state.fingers.get(_L1)
                                if (
                                    _R1 not in eff_busy
                                    and _L2 not in eff_busy
                                    and s_l1_now is not None
                                    and s_l1_now.last_onset > -5000
                                    and 0 < (t - s_l1_now.last_onset) < 130
                                ):
                                    if 0.35 <= (s_l1_now.nx - o0.nx) <= 1.65:
                                        _add_combo((_L2, _R1), True)
                                    if 0.35 <= (s_l1_now.nx - o1.nx) <= 1.65:
                                        _add_combo((_R1, _L2), True)
                        used_mf = False
                    elif tail_locked_fingers and any(o.kind == "arc_chain" for o in new_items):
                        free_for_arc = [f for f in PRIMARY_FINGERS if f not in eff_strict_busy]
                        if n_new <= len(free_for_arc):
                            used_mf = False
                            for perm in itertools.permutations(free_for_arc, n_new):
                                _add_combo(perm, False)
                        else:
                            used_mf = True
                            avail = [f for f in (PRIMARY_FINGERS + AUX_FINGERS_ALL) if f not in eff_strict_busy]
                            for perm in _generate_multifinger_combos(
                                new_items, avail, tail_locked_fingers, rel_set, (), forced, mode,
                                max_combos=(16 if n_new >= 4 else 24),
                                same_side_stacked_arc_pairs=data.same_side_stacked_arc_pairs,
                            ):
                                _add_combo(perm, True)
                    else:
                        used_mf = True
                        avail = [f for f in (PRIMARY_FINGERS + AUX_FINGERS_ALL) if f not in eff_busy]
                        if len(avail) < n_new:
                            avail = list(PRIMARY_FINGERS + AUX_FINGERS_ALL)
                        for perm in _generate_multifinger_combos(
                            new_items, avail, tail_locked_fingers, rel_set, (), forced, mode,
                            max_combos=(16 if n_new >= 4 else 24),
                            same_side_stacked_arc_pairs=data.same_side_stacked_arc_pairs,
                        ):
                            _add_combo(perm, True)

                    for perm, is_mf_combo in combo_tasks:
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
                                used_multifinger=is_mf_combo,
                                concurrent_count=concurrent,
                                prev_slice_t=prev_slice_t,
                            )
                        )

                    if used_mf and n_new > len(free_primary) and any(max(o.ny, o.end_ny) >= 0.60 for o in new_items):
                        deficit_tk = n_new - len(free_primary)
                        eligible_takeovers: list[tuple[FingerId, FingerId]] = []
                        for prim_f, aux_f in ((_L1, _L0), (_R1, _R0)):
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
                                avail_tk = list(free_primary) + list(freed_prims) + [
                                    f for f in AUX_FINGERS_ALL if f not in eff_busy and f not in used_aux
                                ]
                                tk_perms = _generate_multifinger_combos(
                                    new_items,
                                    avail_tk,
                                    tail_locked_fingers,
                                    rel_set,
                                    freed_prims,
                                    forced,
                                    mode,
                                    max_combos=12,
                                    same_side_stacked_arc_pairs=data.same_side_stacked_arc_pairs,
                                )
                                for perm in tk_perms:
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
            fallback_items = sl.effective_items if sl.effective_items else sl.new_items
            for state in beam:
                busy_fingers = {
                    fid
                    for fid, slot in state.fingers.items()
                    if slot.holding_id is not None and slot.holding_end > t + 3
                }
                free_primary = [f for f in PRIMARY_FINGERS if f not in busy_fingers]
                pool = free_primary if len(fallback_items) <= len(free_primary) else list(PRIMARY_FINGERS + AUX_FINGERS_ALL)
                pool = [f for f in pool if f not in busy_fingers][: len(fallback_items)]
                combo = tuple(zip(fallback_items, pool))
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
                        concurrent_count=len(busy_fingers) + len(fallback_items),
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
        path = _reconstruct_path(st, mode, len(results) + 1, data, player_strategy=eff_strategy)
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
