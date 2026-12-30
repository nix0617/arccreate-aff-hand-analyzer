"""Charter audit diagnostics and local What-If counterfactual suggestion engine."""

from __future__ import annotations

import re

from aff_hand_analyzer.geometry import BeatGrid
from aff_hand_analyzer.models import (
    AffChart,
    ArcChain,
    AuditIssue,
    CostBreakdown,
    DeviceProfile,
    FingerId,
    HandSide,
    IssueCategory,
    IssueSeverity,
    NoteAssignment,
    SolvedPath,
    SolverMode,
    Suggestion,
)
from aff_hand_analyzer.solver import ChartPlayableData, extract_playable_data, solve_handing

_ARC_COLOR_RE = re.compile(
    r"^(arc\(\s*[^,]+,\s*[^,]+,\s*[^,]+,\s*[^,]+,\s*[^,]+,\s*[^,]+,\s*[^,]+,\s*)(\d+)(\s*,.*)$"
)
_HOLD_RE = re.compile(r"^(hold\(\s*[^,]+,\s*)([^,]+)(\s*,.*)$")
_TAP_RE = re.compile(r"^(\(\s*[^,]+,\s*)([^)]+)(\)\s*;?.*)$")


def _format_lane(lane: float) -> str:
    if abs(lane - round(lane)) < 1e-6:
        return str(int(round(lane)))
    return f"{lane:.2f}"


def _format_arc_color_snippet(raw_line: str | None, new_color: int) -> str | None:
    if not raw_line:
        return None
    m = _ARC_COLOR_RE.match(raw_line.strip())
    if not m:
        return None
    return f"{m.group(1)}{new_color}{m.group(3)}"


def _format_hold_trim_snippet(raw_line: str | None, new_end: int) -> str | None:
    if not raw_line:
        return None
    m = _HOLD_RE.match(raw_line.strip())
    if not m:
        return None
    return f"{m.group(1)}{new_end}{m.group(3)}"


def _format_tap_lane_snippet(raw_line: str | None, new_lane: float) -> str | None:
    if not raw_line:
        return None
    m = _TAP_RE.match(raw_line.strip())
    if not m:
        return None
    return f"{m.group(1)}{_format_lane(new_lane)}{m.group(3)}"


def _get_raw_line(chart: AffChart, line_num: int) -> str | None:
    if 1 <= line_num <= len(chart.raw_lines):
        return chart.raw_lines[line_num - 1].strip()
    return None


def _color_label_zh(color: int) -> str:
    if color == 0:
        return "藍蛇 (0)"
    if color == 1:
        return "紅蛇 (1)"
    if color == 2:
        return "綠蛇 (2)"
    return f"自訂色蛇 ({color})"


def _merge_flag_events(
    raw_flags: list[tuple[IssueCategory, IssueSeverity, int, int, str, int, CostBreakdown, str]],
    beat_grid: BeatGrid,
    *,
    merge_gap_ms: int = 250,
) -> list[AuditIssue]:
    """Merge adjacent flags of the same category within merge_gap_ms into clean AuditIssues."""
    if not raw_flags:
        return []
    raw_flags.sort(key=lambda x: (x[0].value, x[2], x[3]))

    sev_rank = {IssueSeverity.INFO: 0, IssueSeverity.WARNING: 1, IssueSeverity.ERROR: 2}
    merged: list[dict] = []

    for cat, sev, start_t, end_t, nid, line_no, cb, msg in raw_flags:
        if (
            merged
            and merged[-1]["cat"] == cat
            and start_t <= merged[-1]["end_t"] + merge_gap_ms
            and cat != IssueCategory.JUDGEMENT_MODIFIER_NOTICE
        ):
            cur = merged[-1]
            cur["end_t"] = max(cur["end_t"], end_t)
            if sev_rank[sev] > sev_rank[cur["sev"]]:
                cur["sev"] = sev
            if nid and nid not in cur["note_ids"]:
                cur["note_ids"].append(nid)
            if line_no > 0 and line_no not in cur["lines"]:
                cur["lines"].append(line_no)
            if cb.total > cur["cost_spike"]:
                cur["cost_spike"] = cb.total
                cur["msg"] = msg
                cur["cb"] = cb
        else:
            merged.append(
                {
                    "cat": cat,
                    "sev": sev,
                    "start_t": start_t,
                    "end_t": end_t,
                    "note_ids": [nid] if nid else [],
                    "lines": [line_no] if line_no > 0 else [],
                    "cost_spike": cb.total,
                    "cb": cb,
                    "msg": msg,
                }
            )

    merged.sort(key=lambda d: (d["start_t"], -sev_rank[d["sev"]], d["cat"].value))
    issues: list[AuditIssue] = []
    for idx, d in enumerate(merged, start=1):
        issues.append(
            AuditIssue(
                issue_id=f"issue_{idx:03d}_{d['cat'].value.lower()}",
                severity=d["sev"],
                category=d["cat"],
                start_timing=d["start_t"],
                end_timing=d["end_t"],
                bar_beat_label=beat_grid.format_bar_beat(d["start_t"]),
                note_ids=d["note_ids"],
                line_numbers=sorted(d["lines"]),
                cost_spike=round(d["cost_spike"], 2),
                cost_breakdown=d["cb"],
                message_zh=d["msg"],
            )
        )
    return issues


def _extract_local_subchart(
    chart: AffChart,
    data: ChartPlayableData,
    win_start: int,
    win_end: int,
) -> AffChart:
    """Slice chart around [win_start, win_end], keeping overlapping holds and full connected arc chains."""
    # Find chains overlapping window
    keep_arc_ids: set[str] = set()
    for ch in data.chains.values():
        if ch.end_timing >= win_start and ch.start_timing <= win_end:
            keep_arc_ids.update(ch.segment_ids)

    sub_arcs = [
        a.model_copy(deep=True)
        for a in chart.arcs
        if a.note_id in keep_arc_ids or (a.end_timing >= win_start and a.timing <= win_end)
    ]
    # Keep only arctaps inside window on trace arcs
    for a in sub_arcs:
        if a.is_trace:
            a.arctaps = [at for at in a.arctaps if win_start <= at.timing <= win_end]

    sub_taps = [t.model_copy() for t in chart.taps if win_start <= t.timing <= win_end]
    sub_holds = [
        h.model_copy()
        for h in chart.holds
        if h.end_timing >= win_start and h.timing <= win_end
    ]
    # Preserve timing events at or before win_end
    sub_timings = [ev.model_copy() for ev in chart.timings if ev.timing <= win_end]
    if not sub_timings and chart.timings:
        sub_timings = [chart.timings[0].model_copy()]

    return AffChart(
        audio_offset=chart.audio_offset,
        timing_point_density_factor=chart.timing_point_density_factor,
        timing_groups={gid: grp.model_copy(deep=True) for gid, grp in chart.timing_groups.items()},
        timings=sub_timings,
        taps=sub_taps,
        holds=sub_holds,
        arcs=sub_arcs,
        raw_lines=chart.raw_lines,
        source_path=chart.source_path,
    )


_FINGER_ROLE_ZH: dict[FingerId, str] = {
    FingerId.L0: "L0 左大拇指",
    FingerId.R0: "R0 右大拇指",
    FingerId.L1: "L1 左食指",
    FingerId.R1: "R1 右食指",
    FingerId.L2: "L2 左中指",
    FingerId.R2: "R2 右中指",
    FingerId.L3: "L3 左無名指",
    FingerId.R3: "R3 右無名指",
}


def detect_audit_issues(
    chart: AffChart,
    beat_grid: BeatGrid,
    data: ChartPlayableData,
    charter_paths: list[SolvedPath],
    player_paths: list[SolvedPath],
) -> list[AuditIssue]:
    """Detect structured Traditional Chinese audit issues from solver paths and chart properties."""
    raw_flags: list[tuple[IssueCategory, IssueSeverity, int, int, str, int, CostBreakdown, str]] = []

    # 1. Judgement offset/size notices
    for gid, grp in sorted(chart.timing_groups.items()):
        if grp.is_judged and not grp.is_mine_group and grp.has_judgement_offset_or_size_override:
            name_part = f" ({grp.name})" if grp.name else ""
            raw_flags.append(
                (
                    IssueCategory.JUDGEMENT_MODIFIER_NOTICE,
                    IssueSeverity.INFO,
                    0,
                    0,
                    f"tg_{gid}",
                    0,
                    CostBreakdown(),
                    (
                        f"TimingGroup #{gid}{name_part} 使用了自訂判定偏移或大小覆寫 "
                        f"(offset=({grp.judgeoffsetx:.1f}, {grp.judgeoffsety:.1f}, {grp.judgeoffsetz:.1f}), "
                        f"size=({grp.judgesizex:.1f}, {grp.judgesizey:.1f}))，分析已套用對應 X/Y 偏移，"
                        "建議人工複查實際視覺判定感受。"
                    ),
                )
            )

    if not charter_paths or not charter_paths[0].ordered_assignments:
        return _merge_flag_events(raw_flags, beat_grid)

    primary = charter_paths[0]
    ordered = primary.ordered_assignments
    judged_holds = [
        h
        for h in chart.holds
        if (grp := chart.timing_groups.get(h.timing_group)) is not None and grp.is_judged and not grp.is_mine_group
    ]

    # Map last assignment per finger for displacement jack distance check
    prev_by_finger: dict[FingerId, NoteAssignment] = {}

    for na in ordered:
        cb = na.cost
        prev_same = prev_by_finger.get(na.finger)
        prev_by_finger[na.finger] = na

        # A. ARC_COLOR_CONFLICT
        if na.note_kind == "arc_chain" and na.arc_color in (0, 1):
            expected_hand = HandSide.L if na.arc_color == 0 else HandSide.R
            if na.hand != expected_hand and not (
                na.note_id in data.same_side_stacked_arc_pairs and cb.arc_color <= 0.0
            ):
                # Check if overlapping another arc of the same color
                same_color_overlap = any(
                    ch.chain_id != na.note_id
                    and ch.color == na.arc_color
                    and ch.start_timing <= na.end_timing
                    and ch.end_timing >= na.timing
                    for ch in data.chains.values()
                )
                sev = IssueSeverity.ERROR if same_color_overlap else IssueSeverity.WARNING
                reason = (
                    "同時存在兩條同色蛇，物理上必須其中一條反手接"
                    if same_color_overlap
                    else "受前後鍵位或長押鎖手影響，正攻被迫以反手接此蛇"
                )
                exp_zh = "左手" if expected_hand == HandSide.L else "右手"
                act_zh = "左手" if na.hand == HandSide.L else "右手"
                raw_flags.append(
                    (
                        IssueCategory.ARC_COLOR_CONFLICT,
                        sev,
                        na.timing,
                        na.end_timing,
                        na.note_id,
                        na.source_line,
                        cb,
                        f"蛇色衝突：{_color_label_zh(na.arc_color)}正攻慣例應由{exp_zh}承接，但求解器被迫改用{act_zh}（{reason}）。",
                    )
                )

        # B. Multi-finger exception classification (UNINTENDED vs INTENTIONAL)
        if na.handover_finger is not None:
            ho_t = na.handover_timing or na.timing
            if na.finger in (FingerId.L0, FingerId.R0) and na.handover_finger in (FingerId.L1, FingerId.R1):
                ho_msg = (
                    f"Hold 中途換指接替：{_FINGER_ROLE_ZH[na.finger]} 起手按住內側 Hold，"
                    f"中途於 {ho_t}ms 改由 {_FINGER_ROLE_ZH[na.handover_finger]} 接替按住，"
                    "讓中指／無名指（L2/R2）騰出空間承接外側地面 Hold。"
                )
            elif na.handover_finger in (FingerId.L1, FingerId.R1):
                ho_msg = (
                    f"Hold 中途換手接替：{_FINGER_ROLE_ZH[na.finger]} 起手按住地面 Hold，"
                    f"中途於 {ho_t}ms 改由 {_FINGER_ROLE_ZH[na.handover_finger]} 接替按住，"
                    f"讓 {_FINGER_ROLE_ZH[na.finger]} 順手承接後續同側長押。"
                )
            else:
                ho_msg = (
                    f"Hold 中途換指技巧：{_FINGER_ROLE_ZH[na.finger]} 起手按住地面 Hold，"
                    f"中途於 {ho_t}ms 由 {_FINGER_ROLE_ZH[na.handover_finger]} 同時接替按住，"
                    "讓食指鬆開上移擊打天鍵。"
                )
            raw_flags.append(
                (
                    IssueCategory.INTENTIONAL_MULTIFINGER,
                    IssueSeverity.INFO,
                    ho_t,
                    na.end_timing,
                    na.note_id,
                    na.source_line,
                    cb,
                    ho_msg,
                )
            )
        if na.is_multifinger:
            ending_soon_hold = next(
                (
                    h
                    for h in judged_holds
                    if h.timing <= na.timing < h.end_timing and (h.end_timing - na.timing) <= 120
                ),
                None,
            )
            if (
                ending_soon_hold is not None
                and na.finger not in (FingerId.L1, FingerId.R1)
                and ((ending_soon_hold.end_timing - na.timing) <= 65 or na.ny < 0.20)
            ):
                ov_ms = ending_soon_hold.end_timing - na.timing
                raw_flags.append(
                    (
                        IssueCategory.UNINTENDED_MULTIFINGER,
                        IssueSeverity.WARNING,
                        na.timing,
                        max(na.end_timing, ending_soon_hold.end_timing),
                        na.note_id,
                        na.source_line,
                        cb,
                        (
                            f"疑為非預期多指（{na.concurrent_fingers} 指並行，啟用 {_FINGER_ROLE_ZH[na.finger]}）："
                            f"長押 (行 {ending_soon_hold.line}) 尾端僅比此鍵晚 {ov_ms}ms 結束，"
                            "容易在雙指遊玩時被迫出第 3 指或斷尾。"
                        ),
                    )
                )
            else:
                sev = IssueSeverity.WARNING if (na.concurrent_fingers >= 4 or cb.hand_span >= 4.0) else IssueSeverity.INFO
                span_note = "，且同手張距偏大" if cb.hand_span >= 4.0 else ""
                if na.finger in (FingerId.L1, FingerId.R1):
                    msg = (
                        f"Hold 中途換指多指配置（{na.concurrent_fingers} 指並行）："
                        f"大拇指（L0/R0）中途接替按住地面 Hold，釋放 {_FINGER_ROLE_ZH[na.finger]} 上移擊打天鍵{span_note}。"
                    )
                else:
                    msg = (
                        f"多指天地分工（{na.concurrent_fingers} 指並行）："
                        f"食指優先負責天鍵／高軌蛇，大拇指（L0/R0）負責地鍵／Hold／低位，"
                        f"中指／無名指（L2/R2/L3/R3）輔助外側高音或爆發拆分；此鍵使用 {_FINGER_ROLE_ZH[na.finger]}{span_note}。"
                    )
                raw_flags.append(
                    (
                        IssueCategory.INTENTIONAL_MULTIFINGER,
                        sev,
                        na.timing,
                        na.end_timing,
                        na.note_id,
                        na.source_line,
                        cb,
                        msg,
                    )
                )

        # C. DISPLACEMENT_JACK / HIGH_SPEED_JACK
        if cb.jack >= 11.0:
            dist = 0.0
            dt = None
            if prev_same is not None:
                dt = na.timing - prev_same.timing
                dist = ((na.nx - prev_same.nx) ** 2 + (na.ny - prev_same.ny) ** 2) ** 0.5
            sev = IssueSeverity.ERROR if cb.jack >= 25.0 else IssueSeverity.WARNING
            if dist > 0.25:
                dt_txt = f"{dt}ms 內" if dt is not None else "短時間內"
                raw_flags.append(
                    (
                        IssueCategory.DISPLACEMENT_JACK,
                        sev,
                        na.timing,
                        na.end_timing,
                        na.note_id,
                        na.source_line,
                        cb,
                        (
                            f"位移縱連 / 單手跨軌硬抗：{na.hand.value} 手於 {dt_txt}需位移 "
                            f"{dist:.2f} 軌寬並連續擊打（jack 成本 {cb.jack:.1f}）。"
                        ),
                    )
                )
            else:
                dt_txt = f"{dt}ms " if dt is not None else ""
                raw_flags.append(
                    (
                        IssueCategory.HIGH_SPEED_JACK,
                        sev,
                        na.timing,
                        na.end_timing,
                        na.note_id,
                        na.source_line,
                        cb,
                        f"高速單手縱連：{na.hand.value} 手連續擊打間隔僅 {dt_txt}（jack 成本 {cb.jack:.1f}）。",
                    )
                )

        # D. SEVERE_CROSSHAND_COLLISION
        if cb.crosshand >= 8.0 and (na.crosshand_depth > 0.6 or cb.crosshand >= 14.0):
            sev = IssueSeverity.ERROR if cb.crosshand >= 22.0 else IssueSeverity.WARNING
            raw_flags.append(
                (
                    IssueCategory.SEVERE_CROSSHAND_COLLISION,
                    sev,
                    na.timing,
                    na.end_timing,
                    na.note_id,
                    na.source_line,
                    cb,
                    (
                        f"深度反手 / 雙手打結風險：反手深度達 {na.crosshand_depth:.2f} 軌寬"
                        f"（crosshand 成本 {cb.crosshand:.1f}），可能出現遮擋或雙手碰撞。"
                    ),
                )
            )

        # E. EXCESSIVE_HAND_VELOCITY
        if cb.movement >= 7.0:
            sev = IssueSeverity.ERROR if cb.movement >= 20.0 else IssueSeverity.WARNING
            raw_flags.append(
                (
                    IssueCategory.EXCESSIVE_HAND_VELOCITY,
                    sev,
                    na.timing,
                    na.end_timing,
                    na.note_id,
                    na.source_line,
                    cb,
                    (
                        f"手部移速過高：{na.finger.value} 移動速度達 {na.finger_velocity:.1f} 軌寬/秒"
                        f"（movement 成本 {cb.movement:.1f}）。"
                    ),
                )
            )

        # F. ARC_LOCK_SWAP_RISK
        if cb.arc_lock >= 7.5:
            raw_flags.append(
                (
                    IssueCategory.ARC_LOCK_SWAP_RISK,
                    IssueSeverity.WARNING,
                    na.timing,
                    na.end_timing,
                    na.note_id,
                    na.source_line,
                    cb,
                    f"串蛇 / 同色換手風險：雙蛇過近或同色蛇短時間內換手（arc_lock 成本 {cb.arc_lock:.1f}）。",
                )
            )

        # G. MINE_COLLISION_RISK
        if cb.mine_proximity > 0.0:
            raw_flags.append(
                (
                    IssueCategory.MINE_COLLISION_RISK,
                    IssueSeverity.WARNING,
                    na.timing,
                    na.end_timing,
                    na.note_id,
                    na.source_line,
                    cb,
                    f"地雷誤觸風險：{na.finger.value} 所在位置靠近判定反轉（max=miss）地雷物件。",
                )
            )

    # H. HANDING_AMBIGUITY (compare charter Path #1 vs Path #2)
    if len(charter_paths) >= 2:
        p1, p2 = charter_paths[0], charter_paths[1]
        diffs: list[NoteAssignment] = []
        for na1 in p1.ordered_assignments:
            na2 = p2.assignments.get(na1.note_id)
            if na2 is not None and na1.hand != na2.hand:
                diffs.append(na1)
        if diffs:
            # Group contiguous differences within 400ms
            win: list[NoteAssignment] = []
            def _flush_ambig(group: list[NoteAssignment]) -> None:
                if len(group) < 2:
                    return
                t0, t1 = group[0].timing, group[-1].timing
                dur_s = max((t1 - t0) / 1000.0, 0.25)
                nps = len(group) / dur_s
                c1 = sum(p1.assignments[x.note_id].cost.total for x in group)
                c2 = sum(p2.assignments[x.note_id].cost.total for x in group)
                if nps >= 4.0 and abs(c2 - c1) < 2.5:
                    raw_flags.append(
                        (
                            IssueCategory.HANDING_AMBIGUITY,
                            IssueSeverity.INFO,
                            t0,
                            t1,
                            group[0].note_id,
                            group[0].source_line,
                            group[0].cost,
                            (
                                f"讀譜／起手歧義區間：正攻 Top-1 與 Top-2 給出相反左右手安排，"
                                f"局部成本差僅 {abs(c2 - c1):.2f}（密度約 {nps:.1f} NPS），玩家容易猶豫起手。"
                            ),
                        )
                    )

            for d in diffs:
                if win and d.timing - win[-1].timing > 400:
                    _flush_ambig(win)
                    win = [d]
                else:
                    win.append(d)
            _flush_ambig(win)

    # I. CHARTER_PLAYER_DIVERGENCE (compare charter Path #1 vs player Path #1)
    if player_paths and player_paths[0].ordered_assignments:
        cp = charter_paths[0]
        pp = player_paths[0]
        div_notes: list[NoteAssignment] = []
        for c_na in cp.ordered_assignments:
            p_na = pp.assignments.get(c_na.note_id)
            if p_na is not None and c_na.hand != p_na.hand and not (c_na.is_ambiguous and not p_na.is_multifinger):
                div_notes.append(c_na)

        win_div: list[NoteAssignment] = []

        def _flush_div(group: list[NoteAssignment]) -> None:
            if not group:
                return
            t0 = group[0].timing
            t1 = max(x.end_timing for x in group)
            # Evaluate ergonomic difference across all notes in the time span
            span_notes = [x for x in cp.ordered_assignments if t0 - 100 <= x.timing <= t1 + 100]
            c_ergo = sum(x.cost.ergonomic_total for x in span_notes)
            p_ergo = sum(pp.assignments[x.note_id].cost.ergonomic_total for x in span_notes if x.note_id in pp.assignments)
            saving = c_ergo - p_ergo
            if saving >= 8.0 and c_ergo > 0 and (saving / c_ergo) >= 0.25:
                pct = (saving / c_ergo) * 100.0
                raw_flags.append(
                    (
                        IssueCategory.CHARTER_PLAYER_DIVERGENCE,
                        IssueSeverity.WARNING,
                        t0,
                        t1,
                        group[0].note_id,
                        group[0].source_line,
                        CostBreakdown(
                            movement=max(0.0, sum(x.cost.movement - pp.assignments[x.note_id].cost.movement for x in span_notes if x.note_id in pp.assignments)),
                            crosshand=max(0.0, sum(x.cost.crosshand - pp.assignments[x.note_id].cost.crosshand for x in span_notes if x.note_id in pp.assignments)),
                            jack=max(0.0, sum(x.cost.jack - pp.assignments[x.note_id].cost.jack for x in span_notes if x.note_id in pp.assignments)),
                        ),
                        (
                            f"正攻與實戰拆譜分歧：玩家改用非常規手序／反色搶接後，體感負荷由 {c_ergo:.1f} 降至 {p_ergo:.1f}"
                            f"（下降 {pct:.0f}%），實戰中玩家極可能不會按正攻遊玩。"
                        ),
                    )
                )

        for dn in div_notes:
            if win_div and dn.timing - win_div[-1].timing > 450:
                _flush_div(win_div)
                win_div = [dn]
            else:
                win_div.append(dn)
        _flush_div(win_div)

    return _merge_flag_events(raw_flags, beat_grid)


def _eval_local_cost(
    sub_chart: AffChart,
    mode: SolverMode,
    device: DeviceProfile,
    *,
    ergonomic: bool = False,
    forced_assignments: dict[str, FingerId] | None = None,
) -> tuple[float, list[SolvedPath]]:
    paths = solve_handing(
        sub_chart,
        mode=mode,
        device=device,
        top_k=1,
        beam_width=20,
        forced_assignments=forced_assignments,
    )
    if not paths:
        return (0.0, paths)
    cost = paths[0].ergonomic_cost if ergonomic else paths[0].total_cost
    return (cost, paths)


def _focal_window_cost(
    path: SolvedPath,
    focal_start: int,
    focal_end: int,
    *,
    ergonomic: bool = False,
) -> float:
    total = 0.0
    for na in path.ordered_assignments:
        if na.end_timing >= focal_start and na.timing <= focal_end:
            total += na.cost.ergonomic_total if ergonomic else na.cost.total
    return total


def generate_counterfactual_suggestions(
    chart: AffChart,
    beat_grid: BeatGrid,
    data: ChartPlayableData,
    charter_paths: list[SolvedPath],
    player_paths: list[SolvedPath],
    issues: list[AuditIssue],
    device: DeviceProfile,
) -> list[AuditIssue]:
    """Run local What-If mutation simulations to attach concrete suggestions to audit issues."""
    if not charter_paths or not charter_paths[0].ordered_assignments:
        return issues

    player_main = player_paths[0] if player_paths else None

    actionable = [
        iss
        for iss in issues
        if iss.category
        not in (
            IssueCategory.JUDGEMENT_MODIFIER_NOTICE,
            IssueCategory.MINE_COLLISION_RISK,
        )
    ]
    actionable.sort(key=lambda i: (0 if i.severity == IssueSeverity.ERROR else 1, -i.cost_spike))
    target_issue_ids = {i.issue_id for i in actionable[:24]}

    for issue in issues:
        if issue.issue_id not in target_issue_ids:
            continue

        win_start = issue.start_timing - 1500
        win_end = issue.end_timing + 1500
        focal_start = issue.start_timing - 250
        focal_end = issue.end_timing + 250

        sub_base = _extract_local_subchart(chart, data, win_start, win_end)
        sub_data = extract_playable_data(sub_base)
        base_full_total, base_c_paths = _eval_local_cost(sub_base, SolverMode.CHARTER, device, ergonomic=False)
        if not base_c_paths:
            continue
        base_full_ergo = base_c_paths[0].ergonomic_cost
        base_focal_total = max(
            _focal_window_cost(base_c_paths[0], focal_start, focal_end, ergonomic=False), 1e-6
        )
        base_focal_ergo = max(
            _focal_window_cost(base_c_paths[0], focal_start, focal_end, ergonomic=True), 1e-6
        )

        candidates: list[Suggestion] = []

        def _score_charter_mutation(new_full_total: float) -> tuple[float, float, float] | None:
            net_saving = base_full_total - new_full_total
            if net_saving < 1.5:
                return None
            denom = max(base_focal_total, net_saving)
            eff_after = max(0.0, denom - net_saving)
            pct = (net_saving / denom) * 100.0
            if pct < 20.0:
                return None
            return (denom, eff_after, pct)

        # 1. Arc color swap (0 <-> 1) and neutralize (-> 2)
        if issue.category in (
            IssueCategory.ARC_COLOR_CONFLICT,
            IssueCategory.SEVERE_CROSSHAND_COLLISION,
            IssueCategory.CHARTER_PLAYER_DIVERGENCE,
            IssueCategory.EXCESSIVE_HAND_VELOCITY,
            IssueCategory.ARC_LOCK_SWAP_RISK,
            IssueCategory.DISPLACEMENT_JACK,
        ):
            overlapping_chains: list[ArcChain] = [
                ch
                for ch in sub_data.chains.values()
                if ch.color in (0, 1)
                and ch.end_timing >= issue.start_timing - 100
                and ch.start_timing <= issue.end_timing + 100
            ]
            # Limit to at most 4 nearby chains to keep What-If snappy
            for ch in overlapping_chains[:4]:
                seg_ids = set(ch.segment_ids)
                first_line = ch.lines[0] if ch.lines else None
                raw_line = _get_raw_line(chart, first_line) if first_line else None
                swapped_color = 1 - ch.color

                # Test 0 <-> 1
                mut = sub_base.model_copy(deep=True)
                for a in mut.arcs:
                    if a.note_id in seg_ids:
                        a.color = swapped_color
                new_full_total, _ = _eval_local_cost(mut, SolverMode.CHARTER, device, ergonomic=False)
                scored = _score_charter_mutation(new_full_total)
                if scored is not None:
                    denom, eff_after, pct = scored
                    candidates.append(
                        Suggestion(
                            target="charter",
                            action_type="swap_arc_color",
                            summary_zh=(
                                f"建議將行 {first_line or '?'} 起的{_color_label_zh(ch.color)}改為"
                                f"{_color_label_zh(swapped_color)}（問題區成本 {denom:.1f} → {eff_after:.1f}，"
                                f"下降 {pct:.0f}%）。"
                            ),
                            aff_line=first_line,
                            original_aff_snippet=raw_line,
                            suggested_aff_snippet=_format_arc_color_snippet(raw_line, swapped_color),
                            cost_before=round(denom, 2),
                            cost_after=round(eff_after, 2),
                            cost_reduction_pct=round(pct, 1),
                        )
                    )

                # Test -> Green (2) only when conflict involves same-color overlap
                if issue.category in (IssueCategory.ARC_COLOR_CONFLICT, IssueCategory.ARC_LOCK_SWAP_RISK):
                    mut_g = sub_base.model_copy(deep=True)
                    for a in mut_g.arcs:
                        if a.note_id in seg_ids:
                            a.color = 2
                    new_full_g, _ = _eval_local_cost(mut_g, SolverMode.CHARTER, device, ergonomic=False)
                    scored_g = _score_charter_mutation(new_full_g)
                    if scored_g is not None:
                        denom_g, eff_after_g, pct_g = scored_g
                        candidates.append(
                            Suggestion(
                                target="charter",
                                action_type="neutralize_arc_color",
                                summary_zh=(
                                    f"建議將行 {first_line or '?'} 起的{_color_label_zh(ch.color)}改為"
                                    f"綠蛇 (2) 以解除正攻蛇色綁定（問題區成本 {denom_g:.1f} → {eff_after_g:.1f}，"
                                    f"下降 {pct_g:.0f}%）。"
                                ),
                                aff_line=first_line,
                                original_aff_snippet=raw_line,
                                suggested_aff_snippet=_format_arc_color_snippet(raw_line, 2),
                                cost_before=round(denom_g, 2),
                                cost_after=round(eff_after_g, 2),
                                cost_reduction_pct=round(pct_g, 1),
                            )
                        )

        # 2. Tap lane shift / mirror
        if issue.category in (
            IssueCategory.DISPLACEMENT_JACK,
            IssueCategory.EXCESSIVE_HAND_VELOCITY,
            IssueCategory.SEVERE_CROSSHAND_COLLISION,
            IssueCategory.HIGH_SPEED_JACK,
        ):
            issue_taps = [
                t
                for t in sub_base.taps
                if issue.start_timing - 20 <= t.timing <= issue.end_timing + 20
                and (not issue.note_ids or t.note_id in issue.note_ids or abs(t.timing - issue.start_timing) <= 60)
            ]
            for tap in issue_taps[:3]:
                raw_line = _get_raw_line(chart, tap.line)
                occupied_lanes = {
                    t2.lane
                    for t2 in sub_base.taps
                    if t2.note_id != tap.note_id and abs(t2.timing - tap.timing) <= 40
                }
                trial_lanes: list[float] = []
                for cand_lane in (tap.lane - 1.0, tap.lane + 1.0, 5.0 - tap.lane):
                    if 1.0 <= cand_lane <= 4.0 and abs(cand_lane - tap.lane) > 0.1:
                        if all(abs(cand_lane - occ) > 0.25 for occ in occupied_lanes):
                            if all(abs(cand_lane - prev) > 0.1 for prev in trial_lanes):
                                trial_lanes.append(cand_lane)
                best_lane_sug: Suggestion | None = None
                for nl in trial_lanes:
                    mut = sub_base.model_copy(deep=True)
                    for t2 in mut.taps:
                        if t2.note_id == tap.note_id:
                            t2.lane = nl
                            break
                    new_full_total, _ = _eval_local_cost(mut, SolverMode.CHARTER, device, ergonomic=False)
                    scored = _score_charter_mutation(new_full_total)
                    if scored is not None:
                        denom, eff_after, pct = scored
                        if best_lane_sug is None or pct > best_lane_sug.cost_reduction_pct:
                            best_lane_sug = Suggestion(
                                target="charter",
                                action_type="shift_lane",
                                summary_zh=(
                                    f"建議將行 {tap.line} 的地鍵由第 {_format_lane(tap.lane)} 軌移至"
                                    f"第 {_format_lane(nl)} 軌（問題區成本 {denom:.1f} → {eff_after:.1f}，"
                                    f"下降 {pct:.0f}%）。"
                                ),
                                aff_line=tap.line,
                                original_aff_snippet=raw_line,
                                suggested_aff_snippet=_format_tap_lane_snippet(raw_line, nl),
                                cost_before=round(denom, 2),
                                cost_after=round(eff_after, 2),
                                cost_reduction_pct=round(pct, 1),
                            )
                if best_lane_sug is not None:
                    candidates.append(best_lane_sug)

        # 3. Hold tail trim
        if issue.category in (
            IssueCategory.UNINTENDED_MULTIFINGER,
            IssueCategory.EXCESSIVE_HAND_VELOCITY,
        ):
            active_holds = [
                h
                for h in sub_base.holds
                if (grp := sub_base.timing_groups.get(h.timing_group)) is not None
                and grp.is_judged
                and not grp.is_mine_group
                and h.timing < issue.start_timing < h.end_timing
                and (h.end_timing - issue.start_timing) <= 180
            ]
            for hold in active_holds[:3]:
                bpm = max(abs(beat_grid.active_bpm(issue.start_timing, hold.timing_group)), 1.0)
                trim_gap = max(int(60000.0 / bpm / 4.0), 30)
                new_end = issue.start_timing - trim_gap
                if new_end - hold.timing < 60:
                    continue
                mut = sub_base.model_copy(deep=True)
                for h2 in mut.holds:
                    if h2.note_id == hold.note_id:
                        h2.end_timing = new_end
                        break
                new_full_total, _ = _eval_local_cost(mut, SolverMode.CHARTER, device, ergonomic=False)
                scored = _score_charter_mutation(new_full_total)
                if scored is not None:
                    denom, eff_after, pct = scored
                    raw_line = _get_raw_line(chart, hold.line)
                    candidates.append(
                        Suggestion(
                            target="charter",
                            action_type="trim_hold_tail",
                            summary_zh=(
                                f"建議將行 {hold.line} 的長押尾端由 {hold.end_timing}ms 縮短至 "
                                f"{new_end}ms（提前至衝突鍵前 1/16 拍），以消除非預期多指或卡手"
                                f"（問題區成本 {denom:.1f} → {eff_after:.1f}，下降 {pct:.0f}%）。"
                            ),
                            aff_line=hold.line,
                            original_aff_snippet=raw_line,
                            suggested_aff_snippet=_format_hold_trim_snippet(raw_line, new_end),
                            cost_before=round(denom, 2),
                            cost_after=round(eff_after, 2),
                            cost_reduction_pct=round(pct, 1),
                        )
                    )

        # 4. Player suggestions: cross-color grab or early lead-hand flip
        if player_main is not None and issue.category in (
            IssueCategory.CHARTER_PLAYER_DIVERGENCE,
            IssueCategory.ARC_COLOR_CONFLICT,
            IssueCategory.SEVERE_CROSSHAND_COLLISION,
            IssueCategory.EXCESSIVE_HAND_VELOCITY,
            IssueCategory.DISPLACEMENT_JACK,
        ):
            p_full_ergo, p_local = _eval_local_cost(sub_base, SolverMode.PLAYER, device, ergonomic=True)
            if p_local:
                p_focal_ergo = _focal_window_cost(p_local[0], focal_start, focal_end, ergonomic=True)
                focal_ergo_saving = base_focal_ergo - p_focal_ergo
                full_ergo_saving = base_full_ergo - p_full_ergo
                if full_ergo_saving > 0.0 and focal_ergo_saving > 0.0:
                    saving = min(focal_ergo_saving, full_ergo_saving)
                    pct_p = (saving / base_focal_ergo) * 100.0
                    eff_p_after = max(0.0, base_focal_ergo - saving)
                    if pct_p >= 20.0 and saving >= 1.5:
                        # Identify first diverging hand near issue
                        diff_desc = "調整部分鍵位手序或非常規色蛇搶接"
                        diff_line = issue.line_numbers[0] if issue.line_numbers else None
                        action = "flip_lead_hand"
                        for c_na in base_c_paths[0].ordered_assignments:
                            p_na = p_local[0].assignments.get(c_na.note_id)
                            if (
                                p_na is not None
                                and (c_na.hand != p_na.hand or (p_na.is_multifinger and not c_na.is_multifinger))
                                and issue.start_timing - 450 <= c_na.timing <= issue.end_timing + 150
                            ):
                                h_zh = "左手" if p_na.hand == HandSide.L else "右手"
                                if p_na.is_multifinger and not c_na.is_multifinger:
                                    diff_desc = f"在 {beat_grid.format_timestamp(c_na.timing)} (行 {c_na.source_line}) 啟用輔助指 {p_na.finger.value} 協助點按以減少單手爆發與位移"
                                    action = "tactical_multifinger"
                                elif c_na.note_kind == "arc_chain" and c_na.arc_color in (0, 1):
                                    diff_desc = f"在 {beat_grid.format_timestamp(c_na.timing)} 改由{h_zh}反色搶接{_color_label_zh(c_na.arc_color)}"
                                    action = "cross_color_grab"
                                else:
                                    diff_desc = f"在 {beat_grid.format_timestamp(c_na.timing)} (行 {c_na.source_line}) 改由{h_zh}起手承接"
                                    action = "flip_lead_hand"
                                diff_line = c_na.source_line
                                break
                        candidates.append(
                            Suggestion(
                                target="player",
                                action_type=action,
                                summary_zh=(
                                    f"玩家拆譜：{diff_desc}，問題區體感負荷 {base_focal_ergo:.1f} → {eff_p_after:.1f}"
                                    f"（下降 {pct_p:.0f}%）。"
                                ),
                                aff_line=diff_line,
                                cost_before=round(base_focal_ergo, 2),
                                cost_after=round(eff_p_after, 2),
                                cost_reduction_pct=round(pct_p, 1),
                            )
                        )

        # Deduplicate & keep top 3 suggestions by highest cost_reduction_pct
        candidates.sort(key=lambda s: (0 if s.target == "charter" else 1, -s.cost_reduction_pct))
        charter_cands = sorted([c for c in candidates if c.target == "charter"], key=lambda s: -s.cost_reduction_pct)
        player_cands = sorted([c for c in candidates if c.target == "player"], key=lambda s: -s.cost_reduction_pct)

        selected: list[Suggestion] = []
        selected.extend(charter_cands[:2])
        if player_cands:
            selected.append(player_cands[0])
        elif len(charter_cands) > 2:
            selected.append(charter_cands[2])
        selected.sort(key=lambda s: -s.cost_reduction_pct)
        issue.suggestions = selected[:3]

    return issues
