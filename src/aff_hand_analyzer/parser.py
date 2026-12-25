"""ArcCreate-compatible .aff chart file parser."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from aff_hand_analyzer.geometry import arc_easing_x, arc_easing_y
from aff_hand_analyzer.models import (
    AffChart,
    ArcNote,
    ArcTapNote,
    CameraEvent,
    HoldNote,
    ParseWarning,
    SceneControlEvent,
    TapNote,
    TimingEvent,
    TimingGroupProperties,
)

_ARCTAP_RE = re.compile(r"arctap\(\s*([^)]+)\s*\)")

_BOOL_FLAGS = {
    "noinput",
    "autoplay",
    "noclip",
    "noheightindicator",
    "nohead",
    "noarccap",
    "noshadow",
    "noconnection",
    "fadingholds",
    "ignoremirror",
    "sloppyjudge",
    "earlyjudge",
}

_FLOAT_PARAMS = {
    "anglex",
    "angley",
    "arcresolution",
    "droprate",
    "judgeoffsetx",
    "judgeoffsety",
    "judgeoffsetz",
    "judgesizex",
    "judgesizey",
}

_VALID_JUDGEMENTS = {
    "max",
    "perfectearly",
    "goodearly",
    "missearly",
    "perfectlate",
    "goodlate",
    "misslate",
    "perfect",
    "good",
    "miss",
}


def _split_respecting_quotes(raw: str, sep: str = ",") -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    in_quotes = False
    quote_char = ""
    i = 0
    while i < len(raw):
        ch = raw[i]
        if ch in ('"', "'"):
            if in_quotes and ch == quote_char:
                in_quotes = False
                quote_char = ""
            elif not in_quotes:
                in_quotes = True
                quote_char = ch
            buf.append(ch)
        elif ch == sep and not in_quotes:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail or parts:
        parts.append(tail)
    return parts


def _strip_comment(line: str) -> str:
    in_quotes = False
    quote_char = ""
    i = 0
    while i < len(line):
        ch = line[i]
        if ch in ('"', "'"):
            if in_quotes and ch == quote_char:
                in_quotes = False
                quote_char = ""
            elif not in_quotes:
                in_quotes = True
                quote_char = ch
        elif not in_quotes and ch == "/" and i + 1 < len(line) and line[i + 1] == "/":
            return line[:i]
        i += 1
    return line


def _parse_bool(val: str) -> bool:
    low = val.strip().lower()
    if low == "true":
        return True
    if low == "false":
        return False
    raise ValueError(f"Invalid boolean value: {val!r}")


def _parse_sc_arg(raw: str) -> Any:
    s = raw.strip()
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    try:
        if "." not in s and "e" not in s.lower():
            return int(s)
        return float(s)
    except ValueError:
        return s


def parse_timing_group_properties(prop_str: str, group_id: int) -> TimingGroupProperties:
    """Parse timinggroup(...) properties string matching ArcCreate RawTimingGroup.cs."""
    tg = TimingGroupProperties(group_id=group_id)
    if not prop_str.strip():
        return tg

    for token in _split_respecting_quotes(prop_str, ","):
        if not token:
            continue
        tg.raw_flags.append(token)
        if "=" in token:
            key_raw, val_raw = token.split("=", 1)
            key = key_raw.strip().lower()
            val = val_raw.strip()
            if key == "name":
                tg.name = val.strip('"').strip("'")
            elif key in _FLOAT_PARAMS:
                setattr(tg, key, float(val))
            elif key == "max":
                mapped = val.strip('"').lower()
                if mapped in _VALID_JUDGEMENTS:
                    tg.judgement_maps["max"] = mapped
            elif key == "perfect":
                mapped = val.strip('"').lower()
                if mapped in _VALID_JUDGEMENTS:
                    tg.judgement_maps["perfectearly"] = mapped
                    tg.judgement_maps["perfectlate"] = mapped
            elif key == "good":
                mapped = val.strip('"').lower()
                if mapped in _VALID_JUDGEMENTS:
                    tg.judgement_maps["goodearly"] = mapped
                    tg.judgement_maps["goodlate"] = mapped
            elif key == "miss":
                mapped = val.strip('"').lower()
                if mapped in _VALID_JUDGEMENTS:
                    tg.judgement_maps["missearly"] = mapped
                    tg.judgement_maps["misslate"] = mapped
            elif key in {
                "perfectearly",
                "perfectlate",
                "goodearly",
                "goodlate",
                "missearly",
                "misslate",
            }:
                mapped = val.strip('"').lower()
                if mapped in _VALID_JUDGEMENTS:
                    tg.judgement_maps[key] = mapped
        else:
            flag = token.strip().lower()
            if flag in _BOOL_FLAGS:
                setattr(tg, flag, True)
            elif flag in ("light", "conflict"):
                tg.side = flag
    return tg


def _parse_arc_line(
    line: str,
    line_num: int,
    timing_group: int,
    arc_seq: int,
) -> ArcNote:
    close_paren = line.find(")")
    if close_paren == -1:
        raise ValueError("Missing closing ')' in arc statement")
    param_str = line[len("arc(") : close_paren]
    params = _split_respecting_quotes(param_str, ",")
    if len(params) not in (10, 11):
        raise ValueError(f"Expected 10 or 11 arc parameters, got {len(params)}")

    tick = int(params[0])
    end_tick = int(params[1])
    if end_tick < tick:
        raise ValueError(f"Arc end timing {end_tick} < start timing {tick}")

    x_start = float(params[2])
    x_end = float(params[3])
    line_type = params[4].strip().lower()
    y_start = float(params[5])
    y_end = float(params[6])
    color = int(params[7])
    if color < 0:
        raise ValueError(f"Arc color must be non-negative, got {color}")
    sfx = params[8].strip()
    is_trace = _parse_bool(params[9])
    arc_res = float(params[10]) if len(params) == 11 else 1.0

    arc_id = f"arc_L{line_num}_{arc_seq}"
    arctaps: list[ArcTapNote] = []

    remainder = line[close_paren + 1 :].strip()
    if remainder.endswith(";"):
        remainder = remainder[:-1].strip()
    if remainder:
        # Supports both [arctap(t1),arctap(t2)] and [arctap(t1)][arctap(t2)]
        duration = end_tick - tick
        for idx, match in enumerate(_ARCTAP_RE.finditer(remainder)):
            args_str = match.group(1).strip()
            parts = _split_respecting_quotes(args_str, ",")
            at_time = int(parts[0])
            at_width = float(parts[1]) if len(parts) >= 2 else 1.0
            if duration <= 0:
                u = 0.0
            else:
                u = max(0.0, min(1.0, (at_time - tick) / duration))
            ax = arc_easing_x(x_start, x_end, u, line_type)
            ay = arc_easing_y(y_start, y_end, u, line_type)
            arctaps.append(
                ArcTapNote(
                    note_id=f"arctap_L{line_num}_{arc_seq}_{idx}",
                    timing=at_time,
                    width=at_width,
                    parent_arc_id=arc_id,
                    timing_group=timing_group,
                    line=line_num,
                    arc_x=ax,
                    arc_y=ay,
                )
            )

    return ArcNote(
        note_id=arc_id,
        timing=tick,
        end_timing=end_tick,
        x_start=x_start,
        x_end=x_end,
        line_type=line_type,
        y_start=y_start,
        y_end=y_end,
        color=color,
        sfx=sfx,
        is_trace=is_trace,
        arc_resolution=arc_res,
        arctaps=arctaps,
        timing_group=timing_group,
        line=line_num,
    )


def _merge_external_chart(
    target: AffChart,
    ext: AffChart,
    *,
    offset_ms: int,
    base_group_id: int,
    id_prefix: str,
) -> int:
    """Merge an include()/fragment() chart into target with timing group remapping."""
    group_map: dict[int, int] = {}
    next_gid = base_group_id
    for old_gid, props in sorted(ext.timing_groups.items()):
        if old_gid == 0:
            # Map external default group into a dedicated group if properties exist or fragment offset
            new_gid = next_gid
            next_gid += 1
            group_map[old_gid] = new_gid
            cloned = props.model_copy(update={"group_id": new_gid})
            target.timing_groups[new_gid] = cloned
        else:
            new_gid = next_gid
            next_gid += 1
            group_map[old_gid] = new_gid
            target.timing_groups[new_gid] = props.model_copy(update={"group_id": new_gid})

    for ev in ext.timings:
        new_time = ev.timing if (offset_ms != 0 and ev.timing == 0) else ev.timing + offset_ms
        target.timings.append(
            ev.model_copy(update={"timing": new_time, "timing_group": group_map[ev.timing_group]})
        )
    for note in ext.taps:
        target.taps.append(
            note.model_copy(
                update={
                    "note_id": f"{id_prefix}_{note.note_id}",
                    "timing": note.timing + offset_ms,
                    "timing_group": group_map[note.timing_group],
                }
            )
        )
    for note in ext.holds:
        target.holds.append(
            note.model_copy(
                update={
                    "note_id": f"{id_prefix}_{note.note_id}",
                    "timing": note.timing + offset_ms,
                    "end_timing": note.end_timing + offset_ms,
                    "timing_group": group_map[note.timing_group],
                }
            )
        )
    for arc in ext.arcs:
        new_arc_id = f"{id_prefix}_{arc.note_id}"
        new_arctaps = [
            at.model_copy(
                update={
                    "note_id": f"{id_prefix}_{at.note_id}",
                    "parent_arc_id": new_arc_id,
                    "timing": at.timing + offset_ms,
                    "timing_group": group_map[at.timing_group],
                }
            )
            for at in arc.arctaps
        ]
        target.arcs.append(
            arc.model_copy(
                update={
                    "note_id": new_arc_id,
                    "timing": arc.timing + offset_ms,
                    "end_timing": arc.end_timing + offset_ms,
                    "timing_group": group_map[arc.timing_group],
                    "arctaps": new_arctaps,
                }
            )
        )
    for cam in ext.cameras:
        target.cameras.append(
            cam.model_copy(
                update={"timing": cam.timing + offset_ms, "timing_group": group_map[cam.timing_group]}
            )
        )
    for sc in ext.scenecontrols:
        target.scenecontrols.append(
            sc.model_copy(
                update={"timing": sc.timing + offset_ms, "timing_group": group_map[sc.timing_group]}
            )
        )
    target.warnings.extend(ext.warnings)
    return next_gid


def _parse_aff_internal(
    text: str,
    *,
    base_dir: Path | None,
    source_path: str | None,
    visited: set[Path],
) -> AffChart:
    text = text.lstrip("\ufeff")
    raw_lines = text.splitlines()
    chart = AffChart(raw_lines=raw_lines, source_path=source_path)

    in_header = True
    tg_stack: list[int] = [0]
    next_group_id = 1
    tap_seq = 0
    hold_seq = 0
    arc_seq = 0
    ref_seq = 0

    for line_num, raw_line in enumerate(raw_lines, start=1):
        line = _strip_comment(raw_line).strip()
        if not line:
            continue

        if in_header:
            if line == "-":
                in_header = False
                continue
            if ":" in line:
                key, val = line.split(":", 1)
                key_clean = key.strip()
                val_clean = val.strip()
                if key_clean == "AudioOffset":
                    try:
                        chart.audio_offset = int(val_clean)
                    except ValueError:
                        chart.warnings.append(
                            ParseWarning(line=line_num, message=f"Invalid AudioOffset: {val_clean}", raw_line=raw_line)
                        )
                elif key_clean in ("TimingPointDensityFactor", "TimingPointsDensityFactor"):
                    try:
                        chart.timing_point_density_factor = float(val_clean)
                    except ValueError:
                        chart.warnings.append(
                            ParseWarning(
                                line=line_num,
                                message=f"Invalid TimingPointDensityFactor: {val_clean}",
                                raw_line=raw_line,
                            )
                        )
                else:
                    chart.warnings.append(
                        ParseWarning(line=line_num, message=f"Unrecognized header: {key_clean}", raw_line=raw_line)
                    )
            else:
                chart.warnings.append(
                    ParseWarning(line=line_num, message="Malformed header line", raw_line=raw_line)
                )
            continue

        cur_tg = tg_stack[-1]

        try:
            if line.startswith("};"):
                if len(tg_stack) > 1:
                    tg_stack.pop()
                else:
                    chart.warnings.append(
                        ParseWarning(line=line_num, message="Unexpected closing timinggroup '};'", raw_line=raw_line)
                    )
            elif line.startswith("timinggroup("):
                close_paren = line.rfind(")")
                brace_pos = line.rfind("{")
                if close_paren == -1 or brace_pos == -1 or brace_pos < close_paren:
                    raise ValueError("Invalid timinggroup header syntax")
                prop_str = line[len("timinggroup(") : close_paren]
                gid = next_group_id
                next_group_id += 1
                chart.timing_groups[gid] = parse_timing_group_properties(prop_str, gid)
                tg_stack.append(gid)
            elif line.startswith("timing("):
                inner = line[len("timing(") : line.rfind(")")]
                parts = _split_respecting_quotes(inner, ",")
                if len(parts) < 3:
                    raise ValueError(f"Expected 3 timing parameters, got {len(parts)}")
                chart.timings.append(
                    TimingEvent(
                        timing=int(parts[0]),
                        bpm=float(parts[1]),
                        divisor=float(parts[2]),
                        timing_group=cur_tg,
                        line=line_num,
                    )
                )
            elif line.startswith("("):
                inner = line[1 : line.find(")")]
                parts = _split_respecting_quotes(inner, ",")
                if len(parts) != 2:
                    raise ValueError(f"Expected 2 tap parameters, got {len(parts)}")
                chart.taps.append(
                    TapNote(
                        note_id=f"tap_L{line_num}_{tap_seq}",
                        timing=int(parts[0]),
                        lane=float(parts[1]),
                        timing_group=cur_tg,
                        line=line_num,
                    )
                )
                tap_seq += 1
            elif line.startswith("hold("):
                inner = line[len("hold(") : line.find(")")]
                parts = _split_respecting_quotes(inner, ",")
                if len(parts) != 3:
                    raise ValueError(f"Expected 3 hold parameters, got {len(parts)}")
                t_start = int(parts[0])
                t_end = int(parts[1])
                if t_end <= t_start:
                    raise ValueError(f"Hold end timing {t_end} <= start timing {t_start}")
                chart.holds.append(
                    HoldNote(
                        note_id=f"hold_L{line_num}_{hold_seq}",
                        timing=t_start,
                        end_timing=t_end,
                        lane=float(parts[2]),
                        timing_group=cur_tg,
                        line=line_num,
                    )
                )
                hold_seq += 1
            elif line.startswith("arc("):
                chart.arcs.append(_parse_arc_line(line, line_num, cur_tg, arc_seq))
                arc_seq += 1
            elif line.startswith("camera("):
                inner = line[len("camera(") : line.rfind(")")]
                parts = _split_respecting_quotes(inner, ",")
                if len(parts) != 9:
                    raise ValueError(f"Expected 9 camera parameters, got {len(parts)}")
                chart.cameras.append(
                    CameraEvent(
                        timing=int(parts[0]),
                        move_x=float(parts[1]),
                        move_y=float(parts[2]),
                        move_z=float(parts[3]),
                        rot_x=float(parts[4]),
                        rot_y=float(parts[5]),
                        rot_z=float(parts[6]),
                        camera_type=parts[7].strip(),
                        duration=int(parts[8]),
                        timing_group=cur_tg,
                        line=line_num,
                    )
                )
            elif line.startswith("scenecontrol("):
                inner = line[len("scenecontrol(") : line.rfind(")")]
                parts = _split_respecting_quotes(inner, ",")
                if len(parts) < 2:
                    raise ValueError(f"Expected at least 2 scenecontrol parameters, got {len(parts)}")
                chart.scenecontrols.append(
                    SceneControlEvent(
                        timing=int(parts[0]),
                        sc_type=parts[1].strip().strip('"'),
                        args=[_parse_sc_arg(p) for p in parts[2:]],
                        timing_group=cur_tg,
                        line=line_num,
                    )
                )
            elif line.startswith("include("):
                inner = line[len("include(") : line.rfind(")")].strip().strip('"').strip("'")
                if base_dir is None:
                    chart.warnings.append(
                        ParseWarning(line=line_num, message=f"Cannot resolve include({inner}) without base_dir", raw_line=raw_line)
                    )
                else:
                    ref_path = (base_dir / inner).resolve()
                    if ref_path in visited:
                        chart.warnings.append(
                            ParseWarning(line=line_num, message=f"Circular include skipped: {inner}", raw_line=raw_line)
                        )
                    elif not ref_path.is_file():
                        chart.warnings.append(
                            ParseWarning(line=line_num, message=f"Included file not found: {inner}", raw_line=raw_line)
                        )
                    else:
                        ext_visited = set(visited)
                        ext_visited.add(ref_path)
                        ext = _parse_aff_internal(
                            ref_path.read_text(encoding="utf-8"),
                            base_dir=ref_path.parent,
                            source_path=str(ref_path),
                            visited=ext_visited,
                        )
                        next_group_id = _merge_external_chart(
                            chart,
                            ext,
                            offset_ms=0,
                            base_group_id=next_group_id,
                            id_prefix=f"inc{ref_seq}",
                        )
                        ref_seq += 1
            elif line.startswith("fragment("):
                inner = line[len("fragment(") : line.rfind(")")]
                parts = _split_respecting_quotes(inner, ",")
                if len(parts) != 2:
                    raise ValueError(f"Expected 2 fragment parameters, got {len(parts)}")
                frag_offset = int(parts[0])
                frag_file = parts[1].strip().strip('"').strip("'")
                if base_dir is None:
                    chart.warnings.append(
                        ParseWarning(
                            line=line_num,
                            message=f"Cannot resolve fragment({frag_offset}, {frag_file}) without base_dir",
                            raw_line=raw_line,
                        )
                    )
                else:
                    ref_path = (base_dir / frag_file).resolve()
                    if ref_path in visited:
                        chart.warnings.append(
                            ParseWarning(line=line_num, message=f"Circular fragment skipped: {frag_file}", raw_line=raw_line)
                        )
                    elif not ref_path.is_file():
                        chart.warnings.append(
                            ParseWarning(line=line_num, message=f"Fragment file not found: {frag_file}", raw_line=raw_line)
                        )
                    else:
                        ext_visited = set(visited)
                        ext_visited.add(ref_path)
                        ext = _parse_aff_internal(
                            ref_path.read_text(encoding="utf-8"),
                            base_dir=ref_path.parent,
                            source_path=str(ref_path),
                            visited=ext_visited,
                        )
                        next_group_id = _merge_external_chart(
                            chart,
                            ext,
                            offset_ms=frag_offset,
                            base_group_id=next_group_id,
                            id_prefix=f"frag{ref_seq}",
                        )
                        ref_seq += 1
            else:
                chart.warnings.append(
                    ParseWarning(line=line_num, message="Unrecognized AFF statement", raw_line=raw_line)
                )
        except Exception as exc:
            chart.warnings.append(
                ParseWarning(line=line_num, message=f"Parse error: {exc}", raw_line=raw_line)
            )

    if len(tg_stack) > 1:
        chart.warnings.append(
            ParseWarning(line=len(raw_lines), message="Unclosed timinggroup block at EOF")
        )

    return chart


def parse_aff(source: str | Path, *, base_dir: Path | None = None) -> AffChart:
    """Parse an ArcCreate .aff chart from a file Path or raw text string."""
    if isinstance(source, Path):
        resolved = source.resolve()
        text = resolved.read_text(encoding="utf-8")
        return _parse_aff_internal(
            text,
            base_dir=base_dir or resolved.parent,
            source_path=str(resolved),
            visited={resolved},
        )
    return _parse_aff_internal(
        source,
        base_dir=base_dir.resolve() if base_dir else None,
        source_path=None,
        visited=set(),
    )
