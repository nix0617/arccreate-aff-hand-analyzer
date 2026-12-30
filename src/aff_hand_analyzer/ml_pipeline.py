"""ML training dataset builder: quality filtering, chart-level splits, sliding windows, and normalization stats."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Literal

from aff_hand_analyzer.advisor import detect_audit_issues
from aff_hand_analyzer.geometry import BeatGrid
from aff_hand_analyzer.ml_export import compute_chart_summary, extract_ml_records
from aff_hand_analyzer.models import (
    AnalysisReport,
    ChartFilterConfig,
    DeviceProfile,
    HandSide,
    IssueSeverity,
    MLChartSummary,
    MLDatasetManifest,
    MLNoteRecord,
    MLSequenceWindow,
    SolverMode,
)
from aff_hand_analyzer.parser import parse_aff
from aff_hand_analyzer.solver import extract_playable_data, solve_handing

FEATURE_NAMES: tuple[str, ...] = (
    "nx",
    "ny",
    "end_nx",
    "end_ny",
    "duration_s",
    "log1p_dt_prev_s",
    "log1p_dt_same_finger_s",
    "bpm_scaled",
    "scroll_bpm_scaled",
    "beat_phase_sin",
    "beat_phase_cos",
    "is_tap",
    "is_hold",
    "is_arc_chain",
    "is_arctap",
    "arc_is_blue",
    "arc_is_red",
    "arc_is_neutral",
)

HAND_VOCAB: dict[str, int] = {"L": 0, "R": 1}
FINGER_VOCAB: dict[str, int] = {
    "L0": 0,
    "R0": 1,
    "L1": 2,
    "R1": 3,
    "L2": 4,
    "R2": 5,
    "L3": 6,
    "R3": 7,
}
PAD_IGNORE_INDEX = -100


def assign_chart_split(
    chart_id: str,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
) -> Literal["train", "val", "test"]:
    """Deterministically hash chart_id into train/val/test so no chart leaks across splits."""
    train_r, val_r, _ = ratios
    digest = hashlib.sha256(chart_id.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") / float(1 << 64)
    if bucket < train_r:
        return "train"
    if bucket < train_r + val_r:
        return "val"
    return "test"


def evaluate_chart_filter(report: AnalysisReport, cfg: ChartFilterConfig) -> tuple[bool, str]:
    """Return (accepted, rejection_reason) for a chart against ChartFilterConfig."""
    s = report.summary
    if s.total_playable_objects < cfg.min_playable_notes:
        return (False, f"playable_notes {s.total_playable_objects} < {cfg.min_playable_notes}")
    if s.flow_quality_score < cfg.min_flow_quality_score:
        return (False, f"flow_quality_score {s.flow_quality_score:.1f} < {cfg.min_flow_quality_score:.1f}")
    if cfg.max_error_issues is not None:
        err_count = sum(1 for iss in report.issues if iss.severity == IssueSeverity.ERROR)
        if err_count > cfg.max_error_issues:
            return (False, f"error_issues {err_count} > {cfg.max_error_issues}")
    if cfg.max_warning_issues is not None:
        warn_count = sum(1 for iss in report.issues if iss.severity == IssueSeverity.WARNING)
        if warn_count > cfg.max_warning_issues:
            return (False, f"warning_issues {warn_count} > {cfg.max_warning_issues}")
    if cfg.require_two_finger and s.multifinger_ratio > 0.0:
        return (False, f"multifinger_ratio {s.multifinger_ratio:.4f} > 0")
    return (True, "")


def note_record_to_feature_vector(rec: MLNoteRecord) -> list[float]:
    """Convert one MLNoteRecord into the fixed 18-dimensional numeric feature vector."""
    dt_prev = math.log1p(max(rec.dt_prev_any_ms, 0) / 1000.0) if rec.dt_prev_any_ms is not None else 0.0
    dt_same = (
        math.log1p(max(rec.dt_prev_same_finger_ms, 0) / 1000.0)
        if rec.dt_prev_same_finger_ms is not None
        else 0.0
    )
    kind = rec.note_kind
    col = rec.arc_color
    return [
        round(rec.nx, 5),
        round(rec.ny, 5),
        round(rec.end_nx, 5),
        round(rec.end_ny, 5),
        round(rec.duration_ms / 1000.0, 5),
        round(dt_prev, 5),
        round(dt_same, 5),
        round(rec.bpm / 200.0, 5),
        round(rec.effective_scroll_bpm / 200.0, 5),
        round(rec.beat_phase_sin, 5),
        round(rec.beat_phase_cos, 5),
        1.0 if kind == "tap" else 0.0,
        1.0 if kind == "hold" else 0.0,
        1.0 if kind == "arc_chain" else 0.0,
        1.0 if kind == "arctap" else 0.0,
        1.0 if (kind == "arc_chain" and col == 0) else 0.0,
        1.0 if (kind == "arc_chain" and col == 1) else 0.0,
        1.0 if (kind == "arc_chain" and col is not None and col >= 2) else 0.0,
    ]


def slice_records_to_windows(
    records: list[MLNoteRecord],
    summary: MLChartSummary,
    *,
    window_size: int = 64,
    stride: int = 32,
    pad: bool = True,
    split: Literal["train", "val", "test"] | None = None,
) -> list[MLSequenceWindow]:
    """Slice note-level records into strided sliding sequence windows ready for PyTorch training."""
    if not records:
        return []
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if stride <= 0:
        raise ValueError("stride must be positive")

    target_split = split or assign_chart_split(summary.chart_id)
    n_feats = len(FEATURE_NAMES)
    zero_row = [0.0] * n_feats

    starts = list(range(0, len(records), stride))
    windows: list[MLSequenceWindow] = []
    for w_idx, start in enumerate(starts):
        chunk = records[start : start + window_size]
        if not chunk:
            continue
        if len(chunk) < window_size and not pad and start > 0:
            continue

        feats = [note_record_to_feature_vector(r) for r in chunk]
        hands = [HAND_VOCAB[r.assigned_hand.value] for r in chunk]
        fingers = [FINGER_VOCAB[r.assigned_finger.value] for r in chunk]
        mfs = [1 if r.is_multifinger else 0 for r in chunk]
        ergos = [round(r.cost_ergonomic, 4) for r in chunk]
        mask = [1] * len(chunk)

        valid_len = len(chunk)
        ergo_mean = sum(ergos) / valid_len
        is_two_finger = all(m == 0 for m in mfs)

        if pad and valid_len < window_size:
            pad_len = window_size - valid_len
            feats.extend([list(zero_row) for _ in range(pad_len)])
            hands.extend([PAD_IGNORE_INDEX] * pad_len)
            fingers.extend([PAD_IGNORE_INDEX] * pad_len)
            mfs.extend([PAD_IGNORE_INDEX] * pad_len)
            ergos.extend([0.0] * pad_len)
            mask.extend([0] * pad_len)

        windows.append(
            MLSequenceWindow(
                window_id=f"{summary.chart_id}_w{w_idx:04d}",
                chart_id=summary.chart_id,
                split=target_split,
                start_note_index=start,
                length=valid_len,
                window_size=window_size,
                chart_flow_score=summary.flow_quality_score,
                window_ergonomic_mean=round(ergo_mean, 4),
                is_two_finger_window=is_two_finger,
                features=feats,
                hand_labels=hands,
                finger_labels=fingers,
                multifinger_labels=mfs,
                ergonomic_costs=ergos,
                attention_mask=mask,
            )
        )
        if start + window_size >= len(records):
            break

    return windows


def _compute_feature_stats(
    windows: list[MLSequenceWindow],
    *,
    train_only: bool = True,
) -> tuple[list[float], list[float]]:
    n_dim = len(FEATURE_NAMES)
    pool = [w for w in windows if (not train_only or w.split == "train")]
    if not pool:
        pool = windows

    sums = [0.0] * n_dim
    sq_sums = [0.0] * n_dim
    count = 0

    for w in pool:
        for row, m in zip(w.features, w.attention_mask):
            if m == 0:
                continue
            count += 1
            for d in range(n_dim):
                v = row[d]
                sums[d] += v
                sq_sums[d] += v * v

    if count == 0:
        return ([0.0] * n_dim, [1.0] * n_dim)

    means = [s / count for s in sums]
    stds = []
    for d in range(n_dim):
        var = max(0.0, (sq_sums[d] / count) - (means[d] * means[d]))
        stds.append(max(math.sqrt(var), 1e-6))

    return ([round(x, 6) for x in means], [round(x, 6) for x in stds])


def build_ml_dataset(
    input_paths: list[Path],
    *,
    window_size: int = 64,
    stride: int = 32,
    pad: bool = True,
    filter_cfg: ChartFilterConfig | None = None,
    device: DeviceProfile = DeviceProfile.TABLET_INDEX,
    split_ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
) -> tuple[list[MLSequenceWindow], MLDatasetManifest]:
    """Filter charts, assign deterministic chart-level splits, slice sequence windows, and build manifest."""
    cfg = filter_cfg or ChartFilterConfig()
    aff_files: list[Path] = []
    for p in input_paths:
        if p.is_dir():
            aff_files.extend(sorted(p.rglob("*.aff")))
        else:
            aff_files.append(p)

    # Deduplicate preserving order
    seen: set[Path] = set()
    unique_files: list[Path] = []
    for p in aff_files:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique_files.append(p)

    windows: list[MLSequenceWindow] = []
    rejected: dict[str, str] = {}
    split_chart_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    split_window_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}

    total_notes_accepted = 0
    left_notes = 0
    mf_notes = 0
    accepted_charts = 0

    for fp in unique_files:
        chart_id = fp.stem
        chart = parse_aff(fp)
        beat_grid = BeatGrid(chart)
        data = extract_playable_data(chart)

        charter_paths = solve_handing(chart, mode=SolverMode.CHARTER, device=device, data=data)
        player_paths = solve_handing(chart, mode=SolverMode.PLAYER, device=device, data=data)
        issues = detect_audit_issues(chart, beat_grid, data, charter_paths, player_paths)
        summary = compute_chart_summary(
            chart=chart,
            data=data,
            charter_path=charter_paths[0],
            player_path=player_paths[0] if player_paths else None,
            issues=issues,
            chart_id=chart_id,
            device_profile=device,
        )
        report = AnalysisReport(
            chart_id=chart_id,
            source_path=chart.source_path,
            device_profile=device,
            charter_paths=charter_paths,
            player_paths=player_paths,
            issues=issues,
            summary=summary,
            parse_warnings=chart.warnings,
        )

        ok, reason = evaluate_chart_filter(report, cfg)
        if not ok:
            rejected[chart_id] = reason
            continue

        recs = extract_ml_records(chart, report, beat_grid=beat_grid, data=data)
        split = assign_chart_split(chart_id, split_ratios)
        chart_windows = slice_records_to_windows(
            recs,
            summary,
            window_size=window_size,
            stride=stride,
            pad=pad,
            split=split,
        )
        if not chart_windows:
            rejected[chart_id] = "no_windows_generated"
            continue

        accepted_charts += 1
        split_chart_counts[split] += 1
        split_window_counts[split] += len(chart_windows)
        windows.extend(chart_windows)

        total_notes_accepted += len(recs)
        left_notes += sum(1 for r in recs if r.assigned_hand == HandSide.L)
        mf_notes += sum(1 for r in recs if r.is_multifinger)

    means, stds = _compute_feature_stats(windows, train_only=True)
    left_ratio = (left_notes / total_notes_accepted) if total_notes_accepted > 0 else 0.5
    mf_ratio = (mf_notes / total_notes_accepted) if total_notes_accepted > 0 else 0.0

    manifest = MLDatasetManifest(
        feature_names=list(FEATURE_NAMES),
        hand_vocab=dict(HAND_VOCAB),
        finger_vocab=dict(FINGER_VOCAB),
        pad_label_ignore_index=PAD_IGNORE_INDEX,
        window_size=window_size,
        stride=stride,
        padded=pad,
        filter_config=cfg,
        total_charts_scanned=len(unique_files),
        accepted_charts=accepted_charts,
        rejected_charts=rejected,
        split_chart_counts=split_chart_counts,
        split_window_counts=split_window_counts,
        total_notes_accepted=total_notes_accepted,
        hand_balance_left_ratio=round(left_ratio, 4),
        multifinger_note_ratio=round(mf_ratio, 4),
        feature_mean=means,
        feature_std=stds,
    )
    return (windows, manifest)


def write_windows_jsonl(windows: list[MLSequenceWindow], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for win in windows:
            fh.write(json.dumps(win.model_dump(mode="json"), ensure_ascii=False) + "\n")


def export_windows_npz(
    windows: list[MLSequenceWindow],
    manifest: MLDatasetManifest,
    output_path: Path,
) -> None:
    """Export padded windows to a compressed NumPy .npz archive (requires numpy)."""
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "numpy is required for --npz-out; use JSONL output or install numpy"
        ) from exc

    if not manifest.padded:
        raise ValueError("export_windows_npz requires padded windows (--pad)")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    features = np.asarray([w.features for w in windows], dtype=np.float32)
    hand_labels = np.asarray([w.hand_labels for w in windows], dtype=np.int64)
    finger_labels = np.asarray([w.finger_labels for w in windows], dtype=np.int64)
    mf_labels = np.asarray([w.multifinger_labels for w in windows], dtype=np.int64)
    ergo_costs = np.asarray([w.ergonomic_costs for w in windows], dtype=np.float32)
    attention_mask = np.asarray([w.attention_mask for w in windows], dtype=np.uint8)
    splits = np.asarray([w.split for w in windows])
    np.savez_compressed(
        output_path,
        features=features,
        hand_labels=hand_labels,
        finger_labels=finger_labels,
        multifinger_labels=mf_labels,
        ergonomic_costs=ergo_costs,
        attention_mask=attention_mask,
        splits=splits,
        feature_mean=np.asarray(manifest.feature_mean, dtype=np.float32),
        feature_std=np.asarray(manifest.feature_std, dtype=np.float32),
    )
