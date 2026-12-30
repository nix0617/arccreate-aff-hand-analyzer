"""High-level public API and package exports for arccreate-aff-hand-analyzer."""

from __future__ import annotations

from pathlib import Path

from aff_hand_analyzer.advisor import detect_audit_issues, generate_counterfactual_suggestions
from aff_hand_analyzer.geometry import BeatGrid
from aff_hand_analyzer.ml_export import compute_chart_summary, extract_ml_records, write_jsonl
from aff_hand_analyzer.ml_pipeline import (
    build_ml_dataset,
    export_windows_npz,
    slice_records_to_windows,
    write_windows_jsonl,
)
from aff_hand_analyzer.models import (
    AffChart,
    AnalysisReport,
    AuditIssue,
    ChartFilterConfig,
    CostBreakdown,
    DeviceProfile,
    FingerId,
    HandSide,
    IssueCategory,
    IssueSeverity,
    MLChartSummary,
    MLDatasetManifest,
    MLNoteRecord,
    MLSequenceWindow,
    NoteAssignment,
    PlayerStrategy,
    SolvedPath,
    SolverMode,
    Suggestion,
)
from aff_hand_analyzer.parser import parse_aff
from aff_hand_analyzer.server import create_preview_server
from aff_hand_analyzer.solver import extract_playable_data, solve_handing
from aff_hand_analyzer.visualizer import (
    render_handing_html,
    render_handing_svg,
    render_preview_app_html,
    write_visualization,
)


def analyze_aff(
    source: str | Path | AffChart,
    *,
    chart_id: str | None = None,
    mode: SolverMode | str = "both",
    device: DeviceProfile | str = DeviceProfile.TABLET_INDEX,
    player_strategy: PlayerStrategy | str = PlayerStrategy.BALANCED,
    compute_all_player_strategies: bool = True,
    top_k: int = 3,
    beam_width: int = 24,
    enable_suggestions: bool = True,
) -> AnalysisReport:
    """Parse (if needed) and analyze an ArcCreate .aff chart."""
    if isinstance(source, AffChart):
        chart = source
        cid = chart_id or (Path(chart.source_path).stem if chart.source_path else "inline_chart")
    else:
        chart = parse_aff(source)
        if chart_id:
            cid = chart_id
        elif isinstance(source, Path):
            cid = source.stem
        else:
            cid = "inline_chart"

    dev = DeviceProfile(device) if isinstance(device, str) else device
    mode_str = mode.value if isinstance(mode, SolverMode) else mode.lower()
    p_strat = PlayerStrategy(player_strategy) if isinstance(player_strategy, str) else player_strategy

    beat_grid = BeatGrid(chart)
    data = extract_playable_data(chart)

    charter_paths = []
    player_paths = []
    player_strategy_paths: dict[str, list[SolvedPath]] = {}
    if mode_str in ("charter", "both"):
        charter_paths = solve_handing(
            chart,
            mode=SolverMode.CHARTER,
            device=dev,
            top_k=top_k,
            beam_width=beam_width,
            data=data,
        )
    if mode_str in ("player", "both"):
        if compute_all_player_strategies and dev == DeviceProfile.TABLET_INDEX:
            for st in (
                PlayerStrategy.BALANCED,
                PlayerStrategy.MIN_MOVEMENT,
                PlayerStrategy.MIN_JACK,
                PlayerStrategy.MIN_CROSSHAND,
            ):
                st_top_k = top_k if st == p_strat else 1
                player_strategy_paths[st.value] = solve_handing(
                    chart,
                    mode=SolverMode.PLAYER,
                    device=dev,
                    player_strategy=st,
                    top_k=st_top_k,
                    beam_width=beam_width,
                    data=data,
                )
            player_paths = player_strategy_paths.get(p_strat.value, [])
        else:
            player_paths = solve_handing(
                chart,
                mode=SolverMode.PLAYER,
                device=dev,
                player_strategy=p_strat,
                top_k=top_k,
                beam_width=beam_width,
                data=data,
            )
            player_strategy_paths[p_strat.value] = player_paths

    # Ensure charter_paths has at least primary result when computing summary/audit in player-only mode
    audit_primary_paths = charter_paths if charter_paths else player_paths
    if mode_str == "player":
        issues: list[AuditIssue] = []
    else:
        issues = detect_audit_issues(chart, beat_grid, data, charter_paths, player_paths)
        if enable_suggestions and issues:
            issues = generate_counterfactual_suggestions(
                chart, beat_grid, data, charter_paths, player_paths, issues, dev
            )

    summary = compute_chart_summary(
        chart=chart,
        data=data,
        charter_path=audit_primary_paths[0],
        player_path=player_paths[0] if player_paths else None,
        issues=issues,
        chart_id=cid,
        device_profile=dev,
    )

    return AnalysisReport(
        chart_id=cid,
        source_path=chart.source_path,
        device_profile=dev,
        charter_paths=charter_paths,
        player_paths=player_paths,
        player_strategy_paths=player_strategy_paths,
        issues=issues,
        summary=summary,
        parse_warnings=chart.warnings,
    )


def export_ml_records(
    source: str | Path,
    *,
    chart_id: str | None = None,
    device: DeviceProfile | str = DeviceProfile.TABLET_INDEX,
) -> tuple[list[MLNoteRecord], MLChartSummary]:
    """Convenience helper returning per-note ML records and chart summary."""
    chart = parse_aff(source)
    beat_grid = BeatGrid(chart)
    data = extract_playable_data(chart)
    report = analyze_aff(chart, chart_id=chart_id, mode="both", device=device)
    records = extract_ml_records(chart, report, beat_grid=beat_grid, data=data)
    return (records, report.summary)


__all__ = [
    "AffChart",
    "AnalysisReport",
    "AuditIssue",
    "ChartFilterConfig",
    "CostBreakdown",
    "DeviceProfile",
    "FingerId",
    "HandSide",
    "IssueCategory",
    "IssueSeverity",
    "MLChartSummary",
    "MLDatasetManifest",
    "MLNoteRecord",
    "MLSequenceWindow",
    "NoteAssignment",
    "PlayerStrategy",
    "SolvedPath",
    "SolverMode",
    "Suggestion",
    "analyze_aff",
    "build_ml_dataset",
    "create_preview_server",
    "export_ml_records",
    "export_windows_npz",
    "extract_ml_records",
    "parse_aff",
    "render_handing_html",
    "render_handing_svg",
    "render_preview_app_html",
    "slice_records_to_windows",
    "write_jsonl",
    "write_visualization",
    "write_windows_jsonl",
]
