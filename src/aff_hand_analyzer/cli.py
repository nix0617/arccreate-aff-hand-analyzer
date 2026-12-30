"""Command-line interface for arccreate-aff-hand-analyzer."""

from __future__ import annotations

import json
from pathlib import Path

import click

from aff_hand_analyzer import (
    analyze_aff,
    build_ml_dataset,
    extract_ml_records,
    parse_aff,
    write_jsonl,
    write_visualization,
)
from aff_hand_analyzer.geometry import BeatGrid
from aff_hand_analyzer.ml_pipeline import export_windows_npz, write_windows_jsonl
from aff_hand_analyzer.models import (
    AnalysisReport,
    ChartFilterConfig,
    DeviceProfile,
    IssueSeverity,
    MLChartSummary,
    MLDatasetManifest,
    MLNoteRecord,
    MLSequenceWindow,
    PlayerStrategy,
)
from aff_hand_analyzer.solver import extract_playable_data

_SEV_ICON = {
    IssueSeverity.ERROR: "[ERROR]",
    IssueSeverity.WARNING: "[WARN ]",
    IssueSeverity.INFO: "[INFO ]",
}


def _format_text_report(report: AnalysisReport, *, show_notes: bool = False) -> str:
    s = report.summary
    two_finger_rate = (1.0 - s.multifinger_ratio) * 100.0
    lines: list[str] = [
        "=" * 72,
        f"ArcCreate .aff 手序審譜報告 — {report.chart_id}",
        "=" * 72,
        f"設備模型      : {s.device_profile.value}",
        f"譜面流暢評分  : {s.flow_quality_score:.1f} / 100.0",
        f"物件統計      : Tap={s.total_raw_taps}, Hold={s.total_raw_holds}, Arc={s.total_raw_arcs}, "
        f"ArcTap={s.total_raw_arctaps} | 可判定物件={s.total_playable_objects}",
        f"特殊組排除    : noinput/autoplay 排除 {s.excluded_noinput_notes} 鍵 | 地雷物件 {s.mine_notes} 鍵",
        f"密度 (NPS)    : 平均 {s.nps_mean:.2f} | P95 {s.nps_p95:.2f} | 峰值(1s) {s.nps_peak_1s:.2f}",
        "-" * 72,
        "手序指標：",
        f"  雙指覆蓋率       : {two_finger_rate:.1f}%  (多指例外率: {s.multifinger_ratio * 100.0:.1f}%)",
        f"  交互交替率       : {s.alternation_ratio * 100.0:.1f}%",
        f"  反手比例         : {s.crosshand_ratio * 100.0:.1f}%",
        f"  蛇色正攻合規率   : {s.arc_color_compliance_rate * 100.0:.1f}%",
    ]
    if s.charter_player_alignment_rate is not None:
        lines.append(f"  正攻/實戰一致率  : {s.charter_player_alignment_rate * 100.0:.1f}%")
    lines.append(
        f"  體感負荷 (Ergo)  : Mean={s.ergonomic_cost_mean:.2f}, P95={s.ergonomic_cost_p95:.2f}, Max={s.ergonomic_cost_max:.2f}"
    )

    if report.parse_warnings:
        lines.append("-" * 72)
        lines.append(f"解析警告 ({len(report.parse_warnings)} 筆)：")
        for w in report.parse_warnings[:10]:
            lines.append(f"  - 行 {w.line}: {w.message}")

    lines.append("-" * 72)
    if not report.issues:
        lines.append("審譜結果：未發現明顯手序異常或正攻衝突。")
    else:
        lines.append(f"審譜問題與建議 ({len(report.issues)} 筆)：")
        for iss in report.issues:
            line_str = ",".join(str(x) for x in iss.line_numbers) if iss.line_numbers else "-"
            lines.append(
                f"\n{_SEV_ICON[iss.severity]} {iss.category.value} | {iss.bar_beat_label} | 行: {line_str}"
            )
            lines.append(f"  診斷：{iss.message_zh}")
            if iss.suggestions:
                lines.append("  建議方案：")
                for sug in iss.suggestions:
                    tag = "譜師改譜" if sug.target == "charter" else "玩家拆譜"
                    lines.append(f"    • [{tag}] {sug.summary_zh}")
                    if sug.original_aff_snippet and sug.suggested_aff_snippet:
                        lines.append(f"      原句: {sug.original_aff_snippet}")
                        lines.append(f"      建議: {sug.suggested_aff_snippet}")

    if show_notes:
        active_path = report.charter_paths[0] if report.charter_paths else (report.player_paths[0] if report.player_paths else None)
        if active_path and active_path.ordered_assignments:
            lines.append("-" * 72)
            lines.append(f"逐鍵手序 ({active_path.mode.value} Rank #1)：")
            lines.append(f"  {'Time(ms)':>8}  {'Kind':<10}  {'(nx,ny)':<13}  {'Finger':<6}  {'MF':<3}  {'Cross':<5}  {'Cost':>6}")
            for na in active_path.ordered_assignments:
                mf_s = f"Y({na.concurrent_fingers})" if na.is_multifinger else "-"
                cr_s = f"{na.crosshand_depth:.2f}" if na.is_crosshand else "-"
                lines.append(
                    f"  {na.timing:>8}  {na.note_kind:<10}  ({na.nx:+.2f},{na.ny:.2f})  "
                    f"{na.finger.value:<6}  {mf_s:<4}  {cr_s:<5}  {na.cost.total:>6.2f}"
                )

    lines.append("=" * 72)
    return "\n".join(lines)


@click.group()
def main() -> None:
    """ArcCreate .aff dual-mode handing analyzer, charter auditor, and ML feature exporter."""


@main.command("analyze")
@click.argument("aff_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--mode",
    type=click.Choice(["charter", "player", "both"], case_sensitive=False),
    default="both",
    show_default=True,
    help="Solver mode: charter (正攻審譜), player (實戰拆譜), or both.",
)
@click.option(
    "--device",
    type=click.Choice([d.value for d in DeviceProfile], case_sensitive=False),
    default=DeviceProfile.TABLET_INDEX.value,
    show_default=True,
    help="Device ergonomics profile.",
)
@click.option(
    "--player-strategy",
    type=click.Choice([s.value for s in PlayerStrategy], case_sensitive=False),
    default=PlayerStrategy.BALANCED.value,
    show_default=True,
    help="Player strategy profile: balanced (整體最好), min_movement (最少位移), min_jack (最少爆發), min_crosshand (最少反手).",
)
@click.option(
    "--format",
    "fmt",
    type=click.Choice(["text", "json"], case_sensitive=False),
    default="text",
    show_default=True,
    help="Output format.",
)
@click.option(
    "-o",
    "--output",
    "out_path",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Optional output file path.",
)
@click.option("--show-notes", is_flag=True, help="Include per-note hand assignment table in text output.")
@click.option("--no-suggestions", is_flag=True, help="Skip counterfactual What-If suggestion search.")
def analyze_cmd(
    aff_path: Path,
    mode: str,
    device: str,
    player_strategy: str,
    fmt: str,
    out_path: Path | None,
    show_notes: bool,
    no_suggestions: bool,
) -> None:
    """Analyze a single ArcCreate .aff chart and print audit diagnostics & suggestions."""
    report = analyze_aff(
        aff_path,
        mode=mode.lower(),
        device=DeviceProfile(device.lower()),
        player_strategy=PlayerStrategy(player_strategy.lower()),
        enable_suggestions=not no_suggestions,
    )
    if fmt.lower() == "json":
        payload = json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2)
    else:
        payload = _format_text_report(report, show_notes=show_notes)

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload + "\n", encoding="utf-8")
        click.echo(f"已寫入報告至：{out_path}")
    else:
        click.echo(payload)


@main.command("ml-export")
@click.argument("input_path", type=click.Path(exists=True, path_type=Path))
@click.option(
    "-o",
    "--output",
    "output_jsonl",
    type=click.Path(dir_okay=False, path_type=Path),
    required=True,
    help="Destination JSONL file path for per-note ML records.",
)
@click.option(
    "--summary-out",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Optional JSON output path for chart-level ML summary metrics.",
)
@click.option(
    "--device",
    type=click.Choice([d.value for d in DeviceProfile], case_sensitive=False),
    default=DeviceProfile.TABLET_INDEX.value,
    show_default=True,
)
def ml_export_cmd(
    input_path: Path,
    output_jsonl: Path,
    summary_out: Path | None,
    device: str,
) -> None:
    """Export ML-ready note-level JSONL records from an .aff file or directory of .aff files."""
    aff_files = sorted(input_path.rglob("*.aff")) if input_path.is_dir() else [input_path]
    if not aff_files:
        raise click.ClickException(f"No .aff files found under {input_path}")

    all_records: list[MLNoteRecord] = []
    summaries: list[dict] = []
    dev = DeviceProfile(device.lower())

    for fp in aff_files:
        chart = parse_aff(fp)
        beat_grid = BeatGrid(chart)
        data = extract_playable_data(chart)
        report = analyze_aff(chart, chart_id=fp.stem, mode="both", device=dev, enable_suggestions=False)
        recs = extract_ml_records(chart, report, beat_grid=beat_grid, data=data)
        all_records.extend(recs)
        summaries.append(report.summary.model_dump(mode="json"))

    write_jsonl(all_records, output_jsonl)
    if summary_out is not None:
        summary_out.parent.mkdir(parents=True, exist_ok=True)
        summary_payload = summaries[0] if len(summaries) == 1 else summaries
        summary_out.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    click.echo(f"已匯出 {len(aff_files)} 份譜面共 {len(all_records)} 筆 note 特徵至：{output_jsonl}")


@main.command("ml-dataset")
@click.argument("input_path", type=click.Path(exists=True, path_type=Path))
@click.option(
    "-o",
    "--output",
    "output_jsonl",
    type=click.Path(dir_okay=False, path_type=Path),
    required=True,
    help="Destination JSONL file path for sliding-window ML sequences.",
)
@click.option(
    "--manifest-out",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Optional JSON output path for dataset manifest & Z-score stats.",
)
@click.option(
    "--npz-out",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Optional compressed NumPy .npz output path (requires numpy).",
)
@click.option("--window-size", type=int, default=64, show_default=True)
@click.option("--stride", type=int, default=32, show_default=True)
@click.option("--pad/--no-pad", default=True, show_default=True)
@click.option("--min-quality", type=float, default=0.0, show_default=True)
@click.option("--max-errors", type=int, default=None)
@click.option("--two-finger-only", is_flag=True, help="Exclude charts containing multi-finger exceptions.")
@click.option(
    "--device",
    type=click.Choice([d.value for d in DeviceProfile], case_sensitive=False),
    default=DeviceProfile.TABLET_INDEX.value,
    show_default=True,
)
def ml_dataset_cmd(
    input_path: Path,
    output_jsonl: Path,
    manifest_out: Path | None,
    npz_out: Path | None,
    window_size: int,
    stride: int,
    pad: bool,
    min_quality: float,
    max_errors: int | None,
    two_finger_only: bool,
    device: str,
) -> None:
    """Filter charts, split deterministically, slice sliding windows, and export an ML dataset."""
    cfg = ChartFilterConfig(
        min_flow_quality_score=min_quality,
        max_error_issues=max_errors,
        require_two_finger=two_finger_only,
    )
    windows, manifest = build_ml_dataset(
        [input_path],
        window_size=window_size,
        stride=stride,
        pad=pad,
        filter_cfg=cfg,
        device=DeviceProfile(device.lower()),
    )
    write_windows_jsonl(windows, output_jsonl)
    if manifest_out is not None:
        manifest_out.parent.mkdir(parents=True, exist_ok=True)
        manifest_out.write_text(
            json.dumps(manifest.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    if npz_out is not None:
        try:
            export_windows_npz(windows, manifest, npz_out)
        except (RuntimeError, ValueError) as exc:
            raise click.ClickException(str(exc)) from exc

    click.echo(
        f"已建立資料集：掃描 {manifest.total_charts_scanned} 份 / 納入 {manifest.accepted_charts} 份譜面，"
        f"共 {len(windows)} 個序列視窗 → {output_jsonl}"
    )


@main.command("visualize")
@click.argument("aff_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "-o",
    "--output",
    "output_path",
    type=click.Path(dir_okay=False, path_type=Path),
    required=True,
    help="Output file path (.html for interactive offline preview, .svg for static vector preview).",
)
@click.option(
    "--mode",
    type=click.Choice(["charter", "player", "both"], case_sensitive=False),
    default="both",
    show_default=True,
    help="Solver mode(s) to include in visualization.",
)
@click.option(
    "--device",
    type=click.Choice([d.value for d in DeviceProfile], case_sensitive=False),
    default=DeviceProfile.TABLET_INDEX.value,
    show_default=True,
)
@click.option(
    "--player-strategy",
    type=click.Choice([s.value for s in PlayerStrategy], case_sensitive=False),
    default=PlayerStrategy.BALANCED.value,
    show_default=True,
    help="Default player strategy profile for preview.",
)
@click.option(
    "--ms-per-column",
    type=int,
    default=4000,
    show_default=True,
    help="Milliseconds displayed per vertical track column.",
)
def visualize_cmd(
    aff_path: Path,
    output_path: Path,
    mode: str,
    device: str,
    player_strategy: str,
    ms_per_column: int,
) -> None:
    """Export a 2D SVG or self-contained offline HTML track handing preview."""
    chart = parse_aff(aff_path)
    report = analyze_aff(
        chart,
        chart_id=aff_path.stem,
        mode=mode.lower(),
        device=DeviceProfile(device.lower()),
        player_strategy=PlayerStrategy(player_strategy.lower()),
    )
    svg_mode = "player" if mode.lower() == "player" else "charter"
    write_visualization(chart, report, output_path, mode=svg_mode, ms_per_column=ms_per_column)
    click.echo(f"已輸出 2D 手序視覺化至：{output_path}")


@main.command("schema")
@click.option(
    "--target",
    type=click.Choice(
        ["report", "ml-note", "ml-summary", "ml-window", "ml-manifest"],
        case_sensitive=False,
    ),
    default="report",
    show_default=True,
    help="Target model whose JSON Schema should be printed.",
)
def schema_cmd(target: str) -> None:
    """Print Pydantic JSON Schema for downstream ML / API integration."""
    t = target.lower()
    if t == "report":
        sch = AnalysisReport.model_json_schema()
    elif t == "ml-note":
        sch = MLNoteRecord.model_json_schema()
    elif t == "ml-window":
        sch = MLSequenceWindow.model_json_schema()
    elif t == "ml-manifest":
        sch = MLDatasetManifest.model_json_schema()
    else:
        sch = MLChartSummary.model_json_schema()
    click.echo(json.dumps(sch, ensure_ascii=False, indent=2))


@main.command("serve")
@click.option("--host", type=str, default="127.0.0.1", show_default=True, help="Bind host address.")
@click.option("--port", type=int, default=8765, show_default=True, help="Bind TCP port.")
@click.option(
    "--aff",
    "initial_aff",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Optional initial .aff chart to preload on startup.",
)
@click.option("--no-browser", is_flag=True, help="Do not automatically open the browser.")
def serve_cmd(host: str, port: int, initial_aff: Path | None, no_browser: bool) -> None:
    """Start the local interactive 3D preview web server supporting .aff upload and .ogg audio sync."""
    from aff_hand_analyzer.server import run_preview_server

    run_preview_server(host=host, port=port, initial_aff=initial_aff, open_browser=not no_browser)
