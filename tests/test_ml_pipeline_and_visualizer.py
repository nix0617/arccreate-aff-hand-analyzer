import json
import tempfile
import unittest
from pathlib import Path

from click.testing import CliRunner

from aff_hand_analyzer import (
    ChartFilterConfig,
    analyze_aff,
    build_ml_dataset,
    parse_aff,
    render_handing_html,
    render_handing_svg,
)
from aff_hand_analyzer.cli import main
from aff_hand_analyzer.ml_pipeline import FEATURE_NAMES, PAD_IGNORE_INDEX
from aff_hand_analyzer.models import MLDatasetManifest, MLSequenceWindow

FIXTURE = Path(__file__).parent / "fixtures" / "audit_showcase.aff"


def _clean_stream_aff(n_notes: int = 16) -> str:
    lines = ["AudioOffset:0", "-", "timing(0,150.00,4.00);"]
    lanes = [1, 4, 2, 3]
    for i in range(n_notes):
        lines.append(f"({i * 150},{lanes[i % 4]});")
    return "\n".join(lines) + "\n"


class TestMLPipelineAndVisualizer(unittest.TestCase):
    def setUp(self) -> None:
        self.runner = CliRunner()

    def test_build_ml_dataset_filtering_splits_and_window_dims(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for idx in range(5):
                (root / f"clean_{idx}.aff").write_text(_clean_stream_aff(20), encoding="utf-8")
            (root / "bad_showcase.aff").write_text(FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")
            (root / "tiny.aff").write_text("AudioOffset:0\n-\ntiming(0,120,4);\n(0,1);\n", encoding="utf-8")

            cfg = ChartFilterConfig(
                min_flow_quality_score=50.0,
                max_error_issues=0,
                require_two_finger=True,
                min_playable_notes=4,
            )
            windows, manifest = build_ml_dataset(
                [root],
                window_size=8,
                stride=4,
                pad=True,
                filter_cfg=cfg,
            )
            self.assertEqual(manifest.total_charts_scanned, 7)
            self.assertEqual(manifest.accepted_charts, 5)
            self.assertIn("bad_showcase", manifest.rejected_charts)
            self.assertIn("tiny", manifest.rejected_charts)
            self.assertEqual(len(manifest.feature_names), len(FEATURE_NAMES))
            self.assertEqual(len(manifest.feature_mean), len(FEATURE_NAMES))
            self.assertEqual(len(manifest.feature_std), len(FEATURE_NAMES))
            self.assertTrue(all(s >= 1e-6 for s in manifest.feature_std))

            # Verify no chart leaks across splits
            chart_to_splits: dict[str, set[str]] = {}
            for w in windows:
                chart_to_splits.setdefault(w.chart_id, set()).add(w.split)
                self.assertEqual(len(w.features), 8)
                self.assertEqual(len(w.features[0]), 18)
                self.assertEqual(len(w.hand_labels), 8)
                self.assertEqual(len(w.finger_labels), 8)
                self.assertEqual(len(w.multifinger_labels), 8)
                self.assertEqual(len(w.attention_mask), 8)
                for lbl, m in zip(w.hand_labels, w.attention_mask):
                    if m == 0:
                        self.assertEqual(lbl, PAD_IGNORE_INDEX)
            self.assertTrue(all(len(sps) == 1 for sps in chart_to_splits.values()))

            # Deterministic split check across repeated runs
            windows2, _ = build_ml_dataset([root], window_size=8, stride=4, pad=True, filter_cfg=cfg)
            self.assertEqual([(w.window_id, w.split) for w in windows], [(w.window_id, w.split) for w in windows2])

    def test_cli_ml_dataset_and_extended_schemas(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_jsonl = root / "windows.jsonl"
            out_manifest = root / "manifest.json"
            res = self.runner.invoke(
                main,
                [
                    "ml-dataset",
                    str(FIXTURE),
                    "-o",
                    str(out_jsonl),
                    "--manifest-out",
                    str(out_manifest),
                    "--window-size",
                    "16",
                    "--stride",
                    "8",
                ],
            )
            self.assertEqual(res.exit_code, 0, res.output)
            lines = out_jsonl.read_text(encoding="utf-8").strip().splitlines()
            self.assertGreaterEqual(len(lines), 1)
            win = MLSequenceWindow.model_validate_json(lines[0])
            self.assertEqual(win.window_size, 16)
            self.assertEqual(len(win.features[0]), 18)
            manifest = MLDatasetManifest.model_validate_json(out_manifest.read_text(encoding="utf-8"))
            self.assertEqual(manifest.accepted_charts, 1)

        for target in ("ml-window", "ml-manifest"):
            sres = self.runner.invoke(main, ["schema", "--target", target])
            self.assertEqual(sres.exit_code, 0, sres.output)
            self.assertIn("properties", json.loads(sres.output))

    def test_svg_html_visualizers_and_cli(self) -> None:
        chart = parse_aff(FIXTURE)
        report = analyze_aff(chart, chart_id="audit_showcase", mode="both")

        svg = render_handing_svg(chart, report, mode="charter", ms_per_column=4000)
        self.assertIn("<svg", svg)
        self.assertIn("L1", svg)
        self.assertIn("R1", svg)
        self.assertIn("data-issue-id=", svg)

        page = render_handing_html(chart, report, ms_per_column=4000)
        self.assertIn("<!DOCTYPE html>", page)
        self.assertIn("switchMode('charter')", page)
        self.assertIn("switchMode('player')", page)
        self.assertIn("jumpToIssue(", page)
        self.assertIn('id="view-charter"', page)
        self.assertIn('id="view-player"', page)
        self.assertIn('"end_ms"', page)
        self.assertIn('"cpts"', page)
        self.assertIn('"combo_times"', page)
        self.assertIn("readout-combo", page)
        self.assertIn("rng-hand-size", page)
        self.assertIn("rng-hand-alpha", page)
        self.assertIn("btn-rb", page)
        for fid_tok in ("'L0'", "'R0'", "'L1'", "'R1'", "'L2'", "'R2'", "'L3'", "'R3'"):
            self.assertIn(fid_tok, page)
        self.assertIn('data-strat="min_movement"', page)
        self.assertIn('data-strat="min_jack"', page)
        self.assertIn('data-strat="min_crosshand"', page)
        self.assertIn("btn-load-aff", page)
        self.assertIn("btn-download-html", page)
        self.assertIn("btn-download-json", page)
        self.assertIn("/*__CHART_DATA_START__*/", page)
        self.assertIn("btn-load-audio", page)
        self.assertIn("audio-el", page)
        self.assertIn("/api/analyze", page)
        self.assertIn("addEventListener('keydown'", page)
        self.assertIn("ArrowLeft", page)
        self.assertIn("ArrowRight", page)
        self.assertIn("Space", page)
        self.assertIn("L0/R0 拇指", svg)
        self.assertIn("L3/R3 無名", svg)

        with tempfile.TemporaryDirectory() as td:
            out_svg = Path(td) / "preview.svg"
            out_html = Path(td) / "preview.html"
            r1 = self.runner.invoke(main, ["visualize", str(FIXTURE), "-o", str(out_svg), "--mode", "charter"])
            self.assertEqual(r1.exit_code, 0, r1.output)
            self.assertIn("<svg", out_svg.read_text(encoding="utf-8"))

            r2 = self.runner.invoke(main, ["visualize", str(FIXTURE), "-o", str(out_html), "--mode", "both"])
            self.assertEqual(r2.exit_code, 0, r2.output)
            self.assertIn("<!DOCTYPE html>", out_html.read_text(encoding="utf-8"))

    def test_preview_server_endpoints(self) -> None:
        import json
        import threading
        import urllib.request

        from aff_hand_analyzer.server import create_preview_server

        server = create_preview_server(host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                html = resp.read().decode("utf-8")
                self.assertIn("<!DOCTYPE html>", html)
                self.assertIn("btn-load-aff", html)

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(health["ok"])
                self.assertIn("min_crosshand", health["strategies"])

            sample_aff = "AudioOffset:120\n-\ntiming(0,180.00,4.00);\n(500,1);\n(667,4);\n"
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/analyze",
                data=json.dumps({"aff_text": sample_aff, "filename": "demo.aff", "device": "tablet_index"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["chart_id"], "demo")
                self.assertEqual(payload["audio_offset"], 120)
                self.assertEqual(len(payload["notes"]), 2)
                self.assertIn("min_crosshand", payload["p_strats"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
