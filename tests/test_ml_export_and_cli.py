import json
import tempfile
import unittest
from pathlib import Path

from click.testing import CliRunner

from aff_hand_analyzer.cli import main
from aff_hand_analyzer.models import MLChartSummary, MLNoteRecord

FIXTURE = Path(__file__).parent / "fixtures" / "audit_showcase.aff"


class TestMLExportAndCLI(unittest.TestCase):
    def setUp(self) -> None:
        self.runner = CliRunner()

    def test_cli_analyze_text_and_json(self) -> None:
        res_txt = self.runner.invoke(main, ["analyze", str(FIXTURE), "--mode", "both", "--format", "text"])
        self.assertEqual(res_txt.exit_code, 0, res_txt.output)
        self.assertIn("手序審譜報告", res_txt.output)
        self.assertIn("Bar ", res_txt.output)
        self.assertIn("建議方案", res_txt.output)

        res_json = self.runner.invoke(main, ["analyze", str(FIXTURE), "--mode", "both", "--format", "json"])
        self.assertEqual(res_json.exit_code, 0, res_json.output)
        payload = json.loads(res_json.output)
        self.assertIn("summary", payload)
        self.assertIn("issues", payload)
        self.assertGreater(len(payload["issues"]), 0)

    def test_cli_ml_export_jsonl_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_jsonl = Path(td) / "notes.jsonl"
            out_summary = Path(td) / "summary.json"
            res = self.runner.invoke(
                main,
                ["ml-export", str(FIXTURE), "-o", str(out_jsonl), "--summary-out", str(out_summary)],
            )
            self.assertEqual(res.exit_code, 0, res.output)
            lines = out_jsonl.read_text(encoding="utf-8").strip().splitlines()
            self.assertGreater(len(lines), 10)
            for ln in lines:
                rec = MLNoteRecord.model_validate_json(ln)
                self.assertEqual(rec.chart_id, "audit_showcase")

            summary = MLChartSummary.model_validate_json(out_summary.read_text(encoding="utf-8"))
            self.assertEqual(summary.excluded_noinput_notes, 3)
            self.assertEqual(summary.mine_notes, 1)

    def test_cli_schema_command(self) -> None:
        for target in ("report", "ml-note", "ml-summary"):
            res = self.runner.invoke(main, ["schema", "--target", target])
            self.assertEqual(res.exit_code, 0, res.output)
            schema = json.loads(res.output)
            self.assertIn("properties", schema)


if __name__ == "__main__":
    unittest.main()
