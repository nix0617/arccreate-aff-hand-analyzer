import unittest

from aff_hand_analyzer import analyze_aff
from aff_hand_analyzer.models import IssueCategory


class TestAdvisor(unittest.TestCase):
    def test_miscolored_arc_swap_suggestion(self) -> None:
        # L1 is locked on Lane 1 Hold when right-side Blue arc starts (forced wrong hand)
        aff = """AudioOffset:0
-
timing(0,150.00,4.00);
hold(0,1500,1);
arc(0,400,1.00,1.00,s,1.00,1.00,1,none,false);
arc(600,1400,1.00,1.00,s,1.00,1.00,0,none,false);
"""
        report = analyze_aff(aff, mode="both")
        color_issues = [i for i in report.issues if i.category == IssueCategory.ARC_COLOR_CONFLICT]
        self.assertTrue(len(color_issues) >= 1)
        sugs = color_issues[0].suggestions
        swap_sugs = [s for s in sugs if s.action_type == "swap_arc_color"]
        self.assertTrue(len(swap_sugs) >= 1, f"Expected swap_arc_color suggestion, got {sugs}")
        self.assertGreater(swap_sugs[0].cost_reduction_pct, 20.0)
        self.assertIn(",1,", swap_sugs[0].suggested_aff_snippet or "")

    def test_unintended_hold_tail_overlap_trim_suggestion(self) -> None:
        # Two holds ending 30ms after tap at 500ms
        aff = """AudioOffset:0
-
timing(0,150.00,4.00);
hold(0,530,1);
hold(0,530,4);
(500,2);
"""
        report = analyze_aff(aff, mode="both")
        mf_issues = [i for i in report.issues if i.category == IssueCategory.UNINTENDED_MULTIFINGER]
        self.assertTrue(len(mf_issues) >= 1)
        trim_sugs = [s for s in mf_issues[0].suggestions if s.action_type == "trim_hold_tail"]
        self.assertTrue(len(trim_sugs) >= 1, f"Expected trim_hold_tail suggestion, got {mf_issues[0].suggestions}")
        self.assertGreater(trim_sugs[0].cost_reduction_pct, 20.0)

    def test_displacement_jack_detection_and_lane_suggestion(self) -> None:
        # Left hand locked on Blue arc while Right hand forced to hit Lane 4 -> Lane 1 -> Lane 4 rapidly
        aff = """AudioOffset:0
-
timing(0,150.00,4.00);
arc(0,1500,0.00,0.00,s,1.00,1.00,0,none,false);
(200,4);
(280,1);
(360,4);
"""
        report = analyze_aff(aff, mode="both")
        jack_or_vel = [
            i
            for i in report.issues
            if i.category in (IssueCategory.DISPLACEMENT_JACK, IssueCategory.EXCESSIVE_HAND_VELOCITY)
        ]
        self.assertTrue(len(jack_or_vel) >= 1)
        self.assertTrue(any(s.action_type == "shift_lane" for i in jack_or_vel for s in i.suggestions))

    def test_charter_vs_player_divergence(self) -> None:
        # Blue arc on far right + Red arc on far left at same height => player swaps hands to eliminate deep crosshand collision
        aff = """AudioOffset:0
-
timing(0,150.00,4.00);
arc(0,1200,1.00,1.00,s,0.50,0.50,0,none,false);
arc(0,1200,0.00,0.00,s,0.50,0.50,1,none,false);
"""
        report = analyze_aff(aff, mode="both")
        div_issues = [i for i in report.issues if i.category == IssueCategory.CHARTER_PLAYER_DIVERGENCE]
        self.assertTrue(len(div_issues) >= 1, f"Expected divergence issue, got {[i.category for i in report.issues]}")
        player_sugs = [s for s in div_issues[0].suggestions if s.target == "player"]
        self.assertTrue(len(player_sugs) >= 1)

    def test_focal_window_undiluted_by_neighbor_arc_conflict(self) -> None:
        from pathlib import Path

        fixture = Path(__file__).parent / "fixtures" / "audit_showcase.aff"
        report = analyze_aff(fixture, mode="both")
        mf_issues = [
            i
            for i in report.issues
            if i.category == IssueCategory.UNINTENDED_MULTIFINGER and i.start_timing == 3600
        ]
        self.assertEqual(len(mf_issues), 1, f"Expected UNINTENDED_MULTIFINGER at 3600ms, got {report.issues}")
        trim_sugs = [s for s in mf_issues[0].suggestions if s.action_type == "trim_hold_tail"]
        self.assertTrue(
            len(trim_sugs) >= 1,
            f"Expected trim_hold_tail suggestion despite neighbor arc conflict, got {mf_issues[0].suggestions}",
        )
        self.assertGreaterEqual(trim_sugs[0].cost_reduction_pct, 20.0)


if __name__ == "__main__":
    unittest.main()
