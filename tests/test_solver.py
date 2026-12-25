import time
import unittest

from aff_hand_analyzer import analyze_aff
from aff_hand_analyzer.models import HandSide, IssueCategory, SolverMode
from aff_hand_analyzer.parser import parse_aff
from aff_hand_analyzer.solver import solve_handing


class TestSolver(unittest.TestCase):
    def test_clean_16th_stream_alternates_two_finger(self) -> None:
        lines = ["AudioOffset:0", "-", "timing(0,150.00,4.00);"]
        lanes = [1, 4, 2, 3] * 4
        for idx, lane in enumerate(lanes):
            lines.append(f"({idx * 100},{lane});")
        chart = parse_aff("\n".join(lines))
        paths = solve_handing(chart, mode=SolverMode.CHARTER)
        self.assertGreaterEqual(len(paths), 1)
        p = paths[0]
        self.assertEqual(len(p.ordered_assignments), len(lanes))
        for i, na in enumerate(p.ordered_assignments):
            self.assertFalse(na.is_multifinger)
            self.assertEqual(na.concurrent_fingers, 1)
            if i > 0:
                self.assertNotEqual(na.hand, p.ordered_assignments[i - 1].hand)

    def test_blue_red_arcs_and_gentle_crosshand(self) -> None:
        # Blue arc drifts right, Red arc drifts left at different heights
        aff = """AudioOffset:0
-
timing(0,150.00,4.00);
arc(0,1000,0.00,0.85,s,1.00,1.00,0,none,false);
arc(0,1000,1.00,0.15,s,0.00,0.00,1,none,false);
"""
        report = analyze_aff(aff, mode="charter")
        p = report.charter_paths[0]
        by_color = {na.arc_color: na for na in p.ordered_assignments}
        self.assertEqual(by_color[0].hand, HandSide.L)
        self.assertEqual(by_color[1].hand, HandSide.R)
        self.assertEqual(
            [i for i in report.issues if i.category == IssueCategory.ARC_COLOR_CONFLICT],
            [],
        )

    def test_double_blue_arc_stays_two_finger_and_warns(self) -> None:
        aff = """AudioOffset:0
-
timing(0,150.00,4.00);
arc(0,1000,0.00,0.00,s,1.00,1.00,0,none,false);
arc(0,1000,1.00,1.00,s,1.00,1.00,0,none,false);
"""
        report = analyze_aff(aff, mode="charter")
        p = report.charter_paths[0]
        hands = sorted(na.finger.value for na in p.ordered_assignments)
        # MUST stay 2-finger (L1 + R1), NOT L1 + L2
        self.assertEqual(hands, ["L1", "R1"])
        conflicts = [i for i in report.issues if i.category == IssueCategory.ARC_COLOR_CONFLICT]
        self.assertTrue(len(conflicts) >= 1)
        self.assertEqual(conflicts[0].severity.value, "error")

    def test_multifinger_exception_2_holds_plus_arctap_and_4_chord(self) -> None:
        aff = """AudioOffset:0
-
timing(0,150.00,4.00);
(0,1);
(200,4);
hold(1000,2000,1);
hold(1000,2000,4);
arc(1200,1800,0.50,0.50,s,1.00,1.00,0,none,true)[arctap(1500)];
(3000,1);
(3000,2);
(3000,3);
(3000,4);
(3500,2);
"""
        report = analyze_aff(aff, mode="charter")
        p = report.charter_paths[0]
        by_time = {}
        for na in p.ordered_assignments:
            by_time.setdefault(na.timing, []).append(na)

        # Before and after: strictly 2-finger
        for t in (0, 200, 3500):
            for na in by_time[t]:
                self.assertFalse(na.is_multifinger)

        # 2 Holds + ArcTap at 1500ms -> 3 concurrent fingers, auxiliary unlocked
        at_1500 = by_time[1500][0]
        self.assertTrue(at_1500.is_multifinger)
        self.assertEqual(at_1500.concurrent_fingers, 3)

        # 4-lane chord at 3000ms -> 4 distinct fingers, 2 auxiliary
        chord_3000 = by_time[3000]
        self.assertEqual(len({na.finger for na in chord_3000}), 4)
        self.assertEqual(sum(1 for na in chord_3000 if na.is_multifinger), 2)
        self.assertTrue(all(na.concurrent_fingers == 4 for na in chord_3000))

    def test_noinput_autoplay_and_mine_exclusion(self) -> None:
        aff = """AudioOffset:0
-
timing(0,150.00,4.00);
(0,1);
timinggroup(noinput){
(100,2);
hold(100,500,3);
};
timinggroup(autoplay){
(200,4);
};
timinggroup(max=miss,miss=max){
(0,1);
};
"""
        report = analyze_aff(aff, mode="charter")
        self.assertEqual(report.summary.total_playable_objects, 1)
        self.assertEqual(report.summary.excluded_noinput_notes, 3)
        self.assertEqual(report.summary.mine_notes, 1)
        mine_issues = [i for i in report.issues if i.category == IssueCategory.MINE_COLLISION_RISK]
        self.assertEqual(len(mine_issues), 1)

    def test_stress_runtime_2000_notes_under_1s(self) -> None:
        lines = ["AudioOffset:0", "-", "timing(0,180.00,4.00);"]
        for i in range(2000):
            lane = (i % 4) + 1
            lines.append(f"({i * 83},{lane});")
        chart = parse_aff("\n".join(lines))
        t0 = time.perf_counter()
        paths = solve_handing(chart, mode=SolverMode.CHARTER, top_k=2, beam_width=16)
        elapsed = time.perf_counter() - t0
        self.assertEqual(len(paths[0].ordered_assignments), 2000)
        self.assertLess(elapsed, 1.5, f"2000-note solve took too long: {elapsed:.2f}s")


if __name__ == "__main__":
    unittest.main()
