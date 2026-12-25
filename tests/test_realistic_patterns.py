import unittest

from aff_hand_analyzer import analyze_aff
from aff_hand_analyzer.models import DeviceProfile, HandSide, IssueCategory


class TestRealisticPatterns(unittest.TestCase):
    def test_crosshand_sky_ground_stream(self) -> None:
        # High Blue arc on the right (L1) + ground taps on lanes 1 and 2 (R1)
        aff = """AudioOffset:0
-
timing(0,150.00,4.00);
arc(0,1200,0.85,0.85,s,1.00,1.00,0,none,false);
(200,1);
(400,2);
(600,1);
(800,2);
(1000,1);
"""
        report = analyze_aff(aff, mode="charter")
        p = report.charter_paths[0]
        self.assertTrue(all(not na.is_multifinger for na in p.ordered_assignments))
        arc_na = next(na for na in p.ordered_assignments if na.note_kind == "arc_chain")
        self.assertEqual(arc_na.hand, HandSide.L)
        for na in p.ordered_assignments:
            if na.note_kind == "tap":
                self.assertEqual(na.hand, HandSide.R)
        self.assertEqual(
            [i for i in report.issues if i.category == IssueCategory.ARC_COLOR_CONFLICT],
            [],
        )

    def test_right_angle_slam_arc_chain_continuity(self) -> None:
        aff = """AudioOffset:0
-
timing(0,150.00,4.00);
arc(0,400,0.00,0.00,s,1.00,1.00,0,none,false);
arc(400,400,0.00,1.00,s,1.00,1.00,0,none,false);
arc(400,800,1.00,1.00,s,1.00,1.00,0,none,false);
arc(800,800,1.00,0.00,s,1.00,1.00,0,none,false);
arc(800,1200,0.00,0.00,s,1.00,1.00,0,none,false);
"""
        report = analyze_aff(aff, mode="charter")
        p = report.charter_paths[0]
        chains = [na for na in p.ordered_assignments if na.note_kind == "arc_chain"]
        self.assertEqual(len(chains), 1)
        self.assertEqual(chains[0].hand, HandSide.L)
        self.assertGreater(chains[0].cost.movement, 10.0)

    def test_device_profile_thumb_vs_tablet(self) -> None:
        aff = """AudioOffset:0
-
timing(0,150.00,4.00);
arc(0,1000,0.85,0.85,s,1.00,1.00,0,none,false);
(200,1);
(400,2);
(600,1);
(800,2);
"""
        tab_report = analyze_aff(aff, mode="player", device=DeviceProfile.TABLET_INDEX)
        thumb_report = analyze_aff(aff, mode="player", device=DeviceProfile.PHONE_THUMB)
        self.assertGreater(
            thumb_report.player_paths[0].ergonomic_cost,
            tab_report.player_paths[0].ergonomic_cost,
        )

    def test_green_neutral_arc_and_float_lanes(self) -> None:
        aff = """AudioOffset:0
-
timing(0,150.00,4.00);
arc(0,1000,0.50,0.50,s,1.00,1.00,2,none,false);
(200,0.50);
(600,4.50);
"""
        report = analyze_aff(aff, mode="charter")
        for na in report.charter_paths[0].ordered_assignments:
            self.assertEqual(na.cost.arc_color, 0.0)
        self.assertEqual(
            [i for i in report.issues if i.category == IssueCategory.ARC_COLOR_CONFLICT],
            [],
        )

    def test_symmetric_stream_handing_ambiguity(self) -> None:
        # Rapid centered taps at lane 2.5 (>= 5 NPS) should admit opposite symmetric lead hands
        lines = ["AudioOffset:0", "-", "timing(0,150.00,4.00);"]
        for idx in range(10):
            lines.append(f"({idx * 150},2.5);")
        report = analyze_aff("\n".join(lines), mode="charter", top_k=3)
        self.assertGreaterEqual(len(report.charter_paths), 2)
        p1, p2 = report.charter_paths[0], report.charter_paths[1]
        self.assertNotEqual(p1.ordered_assignments[0].hand, p2.ordered_assignments[0].hand)
        ambig = [i for i in report.issues if i.category == IssueCategory.HANDING_AMBIGUITY]
        self.assertGreaterEqual(len(ambig), 1)


if __name__ == "__main__":
    unittest.main()
