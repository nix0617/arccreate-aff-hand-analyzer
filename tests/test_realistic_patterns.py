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

    def test_trapezoid_simultaneous_chord_sightreading_rule(self) -> None:
        # Prior notes sit cross-positioned before each unforced 2-note chord; free hands must still obey left=L1, right=R1
        aff = """AudioOffset:0
-
timing(0,180.00,4.00);
arc(0,400,0.00,1.00,s,1.00,1.00,0,none,false);
arc(150,400,0.75,0.75,s,1.00,1.00,1,none,true)[arctap(250)];
(500,3);
arc(500,500,1.00,1.00,s,1.00,1.00,0,none,true)[arctap(500)];
arc(1000,1200,1.00,0.50,so,1.00,1.00,0,none,true)[arctap(1100)];
(1267,1);
arc(1267,1300,0.50,0.50,s,1.00,1.00,1,none,true)[arctap(1267)];
(2000,4);
arc(2000,2200,0.50,0.50,s,1.00,1.00,0,none,true)[arctap(2167)];
(2333,2);
arc(2333,2360,0.50,0.50,s,1.00,1.00,1,none,true)[arctap(2333)];
arc(2800,3400,0.00,1.00,s,1.00,1.00,0,none,false);
arc(2800,3400,1.00,0.00,s,1.00,1.00,1,none,false);
hold(3600,3850,4);
arc(3600,3650,0.50,0.50,s,1.00,1.00,0,none,true)[arctap(3600)];
arc(4100,4300,0.50,0.50,s,1.00,1.00,0,none,true)[arctap(4200)];
arc(4367,4400,0.25,0.25,s,1.00,1.00,0,none,true)[arctap(4367)];
arc(4367,4400,0.75,0.75,s,1.00,1.00,1,none,true)[arctap(4367)];
"""
        report = analyze_aff(aff, mode="charter")
        p = report.charter_paths[0]
        by_t: dict[int, list] = {}
        for na in p.ordered_assignments:
            by_t.setdefault(na.timing, []).append(na)

        for chord_t in (500, 1267, 2333, 3600, 4367):
            pair = sorted(by_t[chord_t], key=lambda x: x.nx)
            self.assertEqual(len(pair), 2, f"Expected 2-note chord at {chord_t}")
            self.assertEqual(pair[0].finger.value, "L1", f"Left note at {chord_t} should be L1: {pair}")
            self.assertEqual(pair[1].finger.value, "R1", f"Right note at {chord_t} should be R1: {pair}")

    def test_8nps_single_finger_burst_avoids_sustained_crosshand_phrase(self) -> None:
        # 180 BPM phrase pattern from 02:07.833..02:09.167 (166ms = 6 NPS gap <= 8 NPS single-finger capability)
        aff = """AudioOffset:0
-
timing(0,180.00,4.00);
arc(0,833,0.00,0.00,s,1.00,1.00,0,none,false);
arc(0,1500,1.00,1.00,s,1.00,1.00,0,none,true)[arctap(833),arctap(1111),arctap(1778)];
arc(0,1500,0.50,0.50,s,1.00,1.00,0,none,true)[arctap(1167),arctap(1500),arctap(1833)];
arc(0,1500,0.00,0.00,s,1.00,1.00,0,none,true)[arctap(1444)];
(1000,4);
(1056,2);
(1333,1);
(1389,3);
(1667,4);
(1722,3);
"""
        report = analyze_aff(aff, mode="charter")
        p = report.charter_paths[0]
        by_t = {na.timing: na for na in p.ordered_assignments}
        self.assertEqual(by_t[833].finger.value, "R1")
        self.assertEqual(by_t[1000].finger.value, "R1")
        for t in (1000, 1056, 1111, 1167, 1333, 1389, 1444, 1500, 1667, 1722, 1778, 1833):
            self.assertFalse(by_t[t].is_crosshand, f"Unexpected crosshand at t={t}: {by_t[t]}")

    def test_paired_3_arctap_zigzags_preserve_alternation(self) -> None:
        # Mirror 3-arctap zig-zag phrase at 180 BPM (00:28.667..00:29.666)
        aff = """AudioOffset:0
-
timing(0,180.00,4.00);
arc(0,333,0.00,1.00,s,1.00,1.00,0,none,false);
(333,4);
arc(333,500,0.50,0.75,si,1.00,1.00,1,none,true)[arctap(417),arctap(500)];
arc(500,833,0.75,0.25,b,1.00,1.00,1,none,true)[arctap(583),arctap(750),arctap(833)];
(667,3);
arc(833,1000,0.25,0.50,so,1.00,1.00,1,none,true)[arctap(917)];
hold(1000,1167,2);
arc(1167,1333,0.50,0.00,so,1.00,1.00,0,none,false);
"""
        report = analyze_aff(aff, mode="charter")
        p = report.charter_paths[0]
        by_t = {na.timing: na for na in p.ordered_assignments}
        self.assertEqual(by_t[750].finger.value, "R1")
        self.assertEqual(by_t[833].finger.value, "L1")
        self.assertEqual(by_t[917].finger.value, "R1")
        self.assertEqual(by_t[1000].finger.value, "L1")

    def test_broken_red_arc_circle_stays_single_right_hand(self) -> None:
        aff = """AudioOffset:0
-
timing(0,180.00,4.00);
arc(106750,106792,0.79,0.79,s,0.96,0.96,1,none,false);
arc(106834,106875,1.03,1.03,s,0.85,0.85,1,none,false);
arc(106917,106959,1.19,1.19,s,0.69,0.69,1,none,false);
arc(107000,107042,1.25,1.25,s,0.50,0.50,1,none,false);
arc(107083,107125,1.19,1.19,s,0.31,0.31,1,none,false);
arc(107167,107208,1.03,1.03,s,0.15,0.15,1,none,false);
arc(107250,107292,0.79,0.79,s,0.04,0.04,1,none,false);
arc(107333,107375,0.50,0.50,s,0.00,0.00,1,none,false);
arc(107416,107458,0.21,0.21,s,0.04,0.04,1,none,false);
arc(107500,107541,-0.03,-0.03,s,0.15,0.15,1,none,false);
arc(107583,107625,-0.19,-0.19,s,0.31,0.31,1,none,false);
arc(107666,107708,-0.25,-0.25,s,0.50,0.50,1,none,false);
arc(107749,107791,-0.19,-0.19,s,0.69,0.69,1,none,false);
arc(107833,107874,-0.03,-0.03,s,0.85,0.85,1,none,false);
arc(107916,107958,0.21,0.21,s,0.96,0.96,1,none,false);
arc(108000,108500,0.50,1.25,sisi,1.00,0.00,1,none,false);
"""
        report = analyze_aff(aff, mode="charter")
        p = report.charter_paths[0]
        chains = [na for na in p.ordered_assignments if na.note_kind == "arc_chain"]
        self.assertEqual(len(chains), 1)
        self.assertEqual(chains[0].hand, HandSide.R)
        self.assertEqual(chains[0].finger.value, "R1")
        self.assertEqual(
            [i for i in report.issues if i.category == IssueCategory.ARC_COLOR_CONFLICT],
            [],
        )
        self.assertEqual(
            [i for i in report.issues if i.category == IssueCategory.HIGH_SPEED_JACK],
            [],
        )

    def test_free_hand_outer_lane_zoning_and_arctap_zigzag(self) -> None:
        # Mirror 2.aff 02:15.083..02:15.916
        aff = """AudioOffset:0
-
timing(0,180.00,4.00);
arc(135083,135166,0.00,-0.25,s,1.00,0.00,0,none,false);
arc(135166,135249,-0.25,-0.25,s,0.00,0.00,0,none,false);
(135333,4);
arc(135333,135499,0.50,0.75,si,1.00,1.00,1,none,true)[arctap(135416),arctap(135499)];
arc(135499,135833,0.75,0.25,b,1.00,1.00,1,none,true)[arctap(135583),arctap(135749),arctap(135833)];
(135666,3);
arc(135833,135999,0.25,0.50,so,1.00,1.00,1,none,true)[arctap(135916)];
"""
        report = analyze_aff(aff, mode="charter")
        by_t = {na.timing: na for na in report.charter_paths[0].ordered_assignments}
        self.assertEqual(by_t[135333].finger.value, "R1")
        self.assertEqual(by_t[135416].finger.value, "L1")
        self.assertEqual(by_t[135499].finger.value, "R1")
        self.assertEqual(by_t[135583].finger.value, "L1")
        self.assertEqual(by_t[135666].finger.value, "L1")
        self.assertEqual(by_t[135749].finger.value, "R1")
        self.assertEqual(by_t[135833].finger.value, "L1")
        self.assertEqual(by_t[135916].finger.value, "R1")

    def test_sparse_own_side_double_tap_keeps_hands_unzoned(self) -> None:
        # Mirror 2.aff 01:07.333..01:08.778
        aff = """AudioOffset:0
-
timing(0,180.00,4.00);
arc(66667,67333,0.50,0.75,si,1.00,1.00,1,none,true)[arctap(67333)];
arc(67333,68000,1.25,0.50,so,1.00,1.00,1,none,true)[arctap(67833),arctap(67889)];
arc(67333,68000,0.75,0.50,so,1.00,1.00,1,none,true)[arctap(67583),arctap(68000)];
arc(67333,68000,1.00,0.50,so,1.00,1.00,1,none,true)[arctap(67389)];
arc(68000,68333,0.50,0.00,si,1.00,1.00,1,none,true)[arctap(68222)];
arc(68333,69000,0.00,1.00,b,1.00,1.00,1,none,true)[arctap(68444),arctap(68778)];
arc(68333,69000,0.25,0.75,b,1.00,1.00,1,none,true)[arctap(68667)];
"""
        report = analyze_aff(aff, mode="charter")
        by_t = {na.timing: na for na in report.charter_paths[0].ordered_assignments}
        self.assertEqual(by_t[67833].finger.value, "R1")
        self.assertEqual(by_t[67889].finger.value, "R1")
        self.assertEqual(by_t[68000].finger.value, "L1")
        self.assertEqual(by_t[68222].finger.value, "L1")
        self.assertEqual(by_t[68444].finger.value, "L1")

    def test_charter_tail_overlap_forces_hand_switch_while_tapless_arc_slides(self) -> None:
        # 165 BPM 00:51.091..00:52.000 (blue arc tail at 51637 + arctap(51637))
        # plus 1ms-rounded red arc tail at 94363 + hold(94364,94545,2)
        # plus hold(120364,120727,1) tail + arctap(120727)
        # plus tapless blue arc continuation at 140500 right on tail of blue arc ending 140500
        aff = """AudioOffset:0
-
timing(0,165.00,4.00);
(51091,4);
arc(51091,51637,0.50,0.00,si,1.00,1.00,0,none,true)[arctap(51273),arctap(51455),arctap(51637)];
arc(51091,51182,1.00,0.25,s,1.00,0.00,0,none,false);
arc(51182,51273,0.25,0.25,s,0.00,0.00,0,none,false);
arc(51273,51364,0.25,1.00,s,0.00,1.00,0,none,false);
arc(51364,51455,1.00,1.00,s,1.00,1.00,0,none,false);
arc(51455,51546,1.00,0.25,s,1.00,0.00,0,none,false);
arc(51546,51637,0.25,0.25,s,0.00,0.00,0,none,false);
arc(51637,51819,0.00,0.75,si,1.00,1.00,0,none,true)[arctap(51819)];
(51728,2);
arc(51819,52000,0.75,0.00,so,1.00,1.00,0,none,true)[arctap(52000)];
(51909,2);
arc(94091,94363,-0.25,-0.25,s,0.00,0.00,1,none,false);
hold(94364,94545,2);
arc(94364,94545,0.25,0.75,sisi,1.00,0.00,1,none,true)[arctap(94545)];
arc(119545,121455,0.00,0.00,s,1.00,1.00,1,none,true);
hold(120364,120727,1);
arc(120545,120546,0.75,0.75,s,0.00,0.00,0,none,true)[arctap(120545)];
arc(120636,120637,0.75,0.75,s,0.00,0.00,0,none,true)[arctap(120636)];
arc(120727,120728,0.75,0.75,s,0.00,0.00,0,none,true)[arctap(120727)];
arc(140000,140500,0.00,0.25,s,1.00,1.00,0,none,false);
arc(140500,141000,0.25,0.00,s,1.00,1.00,0,none,false);
"""
        report = analyze_aff(aff, mode="both", device=DeviceProfile.TABLET_INDEX)
        c_by_t: dict[int, list] = {}
        for na in report.charter_paths[0].ordered_assignments:
            c_by_t.setdefault(na.timing, []).append(na)
        p_by_t: dict[int, list] = {}
        for na in report.player_paths[0].ordered_assignments:
            p_by_t.setdefault(na.timing, []).append(na)

        c_51637 = next(na for na in c_by_t[51637] if na.note_kind == "arctap")
        p_51637 = next(na for na in p_by_t[51637] if na.note_kind == "arctap")
        self.assertEqual(c_51637.finger.value, "R1")
        self.assertEqual(p_51637.finger.value, "R1")

        c_94364 = next(na for na in c_by_t[94364] if na.note_kind == "hold")
        self.assertEqual(c_94364.finger.value, "L1")

        c_120727 = next(na for na in c_by_t[120727] if na.note_kind == "arctap")
        self.assertEqual(c_120727.finger.value, "R1")

        c_140000 = next(na for na in c_by_t[140000] if na.note_kind == "arc_chain")
        self.assertEqual(c_140000.finger.value, "L1")
        self.assertGreaterEqual(c_140000.end_timing, 141000)

    def test_stationary_2hit_motif_and_phrase_opening_sky_ground_v_trace(self) -> None:
        # 165 BPM 00:14.182..00:15.182 stationary 2-hit bursts + 00:52.182..00:53.455 phrase openings
        aff = """AudioOffset:0
-
timing(0,165.00,4.00);
arc(13818,14455,0.88,0.50,s,1.00,1.00,1,none,true)[arctap(14273),arctap(14455)];
arc(13818,14545,0.38,0.00,s,1.00,1.00,1,none,true)[arctap(14182),arctap(14364),arctap(14545)];
arc(14545,14636,0.00,0.00,s,1.00,1.00,1,none,true)[arctap(14636)];
arc(14818,14909,0.75,0.75,s,1.00,1.00,1,none,true)[arctap(14909),arctap(14818)];
arc(15091,15182,0.00,0.00,s,1.00,1.00,1,none,true)[arctap(15091),arctap(15182)];
hold(52182,52273,4);
hold(52182,52273,3);
arc(52545,52727,1.00,-0.25,sisi,1.00,0.00,1,none,true)[arctap(52545),arctap(52727)];
(52636,2);
arc(52727,52909,-0.25,1.00,soso,0.00,1.00,1,none,true)[arctap(52909)];
(52818,2);
arc(53091,53273,0.00,1.25,sisi,1.00,0.00,0,none,true)[arctap(53273),arctap(53091)];
(53182,3);
(53364,3);
arc(53455,54000,0.00,0.00,s,1.00,1.00,0,none,true)[arctap(53455)];
"""
        report = analyze_aff(aff, mode="charter")
        by_t = {na.timing: na for na in report.charter_paths[0].ordered_assignments if na.timing != 52182}
        self.assertEqual([by_t[t].finger.value for t in (14545, 14636, 14818, 14909)], ["L1", "L1", "R1", "R1"])
        self.assertEqual(
            [by_t[t].finger.value for t in (52545, 52636, 52727, 52818, 52909)],
            ["R1", "L1", "R1", "L1", "R1"],
        )
        self.assertEqual(
            [by_t[t].finger.value for t in (53091, 53182, 53273, 53364, 53455)],
            ["L1", "R1", "L1", "R1", "L1"],
        )

    def test_charter_red_blue_ambiguous_either_hand_notes(self) -> None:
        aff = """AudioOffset:0
-
timing(0,165.00,4.00);
(0,2.5);
(1000,2.5);
arc(1000,1001,0.50,0.50,s,1.00,1.00,0,none,true)[arctap(1000)];
(2000,1);
arc(2500,3000,0.50,0.50,s,1.00,1.00,0,none,false);
"""
        report = analyze_aff(aff, mode="charter", top_k=3)
        ordered = report.charter_paths[0].ordered_assignments
        by_t: dict[int, list] = {}
        for na in ordered:
            by_t.setdefault(na.timing, []).append(na)

        self.assertTrue(by_t[0][0].is_ambiguous)
        self.assertEqual(len(by_t[1000]), 2)
        self.assertTrue(all(na.is_ambiguous for na in by_t[1000]))
        self.assertFalse(by_t[2000][0].is_ambiguous)
        self.assertFalse(by_t[2500][0].is_ambiguous)

    def test_player_tactical_multifinger_reduces_locked_burst_and_displacement(self) -> None:
        aff = """AudioOffset:0
-
timing(0,165.00,4.00);
hold(120364,120727,1);
arc(120545,120546,0.75,0.75,s,0.00,0.00,0,none,true)[arctap(120545)];
arc(120636,120637,0.75,0.75,s,0.00,0.00,0,none,true)[arctap(120636)];
arc(120727,120728,0.75,0.75,s,0.00,0.00,0,none,true)[arctap(120727)];
"""
        report = analyze_aff(aff, mode="both", device=DeviceProfile.TABLET_INDEX)
        c_ordered = report.charter_paths[0].ordered_assignments
        p_ordered = report.player_paths[0].ordered_assignments
        self.assertTrue(all(not na.is_multifinger for na in c_ordered))
        self.assertTrue(any(na.finger.value in ("L2", "R2") for na in p_ordered))

        # PLAYER mode (even on PHONE_THUMB) early-releases hold(0,500,1) 20ms early to avoid crosshand
        er_aff = """AudioOffset:0
-
timing(0,165.00,4.00);
hold(0,500,1);
(480,1);
(570,4);
(660,1);
(750,4);
"""
        er_report = analyze_aff(er_aff, mode="both", device=DeviceProfile.PHONE_THUMB)
        c_er = {na.timing: na.finger.value for na in er_report.charter_paths[0].ordered_assignments}
        p_er = {na.timing: na.finger.value for na in er_report.player_paths[0].ordered_assignments}
        self.assertEqual([c_er[t] for t in (0, 480, 570, 660, 750)], ["R1", "L1", "R1", "L1", "R1"])
        self.assertEqual([p_er[t] for t in (0, 480, 570, 660, 750)], ["L1", "L1", "R1", "L1", "R1"])

    def test_isolated_2hit_ground_tap_no_split_vs_3hit_trill_and_double_staircase(self) -> None:
        aff = """AudioOffset:0
-
timing(0,176.00,4.00);
arc(6136,6392,0.50,-0.25,sisi,1.00,0.00,0,none,false);
(6307,3);
(6477,2);
(6563,2);
hold(6648,6818,1);
(57275,2);
(57360,3);
(57445,3);
(57530,3);
hold(57616,57786,2);
arc(82501,82757,0.50,1.25,sisi,1.00,0.00,1,none,false);
(82672,2);
(82842,3);
(82928,3);
hold(83013,83183,4);
(115398,4);
(115569,3);
(115654,3);
hold(115739,115995,1);
"""
        report = analyze_aff(aff, mode="charter")
        by_t = {na.timing: na.finger.value for na in report.charter_paths[0].ordered_assignments}
        self.assertEqual([by_t[t] for t in (6477, 6563, 6648)], ["R1", "R1", "L1"])
        self.assertEqual([by_t[t] for t in (57360, 57445, 57530)], ["R1", "L1", "R1"])
        self.assertEqual([by_t[t] for t in (82842, 82928, 83013)], ["L1", "L1", "R1"])
        self.assertEqual([by_t[t] for t in (115569, 115654, 115739)], ["R1", "R1", "L1"])

        # 16th double-staircase (1,1,2,2,3,3,4,4) should alternate L/R across every tap
        stair_aff = """AudioOffset:0
-
timing(0,176.00,4.00);
(0,1);
(85,1);
(170,2);
(256,2);
(341,3);
(426,3);
(511,4);
(597,4);
"""
        s_rep = analyze_aff(stair_aff, mode="charter")
        s_hands = [na.hand.value for na in s_rep.charter_paths[0].ordered_assignments]
        self.assertEqual(s_hands, ["R", "L", "R", "L", "R", "L", "R", "L"])

    def test_multifinger_sky_index_ground_thumb_and_ambiguous_center_arctap(self) -> None:
        aff = """AudioOffset:0
-
timing(0,176.00,4.00);
arc(39545,39545,0.50,0.50,b,0.00,0.00,1,none,true)[arctap(39545)];
arc(39545,39588,1.00,0.63,b,1.00,1.00,1,none,false);
arc(39545,39588,0.00,0.38,b,1.00,1.00,0,none,false);
arc(39588,39631,0.38,0.00,b,1.00,1.00,0,none,false);
arc(39588,39631,0.63,1.00,b,1.00,1.00,1,none,false);
arc(39631,39631,0.00,0.25,b,1.00,1.00,0,none,false);
arc(39631,39631,1.00,0.75,b,1.00,1.00,1,none,false);
arc(39631,39886,0.75,0.63,si,1.00,1.00,1,none,false);
arc(39631,39886,0.25,0.38,si,1.00,1.00,0,none,false);
hold(39886,40142,3);
hold(39886,40142,2);
"""
        report = analyze_aff(aff, mode="charter", top_k=3)
        ordered = report.charter_paths[0].ordered_assignments
        blue_arc = next(na for na in ordered if na.note_kind == "arc_chain" and na.arc_color == 0)
        red_arc = next(na for na in ordered if na.note_kind == "arc_chain" and na.arc_color == 1)
        center_at = next(na for na in ordered if na.note_kind == "arctap")
        hold_l = next(na for na in ordered if na.note_kind == "hold" and na.nx < 0)
        hold_r = next(na for na in ordered if na.note_kind == "hold" and na.nx > 0)

        self.assertEqual(blue_arc.finger.value, "L1")
        self.assertEqual(red_arc.finger.value, "R1")
        self.assertIn(center_at.finger.value, ("L2", "R2"))
        self.assertTrue(center_at.is_ambiguous)
        self.assertEqual(hold_l.finger.value, "L2")
        self.assertEqual(hold_r.finger.value, "R2")

    def test_mid_hold_thumb_takeover_frees_index_for_sky_arctaps(self) -> None:
        aff = """AudioOffset:0
-
timing(0,176.00,4.00);
hold(57955,58721,4);
hold(57955,58721,1);
arc(58636,58636,0.75,0.75,s,1.00,1.00,0,none,true)[arctap(58636)];
arc(58636,58636,0.25,0.25,s,1.00,1.00,1,none,true)[arctap(58636)];
"""
        report = analyze_aff(aff, mode="charter")
        ordered = report.charter_paths[0].ordered_assignments
        hold_l = next(na for na in ordered if na.note_kind == "hold" and na.nx < 0)
        hold_r = next(na for na in ordered if na.note_kind == "hold" and na.nx > 0)
        at_l = next(na for na in ordered if na.note_kind == "arctap" and na.nx < 0)
        at_r = next(na for na in ordered if na.note_kind == "arctap" and na.nx > 0)

        self.assertEqual(hold_l.finger.value, "L1")
        self.assertEqual(hold_r.finger.value, "R1")
        self.assertEqual(hold_l.handover_finger.value if hold_l.handover_finger else None, "L2")
        self.assertEqual(hold_r.handover_finger.value if hold_r.handover_finger else None, "R2")
        self.assertEqual(at_l.finger.value, "L1")
        self.assertEqual(at_r.finger.value, "R1")

    def test_off_center_trapezoid_vertical_chord_and_3_left_3_right_phrase(self) -> None:
        aff = """AudioOffset:0
-
timing(0,176.00,4.00);
(65456,3);
arc(65456,66137,0.00,1.00,s,1.00,1.00,1,none,true)[arctap(65711),arctap(65967),arctap(66137)];
(65711,2);
(65967,4);
(66137,2);
arc(66137,66819,1.00,0.50,s,1.00,1.00,1,none,true)[arctap(66478)];
(66251,1);
(66365,2);
(66478,3);
(66592,4);
(66706,3);
(66819,1);
"""
        report = analyze_aff(aff, mode="both", top_k=3)
        for path in (report.charter_paths[0], report.player_paths[0]):
            ordered = path.ordered_assignments
            t_66478_tap = next(na for na in ordered if na.timing == 66478 and na.note_kind == "tap")
            t_66478_at = next(na for na in ordered if na.timing == 66478 and na.note_kind == "arctap")
            self.assertEqual(t_66478_tap.finger.value, "R1")
            self.assertEqual(t_66478_at.finger.value, "L1")
            self.assertFalse(t_66478_tap.is_ambiguous)
            self.assertFalse(t_66478_at.is_ambiguous)
        c_by_t = {
            na.timing: na.finger.value
            for na in report.charter_paths[0].ordered_assignments
            if na.note_kind == "tap"
        }
        self.assertEqual([c_by_t[t] for t in (66137, 66251, 66365, 66478, 66592, 66706)], ["L1", "L1", "L1", "R1", "R1", "R1"])

    def test_7hit_off_center_sky_arctap_trills_lead_hand_and_alternation(self) -> None:
        aff = """AudioOffset:0
-
timing(0,176.00,4.00);
arc(91364,92021,0.25,0.75,si,0.00,0.00,1,none,false);
arc(91364,92046,0.50,1.00,si,1.00,1.00,1,none,true)[arctap(91364),arctap(91500),arctap(91637),arctap(91773),arctap(91909)];
arc(91364,92046,0.00,0.50,si,1.00,1.00,1,none,true)[arctap(91364),arctap(91500),arctap(91637),arctap(91773),arctap(91909)];
arc(92046,92728,0.75,0.75,s,1.00,1.00,1,none,true)[arctap(92046),arctap(92143),arctap(92241),arctap(92338),arctap(92435),arctap(92533),arctap(92630)];
arc(92728,93385,0.75,0.25,si,0.00,0.00,1,none,false);
arc(92728,93410,0.50,0.00,si,1.00,1.00,1,none,true)[arctap(92728),arctap(92864),arctap(93001),arctap(93137),arctap(93273)];
arc(92728,93410,1.00,0.50,si,1.00,1.00,1,none,true)[arctap(92728),arctap(92864),arctap(93001),arctap(93137),arctap(93273)];
arc(93409,94091,0.25,0.25,s,1.00,1.00,0,none,true)[arctap(93409),arctap(93506),arctap(93604),arctap(93701),arctap(93798),arctap(93896),arctap(93993)];
"""
        report = analyze_aff(aff, mode="charter")
        by_t = {
            na.timing: na.finger.value
            for na in report.charter_paths[0].ordered_assignments
            if na.note_kind == "arctap"
        }
        self.assertEqual(
            [by_t[t] for t in (92046, 92143, 92241, 92338, 92435, 92533, 92630)],
            ["R1", "L1", "R1", "L1", "R1", "L1", "R1"],
        )
        self.assertEqual(
            [by_t[t] for t in (93409, 93506, 93604, 93701, 93798, 93896, 93993)],
            ["L1", "R1", "L1", "R1", "L1", "R1", "L1"],
        )

    def test_dual_trace_solid_arc_bridged_hand_continuity(self) -> None:
        aff = """AudioOffset:0
-
timing(0,176.00,4.00);
arc(118296,118552,0.50,0.00,sisi,1.00,0.00,1,none,false);
arc(118466,118552,0.50,0.50,s,1.00,1.00,0,none,false);
arc(118552,118637,0.00,0.00,s,0.00,0.00,1,none,true)[arctap(118637)];
arc(118552,118637,0.50,0.50,s,1.00,1.00,1,none,true);
arc(118637,118978,0.00,1.00,b,0.00,0.00,1,none,true)[arctap(118978)];
arc(118637,119319,0.50,0.50,s,1.00,1.00,1,none,true)[arctap(118750),arctap(118864),arctap(119091),arctap(119205)];
arc(118978,119319,1.00,0.00,b,0.00,0.00,0,none,true)[arctap(119319)];
arc(119319,119915,0.50,1.00,si,1.00,1.00,0,none,true)[arctap(119404),arctap(119574),arctap(119745),arctap(119915)];
arc(119319,120000,0.00,1.13,si,0.00,0.00,1,none,true)[arctap(119489),arctap(119659),arctap(119830)];
arc(119915,120000,1.00,0.25,b,1.00,1.00,0,none,true);
arc(120000,120171,1.13,1.13,s,0.00,0.00,1,none,false);
arc(120000,120171,0.25,0.25,s,1.00,1.00,0,none,true)[arctap(120171)];
"""
        report = analyze_aff(aff, mode="charter")
        by_t = {
            na.timing: na.finger.value
            for na in report.charter_paths[0].ordered_assignments
            if na.note_kind == "arctap"
        }
        self.assertEqual(by_t[119205], "L1")
        self.assertEqual(
            [by_t[t] for t in (119319, 119404, 119489, 119574, 119659, 119745, 119830, 119915)],
            ["R1", "L1", "R1", "L1", "R1", "L1", "R1", "L1"],
        )


if __name__ == "__main__":
    unittest.main()
