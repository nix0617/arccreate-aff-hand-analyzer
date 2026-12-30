import unittest

from aff_hand_analyzer import analyze_aff
from aff_hand_analyzer.biomechanics import (
    evaluate_same_hand_pair,
    is_valid_same_hand_pinch,
    middle_up_angle_deg,
    thumb_down_angle_deg,
)
from aff_hand_analyzer.models import DeviceProfile, FingerId, HandSide, IssueCategory, PlayerStrategy


class TestBiomechanicsAndAdvancedPatterns(unittest.TestCase):
    def test_thumb_and_middle_angular_envelopes(self) -> None:
        # Left thumb inward (-45..+90 deg) and Right thumb inward (-45..+90 deg) are symmetric
        self.assertAlmostEqual(thumb_down_angle_deg(HandSide.L, (-1.0, 1.3), (-0.5, 0.0)), 21.04, places=1)
        self.assertAlmostEqual(thumb_down_angle_deg(HandSide.R, (1.0, 1.3), (0.5, 0.0)), 21.04, places=1)
        self.assertTrue(is_valid_same_hand_pinch(HandSide.L, (-0.5, 0.0), (-1.0, 1.29), "thumb_index"))
        self.assertTrue(is_valid_same_hand_pinch(HandSide.R, (0.5, 0.0), (1.0, 1.29), "thumb_index"))

        # Thumb above index or too close (cramp) must be strongly penalized
        c_above = evaluate_same_hand_pair(
            HandSide.L, FingerId.L0, (-0.5, 1.5), FingerId.L1, (-1.0, 1.2), simultaneous=True, dt_ms=0, weight=3.5
        )
        c_cramp = evaluate_same_hand_pair(
            HandSide.L, FingerId.L0, (-0.5, 0.0), FingerId.L1, (-0.5, 0.3), simultaneous=True, dt_ms=0, weight=3.5
        )
        c_ok = evaluate_same_hand_pair(
            HandSide.L, FingerId.L0, (-0.5, 0.0), FingerId.L1, (-1.0, 1.29), simultaneous=True, dt_ms=0, weight=3.5
        )
        self.assertGreater(c_above, 80.0)
        self.assertGreater(c_cramp, 40.0)
        self.assertEqual(c_ok, 0.0)

        # Middle finger upward angle: +21 deg ideal, 0 deg awkward, -10 deg forbidden
        self.assertAlmostEqual(middle_up_angle_deg(HandSide.R, (0.5, 0.0), (1.0, 1.29)), 21.19, places=1)
        c_m20 = evaluate_same_hand_pair(
            HandSide.R, FingerId.R1, (0.5, 0.0), FingerId.R2, (1.0, 1.29), simultaneous=True, dt_ms=0, weight=3.5
        )
        c_m0 = evaluate_same_hand_pair(
            HandSide.R, FingerId.R1, (0.5, 0.0), FingerId.R2, (0.5, 1.29), simultaneous=True, dt_ms=0, weight=3.5
        )
        c_mneg = evaluate_same_hand_pair(
            HandSide.R, FingerId.R1, (0.5, 0.0), FingerId.R2, (0.25, 1.29), simultaneous=True, dt_ms=0, weight=3.5
        )
        self.assertEqual(c_m20, 0.0)
        self.assertGreater(c_m0, c_m20 + 20.0)
        self.assertGreater(c_mneg, c_m0 + 80.0)
        self.assertTrue(is_valid_same_hand_pinch(HandSide.R, (0.5, 0.0), (1.0, 1.29), "index_middle"))
        self.assertFalse(is_valid_same_hand_pinch(HandSide.L, (-0.5, 0.0), (0.0, 1.29), "index_middle"))

    def test_colocated_dual_arc_pinch_and_stacked_arctap_fusion(self) -> None:
        aff = """AudioOffset:0
-
timing(0,178.00,4.00);
arc(1000,1001,0.50,0.50,s,1.00,1.00,1,none,true)[arctap(1000)];
arc(1000,1300,0.50,0.00,s,1.00,0.00,0,none,false);
arc(1000,1300,0.50,1.00,s,1.00,0.00,1,none,false);
arc(2000,2000,1.25,1.25,s,0.00,0.00,1,none,true)[arctap(2000)];
arc(2000,2001,1.25,1.25,s,0.00,0.00,1,none,true)[arctap(2000)];
(1916,1);
"""
        rep = analyze_aff(aff, mode="charter")
        ordered = rep.charter_paths[0].ordered_assignments
        at_1000 = [x for x in ordered if x.timing == 1000 and x.note_kind == "arctap"]
        arcs_1000 = [x for x in ordered if x.timing == 1000 and x.note_kind == "arc_chain"]
        self.assertEqual(len(at_1000), 1)
        self.assertTrue(at_1000[0].is_ambiguous)
        self.assertTrue(all(not x.is_multifinger for x in arcs_1000 + at_1000))

        at_2000 = [x for x in ordered if x.timing == 2000 and x.note_kind == "arctap"]
        self.assertEqual(len(at_2000), 2)
        self.assertEqual(at_2000[0].finger, at_2000[1].finger)
        self.assertEqual(at_2000[0].finger.value, "R1")
        self.assertFalse(at_2000[0].is_ambiguous)
        self.assertFalse(at_2000[1].is_ambiguous)

    def test_crossed_arc_release_into_tight_chord_avoids_teleport(self) -> None:
        aff = """AudioOffset:0
-
timing(0,178.00,4.00);
arc(24268,24690,1.00,0.25,s,1.00,0.00,1,none,false);
(24437,1);
arc(24605,24606,0.50,0.50,s,1.00,1.00,0,none,true)[arctap(24605)];
(24774,2);
(24774,3);
"""
        rep = analyze_aff(aff, mode="charter")
        chord = sorted([x for x in rep.charter_paths[0].ordered_assignments if x.timing == 24774], key=lambda x: x.nx)
        self.assertEqual([x.finger.value for x in chord], ["R1", "L1"])

    def test_trill_into_chord_and_continuous_16th_double_staircase(self) -> None:
        aff = """AudioOffset:0
-
timing(0,178.00,4.00);
(29662,4);
(29746,2);
(29830,3);
(29914,3);
(29999,3);
arc(29999,29999,1.00,1.00,s,1.00,1.00,0,none,true)[arctap(29999)];
(32358,2);
(32442,2);
(32527,2);
(32611,2);
(32695,2);
arc(32695,32695,0.50,0.50,s,1.00,1.00,0,none,true)[arctap(32695)];
"""
        rep = analyze_aff(aff, mode="both", device=DeviceProfile.TABLET_INDEX)
        c_by_t: dict[int, list] = {}
        for x in rep.charter_paths[0].ordered_assignments:
            c_by_t.setdefault(x.timing, []).append(x)
        # 29662..29999: R -> L -> R -> L -> (L + R)
        self.assertEqual([c_by_t[t][0].finger.value for t in (29662, 29746, 29830, 29914)], ["R1", "L1", "R1", "L1"])
        self.assertEqual({x.note_kind: x.finger.value for x in c_by_t[29999]}, {"tap": "L1", "arctap": "R1"})
        # 32358..32695: left-side start -> L lead
        self.assertEqual(c_by_t[32358][0].finger.value, "L1")

        # Continuous sky+ground 16th double-staircase alternates fully
        st_aff = """AudioOffset:0
-
timing(0,178.00,4.00);
(53931,1);
arc(54016,54100,0.00,0.00,s,1.00,1.00,0,none,true)[arctap(54016),arctap(54100)];
(54184,2);
(54268,2);
arc(54353,54437,0.50,0.50,s,1.00,1.00,0,none,true)[arctap(54353),arctap(54437)];
(54521,3);
(54605,3);
arc(54690,54774,1.00,1.00,s,1.00,1.00,0,none,true)[arctap(54690),arctap(54774)];
(54858,4);
"""
        sr = analyze_aff(st_aff, mode="charter")
        seq = sr.charter_paths[0].ordered_assignments
        for i in range(1, len(seq)):
            self.assertNotEqual(seq[i].hand, seq[i - 1].hand, f"Stream jack at {seq[i].timing}")

    def test_upward_sky_arctap_bounce_alternates_cleanly(self) -> None:
        aff = """AudioOffset:0
-
timing(0,178.00,4.00);
arc(140391,140475,1.25,0.75,s,1.00,1.00,0,none,true)[arctap(140391),arctap(140475)];
arc(140559,140560,0.75,0.75,s,0.00,0.00,0,none,true)[arctap(140559)];
arc(140644,140728,0.75,0.25,s,1.00,1.00,0,none,true)[arctap(140644),arctap(140728)];
"""
        rep = analyze_aff(aff, mode="charter")
        hands = [x.hand.value for x in rep.charter_paths[0].ordered_assignments]
        self.assertEqual(hands, ["R", "L", "R", "L", "R"])

    def test_quad_crossed_thumbs_and_player_strategies(self) -> None:
        aff = """AudioOffset:0
-
timing(0,178.00,4.00);
arc(66066,66404,-0.25,-0.25,s,0.00,0.00,0,none,false);
arc(66066,67414,0.00,0.00,s,1.00,1.00,1,none,true)[arctap(66066),arctap(66572),arctap(67414)];
arc(66066,67414,1.00,1.00,s,1.00,1.00,1,none,true)[arctap(66066),arctap(67077),arctap(67414)];
arc(66066,66909,1.25,1.25,s,0.00,0.00,1,none,false);
(66066,1);
(66066,4);
arc(66572,68341,0.75,0.88,si,0.00,0.00,0,none,false);
(66572,3);
arc(67077,67414,0.25,0.13,si,0.00,0.00,1,none,false);
(67077,2);
"""
        rep = analyze_aff(aff, mode="both", device=DeviceProfile.TABLET_INDEX)
        ordered = rep.charter_paths[0].ordered_assignments
        arcs_66066 = sorted([x for x in ordered if x.timing == 66066 and x.note_kind == "arc_chain"], key=lambda x: x.nx)
        ats_66066 = sorted([x for x in ordered if x.timing == 66066 and x.note_kind == "arctap"], key=lambda x: x.nx)
        self.assertEqual([x.finger.value for x in arcs_66066], ["L0", "R0"])
        self.assertEqual([x.finger.value for x in ats_66066], ["L1", "R1"])
        arc_66572 = next(x for x in ordered if x.timing == 66572 and x.note_kind == "arc_chain")
        at_66572 = next(x for x in ordered if x.timing == 66572 and x.note_kind == "arctap")
        arc_67077 = next(x for x in ordered if x.timing == 67077 and x.note_kind == "arc_chain")
        at_67077 = next(x for x in ordered if x.timing == 67077 and x.note_kind == "arctap")
        self.assertEqual(arc_66572.finger.value, "L0")
        self.assertEqual(at_66572.finger.value, "L1")
        self.assertEqual(arc_67077.finger.value, "R0")
        self.assertEqual(at_67077.finger.value, "R1")

        # Verify all 4 player strategies are populated
        self.assertEqual(
            set(rep.player_strategy_paths.keys()),
            {
                PlayerStrategy.BALANCED.value,
                PlayerStrategy.MIN_MOVEMENT.value,
                PlayerStrategy.MIN_JACK.value,
                PlayerStrategy.MIN_CROSSHAND.value,
            },
        )

    def test_inward_thumb_sky_reach_and_sky_arc_primary_index_rule(self) -> None:
        aff = """AudioOffset:0
-
timing(0,178.00,4.00);
arc(68763,71124,0.00,-0.13,s,1.00,1.00,0,none,false);
arc(68763,71124,1.00,1.13,s,1.00,1.00,1,none,false);
hold(68763,68932,1);
hold(68763,68932,4);
(69100,1);
(69100,4);
hold(69268,69606,2);
hold(69268,69606,3);
hold(70112,70280,2);
hold(70112,70280,3);
(70449,2);
(70617,3);
arc(70786,70786,0.75,0.75,s,1.00,1.00,0,none,true)[arctap(70786)];
arc(70954,70954,0.25,0.25,s,1.00,1.00,0,none,true)[arctap(70954)];
(71123,2);
"""
        rep = analyze_aff(aff, mode="charter", device=DeviceProfile.TABLET_INDEX)
        ord_a = rep.charter_paths[0].ordered_assignments
        arc_l = next(x for x in ord_a if x.timing == 68763 and x.note_kind == "arc_chain" and x.arc_color == 0)
        arc_r = next(x for x in ord_a if x.timing == 68763 and x.note_kind == "arc_chain" and x.arc_color == 1)
        h_l = next(x for x in ord_a if x.timing == 68763 and x.note_kind == "hold" and x.nx < 0)
        h_r = next(x for x in ord_a if x.timing == 68763 and x.note_kind == "hold" and x.nx > 0)
        self.assertEqual((arc_l.finger.value, arc_r.finger.value), ("L1", "R1"))
        self.assertEqual((h_l.finger.value, h_r.finger.value), ("L0", "R0"))
        for ts in (69100, 69268, 70112):
            pair = sorted([x for x in ord_a if x.timing == ts], key=lambda x: x.nx)
            self.assertEqual([x.finger.value for x in pair], ["L0", "R0"])
        f_70786 = next(x for x in ord_a if x.timing == 70786).finger.value
        f_70954 = next(x for x in ord_a if x.timing == 70954).finger.value
        self.assertIn(f_70786, ("L0", "R0"))
        self.assertIn(f_70954, ("L0", "R0"))
        self.assertNotEqual(f_70786, f_70954)
        self.assertIn(next(x for x in ord_a if x.timing == 71123).finger.value, ("L0", "R0"))

    def test_hold_jack_leniency_and_arc_footprint_continuation(self) -> None:
        # 1. Hold right after same-hand sky arctap should stay uncrossed on R1 instead of triggering full-bar crosshand
        hold_aff = """AudioOffset:0
-
timing(0,178.00,4.00);
hold(62358,62583,1);
arc(62471,62583,0.25,0.75,s,0.12,0.15,0,none,true)[arctap(62471),arctap(62583)];
hold(62695,62920,3);
arc(62808,62920,0.25,-0.25,s,0.22,0.26,0,none,true)[arctap(62808),arctap(62920)];
"""
        r_hold = analyze_aff(hold_aff, mode="charter")
        h_62695 = next(x for x in r_hold.charter_paths[0].ordered_assignments if x.timing == 62695)
        self.assertEqual(h_62695.finger.value, "R1")

        # 2. Tap directly under freshly released crossed red arc stays on R1
        fp_aff = """AudioOffset:0
-
timing(0,178.00,4.00);
arc(142413,142693,1.25,0.25,s,1.00,0.00,1,none,false);
(142581,1);
(142750,2);
(142919,3);
hold(142919,143088,4);
"""
        r_fp = analyze_aff(fp_aff, mode="charter")
        t_142750 = next(x for x in r_fp.charter_paths[0].ordered_assignments if x.timing == 142750)
        self.assertEqual(t_142750.finger.value, "R1")

    def test_single_hand_roll_limits_and_min_crosshand_strategy(self) -> None:
        # Crossed high-low stream where R1 stays right and L1 stays left via index+middle / thumb in min_crosshand
        aff = """AudioOffset:0
-
timing(0,178.00,4.00);
(124044,1);
arc(124128,124128,0.25,0.25,s,0.98,0.98,0,none,true)[arctap(124128)];
(124213,3);
arc(124296,124296,0.25,0.25,s,0.85,0.85,0,none,true)[arctap(124296)];
(124381,3);
arc(124465,124465,1.25,1.25,s,0.65,0.65,0,none,true)[arctap(124465)];
(124549,1);
arc(124633,124633,0.25,0.25,s,0.42,0.42,0,none,true)[arctap(124633)];
(124718,3);
arc(124802,124802,0.25,0.25,s,0.20,0.20,0,none,true)[arctap(124802)];
(124887,3);
arc(124971,124971,1.25,1.25,s,0.02,0.02,0,none,true)[arctap(124971)];
(125055,1);
"""
        rep = analyze_aff(aff, mode="player", player_strategy=PlayerStrategy.MIN_CROSSHAND)
        mc = rep.player_strategy_paths[PlayerStrategy.MIN_CROSSHAND.value][0].ordered_assignments
        # Must substantially reduce crosshand notes compared to naive L/R alternation
        cross_cnt = sum(1 for x in mc if x.is_crosshand)
        self.assertLessEqual(cross_cnt, 2)
        self.assertTrue(any(x.finger.value in ("L0", "R0", "L2", "R2") for x in mc))

    def test_horizontal_ground_thumb_penalty_vs_sky_inward_thumb(self) -> None:
        # Horizontal ground/low-plane thumb-index should be heavily penalized
        c_horiz_ground = evaluate_same_hand_pair(
            HandSide.R, FingerId.R0, (0.5, 0.0), FingerId.R1, (1.5, 0.0), simultaneous=False, dt_ms=84, weight=3.5
        )
        c_horiz_low = evaluate_same_hand_pair(
            HandSide.L, FingerId.L0, (0.5, 0.24), FingerId.L1, (-0.5, 0.25), simultaneous=False, dt_ms=112, weight=3.5
        )
        # Sky-plane inward thumb while index holds high sky arc should stay low-cost
        c_sky_inward = evaluate_same_hand_pair(
            HandSide.R, FingerId.R0, (-0.5, 1.29), FingerId.R1, (1.0, 1.29), simultaneous=True, dt_ms=0, weight=3.5
        )
        self.assertGreater(c_horiz_ground, 30.0)
        self.assertGreater(c_horiz_low, 25.0)
        self.assertLess(c_sky_inward, 10.0)

    def test_charter_colorless_quad_and_24th_sky_staircase(self) -> None:
        # 1. Colorless 4-note chord should pick symmetric uncrossed (L1, L0, R0, R1)
        quad_aff = """AudioOffset:0
-
timing(0,178.00,4.00);
arc(67414,68089,0.00,0.00,s,1.00,1.00,0,none,true)[arctap(67414),arctap(67751)];
arc(67414,68089,1.00,1.00,s,1.00,1.00,0,none,true)[arctap(67414),arctap(67920)];
arc(67414,68341,0.13,0.13,s,0.00,0.00,1,none,false);
arc(68089,68426,0.00,1.00,s,1.00,1.00,0,none,true)[arctap(68089),arctap(68257),arctap(68426)];
arc(68089,68426,1.00,0.00,s,1.00,1.00,0,none,true)[arctap(68426)];
(68426,2);
(68426,3);
arc(68763,69100,0.00,0.25,si,1.00,1.00,0,none,false);
arc(68763,69100,1.00,0.75,si,1.00,1.00,1,none,false);
hold(68763,68932,1);
hold(68763,68932,4);
"""
        r_quad = analyze_aff(quad_aff, mode="charter", device=DeviceProfile.TABLET_INDEX)
        chord = sorted(
            [x for x in r_quad.charter_paths[0].ordered_assignments if x.timing == 68426],
            key=lambda x: (x.nx, x.ny),
        )
        self.assertEqual([x.finger.value for x in chord], ["L1", "L0", "R0", "R1"])

        # 2. Fast right-to-left sky staircase into 4-finger chord starts with R1
        stair_aff = """AudioOffset:0
-
timing(0,178.00,4.00);
arc(162469,162806,0.50,0.50,s,1.61,1.61,1,none,true)[arctap(162638)];
hold(162469,162638,2);
(162694,2);
arc(162806,162975,0.50,0.50,s,1.61,1.61,0,none,false);
arc(163144,163145,1.50,1.50,s,1.61,1.61,0,none,true)[arctap(163144)];
arc(163200,163201,1.17,1.17,s,1.61,1.61,0,none,true)[arctap(163200)];
arc(163256,163257,0.83,0.83,s,1.61,1.61,0,none,true)[arctap(163256)];
arc(163312,163313,0.50,0.50,s,1.61,1.61,0,none,true)[arctap(163312)];
arc(163368,163369,0.17,0.17,s,1.61,1.61,0,none,true)[arctap(163368)];
arc(163425,163426,-0.17,-0.17,s,1.61,1.61,0,none,true)[arctap(163425)];
arc(163481,163482,-0.50,-0.50,s,1.61,1.61,0,none,true)[arctap(163481)];
arc(163649,163987,-0.25,0.50,si,1.61,1.61,0,none,false);
arc(163649,163987,1.25,0.50,si,1.61,1.61,1,none,false);
hold(163649,164408,0);
hold(163649,164408,5);
"""
        r_stair = analyze_aff(stair_aff, mode="charter", device=DeviceProfile.TABLET_INDEX)
        start_note = next(x for x in r_stair.charter_paths[0].ordered_assignments if x.timing == 163144)
        self.assertEqual(start_note.finger.value, "R1")

    def test_player_horizontal_rolls_use_index_middle_and_sky_stair_stays_two_finger(self) -> None:
        # 1. Ground roll into 2-note chord uses R1 -> R2 (no horizontal R0)
        roll_aff = """AudioOffset:0
-
timing(0,178.00,4.00);
(36066,1);
(36150,3);
(36235,2);
(36319,3);
arc(36403,36741,0.50,0.00,si,1.00,1.00,0,none,false);
(36403,4);
"""
        rep_roll = analyze_aff(roll_aff, mode="player", device=DeviceProfile.TABLET_INDEX)
        for st in (
            PlayerStrategy.BALANCED,
            PlayerStrategy.MIN_MOVEMENT,
            PlayerStrategy.MIN_JACK,
            PlayerStrategy.MIN_CROSSHAND,
        ):
            seq = rep_roll.player_strategy_paths[st.value][0].ordered_assignments
            self.assertFalse(any(x.finger in (FingerId.L0, FingerId.R0) for x in seq), f"{st.value}: {[(x.timing, x.finger.value) for x in seq]}")

        # 2. Holds + low arctaps prefer index+middle instead of horizontal ground thumbs
        hold_aff = """AudioOffset:0
-
timing(0,178.00,4.00);
arc(61684,61685,0.12,0.12,s,0.00,0.00,0,none,true)[arctap(61684)];
arc(61796,61797,0.50,0.50,s,0.00,0.00,0,none,true)[arctap(61796)];
arc(61909,61910,0.87,0.87,s,0.00,0.00,0,none,true)[arctap(61909)];
arc(62021,63707,-0.25,-0.25,soso,0.00,0.50,0,none,true)[arctap(62920)];
arc(62021,63707,0.25,0.25,soso,0.00,0.50,0,none,true)[arctap(62246),arctap(62471),arctap(62808)];
arc(62021,63707,0.75,0.75,soso,0.00,0.50,0,none,true)[arctap(62134),arctap(62583),arctap(63145)];
hold(62021,62246,4);
hold(62358,62583,1);
hold(62695,62920,3);
hold(63032,63257,2);
"""
        rep_hold = analyze_aff(hold_aff, mode="player", device=DeviceProfile.TABLET_INDEX)
        bal_hold = rep_hold.player_strategy_paths[PlayerStrategy.BALANCED.value][0].ordered_assignments
        self.assertFalse(any(x.finger in (FingerId.L0, FingerId.R0) for x in bal_hold if x.timing >= 61684))

        # 3. Alternating 16th sky staircase stays pure 2-finger L1/R1 (no stray L2/R2)
        sky_aff = """AudioOffset:0
-
timing(0,178.00,4.00);
(90560,3);
(90673,2);
arc(91010,91600,1.25,-0.25,s,1.61,1.61,1,none,true)[arctap(91010),arctap(91094),arctap(91178),arctap(91263),arctap(91347),arctap(91431),arctap(91515),arctap(91600)];
(91684,5);
(91768,4);
(91853,4);
"""
        rep_sky = analyze_aff(sky_aff, mode="player", device=DeviceProfile.TABLET_INDEX)
        for st in (
            PlayerStrategy.BALANCED,
            PlayerStrategy.MIN_MOVEMENT,
            PlayerStrategy.MIN_JACK,
        ):
            stair = [x for x in rep_sky.player_strategy_paths[st.value][0].ordered_assignments if 91010 <= x.timing <= 91600]
            self.assertTrue(
                all(x.finger in (FingerId.L1, FingerId.R1) for x in stair),
                f"{st.value}: {[(x.timing, x.finger.value) for x in stair]}",
            )


    def test_subsumed_overlapping_arc_sweep_and_colocated_ground_arc_hold_fusion(self) -> None:
        # 1. Staggered short same-color arcs overlapped by a wider spanning sweep arc fuse onto R1
        sweep_aff = """AudioOffset:0
-
timing(0,180.00,4.00);
arc(1000,1400,-0.25,1.25,s,1.00,1.00,1,none,false);
arc(1020,1130,-0.17,-0.17,s,1.00,1.00,1,none,false);
arc(1080,1190,0.17,0.17,s,1.00,1.00,1,none,false);
arc(1140,1250,0.50,0.50,s,1.00,1.00,1,none,false);
arc(1220,1330,0.83,0.83,s,1.00,1.00,1,none,false);
arc(1280,1390,1.17,1.17,s,1.00,1.00,1,none,false);
"""
        r_sw = analyze_aff(sweep_aff, mode="charter", device=DeviceProfile.TABLET_INDEX)
        sw_ord = r_sw.charter_paths[0].ordered_assignments
        self.assertTrue(all(x.finger == FingerId.R1 for x in sw_ord))
        self.assertTrue(all(not x.is_multifinger for x in sw_ord))

        # 2. Ground y=0 arc starting directly on top of a ground hold fuses onto ONE finger (no extra thumb)
        fuse_aff = """AudioOffset:0
-
timing(0,180.00,4.00);
arc(2000,2900,-0.25,0.50,s,1.00,1.00,0,none,false);
arc(2000,2250,0.67,0.92,s,0.00,0.00,1,none,false);
hold(2000,2250,3);
"""
        r_fu = analyze_aff(fuse_aff, mode="charter", device=DeviceProfile.TABLET_INDEX)
        fu_ord = r_fu.charter_paths[0].ordered_assignments
        red_arc = next(x for x in fu_ord if x.note_kind == "arc_chain" and x.arc_color == 1)
        gnd_hold = next(x for x in fu_ord if x.note_kind == "hold")
        self.assertEqual(red_arc.finger, FingerId.R1)
        self.assertEqual(gnd_hold.finger, FingerId.R1)
        self.assertFalse(gnd_hold.is_multifinger)

    def test_displacement_over_burst_spiral_and_extreme_speed_thumb_index_pinches(self) -> None:
        # 1. Fast 16th sky spiral alternates cleanly through center without jacking
        sp_lines = ["AudioOffset:0", "-", "timing(0,190.00,4.00);"]
        xs = [0.95, 0.25, 0.35, 0.50, 0.65, 0.15, 0.90, 0.05]
        ys = [0.25, 0.15, 0.05, 0.00, 0.06, 0.18, 0.35, 0.55]
        for i, (xv, yv) in enumerate(zip(xs, ys)):
            t = i * 79
            sp_lines.append(f"arc({t},{t + 1},{xv:.2f},{xv:.2f},s,{yv:.2f},{yv:.2f},0,none,true)[arctap({t})];")
        r_sp = analyze_aff("\n".join(sp_lines), mode="charter", device=DeviceProfile.TABLET_INDEX)
        sp_ord = r_sp.charter_paths[0].ordered_assignments
        for i in range(1, len(sp_ord)):
            self.assertNotEqual(sp_ord[i].hand, sp_ord[i - 1].hand, f"Spiral jack at t={sp_ord[i].timing}")

        # 2. Extreme-speed 6-lane sky+ground 2-note chord stream uses alternating L0+L1 / R0+R1 pinches
        pinch_lines = ["AudioOffset:0", "-", "timing(0,190.00,4.00);"]
        pairs = [
            (0, 0, -0.10),
            (79, 3, 0.25),
            (158, 0, 0.00),
            (237, 3, 0.50),
            (316, 1, 0.25),
            (395, 4, 0.75),
        ]
        for t, lane, s_x in pairs:
            pinch_lines.append(f"({t},{lane});")
            pinch_lines.append(f"arc({t},{t + 1},{s_x:.2f},{s_x:.2f},s,1.61,1.61,0,none,true)[arctap({t})];")
        r_pi = analyze_aff("\n".join(pinch_lines), mode="charter", device=DeviceProfile.TABLET_INDEX)
        by_t: dict[int, list] = {}
        for na in r_pi.charter_paths[0].ordered_assignments:
            by_t.setdefault(na.timing, []).append(na)
        hands_seq = []
        for t, _, _ in pairs:
            items = by_t[t]
            self.assertEqual(len(items), 2)
            hands_seq.append({x.finger.value for x in items})
        for i in range(1, len(hands_seq)):
            self.assertTrue(
                hands_seq[i] in ({"L0", "L1"}, {"R0", "R1"}),
                f"Expected same-hand thumb+index pinch at t={pairs[i][0]}, got {hands_seq[i]}",
            )
            self.assertNotEqual(hands_seq[i], hands_seq[i - 1])

    def test_double_ground_jacks_uniformity_and_stream_embedded_alternation(self) -> None:
        # 1. Opposite-side grouped double ground jacks stay uniform single-finger jacks (L,L,R,R)
        grp_aff = """AudioOffset:0
-
timing(0,174.00,4.00);
(1000,2);
(1086,2);
(1172,3);
(1258,3);
"""
        r_grp = analyze_aff(grp_aff, mode="charter")
        self.assertEqual([x.finger.value for x in r_grp.charter_paths[0].ordered_assignments], ["L1", "L1", "R1", "R1"])

        # 2. Alternating-side 4-group ground double jacks stay uniform (R,R,L,L,R,R,L,L)
        grp4_aff = """AudioOffset:0
-
timing(0,174.00,4.00);
(1000,4);
(1086,4);
(1172,2);
(1258,2);
(1344,3);
(1430,3);
(1516,1);
(1602,1);
"""
        r_grp4 = analyze_aff(grp4_aff, mode="charter")
        self.assertEqual(
            [x.finger.value for x in r_grp4.charter_paths[0].ordered_assignments],
            ["R1", "R1", "L1", "L1", "R1", "R1", "L1", "L1"],
        )

        # 3. Single-note-guided mid-stream 2-hit ground pair alternates L/R
        mid_aff = """AudioOffset:0
-
timing(0,158.00,4.00);
arc(1000,1001,1.00,1.00,s,1.00,1.00,1,none,true)[arctap(1000)];
(1095,3);
(1190,3);
arc(1285,1286,0.00,0.00,s,1.00,1.00,0,none,true)[arctap(1285)];
"""
        r_mid = analyze_aff(mid_aff, mode="charter")
        mid_pair = [x.hand for x in r_mid.charter_paths[0].ordered_assignments if x.timing in (1095, 1190)]
        self.assertNotEqual(mid_pair[0], mid_pair[1])

    def test_rising_arc_takeover_same_side_stacked_arcs_and_all_ground_4hold(self) -> None:
        # 1. Rising y=0->y=1 arcs trigger mid-hold L1->L0 / R1->R0 takeover (no L2/R2/L3/R3)
        rise_aff = """AudioOffset:0
-
timing(0,150.00,4.00);
hold(0,2000,2);
hold(0,2000,3);
arc(1000,2500,0.00,0.35,s,0.00,1.00,0,none,false);
arc(1000,2500,1.00,0.65,s,0.00,1.00,1,none,false);
"""
        r_rise = analyze_aff(rise_aff, mode="charter", device=DeviceProfile.TABLET_INDEX)
        ord_rise = r_rise.charter_paths[0].ordered_assignments
        blue_r = next(x for x in ord_rise if x.note_kind == "arc_chain" and x.arc_color == 0)
        red_r = next(x for x in ord_rise if x.note_kind == "arc_chain" and x.arc_color == 1)
        self.assertEqual((blue_r.finger, red_r.finger), (FingerId.L1, FingerId.R1))
        self.assertTrue(all(x.finger not in (FingerId.L2, FingerId.R2, FingerId.L3, FingerId.R3) for x in ord_rise))

        # 2. Same-side vertically stacked red+blue arcs held by R1+R0 with zero ARC_COLOR_CONFLICT
        stack_aff = """AudioOffset:0
-
timing(0,174.00,4.00);
arc(1000,3000,1.25,0.25,s,1.00,1.00,1,none,false);
arc(1000,3000,1.25,0.25,s,0.00,0.00,0,none,false);
(1000,1);
arc(1000,1001,0.00,0.00,s,1.00,1.00,0,none,true)[arctap(1000)];
(1500,2);
arc(2000,2001,0.25,0.25,s,0.60,0.60,0,none,true)[arctap(2000)];
"""
        r_st = analyze_aff(stack_aff, mode="charter", device=DeviceProfile.TABLET_INDEX)
        ord_st = r_st.charter_paths[0].ordered_assignments
        hi_red = next(x for x in ord_st if x.note_kind == "arc_chain" and x.arc_color == 1)
        lo_blue = next(x for x in ord_st if x.note_kind == "arc_chain" and x.arc_color == 0)
        tap_1500 = next(x for x in ord_st if x.timing == 1500)
        at_2000 = next(x for x in ord_st if x.timing == 2000)
        self.assertEqual((hi_red.finger, lo_blue.finger), (FingerId.R1, FingerId.R0))
        self.assertEqual((tap_1500.finger, at_2000.finger), (FingerId.L1, FingerId.L1))
        self.assertEqual([i for i in r_st.issues if i.category == IssueCategory.ARC_COLOR_CONFLICT], [])

        # 3. All-ground 4-hold after sky arcs uses inner L0/R0 and outer L2/R2
        hold4_aff = """AudioOffset:0
-
timing(0,174.00,4.00);
arc(1000,2100,0.00,0.50,s,1.00,1.00,0,none,false);
arc(1000,2100,1.00,0.50,s,1.00,1.00,1,none,false);
(1000,1);
(1000,4);
hold(1700,3200,2);
hold(1850,3200,3);
hold(2400,3200,1);
hold(2400,3200,4);
"""
        r_h4 = analyze_aff(hold4_aff, mode="charter", device=DeviceProfile.TABLET_INDEX)
        by_t4 = sorted([x for x in r_h4.charter_paths[0].ordered_assignments if x.timing == 2400], key=lambda x: x.nx)
        self.assertEqual([x.finger for x in by_t4], [FingerId.L2, FingerId.R2])

        # 4. Sequential two-hand L1->L0 / R1->R0 mid-hold takeover into rising arcs + outer ground holds
        seq_tk_aff = """AudioOffset:0
-
timing(0,150.00,4.00);
hold(0,4000,2);
hold(0,4000,3);
arc(1200,1201,1.00,1.00,s,1.00,1.00,0,none,true)[arctap(1200)];
arc(1600,1601,0.00,0.00,s,1.00,1.00,0,none,true)[arctap(1600)];
arc(3200,6000,-0.25,0.42,s,0.00,1.00,0,none,false);
arc(3200,6000,1.25,0.58,s,0.00,1.00,1,none,false);
hold(4800,6000,1);
hold(4800,6000,4);
"""
        r_stk = analyze_aff(seq_tk_aff, mode="charter", device=DeviceProfile.TABLET_INDEX)
        ord_stk = r_stk.charter_paths[0].ordered_assignments
        arcs_stk = sorted([x for x in ord_stk if x.timing == 3200 and x.note_kind == "arc_chain"], key=lambda x: x.nx)
        outer_stk = sorted([x for x in ord_stk if x.timing == 4800 and x.note_kind == "hold"], key=lambda x: x.nx)
        self.assertEqual([x.finger for x in arcs_stk], [FingerId.L1, FingerId.R1])
        self.assertEqual([x.finger for x in outer_stk], [FingerId.L0, FingerId.R0])
        self.assertTrue(all(x.finger not in (FingerId.L2, FingerId.R2, FingerId.L3, FingerId.R3) for x in ord_stk))

    def test_center_vertical_chord_posture_continuity_skips_rb(self) -> None:
        aff = """AudioOffset:0
-
timing(0,150.00,4.00);
arc(1000,1200,0.00,1.00,s,1.00,0.00,1,none,false);
arc(1200,1201,1.00,1.00,s,1.00,1.00,0,none,true)[arctap(1200)];
arc(1330,1331,0.50,0.50,s,0.00,0.00,0,none,true)[arctap(1330)];
arc(1330,1331,0.50,0.50,s,1.00,1.00,0,none,true)[arctap(1330)];
"""
        rep = analyze_aff(aff, mode="charter", top_k=3)
        chord = sorted([x for x in rep.charter_paths[0].ordered_assignments if x.timing == 1330], key=lambda x: x.ny)
        self.assertEqual([x.finger for x in chord], [FingerId.R1, FingerId.L1])
        self.assertTrue(all(not x.is_ambiguous for x in chord))

    def test_short_crossed_holds_stay_without_handover(self) -> None:
        aff = """AudioOffset:0
-
timing(0,180.00,4.00);
arc(2222,2777,0.00,0.50,sosi,0.00,1.00,0,none,false);
arc(2777,3333,0.50,1.00,siso,1.00,0.00,0,none,false);
hold(3333,4445,2);
hold(3611,4167,3);
"""
        rep = analyze_aff(aff, mode="charter", device=DeviceProfile.TABLET_INDEX)
        holds = [x for x in rep.charter_paths[0].ordered_assignments if x.note_kind == "hold"]
        self.assertEqual(len(holds), 2)
        self.assertTrue(all(h.handover_finger is None for h in holds))

    def test_between_chords_rb_alternation_no_horizontal_thumb_and_strategy_diversity(self) -> None:
        aff = """AudioOffset:0
-
timing(0,180.00,4.00);
(1000,1);
(1000,3);
arc(1092,1093,0.25,0.25,s,0.00,0.00,0,none,true)[arctap(1092)];
arc(1185,1186,0.25,0.25,s,0.00,0.00,0,none,true)[arctap(1185)];
(1277,1);
(1277,3);
arc(1370,1371,0.25,0.25,s,0.00,0.00,0,none,true)[arctap(1370)];
arc(1462,1463,0.25,0.25,s,0.00,0.00,0,none,true)[arctap(1462)];
(1555,1);
(1555,3);
"""
        rc = analyze_aff(aff, mode="charter", device=DeviceProfile.TABLET_INDEX)
        c_ord = rc.charter_paths[0].ordered_assignments
        mid_notes = [x for x in c_ord if x.timing in (1092, 1185, 1370, 1462)]
        self.assertEqual(len(mid_notes), 4)
        self.assertNotEqual(mid_notes[0].hand, mid_notes[1].hand)
        self.assertNotEqual(mid_notes[2].hand, mid_notes[3].hand)
        self.assertTrue(all(x.is_ambiguous for x in mid_notes))

        # No 3-hit same-finger streak in Charter
        for i in range(2, len(c_ord)):
            if c_ord[i].timing > c_ord[i - 1].timing > c_ord[i - 2].timing:
                self.assertFalse(
                    c_ord[i].finger == c_ord[i - 1].finger == c_ord[i - 2].finger,
                    f"Unexpected 3-hit streak at t={c_ord[i].timing}",
                )

        # Player MIN_JACK must not use horizontal thumbs (L0/R0) on center ground/low-sky notes
        rp_mj = analyze_aff(aff, mode="player", device=DeviceProfile.TABLET_INDEX, player_strategy=PlayerStrategy.MIN_JACK)
        mj_ord = rp_mj.player_paths[0].ordered_assignments
        self.assertTrue(all(x.finger not in (FingerId.L0, FingerId.R0) for x in mj_ord if x.timing in (1092, 1185, 1370, 1462)))

        # Distinct Player strategies across the same phrase
        seqs = {}
        for st in PlayerStrategy:
            rs = analyze_aff(aff, mode="player", device=DeviceProfile.TABLET_INDEX, player_strategy=st, top_k=1)
            seqs[st] = tuple(x.finger.value for x in rs.player_paths[0].ordered_assignments)
        self.assertGreaterEqual(len(set(seqs.values())), 2)

    def test_charter_normal_burst_stays_two_finger(self) -> None:
        aff = """AudioOffset:0
-
timing(0,180.00,4.00);
arc(1000,1001,0.25,0.25,s,1.00,1.00,0,none,true)[arctap(1000)];
arc(1092,1093,0.38,0.38,s,1.00,1.00,0,none,true)[arctap(1092)];
arc(1185,1186,0.50,0.50,s,1.00,1.00,0,none,true)[arctap(1185)];
arc(1277,1278,0.75,0.75,s,1.00,1.00,0,none,true)[arctap(1277)];
(1277,4);
arc(1555,1833,0.00,0.75,s,1.00,0.00,0,none,false);
(1555,4);
"""
        rc = analyze_aff(aff, mode="charter", device=DeviceProfile.TABLET_INDEX)
        c1277 = [x for x in rc.charter_paths[0].ordered_assignments if x.timing == 1277]
        self.assertEqual(len(c1277), 2)
        self.assertTrue(all(x.finger in (FingerId.L1, FingerId.R1) for x in c1277))

    def test_staggered_pre_4key_direct_thumbs_and_ground_4hold_handover(self) -> None:
        # 1. Staggered ground holds followed 200ms later by rising sky arcs start directly on L0/R0
        aff_pre = """AudioOffset:0
-
timing(0,180.00,4.00);
hold(1000,3000,1);
hold(1000,3000,4);
arc(1200,3000,0.25,0.25,s,0.00,1.00,0,none,false);
arc(1200,3000,0.75,0.75,s,0.00,1.00,1,none,false);
"""
        rp = analyze_aff(aff_pre, mode="charter", device=DeviceProfile.TABLET_INDEX)
        ords = rp.charter_paths[0].ordered_assignments
        holds = sorted([x for x in ords if x.note_kind == "hold"], key=lambda x: x.nx)
        arcs = sorted([x for x in ords if x.note_kind == "arc_chain"], key=lambda x: x.arc_color or 0)
        self.assertEqual([h.finger for h in holds], [FingerId.L0, FingerId.R0])
        self.assertTrue(all(h.handover_finger is None for h in holds))
        self.assertEqual([a.finger for a in arcs], [FingerId.L1, FingerId.R1])

        # 2. All-ground 4-hold after sky arcs performs L0->L1 / R0->R1 handover with L2/R2 on outer lanes
        aff_ho = """AudioOffset:0
-
timing(0,174.00,4.00);
arc(1000,2100,0.00,0.50,s,1.00,1.00,0,none,false);
arc(1000,2100,1.00,0.50,s,1.00,1.00,1,none,false);
(1000,1);
(1000,4);
hold(1700,3200,2);
hold(1850,3200,3);
hold(2400,3200,1);
hold(2400,3200,4);
"""
        rh = analyze_aff(aff_ho, mode="charter", device=DeviceProfile.TABLET_INDEX)
        h_ord = rh.charter_paths[0].ordered_assignments
        inner_l = next(x for x in h_ord if x.timing == 1700 and x.note_kind == "hold")
        inner_r = next(x for x in h_ord if x.timing == 1850 and x.note_kind == "hold")
        outer = sorted([x for x in h_ord if x.timing == 2400 and x.note_kind == "hold"], key=lambda x: x.nx)
        self.assertEqual((inner_l.finger, inner_r.finger), (FingerId.L0, FingerId.R0))
        self.assertEqual([x.finger for x in outer], [FingerId.L2, FingerId.R2])
        self.assertEqual(inner_l.handover_finger, FingerId.L1)
        self.assertEqual(inner_r.handover_finger, FingerId.R1)

    def test_monotonic_embedded_double_ground_staircase_alternates(self) -> None:
        aff = """AudioOffset:0
-
timing(0,141.00,4.00);
(1000,1);
(1106,2);
(1212,2);
(1319,3);
(1425,3);
(1531,4);
"""
        rep = analyze_aff(aff, mode="charter", device=DeviceProfile.TABLET_INDEX)
        hands = [x.hand.value for x in rep.charter_paths[0].ordered_assignments]
        self.assertEqual(hands, ["L", "R", "L", "R", "L", "R"])

    def test_ground_plane_arcs_use_thumbs_under_sky_arctaps_and_free_index_for_holds(self) -> None:
        aff = """AudioOffset:0
-
timing(0,150.00,4.00);
arc(1000,3200,0.50,0.00,s,0.00,0.00,0,none,false);
arc(1000,3200,0.50,1.00,s,0.00,0.00,1,none,false);
arc(1400,1400,0.15,0.15,s,1.00,1.00,0,none,true)[arctap(1400)];
arc(1400,1400,0.85,0.85,s,1.00,1.00,0,none,true)[arctap(1400)];
arc(2200,2200,0.25,0.25,s,0.60,0.60,0,none,true)[arctap(2200)];
arc(2700,2700,0.75,0.75,s,0.25,0.25,0,none,true)[arctap(2700)];
hold(3200,3600,1);
hold(3200,3600,4);
"""
        rep = analyze_aff(aff, mode="charter", device=DeviceProfile.TABLET_INDEX)
        ords = rep.charter_paths[0].ordered_assignments
        arcs = sorted([x for x in ords if x.note_kind == "arc_chain"], key=lambda x: x.arc_color or 0)
        self.assertEqual([a.finger for a in arcs], [FingerId.L0, FingerId.R0])
        ats = [x for x in ords if x.note_kind == "arctap"]
        self.assertTrue(all(x.finger in (FingerId.L1, FingerId.R1) for x in ats))
        holds = sorted([x for x in ords if x.note_kind == "hold"], key=lambda x: x.nx)
        self.assertEqual([h.finger for h in holds], [FingerId.L1, FingerId.R1])

    def test_moderate_anchored_jack_column_stays_single_finger_with_side_accents(self) -> None:
        lines = [
            "AudioOffset:0",
            "-",
            "timing(0,182.00,4.00);",
            "arc(500,1000,1.00,0.00,s,1.00,0.00,1,none,false);",
        ]
        # 12-hit 165ms center rising arctap column with bottom-left and bottom-right accents
        for k in range(12):
            t = 1000 + k * 165
            y = round(0.06 * k, 2)
            lines.append(f"arc({t},{t},0.50,0.50,s,{y:.2f},{y:.2f},0,none,true)[arctap({t})];")
            if k == 5:
                lines.append(f"({t},1);")
            elif k == 9:
                lines.append(f"({t},4);")
        rep = analyze_aff("\n".join(lines), mode="charter", device=DeviceProfile.TABLET_INDEX)
        ords = rep.charter_paths[0].ordered_assignments
        col_ats = [x for x in ords if x.note_kind == "arctap"]
        side_taps = [x for x in ords if x.note_kind == "tap"]
        self.assertEqual(len(col_ats), 12)
        self.assertTrue(all(x.finger == FingerId.L1 for x in col_ats))
        self.assertTrue(all(x.finger == FingerId.R1 for x in side_taps))

        # Open unanchored 8-hit moderate column keeps a consistent style (never switches mid-stream)
        open_lines = ["AudioOffset:0", "-", "timing(0,182.00,4.00);"]
        for k in range(8):
            t = 1000 + k * 165
            open_lines.append(f"({t},2);")
        open_rep = analyze_aff("\n".join(open_lines), mode="charter", device=DeviceProfile.TABLET_INDEX)
        open_hands = [x.hand.value for x in open_rep.charter_paths[0].ordered_assignments]
        switches = [open_hands[k] != open_hands[k - 1] for k in range(1, len(open_hands))]
        self.assertTrue(all(switches) or (not any(switches)))

    def test_four_key_section_keeps_interleaved_vertical_chords_on_thumb_index(self) -> None:
        aff = """AudioOffset:0
-
timing(0,180.00,4.00);
(1000,1);
arc(1000,1000,0.00,0.00,s,1.00,1.00,0,none,true)[arctap(1000)];
(1080,4);
arc(1080,1080,1.00,1.00,s,1.00,1.00,0,none,true)[arctap(1080)];
(1160,1);
arc(1160,1160,0.00,0.00,s,1.00,1.00,0,none,true)[arctap(1160)];
hold(1295,1400,1);
arc(1295,1400,0.00,0.00,s,1.00,1.00,0,none,false);
(1430,4);
arc(1430,1430,1.00,1.00,s,1.00,1.00,0,none,true)[arctap(1430)];
(1565,1);
arc(1565,1565,0.00,0.00,s,1.00,1.00,0,none,true)[arctap(1565)];
(1565,4);
arc(1565,1565,1.00,1.00,s,1.00,1.00,0,none,true)[arctap(1565)];
"""
        rep = analyze_aff(aff, mode="charter", device=DeviceProfile.TABLET_INDEX)
        by_t: dict[int, list] = {}
        for x in rep.charter_paths[0].ordered_assignments:
            by_t.setdefault(x.timing, []).append(x)
        self.assertEqual({x.finger for x in by_t[1295]}, {FingerId.L0, FingerId.L1})
        self.assertEqual({x.finger for x in by_t[1430]}, {FingerId.R0, FingerId.R1})

    def test_sky_flanked_double_ground_pairs_alternate_cleanly(self) -> None:
        aff = """AudioOffset:0
-
timing(0,187.50,4.00);
arc(1000,1000,1.00,1.00,s,1.00,1.00,0,none,true)[arctap(1000)];
(1080,2);
(1160,2);
(1240,3);
(1320,3);
arc(1400,1400,0.00,0.00,s,1.00,1.00,0,none,true)[arctap(1400)];
(1480,1);
"""
        rep = analyze_aff(aff, mode="charter", device=DeviceProfile.TABLET_INDEX)
        hands = [x.hand.value for x in rep.charter_paths[0].ordered_assignments]
        self.assertEqual(hands, ["R", "L", "R", "L", "R", "L", "R"] if hands[0] == "R" else ["L", "R", "L", "R", "L", "R", "L"])
        self.assertEqual(len(hands), 7)
        for k in range(1, len(hands)):
            self.assertNotEqual(hands[k], hands[k - 1])

    def test_four_key_section_includes_same_half_diagonal_thumb_index_pinches(self) -> None:
        aff = """AudioOffset:0
-
timing(0,150.00,4.00);
(1000,1);
arc(1000,1200,0.00,0.00,s,1.00,1.00,0,none,false);
(1000,4);
(1200,1);
(1200,4);
arc(1200,1400,1.00,1.00,s,1.00,1.00,1,none,false);
(1400,1);
arc(1400,1400,0.40,0.40,s,1.00,1.00,0,none,true)[arctap(1400)];
(1500,4);
arc(1500,1500,0.60,0.60,s,1.00,1.00,0,none,true)[arctap(1500)];
(1600,1);
arc(1600,1600,0.40,0.40,s,1.00,1.00,0,none,true)[arctap(1600)];
(1900,1);
arc(1900,2200,0.00,0.00,s,1.00,1.00,0,none,false);
(1900,4);
arc(1900,2200,1.00,1.00,s,1.00,1.00,1,none,false);
"""
        rep = analyze_aff(aff, mode="charter", device=DeviceProfile.TABLET_INDEX)
        by_t: dict[int, list] = {}
        for x in rep.charter_paths[0].ordered_assignments:
            by_t.setdefault(x.timing, []).append(x)
        self.assertEqual({x.finger for x in by_t[1400]}, {FingerId.L0, FingerId.L1})
        self.assertEqual({x.finger for x in by_t[1500]}, {FingerId.R0, FingerId.R1})
        self.assertEqual({x.finger for x in by_t[1600]}, {FingerId.L0, FingerId.L1})

    def test_player_4key_rapid_jack_keeps_thumb_index_no_bogus_middle_swap(self) -> None:
        lines = ["AudioOffset:0", "-", "timing(0,166.00,4.00);"]
        for k in range(5):
            t = 1000 + k * 90
            lines.extend([
                f"({t},0);",
                f"({t},5);",
                f"arc({t},{t},-0.25,-0.25,s,1.50,1.50,0,none,true)[arctap({t})];",
                f"arc({t},{t},1.25,1.25,s,1.50,1.50,0,none,true)[arctap({t})];",
            ])
        aff = "\n".join(lines)
        for st in PlayerStrategy:
            rp = analyze_aff(aff, mode="player", device=DeviceProfile.TABLET_INDEX, player_strategy=st, top_k=1)
            ords = rp.player_paths[0].ordered_assignments
            self.assertEqual(
                [x.finger.value for x in ords if x.finger in (FingerId.L2, FingerId.R2, FingerId.L3, FingerId.R3)],
                [],
                f"Strategy {st.value} substituted middle/ring on rapid 4-key jacks",
            )
            self.assertTrue(all(x.finger in (FingerId.L0, FingerId.L1, FingerId.R0, FingerId.R1) for x in ords))

    def test_reentered_sky_trill_leads_for_stationary_chord_burst_and_embedded_sky_pairs_alternate(self) -> None:
        aff = """AudioOffset:0
-
timing(0,154.00,4.00);
(1000,1);
arc(1000,1000,0.67,0.67,s,1.00,1.00,0,none,true)[arctap(1000)];
arc(1098,1098,0.67,0.67,s,1.00,1.00,0,none,true)[arctap(1098)];
arc(1195,1195,0.67,0.67,s,1.00,1.00,0,none,true)[arctap(1195)];
arc(1293,1293,0.67,0.67,s,1.00,1.00,0,none,true)[arctap(1293)];
arc(1488,1488,0.67,0.67,s,1.00,1.00,0,none,true)[arctap(1488)];
arc(1585,1585,0.67,0.67,s,1.00,1.00,0,none,true)[arctap(1585)];
arc(1683,1683,0.67,0.67,s,1.00,1.00,0,none,true)[arctap(1683)];
arc(1780,1780,0.67,0.67,s,1.00,1.00,0,none,true)[arctap(1780)];
(1878,2);
arc(1878,1878,0.67,0.67,s,1.00,1.00,0,none,true)[arctap(1878)];
"""
        rep = analyze_aff(aff, mode="charter", device=DeviceProfile.TABLET_INDEX)
        by_t: dict[int, list] = {}
        for x in rep.charter_paths[0].ordered_assignments:
            by_t.setdefault(x.timing, []).append(x)
        self.assertEqual(
            [by_t[t][0].finger.value for t in (1488, 1585, 1683, 1780)],
            ["L1", "R1", "L1", "R1"],
        )
        self.assertEqual({x.note_kind: x.finger.value for x in by_t[1878]}, {"tap": "L1", "arctap": "R1"})

        stream_aff = """AudioOffset:0
-
timing(0,154.00,4.00);
(1000,4);
arc(1097,1097,0.64,0.64,s,1.00,1.00,0,none,true)[arctap(1097)];
arc(1195,1195,0.61,0.61,s,1.00,1.00,0,none,true)[arctap(1195)];
(1292,2);
arc(1390,1390,0.44,0.44,s,1.00,1.00,0,none,true)[arctap(1390)];
arc(1487,1487,0.47,0.47,s,1.00,1.00,0,none,true)[arctap(1487)];
(1585,3);
"""
        s_rep = analyze_aff(stream_aff, mode="charter", device=DeviceProfile.TABLET_INDEX)
        s_hands = [x.hand.value for x in s_rep.charter_paths[0].ordered_assignments]
        for k in range(1, len(s_hands)):
            self.assertNotEqual(s_hands[k], s_hands[k - 1])


if __name__ == "__main__":
    unittest.main()
