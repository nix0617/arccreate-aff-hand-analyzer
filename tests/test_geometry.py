import math
import unittest

from aff_hand_analyzer.geometry import (
    BeatGrid,
    arc_easing_x,
    arc_easing_y,
    arc_xy_to_nxy,
    build_arc_chains,
    chain_position_at,
    chain_segment_travel,
    compute_combo_events,
    is_oscillating_arc_chain,
    lane_to_arc_x,
    lane_to_nx,
    tap_hold_to_nxy,
)
from aff_hand_analyzer.parser import parse_aff


class TestGeometry(unittest.TestCase):
    def test_coordinate_orientation_and_scale(self) -> None:
        self.assertAlmostEqual(lane_to_arc_x(1), -0.25)
        self.assertAlmostEqual(lane_to_arc_x(4), 1.25)
        self.assertAlmostEqual(lane_to_nx(1), -1.5)
        self.assertAlmostEqual(lane_to_nx(2), -0.5)
        self.assertAlmostEqual(lane_to_nx(3), 0.5)
        self.assertAlmostEqual(lane_to_nx(4), 1.5)

        # Consistency between lane -> arc_x -> nx and lane -> nx
        for lane in (1, 2, 3, 4):
            nx_a, ny_a = arc_xy_to_nxy(lane_to_arc_x(lane), 0.0)
            nx_t, ny_t = tap_hold_to_nxy(lane)
            self.assertAlmostEqual(nx_a, nx_t)
            self.assertAlmostEqual(ny_t, 0.0)
            self.assertAlmostEqual(ny_a, 1.0 / 4.25)

        # Sky y=1.0 height
        _, ny_top = arc_xy_to_nxy(0.5, 1.0)
        self.assertAlmostEqual(ny_top, 5.5 / 4.25)

    def test_arc_formula_easing_exactness(self) -> None:
        # si: sin(pi/2 * u) -> fast start, slow end on X; linear on Y
        self.assertAlmostEqual(arc_easing_x(0.0, 1.0, 0.25, "si"), math.sin(math.pi / 8.0), places=5)
        self.assertAlmostEqual(arc_easing_y(0.0, 1.0, 0.25, "si"), 0.25, places=5)
        self.assertGreater(arc_easing_x(0.0, 1.0, 0.25, "si"), arc_easing_x(0.0, 1.0, 0.25, "so"))

        # so: 1 - cos(pi/2 * u) -> slow start, fast end on X; linear on Y
        self.assertAlmostEqual(arc_easing_x(0.0, 1.0, 0.75, "so"), 1.0 - math.cos(3.0 * math.pi / 8.0), places=5)
        self.assertAlmostEqual(arc_easing_y(0.0, 1.0, 0.75, "so"), 0.75, places=5)

        # b: cubic Bezier at u=0.5 equals midpoint 0.5
        self.assertAlmostEqual(arc_easing_x(0.0, 1.0, 0.5, "b"), 0.5, places=5)
        # Near u=0.25, b is closer to start than linear (flattened tangent at ends)
        self.assertLess(arc_easing_x(0.0, 1.0, 0.25, "b"), 0.25)

    def test_beat_grid_across_bpm_changes(self) -> None:
        aff = """AudioOffset:0
-
timing(0,120.00,4.00);
timing(2000,240.00,4.00);
"""
        chart = parse_aff(aff)
        bg = BeatGrid(chart)
        # 120 BPM => 500ms/beat => 2000ms = 4 beats (start of Bar 2)
        bar, beat_in_bar, cum = bg.time_to_bar_beat(2000)
        self.assertEqual(bar, 2)
        self.assertAlmostEqual(beat_in_bar, 1.0)
        self.assertAlmostEqual(cum, 4.0)
        # 240 BPM => 250ms/beat => 2500ms = 6 beats (Bar 2 Beat 3)
        bar2, beat2, cum2 = bg.time_to_bar_beat(2500)
        self.assertEqual(bar2, 2)
        self.assertAlmostEqual(beat2, 3.0)
        self.assertAlmostEqual(cum2, 6.0)

    def test_arc_chain_slam_and_cross_timinggroup(self) -> None:
        aff = """AudioOffset:0
-
timing(0,150.00,4.00);
arc(0,500,0.00,0.00,s,1.00,1.00,0,none,false);
arc(500,500,0.00,1.00,s,1.00,1.00,0,none,false);
timinggroup(name="fast"){
timing(0,300.00,4.00);
arc(500,1000,1.00,1.00,s,1.00,1.00,0,none,false);
};
"""
        chart = parse_aff(aff)
        chains = build_arc_chains(chart)
        self.assertEqual(len(chains), 1)
        ch = chains[0]
        self.assertEqual(len(ch.segments), 3)
        self.assertEqual(ch.start_timing, 0)
        self.assertEqual(ch.end_timing, 1000)

        nx_before, _ = chain_position_at(ch, 250, chart.timing_groups)
        nx_after, _ = chain_position_at(ch, 750, chart.timing_groups)
        self.assertAlmostEqual(nx_before, -1.0)
        self.assertAlmostEqual(nx_after, 1.0)

        dist, peak_vel = chain_segment_travel(ch, 450, 550, chart.timing_groups)
        self.assertAlmostEqual(dist, 2.0, places=3)
        # 2.0 lanes over 95ms slam effective impulse window -> ~21.05 lanes/s
        self.assertGreater(peak_vel, 18.0)

    def test_slam_1ms_rounding_stitch_and_bar_wrap(self) -> None:
        aff = """AudioOffset:0
-
timing(0,180.00,4.00);
arc(35333,35417,0.00,0.13,s,1.00,1.00,0,none,false);
arc(35417,35417,0.13,0.38,s,1.00,0.50,0,none,false);
arc(35416,35499,0.38,0.50,s,0.50,0.50,0,none,false);
"""
        chart = parse_aff(aff)
        chains = build_arc_chains(chart)
        self.assertEqual(len(chains), 1)
        self.assertEqual(len(chains[0].segments), 3)

        # At 180 BPM, 1 beat = 333.333ms; 124000ms = 372 beats -> Bar 94, Beat 1.00 (never Beat 5.00)
        bg = BeatGrid(chart)
        bar, beat_in_bar, _ = bg.time_to_bar_beat(124000)
        self.assertEqual(bar, 94)
        self.assertAlmostEqual(beat_in_bar, 1.0)
        self.assertNotIn("Beat 5.00", bg.format_bar_beat(124000))

    def test_hold_through_broken_arc_stitching_and_gap_interpolation(self) -> None:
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
arc(108584,108900,1.25,1.00,s,1.00,1.00,1,none,false);
"""
        chart = parse_aff(aff)
        chains = build_arc_chains(chart)
        # 15 dashed red segments + 108000..108500 stitch into 1 chain; separate jump-arc (gap=84ms, dy=1.0) stays separate
        self.assertEqual(len(chains), 2)
        dashed_chain = chains[0]
        self.assertEqual(dashed_chain.start_timing, 106750)
        self.assertEqual(dashed_chain.end_timing, 108500)
        self.assertEqual(len(dashed_chain.segments), 16)
        self.assertEqual(chains[1].start_timing, 108584)

        # Midpoint of stitched gap between (106792, arc_x=0.79) and (106834, arc_x=1.03)
        p_start = arc_xy_to_nxy(0.79, 0.96)
        p_end = arc_xy_to_nxy(1.03, 0.85)
        p_mid = chain_position_at(dashed_chain, 106813, chart.timing_groups)
        self.assertAlmostEqual(p_mid[0], (p_start[0] + p_end[0]) * 0.5, places=3)
        self.assertAlmostEqual(p_mid[1], (p_start[1] + p_end[1]) * 0.5, places=3)

        # Travel across a stitched gap reports positive distance & velocity
        dist, peak_vel = chain_segment_travel(dashed_chain, 106792, 106834, chart.timing_groups)
        self.assertGreater(dist, 0.4)
        self.assertGreater(peak_vel, 8.0)

    def test_oscillating_fan_arc_envelope_velocity(self) -> None:
        aff = """AudioOffset:0
-
timing(0,150.00,4.00);
arc(1000,1046,0.05,1.03,s,1.00,0.97,1,none,false);
arc(1046,1092,1.03,0.15,s,0.97,0.99,1,none,false);
arc(1092,1138,0.15,1.05,s,0.99,0.93,1,none,false);
arc(1138,1184,1.05,0.24,s,0.93,0.98,1,none,false);
arc(1184,1230,0.24,1.08,s,0.98,0.90,1,none,false);
arc(1230,1276,1.08,0.34,s,0.90,0.97,1,none,false);
"""
        chart = parse_aff(aff)
        chains = build_arc_chains(chart)
        self.assertEqual(len(chains), 1)
        ch = chains[0]
        self.assertTrue(is_oscillating_arc_chain(ch, chart.timing_groups))
        _, peak_vel = chain_segment_travel(ch, 1000, 1276, chart.timing_groups)
        self.assertLess(peak_vel, 10.0)

    def test_compute_combo_events_matches_arccreate_rules(self) -> None:
        aff = """AudioOffset:0
TimingPointDensityFactor:1.0
-
timing(0,120.00,4.00);
timing(2000,260.00,4.00);
(0,1);
hold(0,1000,2);
arc(0,1000,0.00,0.50,s,1.00,1.00,0,none,false);
arc(1000,1500,0.50,0.75,s,1.00,1.00,0,none,false);
arc(1500,1501,0.50,0.50,s,1.00,1.00,0,none,true)[arctap(1500)];
hold(2000,3000,3);
"""
        # 1 tap (t=0)
        # hold 0..1000 @120 BPM (<255): step=250ms, cnt=4 -> total=3 ticks (250, 500, 750)
        # arc seg0 0..1000 @120 BPM (first of group -> mod=1): step=250ms, raw=4 -> 3 ticks (250, 500, 750)
        # arc seg1 1000..1500 @120 BPM (cont -> mod=0): step=250ms, raw=2 -> 2 ticks (1000, 1250)
        # 1 arctap (t=1500)
        # hold 2000..3000 @260 BPM (>=255): step=60000/260≈230.77ms, cnt=4 -> total=3 ticks
        chart = parse_aff(aff)
        events = compute_combo_events(chart)
        self.assertEqual(len(events), 1 + 3 + 3 + 2 + 1 + 3)
        self.assertEqual(events, sorted(events))

    def test_dashed_zero_ms_slam_stitches_both_directions(self) -> None:
        aff = """AudioOffset:0
-
timing(0,150.00,4.00);
arc(1000,1200,0.00,0.00,s,1.00,1.00,0,none,false);
arc(1200,1200,0.00,0.08,s,1.00,0.99,0,none,false);
arc(1200,1200,0.17,0.25,s,1.00,0.99,0,none,false);
arc(1200,1200,0.33,0.42,s,1.00,0.99,0,none,false);
arc(1200,1200,0.50,0.58,s,1.00,0.99,0,none,false);
arc(1200,1200,0.67,0.75,s,1.00,0.99,0,none,false);
arc(1200,1200,0.83,0.92,s,1.00,0.99,0,none,false);
arc(1200,1600,1.00,1.00,s,1.00,1.00,0,none,false);
arc(2000,2200,1.00,1.00,s,1.00,1.00,1,none,false);
arc(2200,2200,0.17,0.08,s,1.00,0.99,1,none,false);
arc(2200,2200,0.33,0.25,s,1.00,0.99,1,none,false);
arc(2200,2200,0.50,0.42,s,1.00,0.99,1,none,false);
arc(2200,2200,0.67,0.58,s,1.00,0.99,1,none,false);
arc(2200,2200,0.83,0.75,s,1.00,0.99,1,none,false);
arc(2200,2200,1.00,0.92,s,1.00,0.99,1,none,false);
arc(2200,2600,0.00,0.00,s,1.00,1.00,1,none,false);
"""
        chart = parse_aff(aff)
        chains_stitched = build_arc_chains(chart, stitch_dashed_slams=True)
        self.assertEqual(len(chains_stitched), 2)
        self.assertEqual((chains_stitched[0].start_timing, chains_stitched[0].end_timing), (1000, 1600))
        self.assertEqual((chains_stitched[1].start_timing, chains_stitched[1].end_timing), (2000, 2600))
        chains_raw = build_arc_chains(chart, stitch_dashed_slams=False)
        self.assertGreater(len(chains_raw), 2)
        # Combo events must still match raw un-stitched arc segments
        self.assertEqual(len(compute_combo_events(chart)), len(compute_combo_events(parse_aff(aff))))


if __name__ == "__main__":
    unittest.main()
