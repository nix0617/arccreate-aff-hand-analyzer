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
        # 2.0 lanes over 35ms slam effective impulse window -> ~57.14 lanes/s
        self.assertGreater(peak_vel, 50.0)


if __name__ == "__main__":
    unittest.main()
