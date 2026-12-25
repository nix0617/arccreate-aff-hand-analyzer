import tempfile
import unittest
from pathlib import Path

from aff_hand_analyzer.parser import parse_aff


class TestParser(unittest.TestCase):
    def test_standard_and_arccreate_extensions(self) -> None:
        aff = """\ufeffAudioOffset:42
TimingPointsDensityFactor:1.5
-
timing(0,180.00,4.00);
(100,1.50);
hold(200,600,0.25);
arc(1000,2000,0.00,1.00,si,0.00,1.00,0,glass_wav,false,1.5);
arc(2000,3000,0.00,1.00,s,1.00,1.00,0,none,true)[arctap(2200),arctap(2600,2.0)];
arc(3000,4000,1.00,0.00,s,0.50,0.50,1,none,true)[arctap(3200)][arctap(3800)];
camera(0,0.0,0.0,0.0,0.0,0.0,0.0,reset,100);
scenecontrol(500,trackhide,1.0,2,"hello,world");
timinggroup(name="Gimmick, FX",noinput,anglex=15.0,judgeoffsetx=1.0,judgesizex=1.2){
timing(0,90.00,4.00);
(500,2);
};
timinggroup(name="Mine",max=miss,miss=max,perfect=good){
(1200,3);
};
"""
        chart = parse_aff(aff)
        self.assertEqual(chart.audio_offset, 42)
        self.assertAlmostEqual(chart.timing_point_density_factor, 1.5)
        self.assertEqual(len(chart.warnings), 0)

        self.assertEqual(len(chart.taps), 3)
        self.assertAlmostEqual(chart.taps[0].lane, 1.5)
        self.assertAlmostEqual(chart.holds[0].lane, 0.25)

        # 11-arg arc with arc_resolution=1.5
        self.assertAlmostEqual(chart.arcs[0].arc_resolution, 1.5)
        self.assertFalse(chart.arcs[0].is_trace)
        self.assertEqual(chart.arcs[0].sfx, "glass_wav")

        # [arctap(t1),arctap(t2, width)]
        self.assertEqual(len(chart.arcs[1].arctaps), 2)
        self.assertEqual(chart.arcs[1].arctaps[0].timing, 2200)
        self.assertAlmostEqual(chart.arcs[1].arctaps[0].arc_x, 0.2)
        self.assertAlmostEqual(chart.arcs[1].arctaps[1].width, 2.0)

        # Adjacent [arctap(t1)][arctap(t2)]
        self.assertEqual(len(chart.arcs[2].arctaps), 2)
        self.assertEqual(chart.arcs[2].arctaps[0].timing, 3200)
        self.assertEqual(chart.arcs[2].arctaps[1].timing, 3800)

        # Camera & scenecontrol
        self.assertEqual(len(chart.cameras), 1)
        self.assertEqual(len(chart.scenecontrols), 1)
        self.assertEqual(chart.scenecontrols[0].args, [1.0, 2, "hello,world"])

        # TimingGroup quoted name, flags, offsets
        g1 = chart.timing_groups[1]
        self.assertEqual(g1.name, "Gimmick, FX")
        self.assertTrue(g1.noinput)
        self.assertFalse(g1.is_judged)
        self.assertAlmostEqual(g1.anglex, 15.0)
        self.assertAlmostEqual(g1.judgeoffsetx, 1.0)
        self.assertAlmostEqual(g1.judgesizex, 1.2)
        self.assertTrue(g1.has_judgement_offset_or_size_override)

        # Mine group expansion
        g2 = chart.timing_groups[2]
        self.assertTrue(g2.is_mine_group)
        self.assertEqual(g2.judgement_maps["perfectearly"], "good")
        self.assertEqual(g2.judgement_maps["perfectlate"], "good")
        self.assertEqual(g2.judgement_maps["missearly"], "max")
        self.assertEqual(g2.judgement_maps["misslate"], "max")

    def test_include_and_fragment_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inc_path = root / "inc.aff"
            inc_path.write_text(
                "AudioOffset:0\n-\ntiming(0,120.00,4.00);\n(100,1);\n",
                encoding="utf-8",
            )
            frag_path = root / "frag.aff"
            frag_path.write_text(
                "AudioOffset:0\n-\ntiming(0,120.00,4.00);\n(200,2);\nhold(300,500,3);\n",
                encoding="utf-8",
            )
            main_path = root / "main.aff"
            main_path.write_text(
                "AudioOffset:0\n-\ntiming(0,120.00,4.00);\ninclude(inc.aff);\nfragment(1000,frag.aff);\n",
                encoding="utf-8",
            )
            chart = parse_aff(main_path)
            self.assertEqual(len(chart.warnings), 0)
            tap_timings = sorted((t.timing, t.lane) for t in chart.taps)
            self.assertEqual(tap_timings, [(100, 1.0), (1200, 2.0)])
            self.assertEqual(len(chart.holds), 1)
            self.assertEqual((chart.holds[0].timing, chart.holds[0].end_timing), (1300, 1500))
            # timing(0, ...) in fragment must NOT shift to 1000
            frag_tg = chart.holds[0].timing_group
            frag_timings = [ev.timing for ev in chart.timings if ev.timing_group == frag_tg]
            self.assertIn(0, frag_timings)


if __name__ == "__main__":
    unittest.main()
