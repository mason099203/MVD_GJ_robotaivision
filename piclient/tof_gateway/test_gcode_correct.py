"""G-code segment parsing and width-based correction."""

from __future__ import annotations

import unittest

import numpy as np

from gcode_correct import (
    clean_limit,
    displacement_from_widths,
    limit_reason,
    parse_segments,
    render_program,
)
from objects_store import measure_central_object
from params import Params


SAMPLE = """N1
G0 X-12.872 Y6.765 Z-77.674 A7.488 B-97.620 C15.339
N2
G22 O101 S1 J0
N3
G1 X113.639 Y765.277 Z911.103 A-139.073 B14.868 C138.017
N4
G1 X113.625 Y846.138 Z911.099 A-139.075 B14.868 C138.020
N5
G22 O101 S0 J0
N6
G0 X-12.872 Y6.765 Z-77.674 A7.488 B-97.620 C15.339
M99
"""


def _frame(origin_u: int, depth_mm: float) -> dict:
    depth = np.full((80, 100), np.nan, dtype=np.float32)
    confidence = np.zeros_like(depth)
    amplitude = np.zeros_like(depth)
    depth[30:50, origin_u:origin_u + 20] = depth_mm
    confidence[30:50, origin_u:origin_u + 20] = 200
    amplitude[30:50, origin_u:origin_u + 20] = 100
    return measure_central_object(
        depth,
        confidence,
        amplitude,
        Params(),
        {"fx": 100, "fy": 100, "cx": 50, "cy": 40},
    )


class GcodeCorrectTest(unittest.TestCase):
    def test_one_torch_cycle_keeps_only_straight_moves(self) -> None:
        segments = parse_segments(SAMPLE)
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0]["lines"], [5, 7])

    def test_two_cycles_become_two_positions(self) -> None:
        second = SAMPLE.replace("M99", "G22 O101 S1 J0\nG1 X1 Y2 Z3\nG22 O101 S0 J0\nM99")
        self.assertEqual(len(parse_segments(second)), 2)

    def test_width_and_distance_make_a_small_shift(self) -> None:
        baseline = _frame(40, 200)
        current = _frame(41, 201)
        delta = displacement_from_widths(baseline, current)
        self.assertEqual(delta["dx_mm"], 2)
        self.assertEqual(delta["dy_mm"], 0)
        self.assertEqual(delta["dz_mm"], 1)
        self.assertIsNone(limit_reason(delta, 5))
        self.assertIn("左右", limit_reason(delta, 1) or "")

    def test_limit_can_be_changed_inside_the_allowed_range(self) -> None:
        self.assertEqual(clean_limit("8.26"), 8.26)
        with self.assertRaises(ValueError):
            clean_limit(0)
        with self.assertRaises(ValueError):
            clean_limit(101)

    def test_render_shifts_xyz_and_leaves_orientation(self) -> None:
        rendered = render_program(
            SAMPLE,
            {0: {"dx_mm": 0.5, "dy_mm": -0.25, "dz_mm": 1}},
        )
        self.assertIn("X114.139 Y765.027 Z912.103 A-139.073", rendered)
        self.assertIn("X114.125 Y845.888 Z912.099 A-139.075", rendered)
        self.assertIn("G0 X-12.872 Y6.765 Z-77.674", rendered)
        self.assertIn("G22 O101 S1 J0", rendered)


if __name__ == "__main__":
    unittest.main()
