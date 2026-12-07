"""G-code segment parsing and width-based correction."""

from __future__ import annotations

import math
import unittest

import numpy as np

from render import oriented_rectangle, render_views
from objects_store import central_segment, feature_displacement, find_parallel_lines, segment_objects
from gcode_correct import (
    clean_limit,
    cut_direction,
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

    def test_preview_can_draw_the_judged_object(self) -> None:
        depth = np.full((80, 100), np.nan, dtype=np.float32)
        confidence = np.zeros_like(depth)
        amplitude = np.zeros_like(depth)
        depth[30:50, 40:60] = 200
        confidence[30:50, 40:60] = 200
        amplitude[30:50, 40:60] = 100
        params = Params(preview_scale=1)
        plain, _measure = render_views(depth, confidence, amplitude, params)
        marked, _measure = render_views(depth, confidence, amplitude, params, show_object=True)
        self.assertFalse(np.array_equal(plain["depth"], marked["depth"]))
        outline = np.all(marked["depth"] == np.array([23, 160, 212], dtype=np.uint8), axis=2)
        self.assertGreater(int(outline.sum()), 0)
        confidence_outline = np.all(marked["confidence"] == np.array([23, 160, 212], dtype=np.uint8), axis=2)
        self.assertGreater(int(confidence_outline.sum()), 0)

    def test_center_object_is_chosen_and_the_white_box_is_not_burned_in(self) -> None:
        depth = np.full((80, 120), np.nan, dtype=np.float32)
        confidence = np.zeros_like(depth)
        amplitude = np.zeros_like(depth)
        depth[30:50, 50:70] = 300
        confidence[30:50, 50:70] = 200
        amplitude[30:50, 50:70] = 100
        depth[5:18, 5:18] = 300
        confidence[5:18, 5:18] = 180
        amplitude[5:18, 5:18] = 100
        params = Params()
        segments = segment_objects(depth, confidence, amplitude, params)
        chosen = central_segment(segments, 120, 80)
        self.assertIsNotNone(chosen)
        self.assertGreater(chosen["center_u"], 40)

    def test_largest_central_strip_is_chosen(self) -> None:
        depth = np.full((80, 100), np.nan, dtype=np.float32)
        confidence = np.zeros_like(depth)
        amplitude = np.zeros_like(depth)
        depth[34:46, 44:56] = 300
        confidence[34:46, 44:56] = 200
        amplitude[34:46, 44:56] = 100
        depth[15:65, 62:70] = 300
        confidence[15:65, 62:70] = 200
        amplitude[15:65, 62:70] = 100
        depth[2:70, 2:12] = 300
        confidence[2:70, 2:12] = 180
        amplitude[2:70, 2:12] = 100
        segments = segment_objects(depth, confidence, amplitude, Params())
        chosen = central_segment(segments, 100, 80)
        self.assertIsNotNone(chosen)
        self.assertGreater(chosen["center_u"], 55)
        self.assertLess(chosen["center_u"], 75)
        selection = {"u": 0, "v": 0, "w": 30, "h": 30}
        marked, _measure = render_views(
            depth, confidence, amplitude, Params(preview_scale=1),
            show_object=True, selection=selection,
        )
        white = np.all(marked["depth"] == np.array([255, 255, 255], dtype=np.uint8), axis=2)
        self.assertEqual(int(white[0:30, 0:30].sum()), 0)

    def test_denoised_features_shift_the_gcode_object(self) -> None:
        def scene(col: int, row: int, depth_mm: float, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            depth = np.full((80, 100), np.nan, dtype=np.float32)
            confidence = np.zeros_like(depth)
            amplitude = np.zeros_like(depth)
            depth[row : row + 24, col : col + 10] = depth_mm
            confidence[row : row + 24, col : col + 10] = 200
            amplitude[row : row + 24, col : col + 10] = 100
            noise = np.random.default_rng(seed).normal(0, 10, (24, 10)).astype(np.float32)
            depth[row : row + 24, col : col + 10] += noise
            depth[row + 4, col + 3] = np.nan
            confidence[row + 4, col + 3] = 0
            return depth, confidence, amplitude

        baseline = scene(45, 28, 200, 1)
        current = scene(47, 31, 203, 2)
        delta = feature_displacement(*baseline, *current, Params(), {"fx": 100, "fy": 100, "cx": 50, "cy": 40})
        self.assertAlmostEqual(delta["dx_mm"], 4, delta=0.8)
        self.assertAlmostEqual(delta["dy_mm"], 6, delta=0.8)
        self.assertAlmostEqual(delta["dz_mm"], 3, delta=1.0)
        self.assertGreater(delta["feature_response"], 0.2)

    def test_parallel_lines_follow_the_cut_and_ignore_the_side_surface(self) -> None:
        def scene(row: int, col: int) -> dict:
            depth = np.full((80, 100), np.nan, dtype=np.float32)
            confidence = np.zeros_like(depth)
            amplitude = np.zeros_like(depth)
            depth[20:60, 10:90] = 800
            confidence[20:60, 10:90] = 200
            amplitude[20:60, 10:90] = 100
            depth[row:row + 60, col:col + 10] = 300
            confidence[row:row + 60, col:col + 10] = 220
            amplitude[row:row + 60, col:col + 10] = 100
            return find_parallel_lines(depth, confidence, amplitude, Params(), math.pi / 2)

        lines = scene(10, 45)
        moved = scene(14, 47)
        self.assertIsNotNone(lines)
        self.assertEqual(round(lines["gap_px"]), 10)
        self.assertAlmostEqual(lines["center_u"], 49.5, places=2)
        self.assertAlmostEqual(lines["distance_mm"], 300, places=2)
        self.assertAlmostEqual(moved["center_u"] - lines["center_u"], 2, places=2)
        self.assertAlmostEqual(moved["center_v"] - lines["center_v"], 4, places=2)

    def test_cut_direction_follows_the_straight_moves(self) -> None:
        dx, dy = cut_direction(SAMPLE, 0)
        self.assertAlmostEqual(dx, 113.625 - 113.639, places=3)
        self.assertAlmostEqual(dy, 846.138 - 765.277, places=3)
        self.assertGreater(abs(dy), abs(dx) * 10)

    def test_rectangle_stands_square_to_a_vertical_cut(self) -> None:
        mask = np.zeros((40, 40), dtype=bool)
        mask[10:14, 5:25] = True
        box = oriented_rectangle(mask, math.pi / 2)
        self.assertIsNotNone(box)
        self.assertAlmostEqual(float(box[:, 0].min()), 5, places=3)
        self.assertAlmostEqual(float(box[:, 0].max()), 24, places=3)
        self.assertAlmostEqual(float(box[:, 1].min()), 10, places=3)
        self.assertAlmostEqual(float(box[:, 1].max()), 13, places=3)


if __name__ == "__main__":
    unittest.main()
