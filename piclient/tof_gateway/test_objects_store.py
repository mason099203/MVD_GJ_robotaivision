"""Checks for reference objects and displacement math."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from objects_store import (
    ObjectStore,
    NotFound,
    assign_marks,
    diff_params,
    displacement,
    measure_central_object,
    sample_point,
    segment_at,
    segment_objects,
    segment_signature,
    segments_inside,
)
from params import Params


class SamplePointTest(unittest.TestCase):
    def test_center_pixel_is_on_axis(self) -> None:
        depth = np.full((80, 100), 1000, dtype=np.float32)
        confidence = np.full_like(depth, 200)
        amplitude = np.full_like(depth, 100)
        point = sample_point(
            depth,
            confidence,
            amplitude,
            Params(),
            {"fx": 90, "fy": 90, "cx": 50, "cy": 40},
            50,
            40,
        )
        self.assertEqual(point["x_mm"], 0)
        self.assertEqual(point["y_mm"], 0)
        self.assertEqual(point["z_mm"], 1000)

    def test_offset_pixel_uses_intrinsics(self) -> None:
        depth = np.full((80, 100), 1000, dtype=np.float32)
        confidence = np.full_like(depth, 200)
        amplitude = np.full_like(depth, 100)
        point = sample_point(
            depth,
            confidence,
            amplitude,
            Params(),
            {"fx": 90, "fy": 90, "cx": 50, "cy": 40},
            59,
            40,
        )
        self.assertEqual(point["x_mm"], 100)
        self.assertEqual(point["z_mm"], 1000)

    def test_software_flip_mirrors_principal_point(self) -> None:
        depth = np.full((10, 10), 1000, dtype=np.float32)
        confidence = np.full_like(depth, 200)
        amplitude = np.full_like(depth, 100)
        params = Params(hflip=True)
        point = sample_point(
            depth,
            confidence,
            amplitude,
            params,
            {"fx": 10, "fy": 10, "cx": 2, "cy": 4},
            7,
            4,
            software_flip=True,
        )
        self.assertEqual(point["intrinsics"]["cx"], 7)
        self.assertEqual(point["x_mm"], 0)

    def test_invalid_pixel_is_rejected(self) -> None:
        depth = np.zeros((8, 8), dtype=np.float32)
        confidence = np.zeros_like(depth)
        amplitude = np.zeros_like(depth)
        with self.assertRaises(ValueError):
            sample_point(depth, confidence, amplitude, Params(), {}, 1, 1)

    def test_displacement_is_current_minus_baseline(self) -> None:
        delta = displacement(
            {"x_mm": 10, "y_mm": -4, "z_mm": 800},
            {"x_mm": 12.5, "y_mm": -4, "z_mm": 790},
        )
        self.assertEqual(delta["dx_mm"], 2.5)
        self.assertEqual(delta["dy_mm"], 0)
        self.assertEqual(delta["dz_mm"], -10)
        self.assertEqual(delta["x_mm"], 12.5)

    def test_param_diff_ignores_tiny_floats(self) -> None:
        baseline = Params().to_dict()
        current = Params().to_dict()
        current["exposure"] = 40
        current["gamma"] = baseline["gamma"] + 1e-9
        diffs = diff_params(baseline, current)
        self.assertEqual([item["key"] for item in diffs], ["exposure"])


ONE_CUT = "G22 O101 S1 J0\nG1 X1 Y2 Z3\nG22 O101 S0 J0\n"


class ObjectStoreTest(unittest.TestCase):
    def test_create_rename_view_and_delete(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            store = ObjectStore(Path(folder) / "objects.json")
            item = store.create_object("  零件 A  ", ONE_CUT)
            self.assertEqual(item["name"], "零件 A")
            self.assertEqual([view["name"] for view in item["views"]], ["位置 1"])
            self.assertIsNone(item["views"][0]["point"])
            self.assertTrue(item["program"]["paired"])
            with self.assertRaises(ValueError):
                store.create_object("零件 A", ONE_CUT)
            with self.assertRaises(ValueError):
                store.create_object("沒有程式", "G0 X0 Y0 Z0")
            two = store.create_object("兩段", ONE_CUT + ONE_CUT)
            self.assertEqual([view["name"] for view in two["views"]], ["位置 1", "位置 2"])
            renamed = store.rename_object(item["id"], "零件 B")
            self.assertEqual(renamed["name"], "零件 B")
            capture = {
                "params": Params().to_dict(),
                "point": {
                    "u": 3,
                    "v": 4,
                    "distance_mm": 500,
                    "x_mm": 1,
                    "y_mm": 2,
                    "z_mm": 500,
                    "intrinsics": {"fx": 1},
                    "frame": {"width": 10, "height": 8},
                },
            }
            view = store.add_view(item["id"], "正面", capture)
            updated = store.update_view(item["id"], view["id"], name="側面")
            self.assertEqual(updated["name"], "側面")
            self.assertEqual(updated["point"]["u"], 3)
            store.delete_view(item["id"], view["id"])
            with self.assertRaises(NotFound):
                store.get_view(item["id"], view["id"])
            store.delete_object(item["id"])
            store.delete_object(two["id"])
            self.assertEqual(store.list_objects(), [])

    def test_correction_limit_and_paired_export(self) -> None:
        source = (
            "G22 O101 S1 J0\n"
            "G1 X113.639 Y765.277 Z911.103 A-139.073 B14.868 C138.017\n"
            "G22 O101 S0 J0\n"
        )
        with tempfile.TemporaryDirectory() as folder:
            store = ObjectStore(Path(folder) / "objects.json")
            item = store.create_object("零件 A", source)
            self.assertEqual(item["max_correction_mm"], 5)
            self.assertTrue(item["program"]["paired"])
            with self.assertRaises(ValueError):
                store.set_max_correction_mm(item["id"], 0.01)
            item = store.set_max_correction_mm(item["id"], 12)
            self.assertEqual(item["max_correction_mm"], 12)
            view = item["views"][0]
            depth = np.full((40, 50), np.nan, dtype=np.float32)
            confidence = np.zeros_like(depth)
            amplitude = np.zeros_like(depth)
            depth[10:30, 15:35] = 400
            confidence[10:30, 15:35] = 200
            amplitude[10:30, 15:35] = 80
            metrics = measure_central_object(depth, confidence, amplitude, Params(), {"fx": 80, "fy": 80, "cx": 25, "cy": 20})
            stored = store.save_baseline_frame(item["id"], view["id"], depth, confidence, amplitude, metrics, Params().to_dict())
            self.assertEqual(stored["image"]["width_px"], metrics["width_px"])
            loaded = store.load_baseline_frame(view["id"])
            self.assertEqual(loaded["depth"].shape, depth.shape)
            item = store.set_correction(item["id"], 0, {"dx_mm": 0.2, "dy_mm": -0.1, "dz_mm": 0.4})
            self.assertTrue(item["program"]["paired"])
            name, text = store.export_gcode(item["id"])
            self.assertEqual(name, "A.nc")
            self.assertIn("X113.839 Y765.177 Z911.503 A-139.073", text)
            store.delete_view(item["id"], view["id"])
            self.assertIsNone(store.load_baseline_frame(view["id"]))
            store.delete_object(item["id"])
            self.assertFalse((Path(folder) / "gcode" / f"{item['id']}.nc").exists())


def _surfaces(left_mm: float, right_mm: float, origin: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    depth = np.full((80, 120), np.nan, dtype=np.float32)
    confidence = np.zeros_like(depth)
    amplitude = np.zeros_like(depth)
    depth[20:50, origin:origin + 30] = left_mm
    depth[20:50, origin + 30:origin + 60] = right_mm
    confidence[20:50, origin:origin + 60] = 200
    amplitude[20:50, origin:origin + 60] = 100
    return depth, confidence, amplitude


class ObjectIdentityTest(unittest.TestCase):
    def test_hand_drawn_box_keeps_only_the_object_inside(self) -> None:
        segments = segment_objects(*_surfaces(300, 800), Params())
        self.assertEqual(len(segments), 2)
        chosen = min(segments, key=lambda segment: segment["center_u"])
        kept = segments_inside(segments, {
            "u": int(chosen["center_u"]) - 2,
            "v": int(chosen["center_v"]) - 2,
            "w": 8,
            "h": 8,
        })
        self.assertEqual(len(kept), 1)
        self.assertAlmostEqual(kept[0]["distance_mm"], chosen["distance_mm"], places=3)
        with tempfile.TemporaryDirectory() as folder:
            store = ObjectStore(Path(folder) / "objects.json")
            item = store.create_object("框選", ONE_CUT)
            view_id = item["views"][0]["id"]
            saved = store.set_selection(item["id"], view_id, {"u": 10, "v": 12, "w": 30, "h": 20})
            self.assertEqual(saved["views"][0]["selection"], {"u": 10, "v": 12, "w": 30, "h": 20})
            cleared = store.set_selection(item["id"], view_id, None)
            self.assertIsNone(cleared["views"][0]["selection"])
            store.delete_object(item["id"])

    def test_confidence_dip_splits_a_same_distance_surface(self) -> None:
        depth, confidence, amplitude = _surfaces(300, 300)
        confidence[20:50, 39:41] = 40
        segments = segment_objects(depth, confidence, amplitude, Params())
        self.assertEqual(len(segments), 2)

    def test_judgment_range_keeps_only_objects_inside_it(self) -> None:
        params = Params()
        params.object_near_mm = 250
        params.object_far_mm = 450
        segments = segment_objects(*_surfaces(300, 800), params)
        self.assertEqual(len(segments), 1)
        self.assertAlmostEqual(segments[0]["distance_mm"], 300, places=3)

    def test_depth_edge_splits_touching_surfaces(self) -> None:
        params = Params()
        separate = segment_objects(*_surfaces(200, 500), params)
        self.assertEqual(len(separate), 2)
        same = segment_objects(*_surfaces(200, 210), params)
        self.assertEqual(len(same), 1)

    def test_same_shape_and_distance_keeps_the_number(self) -> None:
        params = Params()
        first = segment_objects(*_surfaces(200, 500), params)
        mark = segment_signature(first[0])
        mark["number"] = 1
        shifted = segment_objects(*_surfaces(210, 510, origin=14), params)
        numbers = assign_marks(shifted, [mark])
        self.assertEqual(numbers.count(1), 1)
        far = segment_objects(*_surfaces(700, 900), params)
        self.assertNotIn(1, assign_marks(far, [mark]))

    def test_click_toggles_the_same_object(self) -> None:
        params = Params()
        segments = segment_objects(*_surfaces(200, 500), params)
        chosen = segment_at(segments, int(segments[0]["center_u"]), int(segments[0]["center_v"]))
        self.assertIsNotNone(chosen)
        self.assertIsNone(segment_at(segments, 1, 1))
        with tempfile.TemporaryDirectory() as folder:
            store = ObjectStore(Path(folder) / "objects.json")
            item = store.create_object("標示", ONE_CUT)
            view_id = item["views"][0]["id"]
            marked = store.toggle_mark(item["id"], view_id, segment_signature(chosen))
            self.assertEqual([mark["number"] for mark in marked["views"][0]["marks"]], [1])
            cleared = store.toggle_mark(item["id"], view_id, segment_signature(chosen))
            self.assertEqual(cleared["views"][0]["marks"], [])
            store.delete_object(item["id"])


if __name__ == "__main__":
    unittest.main()
