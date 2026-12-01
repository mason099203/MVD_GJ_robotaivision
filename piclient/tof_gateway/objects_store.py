"""Named reference objects and their viewpoint baselines."""

from __future__ import annotations

import io
import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from gcode_correct import (
    DEFAULT_MAX_CORRECTION_MM,
    clean_limit,
    parse_segments,
    render_program,
)
from params import Params


PARAM_LABELS = {
    "range_mm": "量程",
    "confidence": "置信度",
    "amplitude_threshold": "振幅門檻",
    "exposure": "曝光",
    "hflip": "水平翻轉",
    "vflip": "垂直翻轉",
    "min_range_mm": "最小距離",
    "max_range_mm": "最大距離",
    "gain": "增益",
    "gamma": "gamma",
    "colormap": "色圖",
    "jpeg_quality": "JPEG 品質",
    "preview_scale": "預覽放大",
    "roi_x": "ROI x",
    "roi_y": "ROI y",
    "roi_w": "ROI 寬",
    "roi_h": "ROI 高",
    "mesh_stride": "網格步距",
    "mesh_max_edge_mm": "網格邊長",
}


class NotFound(LookupError):
    pass


def sample_point(
    depth: np.ndarray,
    confidence: np.ndarray,
    amplitude: np.ndarray,
    params: Params,
    intrinsics: dict,
    u: int,
    v: int,
    *,
    software_flip: bool = False,
) -> dict:
    """Read one displayed pixel and convert it to camera millimeters."""
    height, width = depth.shape[:2]
    u = int(u)
    v = int(v)
    if u < 0 or v < 0 or u >= width or v >= height:
        raise ValueError("座標超出畫面")

    depth_mm = float(depth[v, u])
    conf = float(confidence[v, u])
    amp = float(amplitude[v, u])
    valid = (
        np.isfinite(depth_mm)
        and params.min_range_mm <= depth_mm <= params.max_range_mm
        and conf >= params.confidence
        and amp >= params.amplitude_threshold
    )
    if not valid:
        raise ValueError("這個點沒有有效距離，請點在物體表面上")

    fx, fy, cx, cy = _display_intrinsics(intrinsics, params, width, height, software_flip)
    z_m = depth_mm / 1000.0
    x_mm = (u - cx) * z_m / fx * 1000.0
    y_mm = (v - cy) * z_m / fy * 1000.0
    return {
        "valid": True,
        "u": u,
        "v": v,
        "distance_mm": round(depth_mm, 2),
        "x_mm": round(x_mm, 2),
        "y_mm": round(y_mm, 2),
        "z_mm": round(depth_mm, 2),
        "intrinsics": {"fx": fx, "fy": fy, "cx": cx, "cy": cy},
        "frame": {"width": int(width), "height": int(height)},
    }


def measure_central_object(
    depth: np.ndarray,
    confidence: np.ndarray,
    amplitude: np.ndarray,
    params: Params,
    intrinsics: dict,
    *,
    software_flip: bool = False,
) -> dict:
    """Measure the object closest to the middle of a depth frame.

    Width is the silhouette's horizontal span in pixels. Distance is the
    median depth of that silhouette. The returned intrinsics are already in
    display orientation, so a saved frame can be measured again without
    flipping a second time.
    """
    height, width = depth.shape[:2]
    fx, fy, cx, cy = _display_intrinsics(intrinsics, params, width, height, software_flip)
    depth_mm = np.asarray(depth, dtype=np.float32)
    valid = (
        np.isfinite(depth_mm)
        & (depth_mm >= params.min_range_mm)
        & (depth_mm <= params.max_range_mm)
        & (np.asarray(confidence, dtype=np.float32) >= params.confidence)
        & (np.asarray(amplitude, dtype=np.float32) >= params.amplitude_threshold)
    )
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(valid.astype(np.uint8), 8)
    chosen = None
    chosen_dist = None
    mid_u = (width - 1) / 2.0
    mid_v = (height - 1) / 2.0
    for label in range(1, int(count)):
        area = int(stats[label, cv2.CC_STAT_AREA])
        box_w = int(stats[label, cv2.CC_STAT_WIDTH])
        if area < 8 or box_w <= 0:
            continue
        center_u = float(centroids[label, 0])
        center_v = float(centroids[label, 1])
        dist = (center_u - mid_u) ** 2 + (center_v - mid_v) ** 2
        if chosen is None or dist < chosen_dist:
            chosen = (label, box_w, center_u, center_v)
            chosen_dist = dist
    if chosen is None:
        raise ValueError("中央物體沒有有效深度")
    label, box_w, center_u, center_v = chosen
    distance = float(np.median(depth_mm[labels == label]))
    if not np.isfinite(distance) or distance <= 0 or fx <= 0 or fy <= 0:
        raise ValueError("中央物體沒有有效深度")
    return {
        "width_px": int(box_w),
        "center_u": center_u,
        "center_v": center_v,
        "distance_mm": distance,
        "fx": float(fx),
        "fy": float(fy),
        "cx": float(cx),
        "cy": float(cy),
        "x_mm": (center_u - cx) * distance / fx,
        "y_mm": (center_v - cy) * distance / fy,
        "z_mm": distance,
        "frame": {"width": int(width), "height": int(height)},
    }


def point_from_metrics(metrics: dict) -> dict:
    return {
        "u": int(round(float(metrics["center_u"]))),
        "v": int(round(float(metrics["center_v"]))),
        "distance_mm": round(float(metrics["distance_mm"]), 2),
        "x_mm": round(float(metrics["x_mm"]), 2),
        "y_mm": round(float(metrics["y_mm"]), 2),
        "z_mm": round(float(metrics["z_mm"]), 2),
        "intrinsics": {
            "fx": round(float(metrics["fx"]), 4),
            "fy": round(float(metrics["fy"]), 4),
            "cx": round(float(metrics["cx"]), 4),
            "cy": round(float(metrics["cy"]), 4),
        },
        "frame": {
            "width": int(metrics["frame"]["width"]),
            "height": int(metrics["frame"]["height"]),
        },
    }


def displacement(baseline: dict, current: dict) -> dict:
    return {
        "dx_mm": round(float(current["x_mm"]) - float(baseline["x_mm"]), 2),
        "dy_mm": round(float(current["y_mm"]) - float(baseline["y_mm"]), 2),
        "dz_mm": round(float(current["z_mm"]) - float(baseline["z_mm"]), 2),
        "x_mm": float(current["x_mm"]),
        "y_mm": float(current["y_mm"]),
        "z_mm": float(current["z_mm"]),
    }


def diff_params(baseline: dict, current: dict) -> list[dict]:
    diffs = []
    for key in PARAM_LABELS:
        if key not in baseline and key not in current:
            continue
        left = baseline.get(key)
        right = current.get(key)
        if _same_value(left, right):
            continue
        diffs.append(
            {
                "key": key,
                "label": PARAM_LABELS[key],
                "baseline": left,
                "current": right,
            }
        )
    return diffs


def intrinsics_changed(baseline: dict, current: dict) -> bool:
    for key in ("fx", "fy", "cx", "cy"):
        if not _same_value(baseline.get(key), current.get(key)):
            return True
    return False


class ObjectStore:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def list_objects(self) -> list[dict]:
        with self._lock:
            data = self._load()
            return [self._public_object(item) for item in data["objects"]]

    def create_object(self, name: str, source: object) -> dict:
        cleaned = _clean_name(name)
        program = _require_program(source)
        with self._lock:
            data = self._load()
            if any(item["name"] == cleaned for item in data["objects"]):
                raise ValueError("已有同名物件")
            now = _now()
            item = {
                "id": uuid.uuid4().hex,
                "name": cleaned,
                "created_at": now,
                "updated_at": now,
                "max_correction_mm": DEFAULT_MAX_CORRECTION_MM,
                "corrections": {},
                "views": _position_views(len(program)),
            }
            self._write_gcode(item["id"], source if isinstance(source, str) else "")
            data["objects"].append(item)
            try:
                self._save(data)
            except Exception:
                self._remove_gcode(item["id"])
                raise
            return self._public_object(item)

    def rename_object(self, object_id: str, name: str) -> dict:
        cleaned = _clean_name(name)
        with self._lock:
            data = self._load()
            item = _find(data["objects"], object_id, "找不到物件")
            if any(other["name"] == cleaned and other["id"] != object_id for other in data["objects"]):
                raise ValueError("已有同名物件")
            item["name"] = cleaned
            item["updated_at"] = _now()
            self._save(data)
            return self._public_object(item)

    def set_max_correction_mm(self, object_id: str, limit_mm: object) -> dict:
        limit = clean_limit(limit_mm)
        with self._lock:
            data = self._load()
            item = _find(data["objects"], object_id, "找不到物件")
            item["max_correction_mm"] = limit
            item["updated_at"] = _now()
            self._save(data)
            return self._public_object(item)

    def set_gcode(self, object_id: str, source: object) -> dict:
        program = _require_program(source)
        with self._lock:
            data = self._load()
            item = _find(data["objects"], object_id, "找不到物件")
            self._write_gcode(object_id, source if isinstance(source, str) else "")
            if not any(view.get("image") for view in item.get("views") or []):
                for view in item.get("views") or []:
                    self._remove_frame(str(view.get("id") or ""))
                item["views"] = _position_views(len(program))
            item["corrections"] = {}
            item["updated_at"] = _now()
            self._save(data)
            return self._public_object(item)

    def export_gcode(self, object_id: str) -> tuple[str, str]:
        with self._lock:
            data = self._load()
            item = _find(data["objects"], object_id, "找不到物件")
            source = self._read_gcode(object_id)
            if source is None:
                raise NotFound("尚未匯入 G-code")
            summary = self._program_summary(item, source)
            corrections = item.get("corrections") or {} if summary["paired"] else {}
            text = render_program(source, corrections)
            safe = "".join(
                ch for ch in item["name"] if ch.isascii() and (ch.isalnum() or ch in "-_")
            )
            return (safe or "program") + ".nc", text

    def delete_object(self, object_id: str) -> None:
        with self._lock:
            data = self._load()
            item = _find(data["objects"], object_id, "找不到物件")
            for view in item.get("views") or []:
                self._remove_frame(str(view.get("id") or ""))
            self._remove_gcode(object_id)
            data["objects"] = [entry for entry in data["objects"] if entry["id"] != object_id]
            self._save(data)

    def add_view(self, object_id: str, name: str, capture: dict) -> dict:
        cleaned = _clean_name(name)
        view = _view_record(cleaned, capture)
        with self._lock:
            data = self._load()
            item = _find(data["objects"], object_id, "找不到物件")
            if any(existing["name"] == cleaned for existing in item["views"]):
                raise ValueError("這個物件已有同名視角")
            item["views"].append(view)
            item["updated_at"] = _now()
            self._save(data)
            return _copy(view)

    def update_view(
        self,
        object_id: str,
        view_id: str,
        *,
        name: str | None = None,
        capture: dict | None = None,
    ) -> dict:
        if name is None and capture is None:
            raise ValueError("沒有要修改的內容")
        cleaned = _clean_name(name) if name is not None else None
        with self._lock:
            data = self._load()
            item = _find(data["objects"], object_id, "找不到物件")
            view = _find(item["views"], view_id, "找不到視角")
            if cleaned is not None:
                if any(existing["name"] == cleaned and existing["id"] != view_id for existing in item["views"]):
                    raise ValueError("這個物件已有同名視角")
                view["name"] = cleaned
            if capture is not None:
                recorded = _view_record(view["name"], capture)
                view.update(
                    {
                        "captured_at": recorded["captured_at"],
                        "params": recorded["params"],
                        "point": recorded["point"],
                    }
                )
            item["updated_at"] = _now()
            self._save(data)
            return _copy(view)

    def delete_view(self, object_id: str, view_id: str) -> None:
        with self._lock:
            data = self._load()
            item = _find(data["objects"], object_id, "找不到物件")
            before = len(item["views"])
            item["views"] = [view for view in item["views"] if view["id"] != view_id]
            if len(item["views"]) == before:
                raise NotFound("找不到視角")
            self._remove_frame(view_id)
            item["updated_at"] = _now()
            self._save(data)

    def get_view(self, object_id: str, view_id: str) -> tuple[dict, dict]:
        with self._lock:
            data = self._load()
            item = _find(data["objects"], object_id, "找不到物件")
            view = _find(item["views"], view_id, "找不到視角")
            return self._public_object(item), _copy(view)

    def save_baseline_frame(
        self,
        object_id: str,
        view_id: str,
        depth: np.ndarray,
        confidence: np.ndarray,
        amplitude: np.ndarray,
        metrics: dict,
        params: dict,
    ) -> dict:
        payload = _frame_bytes(depth, confidence, amplitude, metrics)
        with self._lock:
            data = self._load()
            item = _find(data["objects"], object_id, "找不到物件")
            view = _find(item["views"], view_id, "找不到視角")
            path = self._frame_path(view_id)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".npz.tmp")
            temporary.write_bytes(payload)
            temporary.replace(path)
            view["captured_at"] = _now()
            view["params"] = dict(params)
            view["point"] = point_from_metrics(metrics)
            view["image"] = _image_summary(metrics)
            item["updated_at"] = view["captured_at"]
            self._save(data)
            return _copy(view)

    def load_baseline_frame(self, view_id: str) -> dict | None:
        path = self._frame_path(view_id)
        if not path.exists():
            return None
        with np.load(path) as packed:
            return {
                "depth": np.array(packed["depth"]),
                "confidence": np.array(packed["confidence"]),
                "amplitude": np.array(packed["amplitude"]),
                "intrinsics": {
                    "fx": float(packed["fx"]),
                    "fy": float(packed["fy"]),
                    "cx": float(packed["cx"]),
                    "cy": float(packed["cy"]),
                },
            }

    def set_correction(self, object_id: str, segment_index: int, delta: dict) -> dict:
        record = {
            "dx_mm": round(float(delta["dx_mm"]), 3),
            "dy_mm": round(float(delta["dy_mm"]), 3),
            "dz_mm": round(float(delta["dz_mm"]), 3),
            "corrected_at": _now(),
        }
        with self._lock:
            data = self._load()
            item = _find(data["objects"], object_id, "找不到物件")
            corrections = dict(item.get("corrections") or {})
            corrections[str(int(segment_index))] = record
            item["corrections"] = corrections
            item["updated_at"] = record["corrected_at"]
            self._save(data)
            return self._public_object(item)

    def _public_object(self, item: dict) -> dict:
        copied = _copy(item)
        copied["max_correction_mm"] = float(item.get("max_correction_mm", DEFAULT_MAX_CORRECTION_MM))
        source = self._read_gcode(str(item["id"]))
        copied["program"] = self._program_summary(item, source)
        return copied

    def _program_summary(self, item: dict, source: str | None) -> dict:
        views = item.get("views") or []
        if not source:
            return {
                "imported": False,
                "segment_count": 0,
                "view_count": len(views),
                "paired": False,
                "message": "尚未匯入 G-code",
                "segments": [],
            }
        segments = parse_segments(source)
        corrections = item.get("corrections") or {}
        paired = len(segments) == len(views) and len(segments) > 0
        if not segments:
            message = "程式裡沒有離子噴頭開關"
        elif not paired:
            message = f"切割位置 {len(segments)} 段，視角 {len(views)} 個，數量不一致，尚未配對"
        else:
            message = f"已配對 {len(segments)} 段"
        listed = []
        for index, segment in enumerate(segments):
            delta = corrections.get(str(index)) if paired else None
            listed.append(
                {
                    "index": index,
                    "view_id": views[index]["id"] if paired else None,
                    "move_count": len(segment["lines"]),
                    "corrected": isinstance(delta, dict),
                    "dx_mm": None if not isinstance(delta, dict) else delta.get("dx_mm"),
                    "dy_mm": None if not isinstance(delta, dict) else delta.get("dy_mm"),
                    "dz_mm": None if not isinstance(delta, dict) else delta.get("dz_mm"),
                }
            )
        return {
            "imported": True,
            "segment_count": len(segments),
            "view_count": len(views),
            "paired": paired,
            "message": message,
            "segments": listed,
        }

    def _gcode_path(self, object_id: str) -> Path:
        return self.path.parent / "gcode" / f"{object_id}.nc"

    def _frame_path(self, view_id: str) -> Path:
        return self.path.parent / "frames" / f"{view_id}.npz"

    def _write_gcode(self, object_id: str, source: str) -> None:
        path = self._gcode_path(object_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".nc.tmp")
        temporary.write_text(source, encoding="utf-8")
        temporary.replace(path)

    def _read_gcode(self, object_id: str) -> str | None:
        path = self._gcode_path(object_id)
        if not path.exists():
            return None
        return path.read_text(encoding="utf-8")

    def _remove_gcode(self, object_id: str) -> None:
        path = self._gcode_path(object_id)
        if path.exists():
            path.unlink()

    def _remove_frame(self, view_id: str) -> None:
        path = self._frame_path(view_id)
        if view_id and path.exists():
            path.unlink()

    def _load(self) -> dict:
        if not self.path.exists():
            return {"objects": []}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("物件資料讀取失敗") from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("objects"), list):
            raise ValueError("物件資料格式不正確")
        return payload

    def _save(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.path)


def _require_program(source: object) -> list[dict]:
    if not isinstance(source, str) or not source.strip():
        raise ValueError("請輸入或匯入 G-code")
    if len(source) > 500_000:
        raise ValueError("G-code 過長")
    segments = parse_segments(source)
    if not segments:
        raise ValueError("程式裡沒有離子噴頭開關")
    return segments


def _position_views(count: int) -> list[dict]:
    views = []
    for index in range(1, count + 1):
        views.append(
            {
                "id": uuid.uuid4().hex,
                "name": f"位置 {index}",
                "captured_at": None,
                "params": {},
                "point": None,
            }
        )
    return views


def _view_record(name: str, capture: dict) -> dict:
    point = capture.get("point")
    params = capture.get("params")
    if not isinstance(point, dict) or not isinstance(params, dict):
        raise ValueError("基準內容不完整")
    return {
        "id": uuid.uuid4().hex,
        "name": name,
        "captured_at": _now(),
        "params": dict(params),
        "point": {
            "u": int(point["u"]),
            "v": int(point["v"]),
            "distance_mm": float(point["distance_mm"]),
            "x_mm": float(point["x_mm"]),
            "y_mm": float(point["y_mm"]),
            "z_mm": float(point["z_mm"]),
            "intrinsics": dict(point.get("intrinsics") or {}),
            "frame": dict(point.get("frame") or {}),
        },
    }


def _display_intrinsics(
    intrinsics: dict,
    params: Params,
    width: int,
    height: int,
    software_flip: bool,
) -> tuple[float, float, float, float]:
    fx = float(intrinsics.get("fx") or max(width, 1) * 0.9)
    fy = float(intrinsics.get("fy") or fx)
    cx = float(intrinsics.get("cx") if intrinsics.get("cx") is not None else width * 0.5)
    cy = float(intrinsics.get("cy") if intrinsics.get("cy") is not None else height * 0.5)
    if fx <= 0:
        fx = max(width, 1) * 0.9
    if fy <= 0:
        fy = fx
    if software_flip and params.hflip:
        cx = (width - 1) - cx
    if software_flip and params.vflip:
        cy = (height - 1) - cy
    return fx, fy, cx, cy


def _clean_name(name: object) -> str:
    if not isinstance(name, str):
        raise ValueError("名稱必須是文字")
    cleaned = " ".join(name.split())
    if not cleaned:
        raise ValueError("名稱不可空白")
    if len(cleaned) > 40:
        raise ValueError("名稱最多 40 個字")
    return cleaned


def _find(items: list[dict], item_id: str, message: str) -> dict:
    for item in items:
        if item.get("id") == item_id:
            return item
    raise NotFound(message)


def _same_value(left: object, right: object) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(float(left) - float(right)) <= 1e-6
    return left == right


def _image_summary(metrics: dict) -> dict:
    return {
        "captured_at": _now(),
        "width_px": int(metrics["width_px"]),
        "center_u": round(float(metrics["center_u"]), 2),
        "center_v": round(float(metrics["center_v"]), 2),
        "distance_mm": round(float(metrics["distance_mm"]), 2),
        "fx": round(float(metrics["fx"]), 4),
        "fy": round(float(metrics["fy"]), 4),
        "frame": {
            "width": int(metrics["frame"]["width"]),
            "height": int(metrics["frame"]["height"]),
        },
    }


def _frame_bytes(depth: np.ndarray, confidence: np.ndarray, amplitude: np.ndarray, metrics: dict) -> bytes:
    buffer = io.BytesIO()
    np.savez_compressed(
        buffer,
        depth=np.asarray(depth, dtype=np.float32),
        confidence=np.asarray(confidence, dtype=np.float32),
        amplitude=np.asarray(amplitude, dtype=np.float32),
        fx=np.float32(metrics["fx"]),
        fy=np.float32(metrics["fy"]),
        cx=np.float32(metrics["cx"]),
        cy=np.float32(metrics["cy"]),
    )
    return buffer.getvalue()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _copy(value):
    return json.loads(json.dumps(value))
