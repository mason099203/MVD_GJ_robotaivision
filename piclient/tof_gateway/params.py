"""Shared viewing and camera parameters for the TOF gateway."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, fields


COLORMAPS = ("rainbow", "jet", "turbo", "bone", "ocean", "gray")
RANGE_MM = (2000, 4000)

PRESETS = {
    "near": {
        "name": "近距 2 m",
        "range_mm": 2000,
        "min_range_mm": 0,
        "max_range_mm": 2000,
        "confidence": 30,
        "amplitude_threshold": 0,
    },
    "far": {
        "name": "遠距 4 m",
        "range_mm": 4000,
        "min_range_mm": 0,
        "max_range_mm": 4000,
        "confidence": 30,
        "amplitude_threshold": 0,
    },
    "inspect": {
        "name": "高置信度量測",
        "range_mm": 2000,
        "min_range_mm": 200,
        "max_range_mm": 2000,
        "confidence": 80,
        "amplitude_threshold": 20,
    },
}


@dataclass
class Params:
    range_mm: int = 4000
    confidence: int = 30
    amplitude_threshold: float = 0.0
    exposure: int = 0
    hflip: bool = False
    vflip: bool = False
    min_range_mm: int = 0
    max_range_mm: int = 4000
    object_near_mm: int = 0
    object_far_mm: int = 4000
    gain: float = 0.0
    gamma: float = 1.7
    colormap: str = "rainbow"
    jpeg_quality: int = 80
    preview_scale: int = 4
    roi_x: int = 80
    roi_y: int = 60
    roi_w: int = 80
    roi_h: int = 60
    mesh_stride: int = 2
    mesh_max_edge_mm: float = 50.0

    def to_dict(self) -> dict:
        return {item.name: getattr(self, item.name) for item in fields(self)}

    def copy(self) -> "Params":
        return deepcopy(self)


def apply_updates(params: Params, updates: dict) -> None:
    if not isinstance(updates, dict):
        raise ValueError("參數內容必須是 JSON 物件")

    unknown = sorted(set(updates) - {item.name for item in fields(Params)})
    if unknown:
        raise ValueError("不支援的參數: " + ", ".join(unknown))

    current = params.to_dict()
    current.update(updates)
    _validate(current)
    for key, value in current.items():
        setattr(params, key, value)


def apply_preset(params: Params, preset_id: str) -> dict:
    preset = PRESETS.get(preset_id)
    if preset is None:
        raise ValueError("找不到預設: " + preset_id)
    updates = {key: value for key, value in preset.items() if key != "name"}
    apply_updates(params, updates)
    return preset


def _validate(values: dict) -> None:
    range_mm = int(values["range_mm"])
    if range_mm not in RANGE_MM:
        raise ValueError("range_mm 只能是 2000（近距）或 4000（遠距）")
    values["range_mm"] = range_mm

    confidence = int(values["confidence"])
    if not 0 <= confidence <= 255:
        raise ValueError("confidence 必須介於 0 到 255")
    values["confidence"] = confidence

    amplitude_threshold = float(values["amplitude_threshold"])
    if amplitude_threshold < 0:
        raise ValueError("amplitude_threshold 不可小於 0")
    values["amplitude_threshold"] = amplitude_threshold

    exposure = int(values["exposure"])
    if not 0 <= exposure <= 3000:
        raise ValueError("exposure 必須介於 0 到 3000，0 表示沿用相機目前值")
    values["exposure"] = exposure

    values["hflip"] = bool(values["hflip"])
    values["vflip"] = bool(values["vflip"])

    min_range = int(values["min_range_mm"])
    max_range = int(values["max_range_mm"])
    if not 0 <= min_range <= 6000 or not 0 <= max_range <= 6000:
        raise ValueError("顯示距離必須介於 0 到 6000 mm")
    if min_range > max_range:
        raise ValueError("min_range_mm 不可大於 max_range_mm")
    values["min_range_mm"] = min_range
    values["max_range_mm"] = max_range

    object_near = int(values["object_near_mm"])
    object_far = int(values["object_far_mm"])
    if not 0 <= object_near <= 6000 or not 0 <= object_far <= 6000:
        raise ValueError("判斷距離必須介於 0 到 6000 mm")
    if object_near > object_far:
        raise ValueError("判斷近距不可大於判斷遠距")
    values["object_near_mm"] = object_near
    values["object_far_mm"] = object_far

    gain = float(values["gain"])
    if gain < 0:
        raise ValueError("gain 不可小於 0，0 表示自動伸縮")
    values["gain"] = gain

    gamma = float(values["gamma"])
    if not 0.1 <= gamma <= 5:
        raise ValueError("gamma 必須介於 0.1 到 5")
    values["gamma"] = gamma

    colormap = str(values["colormap"])
    if colormap not in COLORMAPS:
        raise ValueError("colormap 必須是 " + ", ".join(COLORMAPS))
    values["colormap"] = colormap

    quality = int(values["jpeg_quality"])
    if not 40 <= quality <= 95:
        raise ValueError("jpeg_quality 必須介於 40 到 95")
    values["jpeg_quality"] = quality

    scale = int(values["preview_scale"])
    if not 1 <= scale <= 8:
        raise ValueError("preview_scale 必須介於 1 到 8")
    values["preview_scale"] = scale

    for key in ("roi_x", "roi_y", "roi_w", "roi_h"):
        values[key] = int(values[key])
    if values["roi_w"] <= 0 or values["roi_h"] <= 0:
        raise ValueError("roi_w 與 roi_h 必須大於 0")

    mesh_stride = int(values["mesh_stride"])
    if not 1 <= mesh_stride <= 8:
        raise ValueError("mesh_stride 必須介於 1 到 8")
    values["mesh_stride"] = mesh_stride

    mesh_max_edge_mm = float(values["mesh_max_edge_mm"])
    if not 1 <= mesh_max_edge_mm <= 500:
        raise ValueError("mesh_max_edge_mm 必須介於 1 到 500")
    values["mesh_max_edge_mm"] = mesh_max_edge_mm
