"""Named reference objects and their viewpoint baselines."""

from __future__ import annotations

import io
import json
import math
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from gcode_correct import (
    DEFAULT_MAX_CORRECTION_MM,
    clean_limit,
    cut_direction,
    displacement_from_widths,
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


def central_component_mask(
    depth: np.ndarray,
    confidence: np.ndarray,
    amplitude: np.ndarray,
    params: Params,
) -> np.ndarray | None:
    """Boolean mask of the valid object closest to the middle of the frame."""
    height, width = depth.shape[:2]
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
            chosen = label
            chosen_dist = dist
    if chosen is None:
        return None
    return labels == chosen


def _run_containing_zero(
    position: np.ndarray,
    depth_values: np.ndarray,
    confidence_values: np.ndarray,
) -> tuple[float, float] | None:
    """Inclusive bounds of the contiguous run that crosses coordinate 0."""
    if position.size == 0:
        return None
    order = np.argsort(position, kind="mergesort")
    pos = position[order]
    dep = depth_values[order]
    con = confidence_values[order]
    start = 0
    for index in range(1, int(pos.size) + 1):
        split = index == pos.size
        if not split:
            gap = float(pos[index] - pos[index - 1])
            depth_jump = abs(float(dep[index] - dep[index - 1]))
            confidence_drop = abs(float(con[index] - con[index - 1]))
            split = gap > 1.6 or depth_jump > DEPTH_EDGE_MM or confidence_drop >= CONF_EDGE
        if not split:
            continue
        if float(pos[start]) <= 0.0 <= float(pos[index - 1]):
            return (float(pos[start]), float(pos[index - 1]))
        start = index
    return None


def find_parallel_lines(
    depth: np.ndarray,
    confidence: np.ndarray,
    amplitude: np.ndarray,
    params: Params,
    cut_angle: float | None = None,
) -> dict | None:
    """Two lines through the view center, parallel to the cutting travel.

    The lines run along the cut. The gap between them is the cutting distance,
    measured where a line through the image center crosses the surface.
    A missing angle is treated as a downward cut, so the lines are vertical.
    """
    theta = math.pi / 2.0 if cut_angle is None else float(cut_angle)
    along_u = math.cos(theta)
    along_v = math.sin(theta)
    across_u = math.sin(theta)
    across_v = -math.cos(theta)
    depth_mm = np.asarray(depth, dtype=np.float32)
    conf = np.asarray(confidence, dtype=np.float32)
    height, width = depth_mm.shape[:2]
    center_u = (width - 1) / 2.0
    center_v = (height - 1) / 2.0
    valid = (
        np.isfinite(depth_mm)
        & (depth_mm >= params.min_range_mm)
        & (depth_mm <= params.max_range_mm)
        & (depth_mm >= params.object_near_mm)
        & (depth_mm <= params.object_far_mm)
        & (conf >= params.confidence)
        & (np.asarray(amplitude, dtype=np.float32) >= params.amplitude_threshold)
    )
    ys, xs = np.nonzero(valid)
    if xs.size == 0:
        return None
    du = xs.astype(np.float64) - center_u
    dv = ys.astype(np.float64) - center_v
    along = du * along_u + dv * along_v
    across = du * across_u + dv * across_v
    sampled_depth = depth_mm[ys, xs]
    sampled_conf = conf[ys, xs]

    def edge_is_real(station: int, edge: float, sign: float) -> bool:
        u = center_u + station * along_u + (edge + sign * 1.25) * across_u
        v = center_v + station * along_v + (edge + sign * 1.25) * across_v
        ui = int(math.floor(u + 0.5))
        vi = int(math.floor(v + 0.5))
        if ui < 0 or vi < 0 or ui >= width or vi >= height or not bool(valid[vi, ui]):
            return 0 <= ui < width and 0 <= vi < height and not bool(valid[vi, ui])
        eu = int(math.floor(center_u + station * along_u + edge * across_u + 0.5))
        ev = int(math.floor(center_v + station * along_v + edge * across_v + 0.5))
        if not (0 <= eu < width and 0 <= ev < height) or not bool(valid[ev, eu]):
            return True
        if abs(float(depth_mm[vi, ui] - depth_mm[ev, eu])) > DEPTH_EDGE_MM:
            return True
        return abs(float(conf[vi, ui] - conf[ev, eu])) >= CONF_EDGE

    lefts: list[float] = []
    rights: list[float] = []
    for station in range(-10, 11):
        chosen = np.abs(along - station) <= 0.5
        if not np.any(chosen):
            continue
        bounds = _run_containing_zero(across[chosen], sampled_depth[chosen], sampled_conf[chosen])
        if bounds is None:
            continue
        left, right = bounds
        if right - left < 1.0:
            continue
        if not edge_is_real(station, left, -1.0) or not edge_is_real(station, right, 1.0):
            continue
        lefts.append(left)
        rights.append(right)
    if not lefts:
        return None
    left = float(np.median(np.asarray(lefts)))
    right = float(np.median(np.asarray(rights)))
    if right - left < 1.0:
        return None
    between = (across >= left - 0.5) & (across <= right + 0.5)
    if not np.any(between):
        return None
    along_bounds = _run_containing_zero(along[between], sampled_depth[between], sampled_conf[between])
    if along_bounds is None:
        return None
    along_lo, along_hi = along_bounds
    kept = between & (along >= along_lo) & (along <= along_hi)
    if int(np.count_nonzero(kept)) < 8:
        return None
    distance = float(np.median(sampled_depth[kept]))
    if not np.isfinite(distance) or distance <= 0:
        return None
    along_mid = float(np.mean(along[kept]))
    across_mid = (left + right) / 2.0
    return {
        "gap_px": (right - left) + 1.0,
        "center_u": center_u + along_mid * along_u + across_mid * across_u,
        "center_v": center_v + along_mid * along_v + across_mid * across_v,
        "distance_mm": distance,
        "lines": (
            (
                (center_u + along_lo * along_u + left * across_u, center_v + along_lo * along_v + left * across_v),
                (center_u + along_hi * along_u + left * across_u, center_v + along_hi * along_v + left * across_v),
            ),
            (
                (center_u + along_lo * along_u + right * across_u, center_v + along_lo * along_v + right * across_v),
                (center_u + along_hi * along_u + right * across_u, center_v + along_hi * along_v + right * across_v),
            ),
        ),
    }


def denoise_frame(
    depth: np.ndarray,
    confidence: np.ndarray,
    amplitude: np.ndarray,
    params: Params,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Median-filter the object and leave empty pixels empty.

    A pixel is smoothed only when most of its neighborhood is already valid,
    so the silhouette is not eaten by the invalid background.
    """
    depth_mm = np.asarray(depth, dtype=np.float32)
    conf = np.asarray(confidence, dtype=np.float32)
    amp = np.asarray(amplitude, dtype=np.float32)
    valid = (
        np.isfinite(depth_mm)
        & (depth_mm >= params.min_range_mm)
        & (depth_mm <= params.max_range_mm)
        & (depth_mm >= params.object_near_mm)
        & (depth_mm <= params.object_far_mm)
        & (conf >= params.confidence)
        & (amp >= params.amplitude_threshold)
    )
    kernel_size = 3
    filled = np.where(valid, depth_mm, 0).astype(np.float32)
    median_depth = cv2.medianBlur(filled, kernel_size)
    median_conf = cv2.medianBlur(np.clip(np.nan_to_num(conf), 0, 255).astype(np.uint8), kernel_size)
    count = cv2.filter2D(
        valid.astype(np.float32),
        cv2.CV_32F,
        np.ones((kernel_size, kernel_size), np.float32),
        borderType=cv2.BORDER_CONSTANT,
    )
    majority = count >= (kernel_size * kernel_size) / 2.0
    denoised = np.full(depth_mm.shape, np.nan, dtype=np.float32)
    keep = valid & majority
    denoised[keep] = median_depth[keep]
    denoised[valid & ~majority] = depth_mm[valid & ~majority]
    conf_out = np.zeros(conf.shape, dtype=np.float32)
    conf_out[keep] = median_conf[keep]
    conf_out[valid & ~majority] = conf[valid & ~majority]
    fill = (~valid) & majority & (median_depth > 0) & (median_conf >= params.confidence)
    denoised[fill] = median_depth[fill]
    conf_out[fill] = median_conf[fill]
    return denoised, conf_out, amp


def object_features(
    depth: np.ndarray,
    confidence: np.ndarray,
    amplitude: np.ndarray,
    params: Params,
) -> dict | None:
    """Denoise, then take the outline of the object being corrected."""
    denoised, conf, amp = denoise_frame(depth, confidence, amplitude, params)
    height, width = denoised.shape[:2]
    chosen = central_segment(segment_objects(denoised, conf, amp, params), width, height)
    if chosen is None:
        return None
    mask = chosen["mask"]
    ys, xs = np.nonzero(mask)
    if xs.size < 8:
        return None
    distance = float(np.median(denoised[mask]))
    if not np.isfinite(distance) or distance <= 0:
        return None
    outline = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    return {
        "mask": mask,
        "edge": outline.astype(np.float32),
        "width_px": int(xs.max() - xs.min() + 1),
        "center_u": float(xs.mean()),
        "center_v": float(ys.mean()),
        "distance_mm": distance,
    }


def feature_displacement(
    baseline_depth: np.ndarray,
    baseline_confidence: np.ndarray,
    baseline_amplitude: np.ndarray,
    current_depth: np.ndarray,
    current_confidence: np.ndarray,
    current_amplitude: np.ndarray,
    params: Params,
    intrinsics: dict,
) -> dict:
    """Compare denoised object outlines and convert the shift to millimeters.

    Phase correlation supplies the pixel translation when the outlines agree.
    The object centers are the fallback. Depth is the change in median range
    of that same object. X and Y use the baseline width and distance so a
    closer object does not inflate the step.
    """
    baseline = object_features(baseline_depth, baseline_confidence, baseline_amplitude, params)
    current = object_features(current_depth, current_confidence, current_amplitude, params)
    if baseline is None or current is None:
        raise ValueError("視野中沒有可校正的物件")
    if baseline["edge"].shape != current["edge"].shape:
        raise ValueError("前後圖片尺寸不同，無法比較特徵")
    fx, fy, _cx, _cy = _display_intrinsics(intrinsics, params, baseline["edge"].shape[1], baseline["edge"].shape[0], False)
    if fx <= 0 or fy <= 0:
        raise ValueError("視野中沒有可校正的物件")
    (shift_u, shift_v), response = cv2.phaseCorrelate(baseline["edge"], current["edge"])
    du = float(current["center_u"] - baseline["center_u"])
    dv = float(current["center_v"] - baseline["center_v"])
    height, width = baseline["edge"].shape[:2]
    if float(response) >= 0.2 and abs(float(shift_u)) < width / 2.0 and abs(float(shift_v)) < height / 2.0:
        du = float(shift_u)
        dv = float(shift_v)
    measured_base = {
        "width_px": baseline["width_px"],
        "center_u": baseline["center_u"],
        "center_v": baseline["center_v"],
        "distance_mm": baseline["distance_mm"],
        "fx": fx,
    }
    measured_current = {
        "width_px": current["width_px"],
        "center_u": baseline["center_u"] + du,
        "center_v": baseline["center_v"] + dv,
        "distance_mm": current["distance_mm"],
        "fx": fx,
    }
    delta = displacement_from_widths(measured_base, measured_current)
    delta["feature_response"] = round(float(response), 3)
    return delta


def measure_central_object(
    depth: np.ndarray,
    confidence: np.ndarray,
    amplitude: np.ndarray,
    params: Params,
    intrinsics: dict,
    *,
    software_flip: bool = False,
    cut_angle: float | None = None,
) -> dict:
    """Measure the denoised object in the middle of the view.

    Width and center come from its silhouette. Distance is the median depth
    after the median filter. ``cut_angle`` is accepted so callers that know
    the cutting travel can pass it through; the object itself supplies the
    measurement. Saved frames use ``software_flip=False`` because the stored
    image is already displayed.
    """
    height, width = depth.shape[:2]
    fx, fy, cx, cy = _display_intrinsics(intrinsics, params, width, height, software_flip)
    features = object_features(depth, confidence, amplitude, params)
    if features is None or fx <= 0 or fy <= 0:
        raise ValueError("視野中沒有可校正的物件")
    distance = float(features["distance_mm"])
    center_u = float(features["center_u"])
    center_v = float(features["center_v"])
    return {
        "width_px": int(features["width_px"]),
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
        "mask": features["mask"],
    }


DEPTH_EDGE_MM = 30.0
CONF_EDGE = 24.0
MAX_MARKS = 12


def segment_objects(
    depth: np.ndarray,
    confidence: np.ndarray,
    amplitude: np.ndarray,
    params: Params,
) -> list[dict]:
    """Split a frame into objects using confidence edges and the judgment range.

    Confidence falls across a real edge in a pixel or two, so a neighbor drop
    of CONF_EDGE cuts more tightly than a depth step. A depth jump above
    DEPTH_EDGE_MM still separates surfaces that keep a similar confidence.
    Only pixels inside the preset judgment distance are candidates.
    """
    depth_mm = np.asarray(depth, dtype=np.float32)
    conf = np.asarray(confidence, dtype=np.float32)
    valid = (
        np.isfinite(depth_mm)
        & (depth_mm >= params.min_range_mm)
        & (depth_mm <= params.max_range_mm)
        & (depth_mm >= params.object_near_mm)
        & (depth_mm <= params.object_far_mm)
        & (conf >= params.confidence)
        & (np.asarray(amplitude, dtype=np.float32) >= params.amplitude_threshold)
    )
    edge = np.zeros(valid.shape, dtype=bool)
    horizontal = np.abs(depth_mm[:, 1:] - depth_mm[:, :-1])
    confidence_drop = np.abs(conf[:, 1:] - conf[:, :-1])
    split = valid[:, 1:] & valid[:, :-1] & ((horizontal > DEPTH_EDGE_MM) | (confidence_drop >= CONF_EDGE))
    edge[:, 1:] |= split
    edge[:, :-1] |= split
    vertical = np.abs(depth_mm[1:, :] - depth_mm[:-1, :])
    confidence_drop = np.abs(conf[1:, :] - conf[:-1, :])
    split = valid[1:, :] & valid[:-1, :] & ((vertical > DEPTH_EDGE_MM) | (confidence_drop >= CONF_EDGE))
    edge[1:, :] |= split
    edge[:-1, :] |= split
    count, labels, stats, centroids = cv2.connectedComponentsWithStats((valid & ~edge).astype(np.uint8), 8)
    segments = []
    for label in range(1, int(count)):
        area = int(stats[label, cv2.CC_STAT_AREA])
        box_w = int(stats[label, cv2.CC_STAT_WIDTH])
        box_h = int(stats[label, cv2.CC_STAT_HEIGHT])
        if area < 8 or box_w <= 0 or box_h <= 0:
            continue
        mask = labels == label
        distance = float(np.median(depth_mm[mask]))
        if not np.isfinite(distance) or distance <= 0:
            continue
        segments.append(
            {
                "mask": mask,
                "distance_mm": distance,
                "center_u": float(centroids[label, 0]),
                "center_v": float(centroids[label, 1]),
                "width_px": box_w,
                "height_px": box_h,
                "area": area,
                "hu": _log_hu(mask),
            }
        )
    return segments


def segment_signature(segment: dict) -> dict:
    return {
        "distance_mm": round(float(segment["distance_mm"]), 2),
        "center_u": round(float(segment["center_u"]), 2),
        "center_v": round(float(segment["center_v"]), 2),
        "width_px": int(segment["width_px"]),
        "height_px": int(segment["height_px"]),
        "area": int(segment["area"]),
        "hu": [round(float(value), 5) for value in segment["hu"]],
    }


def segment_at(segments: list[dict], u: int, v: int) -> dict | None:
    if not segments:
        return None
    height, width = segments[0]["mask"].shape
    u = int(u)
    v = int(v)
    if not (0 <= u < width and 0 <= v < height):
        return None
    for segment in segments:
        if bool(segment["mask"][v, u]):
            return segment
    best = None
    best_dist = 4.0
    for segment in segments:
        ys, xs = np.nonzero(segment["mask"])
        if xs.size == 0:
            continue
        dist = float(np.min(np.hypot(xs - u, ys - v)))
        if dist <= best_dist and (best is None or dist < best_dist):
            best = segment
            best_dist = dist
    return best


def clean_selection(value: object, *, strict: bool = False) -> dict | None:
    """A hand-drawn box in image pixels. ``None`` clears it."""
    if value is None:
        return None
    if not isinstance(value, dict):
        if strict:
            raise ValueError("框選格式不正確")
        return None
    try:
        box = {
            "u": int(value["u"]),
            "v": int(value["v"]),
            "w": int(value["w"]),
            "h": int(value["h"]),
        }
    except (KeyError, TypeError, ValueError):
        if strict:
            raise ValueError("框選格式不正確") from None
        return None
    if box["w"] < 4 or box["h"] < 4 or box["w"] > 4000 or box["h"] > 4000:
        if strict:
            raise ValueError("框選太小或太大")
        return None
    if box["u"] < 0 or box["v"] < 0:
        if strict:
            raise ValueError("框選超出畫面")
        return None
    return box


def segments_inside(segments: list[dict], selection: dict | None) -> list[dict]:
    """Keep objects whose center sits inside the hand-drawn box."""
    if not selection:
        return segments
    left = int(selection["u"])
    top = int(selection["v"])
    right = left + int(selection["w"])
    bottom = top + int(selection["h"])
    return [
        segment
        for segment in segments
        if left <= float(segment["center_u"]) < right and top <= float(segment["center_v"]) < bottom
    ]


STRIP_RATIO = 1.8


def _strip_ratio(segment: dict) -> float:
    """Long side divided by short side of the tightest rectangle around the object."""
    ys, xs = np.nonzero(segment["mask"])
    if xs.size < 3:
        return 1.0
    _center, (side_w, side_h), _angle = cv2.minAreaRect(np.column_stack((xs, ys)).astype(np.float32))
    short = min(float(side_w), float(side_h))
    long = max(float(side_w), float(side_h))
    if short <= 0:
        return 1.0
    return long / short


def central_segment(
    segments: list[dict],
    width: int,
    height: int,
    selection: dict | None = None,
) -> dict | None:
    """The largest strip at the middle of the view, or of the hand-drawn box."""
    if not segments:
        return None
    if selection:
        center_u = float(selection["u"]) + float(selection["w"]) / 2.0
        center_v = float(selection["v"]) + float(selection["h"]) / 2.0
        span_u = float(selection["w"])
        span_v = float(selection["h"])
    else:
        center_u = (max(width, 1) - 1) / 2.0
        center_v = (max(height, 1) - 1) / 2.0
        span_u = float(max(width, 1))
        span_v = float(max(height, 1))
    reach_u = span_u * 0.25
    reach_v = span_v * 0.25

    def distance(segment: dict) -> float:
        return (float(segment["center_u"]) - center_u) ** 2 + (float(segment["center_v"]) - center_v) ** 2

    middle = [
        segment
        for segment in segments
        if abs(float(segment["center_u"]) - center_u) <= reach_u
        and abs(float(segment["center_v"]) - center_v) <= reach_v
    ]
    pool = middle or segments
    strips = [segment for segment in pool if _strip_ratio(segment) >= STRIP_RATIO]
    if strips:
        return max(strips, key=lambda segment: (int(segment["area"]), -distance(segment)))
    if middle:
        return max(middle, key=lambda segment: (int(segment["area"]), -distance(segment)))
    return min(segments, key=distance)


def assign_marks(segments: list[dict], marks: list[dict]) -> list[int | None]:
    """Give each live segment the saved number of the same physical object."""
    assigned: list[int | None] = [None] * len(segments)
    remaining = set(range(len(segments)))
    ordered = sorted(marks, key=lambda mark: int(mark.get("number") or 0))
    for mark in ordered:
        best_index = None
        best_score = None
        for index in remaining:
            score = _same_object_score(mark, segments[index])
            if score is None:
                continue
            if best_score is None or score < best_score:
                best_index = index
                best_score = score
        if best_index is None:
            continue
        assigned[best_index] = int(mark["number"])
        remaining.remove(best_index)
    return assigned


def clean_track_marks(marks: object) -> list[dict]:
    if marks is None:
        return []
    if not isinstance(marks, list):
        raise ValueError("標示格式不正確")
    cleaned = []
    for mark in marks[:MAX_MARKS]:
        parsed = _parse_mark(mark)
        if parsed is not None:
            cleaned.append(parsed)
    cleaned.sort(key=lambda mark: mark["number"])
    return cleaned


def _same_object_score(saved: dict, current: dict) -> float | None:
    try:
        saved_distance = float(saved["distance_mm"])
        current_distance = float(current["distance_mm"])
        saved_area = max(float(saved["area"]), 1.0)
        current_area = float(current["area"])
        saved_hu = np.asarray(saved["hu"], dtype=np.float64)
        current_hu = np.asarray(current["hu"], dtype=np.float64)
    except (KeyError, TypeError, ValueError):
        return None
    if saved_hu.shape != (7,) or current_hu.shape != (7,):
        return None
    distance = abs(current_distance - saved_distance)
    if distance > max(50.0, saved_distance * 0.12):
        return None
    area_ratio = current_area / saved_area
    if area_ratio < 0.45 or area_ratio > 2.2:
        return None
    shape = float(np.linalg.norm(saved_hu - current_hu))
    if shape > 1.2:
        return None
    center = float(
        np.hypot(
            float(saved.get("center_u") or 0) - float(current.get("center_u") or 0),
            float(saved.get("center_v") or 0) - float(current.get("center_v") or 0),
        )
    )
    return shape + distance / max(saved_distance, 1.0) + center / 1000.0


def _log_hu(mask: np.ndarray) -> list[float]:
    hu = cv2.HuMoments(cv2.moments(mask.astype(np.uint8))).flatten()
    logged = []
    for value in hu:
        value = float(value)
        if not np.isfinite(value) or value == 0.0:
            logged.append(0.0)
        else:
            logged.append(float(-np.sign(value) * np.log10(abs(value))))
    return logged


def _parse_mark(mark: object) -> dict | None:
    if not isinstance(mark, dict):
        return None
    try:
        number = int(mark["number"]) if "number" in mark else 0
        parsed = segment_signature(mark)
    except (KeyError, TypeError, ValueError):
        return None
    if number < 1 or len(parsed["hu"]) != 7:
        return None
    parsed["number"] = number
    return parsed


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

    def cut_angle(self, object_id: str, view_id: str) -> float | None:
        """Image angle of the G-code cut paired with this position.

        The rectangle marker uses the perpendicular of this angle, so its long
        sides stand square to the cutting travel.
        """
        with self._lock:
            data = self._load()
            item = _find(data["objects"], object_id, "找不到物件")
            views = item.get("views") or []
            index = next((pos for pos, view in enumerate(views) if view.get("id") == view_id), None)
            if index is None:
                raise NotFound("找不到視角")
            source = self._read_gcode(str(item["id"]))
        if not source:
            return None
        segments = parse_segments(source)
        if len(segments) != len(views):
            return None
        vector = cut_direction(source, index)
        if vector is None:
            return None
        return math.atan2(vector[1], vector[0])

    def set_selection(self, object_id: str, view_id: str, selection: object) -> dict:
        box = clean_selection(selection, strict=True)
        with self._lock:
            data = self._load()
            item = _find(data["objects"], object_id, "找不到物件")
            view = _find(item["views"], view_id, "找不到視角")
            view["selection"] = box
            item["updated_at"] = _now()
            self._save(data)
            return self._public_object(item)

    def toggle_mark(self, object_id: str, view_id: str, signature: dict) -> dict:
        incoming = segment_signature(signature)
        with self._lock:
            data = self._load()
            item = _find(data["objects"], object_id, "找不到物件")
            view = _find(item["views"], view_id, "找不到視角")
            marks = [mark for mark in (view.get("marks") or []) if isinstance(mark, dict)]
            hit = None
            hit_score = None
            for index, mark in enumerate(marks):
                score = _same_object_score(mark, incoming)
                if score is None:
                    continue
                if hit_score is None or score < hit_score:
                    hit = index
                    hit_score = score
            if hit is None:
                if len(marks) >= MAX_MARKS:
                    raise ValueError("最多標示 12 個物體")
                used = {int(mark.get("number") or 0) for mark in marks}
                number = 1
                while number in used:
                    number += 1
                stored = dict(incoming)
                stored["number"] = number
                marks.append(stored)
            else:
                del marks[hit]
            view["marks"] = marks
            item["updated_at"] = _now()
            self._save(data)
            return self._public_object(item)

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
        for view in copied.get("views") or []:
            view["marks"] = clean_track_marks(view.get("marks"))
            view["selection"] = clean_selection(view.get("selection"))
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
                "marks": [],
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
