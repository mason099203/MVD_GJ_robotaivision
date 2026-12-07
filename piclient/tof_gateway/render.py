"""Render the three industrial views from one TOF frame."""

from __future__ import annotations

import math

import cv2
import numpy as np

from objects_store import object_features
from params import Params


_COLORMAP = {
    "rainbow": cv2.COLORMAP_RAINBOW,
    "jet": cv2.COLORMAP_JET,
    "turbo": cv2.COLORMAP_TURBO,
    "bone": cv2.COLORMAP_BONE,
    "ocean": cv2.COLORMAP_OCEAN,
}


def prepare_frame(
    depth: np.ndarray,
    confidence: np.ndarray,
    amplitude: np.ndarray,
    params: Params,
    software_flip: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    depth = np.nan_to_num(np.asarray(depth, dtype=np.float32))
    confidence = np.nan_to_num(np.asarray(confidence, dtype=np.float32))
    amplitude = np.nan_to_num(np.asarray(amplitude, dtype=np.float32))
    if software_flip and params.hflip:
        depth = np.fliplr(depth)
        confidence = np.fliplr(confidence)
        amplitude = np.fliplr(amplitude)
    if software_flip and params.vflip:
        depth = np.flipud(depth)
        confidence = np.flipud(confidence)
        amplitude = np.flipud(amplitude)
    return depth, confidence, amplitude


def render_views(
    depth: np.ndarray,
    confidence: np.ndarray,
    amplitude: np.ndarray,
    params: Params,
    *,
    show_object: bool = False,
    marks: list[dict] | None = None,
    cut_angle: float | None = None,
    selection: dict | None = None,
) -> tuple[dict[str, np.ndarray], dict]:
    height, width = depth.shape[:2]
    roi = _clamp_roi(params, width, height)
    measure = _measure(depth, confidence, amplitude, params, roi)

    depth_view = _depth_view(depth, confidence, amplitude, params)
    depth_view = _upscale(depth_view, params.preview_scale)
    _draw_roi(depth_view, roi, params.preview_scale, measure["mean_mm"])
    features = object_features(depth, confidence, amplitude, params) if show_object else None
    if features is not None:
        _draw_object_outline(depth_view, features["mask"], params.preview_scale)

    confidence_view = _confidence_view(confidence)
    confidence_view = _upscale(confidence_view, params.preview_scale)
    if features is not None:
        _draw_object_outline(confidence_view, features["mask"], params.preview_scale)

    amplitude_view = _amplitude_view(amplitude, params)
    amplitude_view = _upscale(amplitude_view, params.preview_scale)

    return {
        "depth": depth_view,
        "confidence": confidence_view,
        "amplitude": amplitude_view,
    }, measure


def encode_jpeg(image: np.ndarray, quality: int) -> bytes:
    ok, encoded = cv2.imencode(
        ".jpg",
        image,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)],
    )
    if not ok:
        raise RuntimeError("JPEG 編碼失敗")
    return encoded.tobytes()


def _depth_view(
    depth: np.ndarray,
    confidence: np.ndarray,
    amplitude: np.ndarray,
    params: Params,
) -> np.ndarray:
    span = max(params.max_range_mm - params.min_range_mm, 1)
    scaled = (depth - params.min_range_mm) * (255.0 / span)
    gray = np.clip(scaled, 0, 255).astype(np.uint8)
    color = _colorize(gray, params.colormap)
    invalid = (
        (depth < params.min_range_mm)
        | (depth > params.max_range_mm)
        | (confidence < params.confidence)
        | (amplitude < params.amplitude_threshold)
    )
    color[invalid] = 0
    return color


def _confidence_view(confidence: np.ndarray) -> np.ndarray:
    peak = float(np.max(confidence)) if confidence.size else 0.0
    scaled = confidence * (255.0 if peak <= 1.5 else 1.0)
    gray = np.clip(scaled, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)


def _amplitude_view(amplitude: np.ndarray, params: Params) -> np.ndarray:
    if params.gain == 0:
        low, high = np.percentile(amplitude, [2, 98])
        if high <= low:
            high = low + 1.0
        scale = 255.0 / (high - low)
        offset = -low * scale
    else:
        scale = params.gain / 16.0
        offset = 0.0
    gray = np.clip(amplitude * scale + offset, 0, 255).astype(np.uint8)
    if params.gamma != 1:
        lut = np.array(
            [min(255, int(((index / 255.0) ** (1.0 / params.gamma)) * 255)) for index in range(256)],
            dtype=np.uint8,
        )
        gray = cv2.LUT(gray, lut)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _colorize(gray: np.ndarray, name: str) -> np.ndarray:
    if name == "gray":
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return cv2.applyColorMap(gray, _COLORMAP[name])


def _upscale(image: np.ndarray, scale: int) -> np.ndarray:
    if scale <= 1:
        return image
    return cv2.resize(
        image,
        (image.shape[1] * scale, image.shape[0] * scale),
        interpolation=cv2.INTER_NEAREST,
    )


def _clamp_roi(params: Params, width: int, height: int) -> tuple[int, int, int, int]:
    x = min(max(params.roi_x, 0), width - 1)
    y = min(max(params.roi_y, 0), height - 1)
    w = min(max(params.roi_w, 1), width - x)
    h = min(max(params.roi_h, 1), height - y)
    return x, y, w, h


def _measure(
    depth: np.ndarray,
    confidence: np.ndarray,
    amplitude: np.ndarray,
    params: Params,
    roi: tuple[int, int, int, int],
) -> dict:
    x, y, w, h = roi
    depth_roi = depth[y : y + h, x : x + w]
    valid = (
        (confidence[y : y + h, x : x + w] >= params.confidence)
        & (amplitude[y : y + h, x : x + w] >= params.amplitude_threshold)
        & (depth_roi >= params.min_range_mm)
        & (depth_roi <= params.max_range_mm)
        & np.isfinite(depth_roi)
    )
    count = int(valid.sum())
    total = int(valid.size)
    if count:
        samples = depth_roi[valid]
        mean_mm = float(samples.mean())
        min_mm = float(samples.min())
        max_mm = float(samples.max())
    else:
        mean_mm = min_mm = max_mm = None
    return {
        "mean_mm": mean_mm,
        "min_mm": min_mm,
        "max_mm": max_mm,
        "valid_pixels": count,
        "valid_ratio": (count / total) if total else 0.0,
        "roi": {"x": x, "y": y, "w": w, "h": h},
    }


def oriented_rectangle(mask: np.ndarray, angle: float | None) -> np.ndarray | None:
    """Four corners of the object box, square to the cutting travel.

    ``angle`` is the cut direction in the image. The box sides then run along
    that travel and perpendicular to it.
    """
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    theta = 0.0 if angle is None else float(angle)
    cosine = math.cos(theta)
    sine = math.sin(theta)
    along = xs * cosine + ys * sine
    across = -xs * sine + ys * cosine
    corners = (
        (float(along.min()), float(across.min())),
        (float(along.max()), float(across.min())),
        (float(along.max()), float(across.max())),
        (float(along.min()), float(across.max())),
    )
    points = [
        [along_value * cosine - across_value * sine, along_value * sine + across_value * cosine]
        for along_value, across_value in corners
    ]
    return np.asarray(points, dtype=np.float64)


def _draw_object_outline(image: np.ndarray, mask: np.ndarray, scale: int) -> None:
    scaled = cv2.resize(mask.astype(np.uint8), (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    contours, _hierarchy = cv2.findContours(scaled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image, contours, -1, (23, 160, 212), 2)


def _draw_roi(
    image: np.ndarray,
    roi: tuple[int, int, int, int],
    scale: int,
    mean_mm: float | None,
) -> None:
    x, y, w, h = [value * scale for value in roi]
    cv2.rectangle(image, (x, y), (x + w, y + h), (255, 255, 255), 1)
    label = "no valid depth" if mean_mm is None else f"{mean_mm:.0f} mm"
    cv2.putText(
        image,
        label,
        (x, max(18, y - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
