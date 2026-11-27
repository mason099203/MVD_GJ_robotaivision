"""Build a compact binary depth mesh from a TOF frame."""

from __future__ import annotations

import struct

import cv2
import numpy as np

from params import Params


MESH_MAGIC = b"TOFM"
MESH_VERSION = 1
# magic, version, width, height, verts, tris, seq, reserved  → 28 bytes, 4-byte aligned
HEADER_STRUCT = struct.Struct("<4sHHIIIII")


_COLORMAP = {
    "rainbow": cv2.COLORMAP_RAINBOW,
    "jet": cv2.COLORMAP_JET,
    "turbo": cv2.COLORMAP_TURBO,
    "bone": cv2.COLORMAP_BONE,
    "ocean": cv2.COLORMAP_OCEAN,
}


def build_mesh_binary(
    depth: np.ndarray,
    confidence: np.ndarray,
    amplitude: np.ndarray,
    params: Params,
    intrinsics: dict,
    seq: int = 0,
) -> bytes:
    positions, colors, indices, width, height = build_mesh(
        depth, confidence, amplitude, params, intrinsics
    )
    return encode_mesh_binary(positions, colors, indices, width, height, seq)


def build_mesh(
    depth: np.ndarray,
    confidence: np.ndarray,
    amplitude: np.ndarray,
    params: Params,
    intrinsics: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    depth = np.asarray(depth, dtype=np.float32)
    confidence = np.asarray(confidence, dtype=np.float32)
    amplitude = np.asarray(amplitude, dtype=np.float32)
    height, width = depth.shape[:2]
    stride = max(1, int(params.mesh_stride))
    max_edge_m = float(params.mesh_max_edge_mm) / 1000.0

    rows = list(range(0, height, stride))
    cols = list(range(0, width, stride))
    if not rows or not cols:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.uint8),
            np.zeros((0,), dtype=np.uint32),
            width,
            height,
        )

    grid_h = len(rows)
    grid_w = len(cols)
    row_idx = np.asarray(rows, dtype=np.int32)
    col_idx = np.asarray(cols, dtype=np.int32)
    yy, xx = np.meshgrid(row_idx, col_idx, indexing="ij")

    depth_s = depth[yy, xx]
    conf_s = confidence[yy, xx]
    amp_s = amplitude[yy, xx]
    valid = (
        (depth_s >= params.min_range_mm)
        & (depth_s <= params.max_range_mm)
        & (conf_s >= params.confidence)
        & (amp_s >= params.amplitude_threshold)
        & np.isfinite(depth_s)
    )

    fx = float(intrinsics.get("fx") or max(width, 1) * 0.9)
    fy = float(intrinsics.get("fy") or fx)
    cx = float(intrinsics.get("cx") if intrinsics.get("cx") is not None else width * 0.5)
    cy = float(intrinsics.get("cy") if intrinsics.get("cy") is not None else height * 0.5)
    if fx <= 0:
        fx = max(width, 1) * 0.9
    if fy <= 0:
        fy = fx

    z = depth_s / 1000.0
    x = (xx.astype(np.float32) - cx) * z / fx
    y = (yy.astype(np.float32) - cy) * z / fy
    points = np.stack((x, y, z), axis=-1)

    colors_bgr = _depth_colors(depth_s, params)
    colors_rgb = colors_bgr[:, :, ::-1].copy()

    vertex_ids = -np.ones((grid_h, grid_w), dtype=np.int32)
    valid_flat = valid.reshape(-1)
    points_flat = points.reshape(-1, 3)
    colors_flat = colors_rgb.reshape(-1, 3)
    kept = valid_flat.nonzero()[0]
    if kept.size == 0:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.uint8),
            np.zeros((0,), dtype=np.uint32),
            width,
            height,
        )

    positions = points_flat[kept].astype(np.float32, copy=False)
    colors = colors_flat[kept].astype(np.uint8, copy=False)
    vertex_ids.reshape(-1)[kept] = np.arange(kept.size, dtype=np.int32)

    if grid_h < 2 or grid_w < 2:
        return positions, colors, np.zeros((0,), dtype=np.uint32), width, height

    v00 = vertex_ids[:-1, :-1]
    v10 = vertex_ids[:-1, 1:]
    v01 = vertex_ids[1:, :-1]
    v11 = vertex_ids[1:, 1:]
    quad_ok = (v00 >= 0) & (v10 >= 0) & (v01 >= 0) & (v11 >= 0)

    p00 = points[:-1, :-1]
    p10 = points[:-1, 1:]
    p01 = points[1:, :-1]
    p11 = points[1:, 1:]
    edge_ok = (
        (_edge_len(p00, p10) < max_edge_m)
        & (_edge_len(p00, p01) < max_edge_m)
        & (_edge_len(p10, p11) < max_edge_m)
        & (_edge_len(p01, p11) < max_edge_m)
        & (_edge_len(p00, p11) < max_edge_m)
        & (_edge_len(p10, p01) < max_edge_m)
    )
    keep = (quad_ok & edge_ok).reshape(-1)
    if not np.any(keep):
        return positions, colors, np.zeros((0,), dtype=np.uint32), width, height

    a = v00.reshape(-1)[keep]
    b = v10.reshape(-1)[keep]
    c = v01.reshape(-1)[keep]
    d = v11.reshape(-1)[keep]
    # Two triangles per quad: (a,b,c) and (b,d,c); camera looks +Z so flip winding for front faces.
    tri = np.column_stack((a, c, b, b, c, d)).astype(np.uint32, copy=False)
    indices = tri.reshape(-1)
    return positions, colors, indices, width, height


def encode_mesh_binary(
    positions: np.ndarray,
    colors: np.ndarray,
    indices: np.ndarray,
    width: int,
    height: int,
    seq: int,
) -> bytes:
    vertex_count = int(positions.shape[0])
    index_count = int(indices.shape[0])
    triangle_count = index_count // 3
    header = HEADER_STRUCT.pack(
        MESH_MAGIC,
        MESH_VERSION,
        int(width),
        int(height),
        vertex_count,
        triangle_count,
        int(seq) & 0xFFFFFFFF,
        0,
    )
    pos_bytes = np.ascontiguousarray(positions, dtype=np.float32).tobytes()
    col_bytes = np.ascontiguousarray(colors, dtype=np.uint8).tobytes()
    # TypedArray views in the browser need 4-byte alignment for uint32 indices.
    pad = (4 - (len(col_bytes) % 4)) % 4
    idx_bytes = np.ascontiguousarray(indices, dtype=np.uint32).tobytes()
    return header + pos_bytes + col_bytes + (b"\x00" * pad) + idx_bytes


def _edge_len(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    delta = a - b
    return np.sqrt(np.sum(delta * delta, axis=-1))


def _depth_colors(depth_mm: np.ndarray, params: Params) -> np.ndarray:
    span = max(params.max_range_mm - params.min_range_mm, 1)
    scaled = (depth_mm - params.min_range_mm) * (255.0 / span)
    gray = np.clip(scaled, 0, 255).astype(np.uint8)
    if params.colormap == "gray":
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return cv2.applyColorMap(gray, _COLORMAP.get(params.colormap, cv2.COLORMAP_RAINBOW))
