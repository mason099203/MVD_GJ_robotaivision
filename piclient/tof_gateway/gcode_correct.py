"""Import ion-cutter G-code and shift a segment by a measured translation."""

from __future__ import annotations

import re


DEFAULT_MAX_CORRECTION_MM = 5.0
_WORD = re.compile(r"([A-Za-z])\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))")
_AXIS = re.compile(r"([XYZ])\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))", re.IGNORECASE)


def clean_limit(value: object) -> float:
    try:
        limit = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("校正上限必須是數字") from exc
    if limit != limit or limit in (float("inf"), float("-inf")):
        raise ValueError("校正上限必須是數字")
    if not 0.1 <= limit <= 100:
        raise ValueError("校正上限必須介於 0.1 到 100 mm")
    return round(limit, 2)


def parse_segments(source: str) -> list[dict]:
    """Each ion-torch on/off pair is one cutting position.

    A position runs from ``G22 ... S1`` through the next ``G22 ... S0``.
    Straight moves (``G1`` with X Y Z) inside that span are the lines a
    later correction may shift.
    """
    if not isinstance(source, str):
        raise ValueError("G-code 必須是文字")
    lines = source.splitlines()
    segments: list[dict] = []
    current: list[int] | None = None
    for index, line in enumerate(lines):
        words = _words(line)
        g_code = words.get("G")
        spindle = words.get("S")
        if g_code == 22 and spindle == 1:
            current = []
            continue
        if g_code == 22 and spindle == 0:
            if current is not None:
                segments.append({"lines": current})
            current = None
            continue
        if current is not None and g_code == 1 and {"X", "Y", "Z"} <= words.keys():
            current.append(index)
    return segments


def cut_direction(source: str, segment_index: int) -> tuple[float, float] | None:
    """Travel of one cutting position, from its first straight move to its last.

    X is to the right in the depth image and Y is down, matching the camera
    frame that is added onto the G-code. A marker perpendicular to the cut
    uses the angle of this vector.
    """
    segments = parse_segments(source)
    if segment_index < 0 or segment_index >= len(segments):
        return None
    lines = source.splitlines()
    points: list[tuple[float, float]] = []
    for line_index in segments[segment_index]["lines"]:
        words = _words(lines[line_index])
        if {"X", "Y"} <= words.keys():
            points.append((words["X"], words["Y"]))
    if len(points) < 2:
        return None
    dx = points[-1][0] - points[0][0]
    dy = points[-1][1] - points[0][1]
    if dx * dx + dy * dy < 1e-6:
        return None
    return (dx, dy)


def displacement_from_widths(
    baseline: dict,
    current: dict,
) -> dict:
    """Turn an object-feature shift into a G-code translation.

    The baseline silhouette and its distance give the physical width.
    Millimetres per pixel on the new frame is that width divided by the new
    pixel width. X and Y are the feature shift in those millimetres. Z is the
    change in the object's median distance.
    """
    base_width = float(baseline["width_px"])
    current_width = float(current["width_px"])
    base_distance = float(baseline["distance_mm"])
    current_distance = float(current["distance_mm"])
    focal = float(baseline["fx"])
    if base_width <= 0 or current_width <= 0 or base_distance <= 0 or focal <= 0:
        raise ValueError("校正物件的寬度或距離無效")
    physical_width = base_width * base_distance / focal
    mm_per_pixel = physical_width / current_width
    dx = (float(current["center_u"]) - float(baseline["center_u"])) * mm_per_pixel
    dy = (float(current["center_v"]) - float(baseline["center_v"])) * mm_per_pixel
    dz = current_distance - base_distance
    return {
        "dx_mm": round(dx, 3),
        "dy_mm": round(dy, 3),
        "dz_mm": round(dz, 3),
        "width_mm": round(physical_width, 3),
        "mm_per_pixel": round(mm_per_pixel, 4),
    }


def limit_reason(delta: dict, limit_mm: float) -> str | None:
    labels = (("dx_mm", "左右"), ("dy_mm", "上下"), ("dz_mm", "前後"))
    for key, label in labels:
        amount = abs(float(delta[key]))
        if amount > float(limit_mm) + 1e-9:
            return f"{label}偏移 {float(delta[key]):.2f} mm 超過上限 {float(limit_mm):.2f} mm"
    return None


def render_program(source: str, corrections: dict) -> str:
    newline = "\n" if source.endswith("\n") else ""
    lines = source.splitlines()
    for index, segment in enumerate(parse_segments(source)):
        delta = _delta_for(corrections, index)
        if delta is None:
            continue
        dx = float(delta["dx_mm"])
        dy = float(delta["dy_mm"])
        dz = float(delta["dz_mm"])
        for line_index in segment["lines"]:
            lines[line_index] = _shift_line(lines[line_index], dx, dy, dz)
    return "\n".join(lines) + newline


def _delta_for(corrections: dict, index: int) -> dict | None:
    if not isinstance(corrections, dict):
        return None
    delta = corrections.get(index)
    if delta is None:
        delta = corrections.get(str(index))
    if not isinstance(delta, dict):
        return None
    if not {"dx_mm", "dy_mm", "dz_mm"} <= delta.keys():
        return None
    return delta


def _shift_line(line: str, dx: float, dy: float, dz: float) -> str:
    if ";" in line:
        code, comment = line.split(";", 1)
        comment = ";" + comment
    else:
        code, comment = line, ""
    deltas = {"X": dx, "Y": dy, "Z": dz}

    def replace(match: re.Match) -> str:
        letter = match.group(1).upper()
        updated = round(float(match.group(2)) + deltas[letter], 3)
        return f"{match.group(1)}{updated:.3f}"

    return _AXIS.sub(replace, code) + comment


def _words(line: str) -> dict[str, float]:
    code = line.split(";", 1)[0]
    found: dict[str, float] = {}
    for match in _WORD.finditer(code):
        found[match.group(1).upper()] = float(match.group(2))
    return found
