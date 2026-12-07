"""Capture thread for a real Arducam TOF camera or a local stand-in."""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path

import numpy as np

from params import Params
from render import encode_jpeg, prepare_frame, render_views


STREAMS = ("depth", "confidence", "amplitude")


class FrameHub:
    def __init__(self) -> None:
        self._cond = threading.Condition()
        self.seq = 0
        self.jpeg = {name: b"" for name in STREAMS}
        self.measure = {}
        self.depth = None
        self.confidence = None
        self.amplitude = None
        self.intrinsics = {}
        self.status = {
            "source": "starting",
            "width": 0,
            "height": 0,
            "fps": 0.0,
            "hardware": {},
            "amplitude_source": "frame",
            "intrinsics": {},
        }

    def publish(
        self,
        jpeg: dict[str, bytes],
        measure: dict,
        status: dict,
        *,
        depth: np.ndarray | None = None,
        confidence: np.ndarray | None = None,
        amplitude: np.ndarray | None = None,
        intrinsics: dict | None = None,
    ) -> None:
        with self._cond:
            self.jpeg = jpeg
            self.measure = measure
            if depth is not None:
                self.depth = depth
            if confidence is not None:
                self.confidence = confidence
            if amplitude is not None:
                self.amplitude = amplitude
            if intrinsics is not None:
                self.intrinsics = dict(intrinsics)
                status = dict(status)
                status["intrinsics"] = dict(intrinsics)
            self.status = status
            self.seq += 1
            self._cond.notify_all()

    def wait(self, name: str, seen: int, timeout: float = 5.0) -> tuple[int, bytes]:
        with self._cond:
            if self.seq == seen or name not in self.jpeg or not self.jpeg[name]:
                self._cond.wait(timeout)
            return self.seq, self.jpeg.get(name, b"")

    def snapshot(self) -> tuple[dict[str, bytes], dict, dict]:
        with self._cond:
            return dict(self.jpeg), dict(self.measure), dict(self.status)

    def snapshot_raw(self) -> dict | None:
        with self._cond:
            if self.depth is None or self.confidence is None or self.amplitude is None:
                return None
            return {
                "seq": self.seq,
                "depth": self.depth.copy(),
                "confidence": self.confidence.copy(),
                "amplitude": self.amplitude.copy(),
                "intrinsics": dict(self.intrinsics),
                "status": dict(self.status),
            }


class CameraWorker(threading.Thread):
    def __init__(self, hub: FrameHub, params: Params, params_lock: threading.Lock, options: dict) -> None:
        super().__init__(name="tof-capture", daemon=True)
        self.hub = hub
        self.params = params
        self.params_lock = params_lock
        self.options = options
        self._stop = threading.Event()
        self._enabled = threading.Event()
        self._session_done = threading.Event()
        self._session_done.set()
        self._state_lock = threading.Lock()
        self._power = "off"
        self._detail = None
        self._applied = {
            "range_mm": None,
            "exposure": None,
            "hflip": None,
            "vflip": None,
        }
        self._hardware_flip = False
        self._hardware_status: dict = {}
        self._intrinsics: dict = {}
        self.overlay_lock = threading.Lock()
        self.show_object = False
        self.track_marks: list[dict] = []
        self.cut_angle: float | None = None
        self.selection: dict | None = None

    def stop(self) -> None:
        self._enabled.clear()
        self._stop.set()

    def enable(self) -> None:
        self._enabled.set()

    def disable(self, wait: bool = True, timeout: float = 8.0) -> None:
        self._enabled.clear()
        if wait:
            self._session_done.wait(timeout)

    def is_enabled(self) -> bool:
        return self._enabled.is_set()

    def power_status(self) -> dict:
        with self._state_lock:
            return {
                "power": self._power,
                "enabled": self._enabled.is_set(),
                "detail": self._detail,
            }

    def _set_power(self, power: str, detail: str | None = None) -> None:
        with self._state_lock:
            self._power = power
            self._detail = detail

    def run(self) -> None:
        self._publish_idle("off")
        while not self._stop.is_set():
            while not self._enabled.is_set() and not self._stop.is_set():
                self._set_power("off")
                self._publish_idle("off")
                self._stop.wait(0.25)
            if self._stop.is_set():
                break
            self._session_done.clear()
            self._set_power("starting")
            self._publish_idle("starting")
            try:
                if self.options.get("simulate"):
                    self._stream_simulated_session()
                else:
                    self._stream_arducam_session()
                if self._enabled.is_set() and not self._stop.is_set():
                    self._set_power("on")
                else:
                    self._set_power("off")
                    self._publish_idle("off")
            except Exception as exc:
                detail = _startup_error(exc)
                self._set_power("error", detail)
                self._enabled.clear()
                self.hub.publish(
                    {},
                    {},
                    {
                        "source": "error",
                        "detail": detail,
                        "fps": 0.0,
                        "hardware": {},
                        "amplitude_source": "none",
                        "power": "error",
                    },
                )
            finally:
                self._session_done.set()

    def _stream_simulated_session(self) -> None:
        width, height = 240, 180
        frames = 0
        window = time.monotonic()
        fps = 0.0
        self._set_power("on")
        while self._enabled.is_set() and not self._stop.is_set():
            started = time.monotonic()
            with self.params_lock:
                params = self.params.copy()
            depth, confidence, amplitude = _synthetic(width, height, params, started)
            self._intrinsics = _default_intrinsics(width, height)
            self._publish(depth, confidence, amplitude, params, True, "simulate", fps, {})
            frames += 1
            now = time.monotonic()
            if now - window >= 1:
                fps = frames / (now - window)
                frames = 0
                window = now
            delay = (1 / 15) - (time.monotonic() - started)
            if delay > 0:
                self._stop.wait(delay)

    def _stream_arducam_session(self) -> None:
        import ArducamDepthCamera as ac

        cam = ac.ArducamCamera()
        device = int(self.options.get("device", 0))
        result, device = self._open(cam, ac, device)
        if not _succeeded(result):
            nodes = ", ".join(f"/dev/video{n}" for n in _video_nodes()) or "none"
            raise RuntimeError(
                f"Failed to open {_node_label(self.options, device)}; SDK returned {_describe(result)}. "
                f"Present video nodes: {nodes}. "
                "This is the same V4L2 index as ./example -d N --depth."
            )
        try:
            self._configure_before_start(cam, ac)
            started = cam.start(ac.FrameType.DEPTH)
            if not _succeeded(started):
                raise RuntimeError(f"相機無法切換到深度模式，SDK 回傳 {_describe(started)}")

            self._read_initial(cam, ac)
            info = cam.getCameraInfo()
            width = int(getattr(info, "width", 0) or 0)
            height = int(getattr(info, "height", 0) or 0)
            self._intrinsics = _read_intrinsics(cam, ac, width, height)
            frames = 0
            window = time.monotonic()
            fps = 0.0
            amplitude_source = "frame"
            self._set_power("on")
            while self._enabled.is_set() and not self._stop.is_set():
                with self.params_lock:
                    params = self.params.copy()
                hardware = self._apply_controls(cam, ac, params)
                frame = cam.requestFrame(2000)
                if frame is None:
                    continue
                if not isinstance(frame, ac.DepthData):
                    cam.releaseFrame(frame)
                    continue
                try:
                    depth = _copy_frame(frame, "depth_data")
                    confidence = _copy_frame(frame, "confidence_data")
                    amplitude = _copy_frame(frame, "amplitude_data")
                    if depth is None or confidence is None:
                        continue
                    if amplitude is None:
                        amplitude = confidence.copy()
                        amplitude_source = "confidence_fallback"
                    else:
                        amplitude_source = "frame"
                    self._intrinsics = _read_intrinsics(
                        cam, ac, int(depth.shape[1]), int(depth.shape[0])
                    )
                finally:
                    cam.releaseFrame(frame)

                self._publish(
                    depth,
                    confidence,
                    amplitude,
                    params,
                    not self._hardware_flip,
                    "arducam",
                    fps,
                    hardware,
                    amplitude_source,
                )
                frames += 1
                now = time.monotonic()
                if now - window >= 1:
                    fps = frames / (now - window)
                    frames = 0
                    window = now
        finally:
            try:
                cam.stop()
            except Exception:
                pass
            try:
                cam.close()
            except Exception:
                pass

    def _open(self, cam, ac, device: int):
        cfg = self.options.get("cfg")
        print(f"opening {_node_label(self.options, device)}", flush=True)
        if cfg:
            return cam.openWithFile(cfg, device), device
        connection = self.options.get("connection", "csi")
        kind = ac.Connection.USB if connection == "usb" else ac.Connection.CSI
        result = cam.open(kind, device)
        if _succeeded(result):
            return result, device
        if connection != "csi":
            return result, device
        for candidate in _video_nodes():
            if candidate == device:
                continue
            fallback = cam.open(kind, candidate)
            if _succeeded(fallback):
                print(
                    f"{_node_label(self.options, device)} failed ({_describe(result)}); "
                    f"opened {_node_label(self.options, candidate)} instead",
                    flush=True,
                )
                return fallback, candidate
        return result, device

    def _configure_before_start(self, cam, ac) -> None:
        """Match ./example --depth: set range or work mode before streaming."""
        info = cam.getCameraInfo()
        type_name = getattr(getattr(info, "device_type", None), "name", "")
        print(
            f"camera {getattr(info, 'width', '?')}x{getattr(info, 'height', '?')} {type_name}",
            flush=True,
        )
        with self.params_lock:
            params = self.params.copy()
        if type_name == "HQVGA":
            _set_control(cam, ac, "RANGE", params.range_mm)
        elif type_name == "VGA":
            mode = getattr(getattr(ac, "TofWorkMode", None), "DOUBLE_FREQ", None)
            if mode is not None:
                _set_control(cam, ac, "MODE", int(getattr(mode, "value", mode)))
        h_ok = _set_control(cam, ac, "HFLIP", int(params.hflip))
        v_ok = _set_control(cam, ac, "VFLIP", int(params.vflip))
        self._hardware_flip = h_ok and v_ok
        self._applied["hflip"] = params.hflip
        self._applied["vflip"] = params.vflip

    def _read_initial(self, cam, ac) -> None:
        with self.params_lock:
            current_range = _control(cam, ac, "RANGE")
            current_exposure = _control(cam, ac, "EXPOSURE")
            if current_range in (2000, 4000):
                self.params.range_mm = int(current_range)
                if self.params.max_range_mm in (2000, 4000):
                    self.params.max_range_mm = int(current_range)
            if isinstance(current_exposure, (int, float)) and current_exposure > 0:
                self.params.exposure = int(current_exposure)
            if current_range in (2000, 4000):
                self._applied["range_mm"] = self.params.range_mm
            self._applied["exposure"] = self.params.exposure

    def _apply_controls(self, cam, ac, params: Params) -> dict:
        if params.range_mm != self._applied["range_mm"]:
            self._hardware_status["range_mm"] = _set_control(cam, ac, "RANGE", params.range_mm)
            self._applied["range_mm"] = params.range_mm
        if params.exposure and params.exposure != self._applied["exposure"]:
            self._hardware_status["exposure"] = _set_control(cam, ac, "EXPOSURE", params.exposure)
            self._applied["exposure"] = params.exposure
        if params.hflip != self._applied["hflip"] or params.vflip != self._applied["vflip"]:
            h_ok = _set_control(cam, ac, "HFLIP", int(params.hflip))
            v_ok = _set_control(cam, ac, "VFLIP", int(params.vflip))
            self._hardware_status["hflip"] = h_ok
            self._hardware_status["vflip"] = v_ok
            self._hardware_flip = h_ok and v_ok
            self._applied["hflip"] = params.hflip
            self._applied["vflip"] = params.vflip
        return dict(self._hardware_status)

    def _publish(
        self,
        depth: np.ndarray,
        confidence: np.ndarray,
        amplitude: np.ndarray,
        params: Params,
        software_flip: bool,
        source: str,
        fps: float,
        hardware: dict,
        amplitude_source: str = "frame",
        width: int | None = None,
        height: int | None = None,
    ) -> None:
        depth, confidence, amplitude = prepare_frame(
            depth, confidence, amplitude, params, software_flip
        )
        with self.overlay_lock:
            show_object = self.show_object
            marks = [dict(mark) for mark in self.track_marks]
            cut_angle = self.cut_angle
            selection = None if self.selection is None else dict(self.selection)
        views, measure = render_views(
            depth,
            confidence,
            amplitude,
            params,
            show_object=show_object,
            marks=marks,
            cut_angle=cut_angle,
            selection=selection,
        )
        jpeg = {
            name: encode_jpeg(image, params.jpeg_quality)
            for name, image in views.items()
        }
        frame_w = width or int(depth.shape[1])
        frame_h = height or int(depth.shape[0])
        intrinsics = self._intrinsics or _default_intrinsics(frame_w, frame_h)
        self.hub.publish(
            jpeg,
            measure,
            {
                "source": source,
                "width": frame_w,
                "height": frame_h,
                "fps": round(fps, 1),
                "hardware": hardware,
                "amplitude_source": amplitude_source,
                "software_flip": software_flip,
                "power": "on",
            },
            depth=depth,
            confidence=confidence,
            amplitude=amplitude,
            intrinsics=intrinsics,
        )

    def _publish_idle(self, power: str) -> None:
        self.hub.publish(
            {},
            {},
            {
                "source": power,
                "width": 0,
                "height": 0,
                "fps": 0.0,
                "hardware": {},
                "amplitude_source": "none",
                "power": power,
            },
        )


def _control(cam, ac, name: str):
    control = getattr(ac.Control, name, None)
    if control is None:
        return None
    try:
        return cam.getControl(control)
    except Exception:
        return None


def _default_intrinsics(width: int, height: int) -> dict:
    width = max(int(width), 1)
    height = max(int(height), 1)
    fx = float(width) * 0.9
    return {
        "fx": fx,
        "fy": fx,
        "cx": width * 0.5,
        "cy": height * 0.5,
    }


def _read_intrinsics(cam, ac, width: int, height: int) -> dict:
    defaults = _default_intrinsics(width, height)
    fx = _control(cam, ac, "INTRINSIC_FX")
    fy = _control(cam, ac, "INTRINSIC_FY")
    cx = _control(cam, ac, "INTRINSIC_CX")
    cy = _control(cam, ac, "INTRINSIC_CY")
    if not isinstance(fx, (int, float)) or fx <= 0:
        return defaults
    # Arducam SDK stores intrinsics scaled by 100.
    return {
        "fx": float(fx) / 100.0,
        "fy": float(fy) / 100.0 if isinstance(fy, (int, float)) and fy > 0 else defaults["fy"],
        "cx": float(cx) / 100.0 if isinstance(cx, (int, float)) else defaults["cx"],
        "cy": float(cy) / 100.0 if isinstance(cy, (int, float)) else defaults["cy"],
    }


def _set_control(cam, ac, name: str, value) -> bool:
    control = getattr(ac.Control, name, None)
    if control is None:
        return False
    try:
        result = cam.setControl(control, value)
    except Exception:
        return False
    return _succeeded(result)


def _startup_error(exc: Exception) -> str:
    if isinstance(exc, ModuleNotFoundError) and exc.name == "ArducamDepthCamera":
        return (
            "This Python has no ArducamDepthCamera module. "
            "The C++ example uses the native SDK; install the Python package, then rerun:\n"
            '  python -m pip install ArducamDepthCamera opencv-python "numpy<2.0.0"\n'
            "If pip reports an externally managed environment, append --break-system-packages."
        )
    return str(exc)


def _succeeded(result) -> bool:
    if result is None or result is True:
        return True
    if getattr(result, "name", None) == "ArducamSuccess":
        return True
    value = getattr(result, "value", result)
    try:
        return int(value) == 0
    except (TypeError, ValueError):
        return False


def _describe(result) -> str:
    name = getattr(result, "name", None)
    value = getattr(result, "value", result)
    if name:
        return f"{name} ({value})"
    return str(result)


def _video_nodes() -> list[int]:
    nodes = []
    for path in sorted(Path("/dev").glob("video*")):
        suffix = path.name.removeprefix("video")
        if suffix.isdigit():
            nodes.append(int(suffix))
    return nodes


def _node_label(options: dict, device: int) -> str:
    if options.get("cfg"):
        return f"config {options['cfg']} device {device}"
    connection = str(options.get("connection", "csi")).upper()
    return f"{connection} /dev/video{device}"


def _copy_frame(frame, name: str):
    value = getattr(frame, name, None)
    if value is None:
        return None
    return np.array(value, dtype=np.float32).copy()


def _synthetic(width: int, height: int, params: Params, now: float):
    yy, xx = np.mgrid[0:height, 0:width]
    plane = 500 + (xx / max(width - 1, 1)) * (params.range_mm - 700)
    cx = int(width * (0.35 + 0.3 * math.sin(now * 0.7)))
    cy = int(height * (0.45 + 0.15 * math.cos(now * 0.5)))
    blob = ((xx - cx) / 18) ** 2 + ((yy - cy) / 14) ** 2
    depth = plane.copy()
    depth[blob < 1] = 350 + 40 * math.sin(now)
    confidence = np.clip(180 - blob * 40, 5, 220).astype(np.float32)
    amplitude = np.clip(900 - blob * 250, 0, 1200).astype(np.float32)
    return depth.astype(np.float32), confidence, amplitude
