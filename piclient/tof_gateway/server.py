"""Network viewer for the Arducam TOF camera.

Three continuous MJPEG views, opened in a browser or VLC the same way an RTSP
camera is opened, plus a JSON API for the parameters used by the official
preview (range, confidence, exposure, flip, display window, amplitude, ROI).

    python server.py --simulate
    python server.py -d 0
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from camera import STREAMS, CameraWorker, FrameHub
from gcode_correct import limit_reason
from mesh import build_mesh_binary
from objects_store import (
    NotFound,
    ObjectStore,
    clean_selection,
    clean_track_marks,
    segments_inside,
    diff_params,
    displacement,
    intrinsics_changed,
    feature_displacement,
    measure_central_object,
    point_from_metrics,
    sample_point,
    segment_at,
    segment_objects,
    segment_signature,
)
from params import PRESETS, Params, apply_preset, apply_updates
from servo_swing import ServoSwitch


_UNSET = object()


STREAM_INFO = {
    "depth": {
        "name": "深度",
        "description": "依距離上色，低置信度與量程外的點會塗黑，並標示 ROI 平均距離。",
    },
    "confidence": {
        "name": "置信度",
        "description": "每個像素的訊號可信程度，用來判斷這幀能不能拿來做工業量測。",
    },
    "amplitude": {
        "name": "振幅",
        "description": "反射強度。gain 為 0 時自動伸縮，並套用 gamma。",
    },
}


class Gateway:
    def __init__(self, options: dict) -> None:
        self.params = Params(max_range_mm=1000)
        self.params_lock = threading.Lock()
        self.hub = FrameHub()
        self.worker = CameraWorker(self.hub, self.params, self.params_lock, options)
        self.servo = ServoSwitch()
        self.objects = ObjectStore(Path(__file__).resolve().parent / "data" / "objects.json")
        self._control_lock = threading.Lock()
        self._link_shutter_tof = True
        self._mesh_lock = threading.Lock()
        self._mesh_cache: dict = {
            "seq": -1,
            "key": None,
            "blob": None,
        }

    def start(self) -> None:
        self.servo.start()
        # Boot with shutter closed so TOF stays off until explicitly opened.
        try:
            self.servo.set_on(False)
        except RuntimeError:
            pass
        self.worker.start()

    def stop(self) -> None:
        self.worker.disable(wait=True, timeout=5.0)
        self.worker.stop()
        try:
            self.servo.set_on(False)
        except RuntimeError:
            pass
        self.servo.close()

    def overlay_status(self) -> dict:
        with self.worker.overlay_lock:
            angle = self.worker.cut_angle
            return {
                "show_object": bool(self.worker.show_object),
                "marks": clean_track_marks(self.worker.track_marks),
                "cut_angle": None if angle is None else round(float(angle), 5),
                "selection": clean_selection(self.worker.selection),
            }

    def set_overlay(
        self,
        show_object: bool,
        marks: object = None,
        *,
        object_id: str | None = None,
        view_id: str | None = None,
        selection: object = _UNSET,
    ) -> dict:
        cleaned = None if marks is None else clean_track_marks(marks)
        angle = None
        if object_id and view_id:
            try:
                angle = self.objects.cut_angle(str(object_id), str(view_id))
            except NotFound:
                angle = None
        chosen = _UNSET if selection is _UNSET else clean_selection(selection, strict=selection is not None)
        with self.worker.overlay_lock:
            self.worker.show_object = bool(show_object)
            if cleaned is not None:
                self.worker.track_marks = cleaned
            if object_id is not None or view_id is not None:
                self.worker.cut_angle = angle
            if chosen is not _UNSET:
                self.worker.selection = chosen
        return self.overlay_status()

    def set_view_selection(self, object_id: str, view_id: str, selection: object) -> dict:
        item = self.objects.set_selection(object_id, view_id, selection)
        view = next(entry for entry in item["views"] if entry["id"] == view_id)
        self.set_overlay(
            self.overlay_status()["show_object"],
            view.get("marks") or [],
            object_id=object_id,
            view_id=view_id,
            selection=view.get("selection"),
        )
        return item

    def mark_at(self, object_id: str, view_id: str, u: int, v: int) -> dict:
        raw = self._grab_frame()
        with self.params_lock:
            params = self.params.copy()
        segments = segment_objects(raw["depth"], raw["confidence"], raw["amplitude"], params)
        _item, view = self.objects.get_view(object_id, view_id)
        segments = segments_inside(segments, view.get("selection"))
        chosen = segment_at(segments, u, v)
        if chosen is None:
            raise ValueError("這個位置沒有可標示的物體")
        item = self.objects.toggle_mark(object_id, view_id, segment_signature(chosen))
        view = next(entry for entry in item["views"] if entry["id"] == view_id)
        self.set_overlay(
            self.overlay_status()["show_object"],
            view.get("marks") or [],
            object_id=object_id,
            view_id=view_id,
            selection=view.get("selection"),
        )
        return item

    def shutter_status(self) -> dict:
        _, _, camera = self.hub.snapshot()
        servo = self.servo.status()
        with self._control_lock:
            linked = self._link_shutter_tof
        return {
            "servo": servo,
            "shutter_open": bool(servo.get("on")),
            "link": linked,
            "camera": camera,
            "power": self.worker.power_status(),
        }

    def set_link(self, linked: bool) -> dict:
        with self._control_lock:
            self._link_shutter_tof = bool(linked)
            linked_now = self._link_shutter_tof
            shutter_open = bool(self.servo.status().get("on"))
        if linked_now:
            # Align TOF to the current shutter state when enabling link.
            return self.set_shutter(shutter_open)
        return self.shutter_status()

    def set_shutter(self, opened: bool) -> dict:
        with self._control_lock:
            linked = self._link_shutter_tof
        if linked:
            if opened:
                servo = self.servo.set_on(True)
                self.worker.enable()
            else:
                self.worker.disable(wait=True, timeout=8.0)
                servo = self.servo.set_on(False)
        else:
            servo = self.servo.set_on(bool(opened))
        return self.shutter_status() | {"servo": servo, "shutter_open": bool(opened)}

    def set_tof(self, on: bool) -> dict:
        with self._control_lock:
            linked = self._link_shutter_tof
        if linked:
            # In link mode TOF follows the shutter; keep them aligned.
            return self.set_shutter(bool(on))
        if on:
            self.worker.enable()
        else:
            self.worker.disable(wait=True, timeout=8.0)
        return self.shutter_status()

    def toggle_shutter(self) -> dict:
        return self.set_shutter(not bool(self.servo.status().get("on")))

    def toggle_tof(self) -> dict:
        power = self.worker.power_status().get("power")
        on = power in ("on", "starting") or self.worker.is_enabled()
        return self.set_tof(not on)

    def mesh_binary(self) -> bytes | None:
        raw = self.hub.snapshot_raw()
        if raw is None:
            return None
        with self.params_lock:
            params = self.params.copy()
        key = (
            raw["seq"],
            params.mesh_stride,
            params.mesh_max_edge_mm,
            params.min_range_mm,
            params.max_range_mm,
            params.confidence,
            params.amplitude_threshold,
            params.colormap,
            round(float(raw["intrinsics"].get("fx", 0)), 3),
            round(float(raw["intrinsics"].get("fy", 0)), 3),
        )
        with self._mesh_lock:
            if self._mesh_cache["key"] == key and self._mesh_cache["blob"] is not None:
                return self._mesh_cache["blob"]
        blob = build_mesh_binary(
            raw["depth"],
            raw["confidence"],
            raw["amplitude"],
            params,
            raw["intrinsics"],
            seq=raw["seq"],
        )
        with self._mesh_lock:
            self._mesh_cache = {"seq": raw["seq"], "key": key, "blob": blob}
        return blob

    def capture_reference(self, u: int, v: int) -> dict:
        raw = self.hub.snapshot_raw()
        if raw is None:
            raise RuntimeError("尚未收到深度幀，請先開啟遮片與 TOF")
        with self.params_lock:
            params = self.params.copy()
        point = sample_point(
            raw["depth"],
            raw["confidence"],
            raw["amplitude"],
            params,
            raw["intrinsics"],
            int(u),
            int(v),
            software_flip=bool(raw["status"].get("software_flip")),
        )
        return {"point": point, "params": params.to_dict()}

    def recognize(self, object_id: str, view_id: str) -> dict:
        item, view = self.objects.get_view(object_id, view_id)
        raw = self.hub.snapshot_raw()
        if raw is None:
            raise RuntimeError("尚未收到深度幀，請先開啟遮片與 TOF")
        with self.params_lock:
            params = self.params.copy()
        baseline = view.get("point")
        if not baseline:
            raise ValueError("請先拍攝基準圖片")
        try:
            current = sample_point(
                raw["depth"],
                raw["confidence"],
                raw["amplitude"],
                params,
                raw["intrinsics"],
                int(baseline["u"]),
                int(baseline["v"]),
                software_flip=bool(raw["status"].get("software_flip")),
            )
            delta = displacement(baseline, current)
        except ValueError as exc:
            current = {
                "valid": False,
                "u": int(baseline["u"]),
                "v": int(baseline["v"]),
                "reason": str(exc),
            }
            delta = None
        diffs = diff_params(view["params"], params.to_dict())
        changed = False
        if current.get("valid"):
            changed = intrinsics_changed(baseline.get("intrinsics") or {}, current["intrinsics"])
        return {
            "object": {"id": item["id"], "name": item["name"]},
            "view": {"id": view["id"], "name": view["name"], "captured_at": view["captured_at"]},
            "baseline": baseline,
            "current": current,
            "displacement": delta,
            "param_diffs": diffs,
            "params_match": not diffs,
            "intrinsics_changed": changed,
        }

    def _grab_frame(self) -> dict:
        raw = self.hub.snapshot_raw()
        if raw is not None:
            return raw
        try:
            self.set_shutter(True)
        except RuntimeError:
            pass
        deadline = time.time() + 3
        while time.time() < deadline:
            raw = self.hub.snapshot_raw()
            if raw is not None:
                return raw
            time.sleep(0.05)
        raise RuntimeError("尚未收到深度幀，請先開啟遮片與 TOF")

    def _measure_live(self, raw: dict, cut_angle: float | None = None) -> tuple[dict, dict]:
        with self.params_lock:
            params = self.params.copy()
        metrics = measure_central_object(
            raw["depth"],
            raw["confidence"],
            raw["amplitude"],
            params,
            raw["intrinsics"],
            software_flip=bool(raw["status"].get("software_flip")),
            cut_angle=cut_angle,
        )
        return metrics, params.to_dict()

    def capture_baseline_view(self, object_id: str, name: str) -> dict:
        raw = self._grab_frame()
        metrics, params = self._measure_live(raw)
        view = self.objects.add_view(
            object_id,
            name,
            {"point": point_from_metrics(metrics), "params": params},
        )
        try:
            return self.objects.save_baseline_frame(
                object_id,
                view["id"],
                raw["depth"],
                raw["confidence"],
                raw["amplitude"],
                metrics,
                params,
            )
        except Exception:
            self.objects.delete_view(object_id, view["id"])
            raise

    def capture_baseline(self, object_id: str, view_id: str) -> dict:
        angle = self.objects.cut_angle(object_id, view_id)
        raw = self._grab_frame()
        metrics, params = self._measure_live(raw, angle)
        return self.objects.save_baseline_frame(
            object_id,
            view_id,
            raw["depth"],
            raw["confidence"],
            raw["amplitude"],
            metrics,
            params,
        )

    def correct_view(self, object_id: str, view_id: str) -> dict:
        item, view = self.objects.get_view(object_id, view_id)
        if not view.get("image"):
            raise ValueError("請先拍攝基準圖片")
        program = item.get("program") or {}
        if not program.get("imported"):
            raise ValueError("請先匯入 G-code")
        if not program.get("paired"):
            raise ValueError(program.get("message") or "切割位置與視角數量不一致")
        segment = next((entry for entry in program.get("segments") or [] if entry.get("view_id") == view_id), None)
        if segment is None:
            raise ValueError("這個視角沒有對應的切割位置")
        if not segment.get("move_count"):
            raise ValueError("這一段沒有直線移動")
        stored = self.objects.load_baseline_frame(view_id)
        if stored is None:
            raise ValueError("基準圖片遺失，請重新拍攝")
        raw = self._grab_frame()
        with self.params_lock:
            params = self.params.copy()
        delta = feature_displacement(
            stored["depth"],
            stored["confidence"],
            stored["amplitude"],
            raw["depth"],
            raw["confidence"],
            raw["amplitude"],
            params,
            stored["intrinsics"],
        )
        limit = float(item.get("max_correction_mm") or 5)
        reason = limit_reason(delta, limit)
        applied = reason is None
        if applied:
            item = self.objects.set_correction(object_id, int(segment["index"]), delta)
        return {
            "applied": applied,
            "reason": reason,
            "displacement": delta,
            "max_correction_mm": limit,
            "object": {"id": item["id"], "name": item["name"]},
            "view": {"id": view["id"], "name": view["name"]},
            "segment": segment["index"],
            "program": item.get("program") if applied else program,
        }


def make_handler(gateway: Gateway):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/":
                self._html()
            elif path == "/api/v1/health":
                self._health()
            elif path == "/api/v1/streams":
                self._json(200, _streams_payload())
            elif path == "/api/v1/params":
                self._json(200, _params_payload(gateway))
            elif path == "/api/v1/measure":
                _, measure, status = gateway.hub.snapshot()
                self._json(200, {"measure": measure, "camera": status})
            elif path == "/api/v1/presets":
                self._json(200, {"presets": PRESETS})
            elif path == "/api/v1/servo":
                self._json(200, gateway.shutter_status())
            elif path == "/api/v1/overlay":
                self._json(200, gateway.overlay_status())
            elif path == "/api/v1/mesh":
                self._mesh()
            elif path == "/api/v1/intrinsics":
                self._intrinsics()
            elif path == "/api/v1/objects" or path.startswith("/api/v1/objects/"):
                self._objects("GET")
            elif path.startswith("/stream/"):
                self._mjpeg(path.removeprefix("/stream/"))
            elif path.startswith("/snapshot/") and path.endswith(".jpg"):
                self._snapshot(path.removeprefix("/snapshot/").removesuffix(".jpg"))
            else:
                self._json(404, {"error": "找不到路徑"})

        def do_PUT(self) -> None:
            self._update_params()

        def do_PATCH(self) -> None:
            path = urlparse(self.path).path
            if path == "/api/v1/params":
                self._update_params()
                return
            if path.startswith("/api/v1/objects/"):
                self._objects("PATCH")
                return
            self._json(404, {"error": "找不到路徑"})

        def do_DELETE(self) -> None:
            path = urlparse(self.path).path
            if path.startswith("/api/v1/objects/"):
                self._objects("DELETE")
                return
            self._json(404, {"error": "找不到路徑"})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path == "/api/v1/servo":
                self._set_servo()
                return
            if path == "/api/v1/overlay":
                self._set_overlay()
                return
            if path == "/api/v1/objects" or path.startswith("/api/v1/objects/") or path == "/api/v1/recognize":
                self._objects("POST")
                return
            prefix = "/api/v1/presets/"
            if path.startswith(prefix):
                preset_id = path.removeprefix(prefix)
                try:
                    with gateway.params_lock:
                        preset = apply_preset(gateway.params, preset_id)
                        payload = _params_payload(gateway)
                except ValueError as exc:
                    self._json(400, {"error": str(exc)})
                    return
                payload["applied_preset"] = {"id": preset_id, "name": preset["name"]}
                self._json(200, payload)
                return
            self._json(404, {"error": "找不到路徑"})

        def log_message(self, fmt: str, *args) -> None:
            message = str(args[0])
            if message.startswith("GET /stream/") or message.startswith("GET /api/v1/mesh"):
                return
            super().log_message(fmt, *args)

        def _update_params(self) -> None:
            if urlparse(self.path).path != "/api/v1/params":
                self._json(404, {"error": "找不到路徑"})
                return
            try:
                updates = _read_json(self)
                with gateway.params_lock:
                    apply_updates(gateway.params, updates)
                    payload = _params_payload(gateway)
            except ValueError as exc:
                self._json(400, {"error": str(exc)})
                return
            self._json(200, payload)

        def _set_overlay(self) -> None:
            try:
                body = _read_json(self)
                marks = body.get("marks") if "marks" in body else None
                object_id = body.get("object_id") if "object_id" in body else None
                view_id = body.get("view_id") if "view_id" in body else None
                selection = body.get("selection") if "selection" in body else _UNSET
                payload = gateway.set_overlay(
                    bool(body.get("show_object")),
                    marks,
                    object_id=None if object_id in (None, "") else str(object_id),
                    view_id=None if view_id in (None, "") else str(view_id),
                    selection=selection,
                )
            except ValueError as exc:
                self._json(400, {"error": str(exc)})
                return
            self._json(200, payload)

        def _set_servo(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or 0)
            try:
                body = _read_json(self) if length > 0 else {}
            except ValueError as exc:
                self._json(400, {"error": str(exc)})
                return
            try:
                if "link" in body:
                    payload = gateway.set_link(bool(body["link"]))
                elif "tof" in body:
                    payload = gateway.set_tof(bool(body["tof"]))
                elif "shutter" in body:
                    payload = gateway.set_shutter(bool(body["shutter"]))
                elif "on" in body:
                    payload = gateway.set_shutter(bool(body["on"]))
                elif body.get("toggle") == "tof":
                    payload = gateway.toggle_tof()
                elif body.get("toggle") == "link":
                    payload = gateway.set_link(not gateway.shutter_status()["link"])
                else:
                    payload = gateway.toggle_shutter()
            except RuntimeError as exc:
                self._json(503, {"error": str(exc), **gateway.shutter_status()})
                return
            self._json(200, payload)

        def _objects(self, method: str) -> None:
            path = urlparse(self.path).path
            parts = [part for part in path.removeprefix("/api/v1/").split("/") if part]
            try:
                if method == "GET" and parts == ["objects"]:
                    self._json(200, {"objects": gateway.objects.list_objects()})
                    return
                if method == "POST" and parts == ["objects"]:
                    body = _read_json(self, max_length=1_000_000)
                    item = gateway.objects.create_object(body.get("name"), body.get("source"))
                    self._json(200, {"object": item})
                    return
                if method == "POST" and parts == ["recognize"]:
                    body = _read_json(self)
                    payload = gateway.recognize(str(body.get("object_id") or ""), str(body.get("view_id") or ""))
                    self._json(200, payload)
                    return
                if len(parts) == 2 and parts[0] == "objects":
                    object_id = parts[1]
                    if method == "PATCH":
                        body = _read_json(self)
                        item = None
                        if "max_correction_mm" in body:
                            item = gateway.objects.set_max_correction_mm(object_id, body.get("max_correction_mm"))
                        if "name" in body:
                            item = gateway.objects.rename_object(object_id, body.get("name"))
                        if item is None:
                            raise ValueError("沒有要修改的內容")
                        self._json(200, {"object": item})
                        return
                    if method == "DELETE":
                        gateway.objects.delete_object(object_id)
                        self._json(200, {"ok": True})
                        return
                if len(parts) == 3 and parts[0] == "objects" and parts[2] == "gcode":
                    object_id = parts[1]
                    if method == "GET":
                        self._json(200, _object_program(gateway, object_id))
                        return
                    if method == "POST":
                        body = _read_json(self, max_length=1_000_000)
                        item = gateway.objects.set_gcode(object_id, body.get("source"))
                        self._json(200, {"object": item})
                        return
                if len(parts) == 4 and parts[0] == "objects" and parts[2] == "gcode" and parts[3] == "export" and method == "GET":
                    filename, text = gateway.objects.export_gcode(parts[1])
                    self._bytes(
                        200,
                        "text/plain; charset=utf-8",
                        text.encode("utf-8"),
                        extra={"Content-Disposition": f'attachment; filename="{filename}"'},
                    )
                    return
                if len(parts) == 3 and parts[0] == "objects" and parts[2] == "views" and method == "POST":
                    body = _read_json(self)
                    if "u" in body or "v" in body:
                        capture = gateway.capture_reference(_pixel(body, "u"), _pixel(body, "v"))
                        view = gateway.objects.add_view(parts[1], body.get("name"), capture)
                    else:
                        view = gateway.capture_baseline_view(parts[1], body.get("name"))
                    self._json(200, {"view": view})
                    return
                if len(parts) == 5 and parts[0] == "objects" and parts[2] == "views" and method == "POST":
                    object_id, view_id, action = parts[1], parts[3], parts[4]
                    if action == "baseline":
                        view = gateway.capture_baseline(object_id, view_id)
                        self._json(200, {"view": view})
                        return
                    if action == "correct":
                        payload = gateway.correct_view(object_id, view_id)
                        self._json(200, payload)
                        return
                    if action == "marks":
                        body = _read_json(self)
                        item = gateway.mark_at(object_id, view_id, _pixel(body, "u"), _pixel(body, "v"))
                        self._json(200, {"object": item})
                        return
                    if action == "selection":
                        body = _read_json(self)
                        item = gateway.set_view_selection(object_id, view_id, body.get("selection"))
                        self._json(200, {"object": item})
                        return
                if len(parts) == 4 and parts[0] == "objects" and parts[2] == "views":
                    object_id, view_id = parts[1], parts[3]
                    if method == "DELETE":
                        gateway.objects.delete_view(object_id, view_id)
                        self._json(200, {"ok": True})
                        return
                    if method == "PATCH":
                        body = _read_json(self)
                        name = body.get("name") if "name" in body else None
                        capture = None
                        if "u" in body or "v" in body:
                            capture = gateway.capture_reference(_pixel(body, "u"), _pixel(body, "v"))
                        view = gateway.objects.update_view(object_id, view_id, name=name, capture=capture)
                        self._json(200, {"view": view})
                        return
            except NotFound as exc:
                self._json(404, {"error": str(exc)})
                return
            except RuntimeError as exc:
                self._json(503, {"error": str(exc)})
                return
            except (ValueError, TypeError, KeyError) as exc:
                self._json(400, {"error": str(exc) or "內容不正確"})
                return
            self._json(404, {"error": "找不到路徑"})

        def _health(self) -> None:
            status = gateway.shutter_status()
            power = (status.get("power") or {}).get("power")
            streaming = status.get("camera", {}).get("source") in ("arducam", "simulate")
            # Gateway itself is up even while shutter/TOF are off.
            self._json(
                200,
                {
                    "ready": streaming,
                    "power": power,
                    "shutter_open": status.get("shutter_open"),
                    "camera": status.get("camera"),
                },
            )

        def _intrinsics(self) -> None:
            _, _, status = gateway.hub.snapshot()
            self._json(
                200,
                {
                    "intrinsics": status.get("intrinsics") or {},
                    "camera": {
                        "source": status.get("source"),
                        "width": status.get("width"),
                        "height": status.get("height"),
                    },
                },
            )

        def _mesh(self) -> None:
            blob = gateway.mesh_binary()
            if blob is None:
                self._json(503, {"error": "尚未收到深度幀"})
                return
            self._bytes(
                200,
                "application/octet-stream",
                blob,
                extra={"X-TOF-Mesh": "TOFM"},
            )

        def _html(self) -> None:
            body = _page().encode("utf-8")
            self._bytes(200, "text/html; charset=utf-8", body)

        def _snapshot(self, name: str) -> None:
            if name not in STREAMS:
                self._json(404, {"error": "沒有這個串流"})
                return
            jpeg, _, _ = gateway.hub.snapshot()
            image = jpeg.get(name, b"")
            if not image:
                self._json(503, {"error": "尚未收到畫面"})
                return
            self._bytes(200, "image/jpeg", image, extra={"Cache-Control": "no-store"})

        def _mjpeg(self, name: str) -> None:
            if name not in STREAMS:
                self._json(404, {"error": "沒有這個串流"})
                return
            self.send_response(200)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Connection", "close")
            self.end_headers()
            seen = 0
            try:
                while True:
                    seen, image = gateway.hub.wait(name, seen)
                    if not image:
                        continue
                    chunk = (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(image)).encode() + b"\r\n\r\n" + image + b"\r\n"
                    )
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                return

        def _json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._bytes(status, "application/json; charset=utf-8", body)

        def _bytes(self, status: int, content_type: str, body: bytes, extra: dict | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store")
            for key, value in (extra or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, PUT, PATCH, POST, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

    return Handler


def _pixel(body: dict, key: str) -> int:
    if key not in body or isinstance(body[key], bool) or not isinstance(body[key], (int, float)):
        raise ValueError("需要畫面座標 u 與 v")
    value = int(body[key])
    if value < 0:
        raise ValueError("座標不可為負")
    return value


def _object_program(gateway: Gateway, object_id: str) -> dict:
    for item in gateway.objects.list_objects():
        if item["id"] == object_id:
            return {"object": item}
    raise NotFound("找不到物件")


def _read_json(handler: BaseHTTPRequestHandler, max_length: int = 65536) -> dict:
    length = int(handler.headers.get("Content-Length", "0"))
    if length <= 0 or length > max_length:
        raise ValueError("JSON 內容長度不正確")
    raw = handler.rfile.read(length)
    try:
        payload = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError("JSON 格式不正確") from exc
    return payload


def _params_payload(gateway: Gateway) -> dict:
    return {"params": gateway.params.to_dict()}


def _streams_payload() -> dict:
    streams = []
    for name, info in STREAM_INFO.items():
        streams.append(
            {
                "id": name,
                "name": info["name"],
                "description": info["description"],
                "mjpeg": f"/stream/{name}",
                "snapshot": f"/snapshot/{name}.jpg",
            }
        )
    return {"streams": streams}


def _page() -> str:
    return """<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TOF 工業串流</title>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; font-family: "Segoe UI", sans-serif; background: #121417; color: #e7e1d8; }
  header, main, section { padding: 16px 20px; }
  h1 { font-size: 22px; margin: 0 0 6px; }
  h2 { font-size: 15px; margin: 0 0 10px; font-weight: 600; }
  p { margin: 0; color: #b7b0a4; }
  .grid { display: grid; grid-template-columns: repeat(2, minmax(0, 420px)); gap: 12px; justify-content: start; }
  figure.panel { margin: 0; max-width: 420px; background: #1c2128; border: 1px solid #30363d; display: flex; flex-direction: column; }
  .panel-toolbar { display: flex; gap: 8px; align-items: center; padding: 8px 10px; border-bottom: 1px solid #30363d; }
  .panel-toolbar select { flex: 1; min-width: 0; }
  .panel-toolbar .panel-path { font-size: 12px; color: #b7b0a4; white-space: nowrap; }
  figcaption { padding: 8px 10px; font-size: 13px; color: #b7b0a4; }
  .panel-stage { position: relative; background: #000; }
  .panel-stage img, #mesh-view {
    width: 100%; aspect-ratio: 4 / 3; object-fit: contain; background: #000; display: block;
  }
  .panel-stage .mesh-host[hidden], .panel-stage img[hidden] { display: none !important; }
  #mesh-park { position: absolute; width: 0; height: 0; overflow: hidden; pointer-events: none; }
  .bars, .settings { display: grid; gap: 10px 16px; }
  .bars { grid-template-columns: 1fr 1fr; }
  .settings { grid-template-columns: repeat(4, minmax(0, 1fr)); align-items: end; }
  label { display: flex; flex-direction: column; gap: 4px; font-size: 13px; color: #b7b0a4; }
  label.bar { display: grid; grid-template-columns: 148px 1fr 96px; gap: 8px; align-items: center; background: #1c2128; border: 1px solid #30363d; padding: 8px 10px; }
  label.bar span b { color: #e7e1d8; font-weight: 600; }
  input[type=range] { width: 100%; accent-color: #d4a017; }
  input, select, button, textarea { font: inherit; padding: 6px 8px; background: #0d1117; color: #e7e1d8; border: 1px solid #30363d; }
  textarea { width: 100%; min-height: 96px; resize: vertical; box-sizing: border-box; }
  button { cursor: pointer; }
  button.on { background: #d4a017; color: #121417; border-color: #d4a017; }
  .servo { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; }
  .servo label.link { flex-direction: row; align-items: center; gap: 8px; margin: 0; color: #e7e1d8; }
  .servo button:disabled { opacity: 0.45; cursor: not-allowed; }
  .wide { grid-column: span 4; display: flex; gap: 8px; align-items: center; }
  #status, #apply { color: #8fbc8f; }
  .mesh-wrap { position: relative; background: #000; width: 100%; }
  #mesh-view { touch-action: none; height: auto; }
  .mesh-hud {
    position: absolute; left: 8px; top: 8px; z-index: 1;
    padding: 6px 8px; font: 11px/1.4 ui-monospace, "Cascadia Mono", monospace;
    color: #e7e1d8; background: rgba(13, 17, 23, 0.78); border: 1px solid #30363d;
    pointer-events: none; white-space: pre;
  }
  .mesh-hud .x { color: #ff6b6b; }
  .mesh-hud .y { color: #6bff95; }
  .mesh-hud .z { color: #6ba8ff; }
  nav.tabs { display: flex; gap: 8px; padding: 0 20px 4px; }
  .page[hidden] { display: none !important; }
  .split { display: grid; grid-template-columns: 260px minmax(0, 1fr); gap: 12px; }
  .card { background: #1c2128; border: 1px solid #30363d; padding: 12px; display: flex; flex-direction: column; gap: 10px; }
  .row { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  .row input[type=text] { flex: 1; min-width: 120px; }
  .list { display: flex; flex-direction: column; gap: 6px; }
  .list button { text-align: left; }
  .shot { position: relative; background: #000; max-width: 420px; }
  .shot img { width: 100%; height: auto; display: block; cursor: crosshair; touch-action: none; user-select: none; }
  .select-box { position: absolute; border: 2px solid #fff; background: rgba(255, 255, 255, 0.12); pointer-events: none; box-sizing: border-box; }
  .mark {
    position: absolute; width: 16px; height: 16px; margin: -8px 0 0 -8px;
    border: 2px solid #d4a017; border-radius: 50%; pointer-events: none;
  }
  .mark::before, .mark::after { content: ""; position: absolute; background: #d4a017; }
  .mark::before { left: 7px; top: -6px; width: 2px; height: 28px; }
  .mark::after { top: 7px; left: -6px; height: 2px; width: 28px; }
  .meta { margin: 0; font: 13px/1.55 ui-monospace, "Cascadia Mono", monospace; white-space: pre-wrap; }
  .warn { color: #e0b15a; }
  @media (max-width: 900px) {
    .grid { grid-template-columns: minmax(0, 420px); }
    .bars, .settings, .split { grid-template-columns: 1fr; }
    .wide { grid-column: auto; flex-wrap: wrap; }
    label.bar { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
<header>
  <h1>Arducam TOF 工業串流</h1>
  <p id="status">連線中</p>
</header>
<nav class="tabs">
  <button type="button" data-page="preview" class="on">預覽</button>
  <button type="button" data-page="objects">物件</button>
  <button type="button" data-page="recognize">辨識</button>
</nav>
<div id="mesh-park">
  <div class="mesh-wrap" id="mesh-root">
    <canvas id="mesh-view"></canvas>
    <div class="mesh-hud" id="mesh-hud">鏡頭與座標載入中…</div>
  </div>
</div>
<div id="page-preview" class="page">
<main class="grid" id="view-grid">
  <figure class="panel" data-panel="0">
    <div class="panel-toolbar">
      <select class="view-select" aria-label="左視窗效果"></select>
      <span class="panel-path"></span>
    </div>
    <div class="panel-stage">
      <img class="stream-view" alt="預覽">
      <div class="mesh-host" hidden></div>
    </div>
    <figcaption class="panel-caption">選擇顯示效果</figcaption>
  </figure>
  <figure class="panel" data-panel="1">
    <div class="panel-toolbar">
      <select class="view-select" aria-label="右視窗效果"></select>
      <span class="panel-path"></span>
    </div>
    <div class="panel-stage">
      <img class="stream-view" alt="預覽">
      <div class="mesh-host" hidden></div>
    </div>
    <figcaption class="panel-caption">選擇顯示效果</figcaption>
  </figure>
</main>
<section>
  <h2>遮片／TOF</h2>
  <div class="servo">
    <label class="link"><input type="checkbox" id="link-mode" checked> 聯動</label>
    <button type="button" id="shutter-btn">遮片關</button>
    <button type="button" id="tof-btn">TOF 關</button>
    <span id="servo-note">聯動開啟時：開遮片→開 TOF，關遮片→先關 TOF 再關蓋。取消勾選可單獨開關。BOARD pin 12</span>
  </div>
</section>
<section>
  <h2>拉霸</h2>
  <div class="bars" id="bars"></div>
</section>
<section>
  <h2>設定參數</h2>
  <form class="settings" id="settings">
    <label>量程 mm<select data-key="range_mm"><option>2000</option><option>4000</option></select></label>
    <label>色圖<select data-key="colormap"></select></label>
    <label>水平翻轉<select data-key="hflip"><option value="false">關</option><option value="true">開</option></select></label>
    <label>垂直翻轉<select data-key="vflip"><option value="false">關</option><option value="true">開</option></select></label>
    <label>ROI x<input data-key="roi_x" type="number" min="0"></label>
    <label>ROI y<input data-key="roi_y" type="number" min="0"></label>
    <label>ROI 寬<input data-key="roi_w" type="number" min="1"></label>
    <label>ROI 高<input data-key="roi_h" type="number" min="1"></label>
    <label>JPEG 品質<input data-key="jpeg_quality" type="number" min="40" max="95"></label>
    <label>預覽放大<input data-key="preview_scale" type="number" min="1" max="8"></label>
    <div class="wide">
      <button type="button" data-preset="near">近距 2 m</button>
      <button type="button" data-preset="far">遠距 4 m</button>
      <button type="button" data-preset="inspect">高置信度量測</button>
      <button type="submit">套用設定</button>
      <span id="apply"></span>
      <span id="measure"></span>
    </div>
  </form>
</section>
</div>
<div id="page-objects" class="page" hidden>
  <section class="split">
    <div class="card">
      <h2>物件</h2>
      <div class="row">
        <input id="object-name" type="text" maxlength="40" placeholder="新物件名稱">
        <button type="button" id="object-add">新增</button>
      </div>
      <textarea id="object-gcode" placeholder="貼上 G-code。每次噴頭開關會自動變成一個位置。"></textarea>
      <input id="object-gcode-file" type="file" accept=".nc,.gcode,.txt,.NC">
      <div class="list" id="object-list"></div>
    </div>
    <div class="card">
      <h2 id="object-title">選擇一個物件</h2>
      <div class="row">
        <input id="object-rename" type="text" maxlength="40" placeholder="物件名稱" disabled>
        <button type="button" id="object-save" disabled>儲存名稱</button>
        <button type="button" id="object-delete" disabled>刪除物件</button>
      </div>
      <p id="object-note">新增物件時貼上或匯入 G-code，會依噴頭開關自動建立位置。每個位置再拍攝基準圖片。</p>
      <div class="shot">
        <img id="object-depth" alt="深度畫面">
        <div class="mark" id="object-mark" hidden></div>
        <div class="select-box" id="object-select" hidden></div>
      </div>
      <p class="meta" id="mark-hint">視野中要校正的物件會先降噪再取邊緣。校正辨識比較前後兩張圖的特徵位移，平移原先 G-code 的 XYZ，並把輪廓畫在置信度畫面上。</p>
      <div class="row"><button type="button" id="object-clear-select" disabled>清除框選</button></div>
      <div class="row">
        <input id="view-name" type="text" maxlength="40" placeholder="位置名稱" disabled>
        <button type="button" id="view-rerecord" disabled>拍攝基準圖片</button>
        <button type="button" id="view-correct" disabled>進行校正辨識</button>
        <button type="button" id="view-rename" disabled>儲存視角名稱</button>
        <button type="button" id="view-delete" disabled>刪除視角</button>
      </div>
      <div class="list" id="view-list"></div>
      <p class="meta" id="view-meta">尚未記錄視角</p>
      <div class="row">
        <label>校正上限 mm<input id="correction-limit" type="number" min="0.1" max="100" step="0.1" value="5" disabled></label>
        <button type="button" id="correction-limit-save" disabled>儲存上限</button>
        <input id="gcode-file" type="file" accept=".nc,.gcode,.txt,.NC" disabled>
        <button type="button" id="gcode-export" disabled>匯出 G-code</button>
      </div>
      <p class="meta" id="gcode-meta">尚未匯入 G-code</p>
    </div>
  </section>
</div>
<div id="page-recognize" class="page" hidden>
  <section class="split">
    <div class="card">
      <h2>辨識基準</h2>
      <label>物件<select id="rec-object"><option value="">選擇物件</option></select></label>
      <label>視角<select id="rec-view" disabled><option value="">選擇視角</option></select></label>
      <div class="row">
        <label>校正上限 mm<input id="rec-limit" type="number" min="0.1" max="100" step="0.1" value="5" disabled></label>
        <button type="button" id="rec-limit-save" disabled>儲存上限</button>
      </div>
      <div class="row">
        <button type="button" id="rec-baseline" disabled>拍攝基準圖片</button>
        <button type="button" id="rec-correct" disabled>進行校正辨識</button>
      </div>
      <p id="rec-note">機械手停在該段要開噴頭的位置後，先拍攝基準圖片。校正辨識把前後兩張圖降噪、取出視野中的物件特徵，再平移原先 G-code 的 XYZ。偏移任一軸超過校正上限時不改程式。</p>
    </div>
    <div class="card">
      <h2>位移</h2>
      <div class="shot">
        <img id="rec-depth" alt="辨識深度畫面">
        <div class="mark" id="rec-mark" hidden></div>
      </div>
      <p class="meta" id="rec-meta">尚未選擇基準點</p>
      <p class="meta" id="rec-diff"></p>
    </div>
  </section>
</div>
<script type="importmap">
{
  "imports": {
    "three": "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js",
    "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"
  }
}
</script>
<script type="module">
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const VIEW_OPTIONS = [
  {id: "depth", label: "深度", path: "/stream/depth", caption: "深度即時串流"},
  {id: "confidence", label: "置信度", path: "/stream/confidence", caption: "置信度即時串流"},
  {id: "amplitude", label: "振幅", path: "/stream/amplitude", caption: "振幅即時串流"},
  {id: "mesh", label: "即時深度網格", path: "/api/v1/mesh", caption: "紅 X／綠 Y／藍 Z　拖曳旋轉　滾輪縮放"}
];
const DEFAULT_VIEWS = ["depth", "mesh"];
const meshRoot = document.querySelector("#mesh-root");
const meshPark = document.querySelector("#mesh-park");
let meshStatsText = "等待網格…";

function viewById(id) {
  return VIEW_OPTIONS.find((item) => item.id === id) || VIEW_OPTIONS[0];
}
function meshVisible() {
  return [...document.querySelectorAll(".panel .view-select")].some((select) => select.value === "mesh");
}
function activeMeshCaption() {
  const panel = [...document.querySelectorAll(".panel")].find((el) => el.querySelector(".view-select").value === "mesh");
  return panel ? panel.querySelector(".panel-caption") : null;
}
function setMeshStats(text) {
  meshStatsText = text;
  const caption = activeMeshCaption();
  if (caption) caption.textContent = text;
}
function applyPanelView(panel, viewId) {
  const view = viewById(viewId);
  const select = panel.querySelector(".view-select");
  const img = panel.querySelector(".stream-view");
  const host = panel.querySelector(".mesh-host");
  const path = panel.querySelector(".panel-path");
  const caption = panel.querySelector(".panel-caption");
  select.value = view.id;
  path.textContent = view.path;
  if (view.id === "mesh") {
    img.hidden = true;
    img.removeAttribute("src");
    host.hidden = false;
    host.appendChild(meshRoot);
    caption.textContent = meshStatsText || view.caption;
  } else {
    if (meshRoot.parentElement === host) meshPark.appendChild(meshRoot);
    host.hidden = true;
    img.hidden = false;
    if (img.getAttribute("src") !== view.path) img.src = view.path;
    caption.textContent = view.caption;
  }
}
function syncPanels(changedPanel) {
  const panels = [...document.querySelectorAll(".panel")];
  // Prefer the panel that just chose mesh; otherwise the first mesh selection keeps the canvas.
  let meshOwner = changedPanel && changedPanel.querySelector(".view-select").value === "mesh"
    ? changedPanel
    : panels.find((panel) => panel.querySelector(".view-select").value === "mesh");
  for (const panel of panels) {
    const id = panel.querySelector(".view-select").value;
    if (id === "mesh" && panel !== meshOwner) {
      // Keep selection, but only one panel can host the WebGL canvas.
      applyPanelView(panel, id);
      if (meshOwner) {
        panel.querySelector(".panel-caption").textContent = "網格已在另一視窗顯示";
        panel.querySelector(".mesh-host").hidden = true;
        panel.querySelector(".stream-view").hidden = true;
      }
      continue;
    }
    applyPanelView(panel, id);
  }
}
function initViewPanels() {
  const panels = [...document.querySelectorAll(".panel")];
  panels.forEach((panel, index) => {
    const select = panel.querySelector(".view-select");
    for (const view of VIEW_OPTIONS) select.add(new Option(view.label, view.id));
    const saved = localStorage.getItem(`tof-view-${index}`);
    select.value = VIEW_OPTIONS.some((view) => view.id === saved) ? saved : DEFAULT_VIEWS[index];
    select.addEventListener("change", () => {
      localStorage.setItem(`tof-view-${index}`, select.value);
      syncPanels(panel);
    });
  });
  syncPanels();
}
initViewPanels();

const BARS = [
  {key: "min_range_mm", label: "min-range", min: 0, max: 6000, step: 1, unit: "mm"},
  {key: "max_range_mm", label: "max-range", min: 0, max: 6000, step: 1, unit: "mm"},
  {key: "object_near_mm", label: "判斷近距", min: 0, max: 6000, step: 1, unit: "mm"},
  {key: "object_far_mm", label: "判斷遠距", min: 0, max: 6000, step: 1, unit: "mm"},
  {key: "exposure", label: "exposure", min: 0, max: 3000, step: 1, unit: ""},
  {key: "confidence", label: "confidence", min: 0, max: 255, step: 1, unit: ""},
  {key: "amplitude_threshold", label: "amplitude", min: 0, max: 16, step: 1, unit: "", amplitude: true},
  {key: "gain", label: "gain x10", min: 0, max: 800, step: 1, scale: 10, unit: "", hint: "0 = 自動"},
  {key: "gamma", label: "gamma x10", min: 1, max: 25, step: 1, scale: 10, unit: ""},
  {key: "mesh_stride", label: "mesh-stride", min: 1, max: 8, step: 1, unit: ""},
  {key: "mesh_max_edge_mm", label: "mesh-edge", min: 1, max: 500, step: 1, unit: "mm"}
];
const SETTINGS = ["range_mm", "colormap", "hflip", "vflip", "roi_x", "roi_y", "roi_w", "roi_h", "jpeg_quality", "preview_scale"];
const maps = ["rainbow", "jet", "turbo", "bone", "ocean", "gray"];
const colormap = document.querySelector("[data-key=colormap]");
maps.forEach((name) => colormap.add(new Option(name, name)));
const bars = document.querySelector("#bars");
for (const spec of BARS) {
  const label = document.createElement("label");
  label.className = "bar";
  label.innerHTML = `<span>${spec.label} <b></b></span><input type="range"><input type="number">`;
  const [slider, exact] = label.querySelectorAll("input");
  slider.min = spec.min;
  slider.max = spec.max;
  slider.step = spec.step;
  exact.dataset.key = spec.key;
  if (spec.amplitude) { exact.min = 0; exact.step = 1; }
  else {
    exact.min = spec.scale ? spec.min / spec.scale : spec.min;
    exact.max = spec.scale ? spec.max / spec.scale : spec.max;
    exact.step = spec.scale ? 1 / spec.scale : spec.step;
  }
  slider.addEventListener("input", () => onSlider(spec, slider));
  exact.addEventListener("change", () => onExact(spec, exact));
  spec.slider = slider;
  spec.exact = exact;
  spec.caption = label.querySelector("b");
  bars.append(label);
}
const pending = {};
let sendTimer = null;

function amplitudeStep(pos) {
  const max = (1 << 12) / 20;
  const span = 16;
  const mapped = (Math.pow(pos, 1.5) - 1) / (Math.pow(span, 1.5) - 1) * max;
  return Math.max(0, Math.round(mapped));
}
function nearestAmplitude(threshold) {
  let best = 0;
  let diff = Infinity;
  for (let pos = 0; pos <= 16; pos++) {
    const gap = Math.abs(amplitudeStep(pos) - threshold);
    if (gap < diff) { best = pos; diff = gap; }
  }
  return best;
}
function paramFromSlider(spec, raw) {
  if (spec.amplitude) return amplitudeStep(raw);
  if (spec.scale) return raw / spec.scale;
  return raw;
}
function sliderFromParam(spec, value) {
  if (spec.amplitude) return nearestAmplitude(value);
  if (spec.scale) return Math.round(value * spec.scale);
  return value;
}
function show(spec, paramValue) {
  spec.exact.value = String(paramValue);
  spec.slider.value = String(sliderFromParam(spec, Number(paramValue)));
  const raw = Number(spec.slider.value);
  spec.caption.textContent = spec.amplitude ? `${raw} → ${paramValue}` : `${paramValue}${spec.unit ? " " + spec.unit : ""}`;
}
function stage(partial) {
  Object.assign(pending, partial);
  clearTimeout(sendTimer);
  sendTimer = setTimeout(commit, 80);
}
function onSlider(spec, slider) {
  let value = paramFromSlider(spec, Number(slider.value));
  const extra = linkRange(spec.key, value);
  show(spec, value);
  stage(Object.assign({[spec.key]: value}, extra));
}
function onExact(spec, exact) {
  let value = Number(exact.value);
  if (spec.key === "gamma") value = Math.min(5, Math.max(0.1, value));
  const extra = linkRange(spec.key, value);
  show(spec, value);
  stage(Object.assign({[spec.key]: value}, extra));
}
function linkRange(key, value) {
  if (key === "min_range_mm" && value > Number(bar("max_range_mm").exact.value)) {
    show(bar("max_range_mm"), value);
    return {max_range_mm: value};
  }
  if (key === "max_range_mm" && value < Number(bar("min_range_mm").exact.value)) {
    show(bar("min_range_mm"), value);
    return {min_range_mm: value};
  }
  if (key === "object_near_mm" && value > Number(bar("object_far_mm").exact.value)) {
    show(bar("object_far_mm"), value);
    return {object_far_mm: value};
  }
  if (key === "object_far_mm" && value < Number(bar("object_near_mm").exact.value)) {
    show(bar("object_near_mm"), value);
    return {object_near_mm: value};
  }
  return {};
}
function bar(key) { return BARS.find((spec) => spec.key === key); }
function fill(params) {
  for (const spec of BARS) show(spec, params[spec.key]);
  for (const key of SETTINGS) {
    document.querySelector(`[data-key=${key}]`).value = String(params[key]);
  }
}
async function commit() {
  const body = Object.assign({}, pending);
  for (const key of Object.keys(pending)) delete pending[key];
  if (!Object.keys(body).length) return;
  const response = await fetch("/api/v1/params", {method: "PATCH", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  const payload = await response.json();
  const note = document.querySelector("#apply");
  if (!response.ok) { note.textContent = payload.error; return; }
  note.textContent = "已套用";
}
async function load() {
  const response = await fetch("/api/v1/params");
  fill((await response.json()).params);
}
async function save(event) {
  event.preventDefault();
  const body = {};
  for (const key of SETTINGS) {
    const value = document.querySelector(`[data-key=${key}]`).value;
    if (key === "hflip" || key === "vflip") body[key] = value === "true";
    else if (key === "colormap") body[key] = value;
    else body[key] = Number(value);
  }
  const response = await fetch("/api/v1/params", {method: "PATCH", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  const payload = await response.json();
  if (!response.ok) { document.querySelector("#apply").textContent = payload.error; return; }
  fill(payload.params);
  document.querySelector("#apply").textContent = "已套用";
}
async function preset(id) {
  const response = await fetch("/api/v1/presets/" + id, {method: "POST"});
  const payload = await response.json();
  if (!response.ok) { document.querySelector("#apply").textContent = payload.error; return; }
  fill(payload.params);
  document.querySelector("#apply").textContent = "已套用 " + payload.applied_preset.name;
}
async function tick() {
  const response = await fetch("/api/v1/measure");
  const payload = await response.json();
  const camera = payload.camera || {};
  if (camera.width) sensor.width = camera.width;
  if (camera.height) sensor.height = camera.height;
  const power = camera.power || camera.source || "-";
  document.querySelector("#status").textContent =
    `TOF ${power}　${camera.width || "-"}x${camera.height || "-"}　${camera.fps || 0} fps`;
  const measure = payload.measure || {};
  const mean = measure.mean_mm == null ? "無有效距離" : `${measure.mean_mm.toFixed(1)} mm`;
  document.querySelector("#measure").textContent =
    `ROI 平均 ${mean}　有效像素 ${(measure.valid_ratio * 100 || 0).toFixed(0)}%`;
  try {
    const shutter = await fetch("/api/v1/servo");
    if (shutter.ok) paintShutter(await shutter.json());
  } catch (_) {}
}
function paintShutter(payload) {
  const shutterBtn = document.querySelector("#shutter-btn");
  const tofBtn = document.querySelector("#tof-btn");
  const linkBox = document.querySelector("#link-mode");
  const note = document.querySelector("#servo-note");
  if (!payload) return;
  const servo = payload.servo || {};
  const power = (payload.power || {}).power || payload.camera?.power || "off";
  const open = !!payload.shutter_open || !!servo.on;
  const linked = payload.link !== false;
  const tofLabel = ({on: "開", starting: "啟動中", off: "關", error: "錯誤", stopping: "關閉中"})[power] || power;
  const tofOn = power === "on" || power === "starting";
  linkBox.checked = linked;
  shutterBtn.classList.toggle("on", open);
  shutterBtn.textContent = open ? "遮片開" : "遮片關";
  tofBtn.classList.toggle("on", tofOn);
  tofBtn.textContent = `TOF ${tofLabel}`;
  tofBtn.disabled = linked;
  if (servo.error && !servo.ready) {
    note.textContent = servo.error;
  } else if (power === "error") {
    note.textContent = (payload.power && payload.power.detail) || payload.camera?.detail || "TOF 啟動失敗";
  } else if (linked) {
    note.textContent = open
      ? "聯動中：遮片已開，TOF 跟隨開啟；關遮片會先關 TOF"
      : "聯動中：遮片已關，TOF 跟隨關閉；開遮片會自動開 TOF";
  } else {
    note.textContent = `獨立模式：遮片 ${open ? "開" : "關"}，TOF ${tofLabel}，可分開操作`;
  }
}
async function loadServo() {
  const response = await fetch("/api/v1/servo");
  paintShutter(await response.json());
}
async function postServo(body) {
  const note = document.querySelector("#servo-note");
  note.textContent = "切換中…";
  const response = await fetch("/api/v1/servo", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(body)
  });
  const payload = await response.json();
  paintShutter(payload);
  if (!response.ok) note.textContent = payload.error || "切換失敗";
}
async function toggleShutter() {
  const open = document.querySelector("#shutter-btn").classList.contains("on");
  await postServo({shutter: !open});
}
async function toggleTof() {
  if (document.querySelector("#link-mode").checked) return;
  const on = document.querySelector("#tof-btn").classList.contains("on");
  await postServo({tof: !on});
}
async function setLinkMode() {
  await postServo({link: document.querySelector("#link-mode").checked});
}

const canvas = document.querySelector("#mesh-view");
const meshHud = document.querySelector("#mesh-hud");
const renderer = new THREE.WebGLRenderer({canvas, antialias: true});
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setClearColor(0x0d1117, 1);
const scene = new THREE.Scene();
const camera3d = new THREE.PerspectiveCamera(50, 1, 0.01, 20);
camera3d.position.set(0, -0.15, -0.05);
camera3d.up.set(0, -1, 0);
const controls = new OrbitControls(camera3d, canvas);
controls.target.set(0, 0, 0.8);
controls.enableDamping = true;
controls.update();
scene.add(new THREE.AmbientLight(0xffffff, 0.85));
const keyLight = new THREE.DirectionalLight(0xffffff, 0.55);
keyLight.position.set(0.4, -0.8, -0.2);
scene.add(keyLight);
const geometry = new THREE.BufferGeometry();
const material = new THREE.MeshStandardMaterial({
  vertexColors: true,
  side: THREE.DoubleSide,
  flatShading: true,
  metalness: 0.05,
  roughness: 0.85
});
const mesh = new THREE.Mesh(geometry, material);
scene.add(mesh);

const axes = new THREE.AxesHelper(0.25);
scene.add(axes);
const sensorGroup = new THREE.Group();
sensorGroup.name = "tof-sensor";
const sensorBody = new THREE.Mesh(
  new THREE.BoxGeometry(0.04, 0.03, 0.02),
  new THREE.MeshStandardMaterial({color: 0xd4a017, metalness: 0.2, roughness: 0.45})
);
sensorBody.position.set(0, 0, -0.01);
sensorGroup.add(sensorBody);
const frustum = new THREE.LineSegments(
  new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(0, 0, 0), new THREE.Vector3(-0.08, -0.06, 0.18),
    new THREE.Vector3(0, 0, 0), new THREE.Vector3(0.08, -0.06, 0.18),
    new THREE.Vector3(0, 0, 0), new THREE.Vector3(-0.08, 0.06, 0.18),
    new THREE.Vector3(0, 0, 0), new THREE.Vector3(0.08, 0.06, 0.18),
    new THREE.Vector3(-0.08, -0.06, 0.18), new THREE.Vector3(0.08, -0.06, 0.18),
    new THREE.Vector3(0.08, -0.06, 0.18), new THREE.Vector3(0.08, 0.06, 0.18),
    new THREE.Vector3(0.08, 0.06, 0.18), new THREE.Vector3(-0.08, 0.06, 0.18),
    new THREE.Vector3(-0.08, 0.06, 0.18), new THREE.Vector3(-0.08, -0.06, 0.18)
  ]),
  new THREE.LineBasicMaterial({color: 0xd4a017})
);
sensorGroup.add(frustum);
scene.add(sensorGroup);

let meshBusy = false;
let framed = false;

function fmtMm(meters) {
  return (meters * 1000).toFixed(1);
}
function updateHud() {
  const t = controls.target;
  meshHud.innerHTML =
    `鏡頭原點 <span class="x">X</span> <span class="y">Y</span> <span class="z">Z</span> = 0 / 0 / 0 mm<br>` +
    `視線方向 +<span class="z">Z</span>　軸長 250 mm<br>` +
    `視點中心 <span class="x">X</span> ${fmtMm(t.x)}  <span class="y">Y</span> ${fmtMm(t.y)}  <span class="z">Z</span> ${fmtMm(t.z)} mm`;
}
function resizeMesh() {
  const width = canvas.clientWidth || 640;
  const height = canvas.clientHeight || 360;
  if (canvas.width !== width || canvas.height !== height) {
    renderer.setSize(width, height, false);
    camera3d.aspect = width / Math.max(height, 1);
    camera3d.updateProjectionMatrix();
  }
}
function animate() {
  resizeMesh();
  controls.update();
  updateHud();
  renderer.render(scene, camera3d);
  requestAnimationFrame(animate);
}
function parseMesh(buffer) {
  const view = new DataView(buffer);
  if (view.byteLength < 28) throw new Error("網格資料太短");
  const magic = String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3));
  if (magic !== "TOFM") throw new Error("網格格式不正確");
  const version = view.getUint16(4, true);
  if (version !== 1) throw new Error("不支援的網格版本");
  const width = view.getUint16(6, true);
  const height = view.getUint32(8, true);
  const vertexCount = view.getUint32(12, true);
  const triangleCount = view.getUint32(16, true);
  const seq = view.getUint32(20, true);
  let offset = 28;
  const positions = new Float32Array(buffer, offset, vertexCount * 3);
  offset += vertexCount * 12;
  const colors = new Uint8Array(buffer, offset, vertexCount * 3);
  offset += vertexCount * 3;
  offset += (4 - (offset % 4)) % 4;
  const indices = new Uint32Array(buffer, offset, triangleCount * 3);
  return {width, height, vertexCount, triangleCount, seq, positions, colors, indices};
}
function applyMesh(parsed, elapsedMs) {
  const pos = parsed.positions.slice();
  const col = new Float32Array(parsed.vertexCount * 3);
  for (let i = 0; i < parsed.colors.length; i++) col[i] = parsed.colors[i] / 255;
  const idx = parsed.indices.slice();
  geometry.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geometry.setAttribute("color", new THREE.BufferAttribute(col, 3));
  geometry.setIndex(new THREE.BufferAttribute(idx, 1));
  geometry.computeVertexNormals();
  geometry.computeBoundingSphere();
  if (!framed && parsed.vertexCount > 0 && geometry.boundingSphere) {
    const sphere = geometry.boundingSphere;
    controls.target.copy(sphere.center);
    const distance = Math.max(sphere.radius * 2.4, 0.35);
    camera3d.position.set(sphere.center.x, sphere.center.y - distance * 0.2, sphere.center.z - distance);
    controls.update();
    framed = true;
  }
  setMeshStats(
    `頂點 ${parsed.vertexCount}　三角面 ${parsed.triangleCount}　幀 #${parsed.seq}　${elapsedMs.toFixed(0)} ms　${parsed.width}x${parsed.height}`
  );
}
async function pollMesh() {
  if (!meshVisible() || meshBusy) return;
  meshBusy = true;
  const started = performance.now();
  try {
    const response = await fetch("/api/v1/mesh", {cache: "no-store"});
    if (!response.ok) {
      setMeshStats("尚未收到深度幀");
      return;
    }
    const buffer = await response.arrayBuffer();
    applyMesh(parseMesh(buffer), performance.now() - started);
  } catch (error) {
    setMeshStats(String(error.message || error));
  } finally {
    meshBusy = false;
  }
}

document.querySelector("#settings").addEventListener("submit", save);
document.querySelectorAll("[data-preset]").forEach((button) => {
  button.addEventListener("click", () => preset(button.dataset.preset));
});
function activeTarget() {
  if (!document.querySelector("#page-objects").hidden) {
    const view = currentView();
    return {
      marks: view && view.marks ? view.marks : [],
      object_id: objectId || "",
      view_id: view ? view.id : "",
      selection: view && view.selection ? view.selection : null
    };
  }
  if (!document.querySelector("#page-recognize").hidden) {
    const item = catalog.find((entry) => entry.id === document.querySelector("#rec-object").value);
    const selected = document.querySelector("#rec-view").value;
    const view = item && item.views.find((entry) => entry.id === selected);
    return {
      marks: view && view.marks ? view.marks : [],
      object_id: item ? item.id : "",
      view_id: view ? view.id : "",
      selection: view && view.selection ? view.selection : null
    };
  }
  return {marks: [], object_id: "", view_id: "", selection: null};
}
async function pushOverlay() {
  const target = activeTarget();
  const judging = document.querySelector("#page-preview").hidden;
  await api("/api/v1/overlay", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      show_object: judging,
      marks: target.marks,
      object_id: target.object_id,
      view_id: target.view_id,
      selection: target.selection
    })
  });
}
pushOverlay().catch(() => {});
document.querySelector("#shutter-btn").addEventListener("click", toggleShutter);
document.querySelector("#tof-btn").addEventListener("click", toggleTof);
document.querySelector("#link-mode").addEventListener("change", setLinkMode);
load();
loadServo();
tick();
setInterval(tick, 1000);
pollMesh();
setInterval(pollMesh, 120);
animate();

const sensor = {width: 0, height: 0};
const OBJECT_HINT = "選擇位置後，點深度畫面上的物體標示。再點一次取消。";
let catalog = [];
let objectId = null;
let viewId = null;
let picked = null;

function showPage(name) {
  for (const id of ["preview", "objects", "recognize"]) {
    document.querySelector("#page-" + id).hidden = id !== name;
    document.querySelector(`[data-page=${id}]`).classList.toggle("on", id === name);
  }
  localStorage.setItem("tof-page", name);
  if (name === "objects") {
    const image = document.querySelector("#object-depth");
    if (!image.getAttribute("src")) image.src = "/stream/depth";
    loadObjects();
  }
  if (name === "recognize") {
    const image = document.querySelector("#rec-depth");
    if (!image.getAttribute("src")) image.src = "/stream/depth";
    loadObjects();
  }
  if (name === "preview") pushOverlay().catch(() => {});
}
document.querySelectorAll("[data-page]").forEach((button) => {
  button.addEventListener("click", () => showPage(button.dataset.page));
});

async function api(path, options) {
  const response = await fetch(path, options);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(payload.error || "請求失敗");
  return payload;
}
function objectNote(text, warn = false) {
  const note = document.querySelector("#object-note");
  note.textContent = text;
  note.className = warn ? "warn" : "";
}
function currentObject() {
  return catalog.find((item) => item.id === objectId) || null;
}
function currentView() {
  const item = currentObject();
  return item ? item.views.find((view) => view.id === viewId) || null : null;
}
function markLines(view) {
  const marks = (view && view.marks) || [];
  const framed = view && view.selection ? "已限定搜尋範圍" : "搜尋視野中心";
  const listed = marks.length
    ? marks.map((mark) => `物件 ${mark.number}　距離 ${fmt(mark.distance_mm)} mm　寬 ${mark.width_px} px`).join("；")
    : "視野中要校正的物件，且要落在判斷距離內。";
  return `${framed}；${listed}`;
}
function placeSelection(selection) {
  const box = document.querySelector("#object-select");
  if (!selection || !sensor.width || !sensor.height) {
    box.hidden = true;
    return;
  }
  box.hidden = false;
  box.style.left = `${selection.u / sensor.width * 100}%`;
  box.style.top = `${selection.v / sensor.height * 100}%`;
  box.style.width = `${selection.w / sensor.width * 100}%`;
  box.style.height = `${selection.h / sensor.height * 100}%`;
}
function sensorPoint(clientX, clientY, rect) {
  const u = Math.floor((clientX - rect.left) / rect.width * sensor.width);
  const v = Math.floor((clientY - rect.top) / rect.height * sensor.height);
  return {
    u: Math.min(sensor.width - 1, Math.max(0, u)),
    v: Math.min(sensor.height - 1, Math.max(0, v))
  };
}
function placeMark(mark, point, frame) {
  const width = frame && frame.width;
  const height = frame && frame.height;
  if (!point || !width || !height) {
    mark.hidden = true;
    return;
  }
  mark.hidden = false;
  mark.style.left = `${(point.u + 0.5) / width * 100}%`;
  mark.style.top = `${(point.v + 0.5) / height * 100}%`;
}
function fmt(value) {
  return Number(value).toFixed(2);
}
function signed(value) {
  const number = Number(value);
  return `${number > 0 ? "+" : ""}${number.toFixed(2)}`;
}
async function loadObjects() {
  try {
    catalog = (await api("/api/v1/objects")).objects || [];
    if (objectId && !currentObject()) {
      objectId = null;
      viewId = null;
    }
    if (viewId && !currentView()) viewId = null;
    paintObjects();
    fillRecognizeSelects();
    pushOverlay().catch(() => {});
  } catch (error) {
    objectNote(error.message, true);
  }
}
function paintObjects() {
  const list = document.querySelector("#object-list");
  list.replaceChildren();
  if (!catalog.length) {
    const empty = document.createElement("p");
    empty.textContent = "尚未建立物件";
    list.append(empty);
  }
  for (const item of catalog) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = `${item.name}（${item.views.length} 個位置）`;
    if (item.id === objectId) button.className = "on";
    button.addEventListener("click", () => {
      objectId = item.id;
      viewId = null;
      picked = null;
      document.querySelector("#view-name").value = "";
      paintObjects();
    });
    list.append(button);
  }
  const item = currentObject();
  const rename = document.querySelector("#object-rename");
  const hasObject = !!item;
  rename.disabled = !hasObject;
  document.querySelector("#object-save").disabled = !hasObject;
  document.querySelector("#object-delete").disabled = !hasObject;
  document.querySelector("#view-name").disabled = !hasObject;
  rename.value = item ? item.name : "";
  document.querySelector("#object-title").textContent = item ? item.name : "選擇一個物件";
  const limit = document.querySelector("#correction-limit");
  limit.disabled = !hasObject;
  limit.value = item ? Number(item.max_correction_mm ?? 5).toFixed(1) : "5";
  document.querySelector("#correction-limit-save").disabled = !hasObject;
  document.querySelector("#gcode-file").disabled = !hasObject;
  document.querySelector("#gcode-export").disabled = !item || !item.program || !item.program.imported;
  paintViews(item);
  paintProgram(item);
  if (!document.querySelector("#page-objects").hidden) pushOverlay().catch(() => {});
}
function paintViews(item) {
  const list = document.querySelector("#view-list");
  list.replaceChildren();
  const view = currentView();
  document.querySelector("#view-rerecord").disabled = !view;
  document.querySelector("#object-clear-select").disabled = !view || !view.selection;
  if (!depthDrag) document.querySelector("#object-select").hidden = true;
  document.querySelector("#view-correct").disabled = !view;
  document.querySelector("#view-rename").disabled = !view;
  document.querySelector("#view-delete").disabled = !view;
  if (!item || !item.views.length) {
    const empty = document.createElement("p");
    empty.textContent = item ? "這個物件還沒有位置" : "";
    list.append(empty);
  } else {
    for (const entry of item.views) {
      const button = document.createElement("button");
      button.type = "button";
      const point = entry.point;
      const mark = entry.image ? `基準圖 Z ${fmt(entry.image.distance_mm)}` : "尚未拍攝基準圖";
      const tagged = (entry.marks || []).length ? `已標示 ${(entry.marks || []).length}` : "未標示";
      button.textContent = point ? `${entry.name}　${mark}　${tagged}` : `${entry.name}　${mark}　${tagged}`;
      if (entry.id === viewId) button.className = "on";
      button.addEventListener("click", () => {
        viewId = entry.id;
        picked = null;
        document.querySelector("#view-name").value = entry.name;
        paintObjects();
      });
      list.append(button);
    }
  }
  document.querySelector("#object-mark").hidden = true;
  const meta = document.querySelector("#view-meta");
  if (!view) {
    meta.textContent = "選擇位置後，點深度畫面標示判斷物件";
    return;
  }
  const point = view.point;
  const image = view.image;
  if (!point) {
    const baseline = image
      ? `${view.name}　已有基準圖　物件寬 ${image.width_px} px　距離 ${fmt(image.distance_mm)} mm`
      : `${view.name}　尚未拍攝基準圖片`;
    meta.textContent = `${baseline}；${markLines(view)}`;
    return;
  }
  const params = view.params || {};
  meta.textContent = [
    image ? `${view.name}　已有基準圖　物件寬 ${image.width_px} px　距離 ${fmt(image.distance_mm)} mm` : `${view.name}　尚未拍攝基準圖片`,
    `中央點 像素 ${point.u}, ${point.v}`,
    `距離 Z ${fmt(point.distance_mm)} mm`,
    `左右 X ${fmt(point.x_mm)} mm　高度 Y ${fmt(point.y_mm)} mm`,
    `量程 ${params.range_mm}　曝光 ${params.exposure}　置信度 ${params.confidence}`,
    `距離範圍 ${params.min_range_mm}–${params.max_range_mm} mm`,
    `翻轉 水平 ${params.hflip ? "開" : "關"}　垂直 ${params.vflip ? "開" : "關"}`,
    markLines(view)
  ].join("\\n");
}
function paintProgram(item) {
  const meta = document.querySelector("#gcode-meta");
  if (!item || !item.program || !item.program.imported) {
    meta.className = "meta";
    meta.textContent = "尚未匯入 G-code";
    return;
  }
  const program = item.program;
  const lines = [program.message];
  for (const segment of program.segments || []) {
    const view = (item.views || []).find((entry) => entry.id === segment.view_id);
    const name = view ? view.name : "未配對";
    const shift = segment.corrected
      ? `已校正 ΔX ${signed(segment.dx_mm)} ΔY ${signed(segment.dy_mm)} ΔZ ${signed(segment.dz_mm)} mm`
      : "尚未校正";
    lines.push(`第 ${segment.index + 1} 段　${name}　直線 ${segment.move_count}　${shift}`);
  }
  meta.className = program.paired ? "meta" : "meta warn";
  meta.textContent = lines.join("\\n");
}
function fillRecognizeSelects() {
  const objectSel = document.querySelector("#rec-object");
  const previous = objectSel.value;
  objectSel.replaceChildren(new Option("選擇物件", ""));
  for (const item of catalog) objectSel.add(new Option(item.name, item.id));
  if ([...objectSel.options].some((option) => option.value === previous)) objectSel.value = previous;
  fillRecognizeViews();
}
function fillRecognizeViews() {
  const objectSel = document.querySelector("#rec-object");
  const viewSel = document.querySelector("#rec-view");
  const previous = viewSel.value;
  const item = catalog.find((entry) => entry.id === objectSel.value);
  viewSel.replaceChildren(new Option("選擇視角", ""));
  viewSel.disabled = !item || !item.views.length;
  const limit = document.querySelector("#rec-limit");
  if (!item) {
    limit.disabled = true;
    document.querySelector("#rec-limit-save").disabled = true;
    document.querySelector("#rec-baseline").disabled = true;
    document.querySelector("#rec-correct").disabled = true;
    return;
  }
  for (const view of item.views) viewSel.add(new Option(view.name, view.id));
  if (item.views.some((view) => view.id === previous)) viewSel.value = previous;
  limit.disabled = false;
  limit.value = Number(item.max_correction_mm ?? 5).toFixed(1);
  document.querySelector("#rec-limit-save").disabled = false;
  const ready = !!viewSel.value;
  document.querySelector("#rec-baseline").disabled = !ready;
  document.querySelector("#rec-correct").disabled = !ready;
}
function rememberObject(payload) {
  const index = catalog.findIndex((item) => item.id === payload.object.id);
  if (index >= 0) catalog[index] = payload.object;
  paintObjects();
  fillRecognizeSelects();
}
async function markPixel(view, u, v) {
  const payload = await api(`/api/v1/objects/${objectId}/views/${view.id}/marks`, {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({u, v})
  });
  rememberObject(payload);
  const updated = currentView();
  objectNote(updated && (updated.marks || []).length ? `已標示 ${(updated.marks || []).length} 個判斷物件` : "已取消標示");
  await pushOverlay();
}
async function saveSelection(view, selection) {
  const payload = await api(`/api/v1/objects/${objectId}/views/${view.id}/selection`, {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({selection})
  });
  rememberObject(payload);
  objectNote(selection ? "已限定視野中心的搜尋範圍" : "已清除搜尋範圍");
  document.querySelector("#object-select").hidden = true;
  await pushOverlay();
}
const depthImage = document.querySelector("#object-depth");
let depthDrag = null;
depthImage.addEventListener("pointerdown", (event) => {
  if (event.button !== 0) return;
  const view = currentView();
  if (!currentObject() || !view) {
    objectNote("請先選擇位置，再框選物體", true);
    return;
  }
  const rect = depthImage.getBoundingClientRect();
  if (!sensor.width || !sensor.height || !rect.width || !rect.height) {
    objectNote("尚未收到畫面，請先開啟遮片與 TOF", true);
    return;
  }
  depthDrag = {pointerId: event.pointerId, x: event.clientX, y: event.clientY, rect, viewId: view.id};
  depthImage.setPointerCapture(event.pointerId);
});
depthImage.addEventListener("pointermove", (event) => {
  if (!depthDrag || event.pointerId !== depthDrag.pointerId) return;
  const start = sensorPoint(depthDrag.x, depthDrag.y, depthDrag.rect);
  const end = sensorPoint(event.clientX, event.clientY, depthDrag.rect);
  placeSelection({
    u: Math.min(start.u, end.u),
    v: Math.min(start.v, end.v),
    w: Math.abs(end.u - start.u) + 1,
    h: Math.abs(end.v - start.v) + 1
  });
});
depthImage.addEventListener("pointerup", async (event) => {
  if (!depthDrag || event.pointerId !== depthDrag.pointerId) return;
  const drag = depthDrag;
  depthDrag = null;
  const view = currentView();
  if (!view || view.id !== drag.viewId) return;
  const start = sensorPoint(drag.x, drag.y, drag.rect);
  const end = sensorPoint(event.clientX, event.clientY, drag.rect);
  const selection = {
    u: Math.min(start.u, end.u),
    v: Math.min(start.v, end.v),
    w: Math.abs(end.u - start.u) + 1,
    h: Math.abs(end.v - start.v) + 1
  };
  try {
    if (selection.w < 4 || selection.h < 4) await markPixel(view, start.u, start.v);
    else await saveSelection(view, selection);
  } catch (error) {
    objectNote(error.message, true);
    document.querySelector("#object-select").hidden = true;
  }
});
document.querySelector("#object-clear-select").addEventListener("click", async () => {
  const view = currentView();
  if (!view) return;
  try {
    await saveSelection(view, null);
  } catch (error) {
    objectNote(error.message, true);
  }
});
document.querySelector("#object-gcode-file").addEventListener("change", async (event) => {
  const file = event.target.files && event.target.files[0];
  if (!file) return;
  document.querySelector("#object-gcode").value = await file.text();
  objectNote(`已讀取 ${file.name}`);
});
document.querySelector("#object-add").addEventListener("click", async () => {
  const source = document.querySelector("#object-gcode").value;
  if (!source.trim()) {
    objectNote("請貼上或匯入 G-code", true);
    return;
  }
  try {
    const created = await api("/api/v1/objects", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({name: document.querySelector("#object-name").value, source})
    });
    objectId = created.object.id;
    viewId = created.object.views[0] ? created.object.views[0].id : null;
    picked = null;
    document.querySelector("#object-name").value = "";
    document.querySelector("#object-gcode").value = "";
    document.querySelector("#object-gcode-file").value = "";
    objectNote(`已建立 ${created.object.views.length} 個位置`);
    await loadObjects();
  } catch (error) {
    objectNote(error.message, true);
  }
});
document.querySelector("#object-save").addEventListener("click", async () => {
  if (!objectId) return;
  try {
    await api("/api/v1/objects/" + objectId, {
      method: "PATCH",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({name: document.querySelector("#object-rename").value})
    });
    objectNote("已儲存名稱");
    await loadObjects();
  } catch (error) {
    objectNote(error.message, true);
  }
});
document.querySelector("#object-delete").addEventListener("click", async () => {
  const item = currentObject();
  if (!item || !confirm(`刪除物件「${item.name}」與它的全部視角？`)) return;
  try {
    await api("/api/v1/objects/" + item.id, {method: "DELETE"});
    objectId = null;
    viewId = null;
    picked = null;
    objectNote(OBJECT_HINT);
    await loadObjects();
  } catch (error) {
    objectNote(error.message, true);
  }
});
document.querySelector("#view-rerecord").addEventListener("click", () => captureBaseline(objectId, viewId, objectNote));
document.querySelector("#view-correct").addEventListener("click", () => runCorrection(objectId, viewId, objectNote));
document.querySelector("#correction-limit-save").addEventListener("click", () => saveLimit(objectId, "#correction-limit", objectNote));
document.querySelector("#gcode-file").addEventListener("change", async (event) => {
  const file = event.target.files && event.target.files[0];
  event.target.value = "";
  if (!file || !objectId) return;
  try {
    const source = await file.text();
    await api(`/api/v1/objects/${objectId}/gcode`, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({source})
    });
    objectNote("已匯入 G-code");
    await loadObjects();
  } catch (error) {
    objectNote(error.message, true);
  }
});
document.querySelector("#gcode-export").addEventListener("click", () => exportGcode(objectId, objectNote));
document.querySelector("#view-rename").addEventListener("click", async () => {
  if (!objectId || !viewId) return;
  try {
    await api(`/api/v1/objects/${objectId}/views/${viewId}`, {
      method: "PATCH",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({name: document.querySelector("#view-name").value})
    });
    objectNote("已儲存視角名稱");
    await loadObjects();
  } catch (error) {
    objectNote(error.message, true);
  }
});
document.querySelector("#view-delete").addEventListener("click", async () => {
  const view = currentView();
  if (!view || !confirm(`刪除視角「${view.name}」？`)) return;
  try {
    await api(`/api/v1/objects/${objectId}/views/${view.id}`, {method: "DELETE"});
    viewId = null;
    objectNote(OBJECT_HINT);
    await loadObjects();
  } catch (error) {
    objectNote(error.message, true);
  }
});
document.querySelector("#rec-object").addEventListener("change", () => {
  document.querySelector("#rec-view").value = "";
  fillRecognizeViews();
  document.querySelector("#rec-mark").hidden = true;
  document.querySelector("#rec-meta").textContent = "選擇視角後，拍攝基準或進行校正";
  document.querySelector("#rec-diff").textContent = "";
  pushOverlay().catch(() => {});
});
document.querySelector("#rec-view").addEventListener("change", () => {
  fillRecognizeViews();
  const item = catalog.find((entry) => entry.id === document.querySelector("#rec-object").value);
  const view = item && item.views.find((entry) => entry.id === document.querySelector("#rec-view").value);
  document.querySelector("#rec-meta").textContent = view ? markLines(view) : "選擇視角後，拍攝基準或進行校正";
  document.querySelector("#rec-diff").textContent = "";
  pushOverlay().catch(() => {});
});
document.querySelector("#rec-baseline").addEventListener("click", () => {
  const selected = document.querySelector("#rec-object").value;
  const view = document.querySelector("#rec-view").value;
  captureBaseline(selected, view, (text, warn = false) => {
    document.querySelector("#rec-meta").textContent = text;
    document.querySelector("#rec-meta").className = warn ? "meta warn" : "meta";
  });
});
document.querySelector("#rec-correct").addEventListener("click", () => {
  const selected = document.querySelector("#rec-object").value;
  const view = document.querySelector("#rec-view").value;
  runCorrection(selected, view, (text, warn = false) => {
    document.querySelector("#rec-meta").textContent = text;
    document.querySelector("#rec-meta").className = warn ? "meta warn" : "meta";
  });
});
document.querySelector("#rec-limit-save").addEventListener("click", () => {
  saveLimit(document.querySelector("#rec-object").value, "#rec-limit", (text, warn = false) => {
    document.querySelector("#rec-diff").textContent = text;
    document.querySelector("#rec-diff").className = warn ? "meta warn" : "meta";
  });
});
async function saveLimit(selectedId, inputSelector, note) {
  if (!selectedId) return;
  try {
    await api("/api/v1/objects/" + selectedId, {
      method: "PATCH",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({max_correction_mm: Number(document.querySelector(inputSelector).value)})
    });
    note("已儲存校正上限");
    await loadObjects();
  } catch (error) {
    note(error.message, true);
  }
}
async function captureBaseline(selectedId, selectedView, note) {
  if (!selectedId || !selectedView) {
    note("請先選擇視角", true);
    return;
  }
  try {
    await api(`/api/v1/objects/${selectedId}/views/${selectedView}/baseline`, {method: "POST"});
    note("已拍攝基準圖片");
    await loadObjects();
  } catch (error) {
    note(error.message, true);
  }
}
async function runCorrection(selectedId, selectedView, note) {
  if (!selectedId || !selectedView) {
    note("請先選擇視角", true);
    return;
  }
  try {
    const payload = await api(`/api/v1/objects/${selectedId}/views/${selectedView}/correct`, {method: "POST"});
    const delta = payload.displacement || {};
    const lines = [
      `ΔX ${signed(delta.dx_mm)}  ΔY ${signed(delta.dy_mm)}  ΔZ ${signed(delta.dz_mm)} mm`,
      `上限 ${fmt(payload.max_correction_mm)} mm`
    ];
    if (payload.applied) lines.push("已寫入這一段的 X Y Z");
    else lines.push(payload.reason || "未寫入座標");
    note(lines.join("\\n"), !payload.applied);
    await loadObjects();
  } catch (error) {
    note(error.message, true);
  }
}
async function exportGcode(selectedId, note) {
  if (!selectedId) return;
  try {
    const response = await fetch(`/api/v1/objects/${selectedId}/gcode/export`);
    if (!response.ok) {
      const payload = await response.json().catch(() => ({}));
      throw new Error(payload.error || "匯出失敗");
    }
    const blob = await response.blob();
    const name = (response.headers.get("Content-Disposition") || "").match(/filename=\"([^\"]+)\"/);
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = name ? name[1] : "corrected.nc";
    link.click();
    URL.revokeObjectURL(link.href);
    note("已匯出 G-code");
  } catch (error) {
    note(error.message, true);
  }
}

const savedPage = localStorage.getItem("tof-page");
if (savedPage === "objects" || savedPage === "recognize") showPage(savedPage);
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Arducam TOF 三路網路串流")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--connection", choices=("csi", "usb"), default="csi")
    parser.add_argument(
        "-d",
        "--device",
        type=int,
        default=0,
        help="Same as ./example -d: V4L2 index N for /dev/videoN. This board's TOF is currently video0.",
    )
    parser.add_argument("--cfg", default=None, help="USB 相機設定檔")
    parser.add_argument("--simulate", action="store_true", help="沒有相機時產生可觀看的測試畫面")
    args = parser.parse_args()

    gateway = Gateway(
        {
            "simulate": args.simulate,
            "connection": args.connection,
            "device": args.device,
            "cfg": args.cfg,
        }
    )
    if not args.simulate:
        print(f"same open path as ./example -d {args.device} --depth", flush=True)
    gateway.start()
    print("shutter closed / TOF off — open shutter on the page to start the camera", flush=True)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(gateway))
    print(f"TOF gateway http://{args.host}:{args.port}", flush=True)
    print("  /stream/depth  /stream/confidence  /stream/amplitude", flush=True)
    print("  GET /api/v1/mesh  POST /api/v1/servo  GET/PATCH /api/v1/params", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        gateway.stop()
        server.server_close()


if __name__ == "__main__":
    main()
