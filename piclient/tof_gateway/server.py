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
from urllib.parse import urlparse

from camera import STREAMS, CameraWorker, FrameHub
from mesh import build_mesh_binary
from params import PRESETS, Params, apply_preset, apply_updates
from servo_swing import ServoSwitch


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
        self.params = Params(max_range_mm=4000)
        self.params_lock = threading.Lock()
        self.hub = FrameHub()
        self.worker = CameraWorker(self.hub, self.params, self.params_lock, options)
        self.servo = ServoSwitch()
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
            elif path == "/api/v1/mesh":
                self._mesh()
            elif path == "/api/v1/intrinsics":
                self._intrinsics()
            elif path.startswith("/stream/"):
                self._mjpeg(path.removeprefix("/stream/"))
            elif path.startswith("/snapshot/") and path.endswith(".jpg"):
                self._snapshot(path.removeprefix("/snapshot/").removesuffix(".jpg"))
            else:
                self._json(404, {"error": "找不到路徑"})

        def do_PUT(self) -> None:
            self._update_params()

        def do_PATCH(self) -> None:
            self._update_params()

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path == "/api/v1/servo":
                self._set_servo()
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
            self.send_header("Access-Control-Allow-Methods", "GET, PUT, PATCH, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

    return Handler


def _read_json(handler: BaseHTTPRequestHandler) -> dict:
    length = int(handler.headers.get("Content-Length", "0"))
    if length <= 0 or length > 65536:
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
  .grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
  figure.panel { margin: 0; background: #1c2128; border: 1px solid #30363d; display: flex; flex-direction: column; }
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
  input, select, button { font: inherit; padding: 6px 8px; background: #0d1117; color: #e7e1d8; border: 1px solid #30363d; }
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
  @media (max-width: 900px) {
    .grid, .bars, .settings { grid-template-columns: 1fr; }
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
<div id="mesh-park">
  <div class="mesh-wrap" id="mesh-root">
    <canvas id="mesh-view"></canvas>
    <div class="mesh-hud" id="mesh-hud">鏡頭與座標載入中…</div>
  </div>
</div>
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
