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

    def start(self) -> None:
        self.worker.start()
        self.servo.start()

    def stop(self) -> None:
        self.worker.stop()
        self.servo.close()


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
                self._json(200, {"servo": gateway.servo.status()})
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
            if str(args[0]).startswith("GET /stream/"):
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
                if "on" in body:
                    payload = gateway.servo.set_on(bool(body["on"]))
                else:
                    payload = gateway.servo.toggle()
            except RuntimeError as exc:
                self._json(503, {"error": str(exc), "servo": gateway.servo.status()})
                return
            self._json(200, {"servo": payload})

        def _health(self) -> None:
            _, _, status = gateway.hub.snapshot()
            ready = status.get("source") in ("arducam", "simulate")
            self._json(200 if ready else 503, {"ready": ready, "camera": status})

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
  .grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
  figure { margin: 0; background: #1c2128; border: 1px solid #30363d; }
  figcaption { padding: 8px 10px; font-size: 14px; }
  img { width: 100%; height: auto; background: #000; display: block; }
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
  .servo { display: flex; gap: 12px; align-items: center; }
  .wide { grid-column: span 4; display: flex; gap: 8px; align-items: center; }
  #status, #apply { color: #8fbc8f; }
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
<main class="grid">
  <figure><img alt="深度" src="/stream/depth"><figcaption>深度　<code>/stream/depth</code></figcaption></figure>
  <figure><img alt="置信度" src="/stream/confidence"><figcaption>置信度　<code>/stream/confidence</code></figcaption></figure>
  <figure><img alt="振幅" src="/stream/amplitude"><figcaption>振幅　<code>/stream/amplitude</code></figcaption></figure>
</main>
<section>
  <h2>伺服開關</h2>
  <div class="servo">
    <button type="button" id="servo">關 0°</button>
    <span id="servo-note">開 180°／關 0°　BOARD pin 12</span>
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
<script>
const BARS = [
  {key: "min_range_mm", label: "min-range", min: 0, max: 6000, step: 1, unit: "mm"},
  {key: "max_range_mm", label: "max-range", min: 0, max: 6000, step: 1, unit: "mm"},
  {key: "exposure", label: "exposure", min: 0, max: 3000, step: 1, unit: ""},
  {key: "confidence", label: "confidence", min: 0, max: 255, step: 1, unit: ""},
  {key: "amplitude_threshold", label: "amplitude", min: 0, max: 16, step: 1, unit: "", amplitude: true},
  {key: "gain", label: "gain x10", min: 0, max: 800, step: 1, scale: 10, unit: "", hint: "0 = 自動"},
  {key: "gamma", label: "gamma x10", min: 1, max: 25, step: 1, scale: 10, unit: ""}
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
  document.querySelector("#status").textContent =
    `來源 ${camera.source || "-"}　${camera.width || "-"}x${camera.height || "-"}　${camera.fps || 0} fps`;
  const measure = payload.measure || {};
  const mean = measure.mean_mm == null ? "無有效距離" : `${measure.mean_mm.toFixed(1)} mm`;
  document.querySelector("#measure").textContent =
    `ROI 平均 ${mean}　有效像素 ${(measure.valid_ratio * 100 || 0).toFixed(0)}%`;
}
function paintServo(servo) {
  const button = document.querySelector("#servo");
  const note = document.querySelector("#servo-note");
  if (!servo) return;
  button.classList.toggle("on", !!servo.on);
  button.textContent = servo.on ? "開 180°" : "關 0°";
  if (servo.error && !servo.ready) note.textContent = servo.error;
  else note.textContent = servo.on ? "目前 180°，再按一次回到 0°" : "目前 0°，再按一次轉到 180°";
}
async function loadServo() {
  const response = await fetch("/api/v1/servo");
  paintServo((await response.json()).servo);
}
async function toggleServo() {
  const response = await fetch("/api/v1/servo", {method: "POST"});
  const payload = await response.json();
  paintServo(payload.servo);
  if (!response.ok) document.querySelector("#servo-note").textContent = payload.error;
}
document.querySelector("#settings").addEventListener("submit", save);
document.querySelectorAll("[data-preset]").forEach((button) => {
  button.addEventListener("click", () => preset(button.dataset.preset));
});
document.querySelector("#servo").addEventListener("click", toggleServo);
load();
loadServo();
tick();
setInterval(tick, 1000);
</script>
</body>
</html>
"""


def _wait_until_camera_ready(gateway: Gateway, timeout: float = 20.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        _, _, status = gateway.hub.snapshot()
        source = status.get("source")
        if source == "error":
            print(status.get("detail") or "camera open failed", file=sys.stderr, flush=True)
            return False
        if source == "arducam":
            print(
                f"camera ready {status.get('width')}x{status.get('height')}",
                flush=True,
            )
            return True
        time.sleep(0.1)
    print("timed out waiting for frames. Stop ./example first; it keeps the camera open.", file=sys.stderr, flush=True)
    return False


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
    if not args.simulate and not _wait_until_camera_ready(gateway):
        gateway.stop()
        sys.exit(1)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(gateway))
    print(f"TOF gateway http://{args.host}:{args.port}", flush=True)
    print("  /stream/depth  /stream/confidence  /stream/amplitude", flush=True)
    print("  GET/PATCH /api/v1/params", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        gateway.stop()
        server.server_close()


if __name__ == "__main__":
    main()
