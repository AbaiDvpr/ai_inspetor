#!/usr/bin/env python3
"""
Live browser version of detection_system.py
Open http://localhost:8080/ — video, status, enroll face, screenshot.
"""
from __future__ import annotations

import argparse
import json
import socket
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import cv2

from detection_system import DetectionSystem, open_video_capture, read_camera_frame

INDEX_HTML = """<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>AI Camera Live</title>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #111; color: #eee; }
    header { padding: 12px 20px; background: #1b1b1b; border-bottom: 1px solid #333; display: flex; gap: 16px; align-items: center; flex-wrap: wrap; }
    h1 { margin: 0; font-size: 1.2rem; }
    .badge { padding: 4px 10px; border-radius: 999px; font-size: 0.85rem; }
    .ok { background: #1f4d2a; color: #9effb0; }
    .fight { background: #6b1010; color: #ffb3b3; animation: pulse 1s infinite; }
    @keyframes pulse { 50% { opacity: 0.65; } }
    main { display: grid; grid-template-columns: 1fr 320px; gap: 16px; padding: 16px; }
    @media (max-width: 1100px) { main { grid-template-columns: 1fr; } }
    .video-wrap { background: #000; border: 2px solid #333; border-radius: 8px; overflow: hidden; }
    .video-wrap.fight { border-color: #ff3333; box-shadow: 0 0 24px #ff333366; }
    img { width: 100%; display: block; }
    .panel { background: #1b1b1b; border: 1px solid #333; border-radius: 8px; padding: 16px; }
    .panel h2 { margin: 0 0 12px; font-size: 1rem; }
    .stat { margin: 8px 0; }
    .stat b { color: #9effb0; }
    form { display: flex; flex-direction: column; gap: 8px; margin-top: 12px; }
    input, button { padding: 10px 12px; border-radius: 6px; border: 1px solid #444; background: #222; color: #eee; }
    button { cursor: pointer; background: #2d5a3d; border-color: #3d7a52; }
    .msg { margin-top: 10px; font-size: 0.9rem; color: #ccc; min-height: 1.2em; }
    .links a { color: #7ec8ff; margin-right: 12px; }
  </style>
</head>
<body>
  <header>
    <h1>AI Camera Live</h1>
    <span id="statusBadge" class="badge ok">online</span>
    <span id="fightBadge" class="badge fight" style="display:none">FIGHT!</span>
    <span class="links"><a href="/live" target="_blank">/live</a><a href="/status" target="_blank">/status</a></span>
  </header>
  <main>
    <div id="videoWrap" class="video-wrap"><img src="/live" alt="live stream"></div>
    <div class="panel">
      <h2>Статус</h2>
      <div class="stat"><b>Люди:</b> <span id="people">-</span></div>
      <div class="stat"><b>Объекты:</b> <span id="objects">-</span></div>
      <div class="stat"><b>ИИН:</b> <span id="iins">-</span></div>
      <div class="stat"><b>Motion:</b> <span id="motion">-</span></div>
      <div class="stat"><b>Aggression:</b> <span id="aggression">-</span></div>
      <div class="stat"><b>FPS:</b> <span id="fps">-</span></div>
      <div class="stat"><b>Время:</b> <span id="ts">-</span></div>
      <h2>Добавить человека</h2>
      <form id="enrollForm">
        <input name="iin" id="iinInput" placeholder="ИИН, например 920312345678" required>
        <button type="submit">Сохранить лицо с камеры</button>
      </form>
      <button id="shotBtn" type="button" style="margin-top:8px">Скриншот</button>
      <div id="msg" class="msg"></div>
    </div>
  </main>
  <script>
    const msg = (t) => { document.getElementById('msg').textContent = t; };
    async function refreshStatus() {
      try {
        const d = await (await fetch('/status')).json();
        document.getElementById('people').textContent = d.people ?? '-';
        document.getElementById('objects').textContent = d.objects ?? '-';
        document.getElementById('iins').textContent = d.iins ?? '-';
        document.getElementById('motion').textContent = d.motion ?? '-';
        document.getElementById('aggression').textContent = d.aggression ?? '-';
        document.getElementById('fps').textContent = d.fps ?? '-';
        document.getElementById('ts').textContent = d.timestamp ?? '-';
        const fight = !!d.fight;
        document.getElementById('fightBadge').style.display = fight ? 'inline-block' : 'none';
        document.getElementById('videoWrap').classList.toggle('fight', fight);
        document.getElementById('statusBadge').textContent = d.running ? 'online' : 'offline';
      } catch (e) {
        document.getElementById('statusBadge').textContent = 'offline';
      }
    }
    setInterval(refreshStatus, 1000);
    refreshStatus();
    document.getElementById('enrollForm').addEventListener('submit', async (e) => {
      e.preventDefault();
      const iin = document.getElementById('iinInput').value.trim();
      const r = await fetch('/enroll', { method: 'POST', body: new URLSearchParams({ iin }) });
      const d = await r.json();
      msg(d.message || '');
    });
    document.getElementById('shotBtn').addEventListener('click', async () => {
      const d = await (await fetch('/screenshot', { method: 'POST' })).json();
      msg(d.message || '');
    });
  </script>
</body>
</html>
"""


class LiveState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.latest_jpeg: bytes | None = None
        self.latest_raw: Any = None
        self.status: dict[str, Any] = {"running": False}
        self.last_message = ""


def install_hooks(system: DetectionSystem) -> None:
    """Capture status metadata without changing detection logic."""
    original_fight = system.detect_fight
    original_process = system.process_frame
    original_track = system.model_detect.track

    def detect_fight_hook(pose_results):
        fight, aggression = original_fight(pose_results)
        system._last_aggression = aggression
        system._last_fight = fight
        return fight, aggression

    def track_hook(frame, **kwargs):
        results = original_track(frame, **kwargs)
        system._last_object_counts = system._summarize_objects(results[0].boxes)
        return results

    def process_frame_hook(frame):
        annotated = original_process(frame)
        fps = int(sum(system.fps_counter) / len(system.fps_counter)) if system.fps_counter else 0
        motion = int(system.motion_history[-1]) if system.motion_history else 0
        aggression = getattr(system, "_last_aggression", 0)
        fight = getattr(system, "_last_fight", aggression >= system.fight_threshold)
        object_counts = getattr(system, "_last_object_counts", {})

        known_iins: list[str] = []
        for idx, box in enumerate(system._last_valid_boxes):
            track_id = int(box.id.item()) if box.id is not None else idx + 1
            cached = system.identity_cache.get(track_id)
            if cached and cached[0] != "Unknown":
                known_iins.append(cached[0])

        system._last_status = {
            "running": True,
            "people": len(system._last_valid_boxes),
            "objects": system._format_object_list(object_counts),
            "iins": ", ".join(known_iins) if known_iins else ("неизвестен" if system._last_valid_boxes else "-"),
            "motion": f"{motion} px",
            "aggression": aggression,
            "fight": fight,
            "fps": fps,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        return annotated

    system.detect_fight = detect_fight_hook
    system.model_detect.track = track_hook
    system.process_frame = process_frame_hook


class LiveDetectionRunner:
    def __init__(self, system: DetectionSystem, state: LiveState) -> None:
        self.system = system
        self.state = state
        self._stop = threading.Event()
        install_hooks(system)

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        source = self.system.source
        if isinstance(source, str) and source.isdigit():
            source = int(source)

        cap = open_video_capture(source)
        if not cap.isOpened():
            print(f"❌ Cannot open source: {source}")
            return

        if isinstance(source, int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        ret, frame = read_camera_frame(cap)
        if not ret or frame is None:
            print("❌ Camera warmup failed")
            cap.release()
            return

        writer = None
        if self.system.save_output:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"output_{ts}.mp4"
            h, w = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(filename, fourcc, 30, (w, h))
            print(f"📹 Recording: {filename}")

        print("✅ Detection loop started")
        show_window = getattr(self.system, "show_window", False)

        try:
            while not self._stop.is_set():
                ret, frame = cap.read()
                if not ret or frame is None or frame.size == 0:
                    ret, frame = read_camera_frame(cap, warmup=5)
                if not ret or frame is None:
                    print("⚠️ Camera lost signal")
                    break

                annotated = self.system.process_frame(frame)
                ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 82])
                if not ok:
                    continue

                with self.state.lock:
                    self.state.latest_jpeg = buf.tobytes()
                    self.state.latest_raw = frame.copy()
                    self.state.status = dict(getattr(self.system, "_last_status", {}))
                    self.state.status["running"] = True

                if writer:
                    writer.write(annotated)

                if show_window:
                    cv2.imshow("AI Camera Live", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        self._stop.set()
        except KeyboardInterrupt:
            pass
        finally:
            with self.state.lock:
                self.state.status["running"] = False
            if writer:
                writer.release()
            cap.release()
            cv2.destroyAllWindows()
            print("✅ Detection loop stopped")


def make_handler(state: LiveState, system: DetectionSystem):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return

        def _send_json(self, data: dict, code: int = 200) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in {"/", "/index.html"}:
                body = INDEX_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/status":
                with state.lock:
                    payload = dict(state.status)
                    payload["message"] = state.last_message
                self._send_json(payload)
                return
            if path == "/live":
                self.send_response(200)
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        with state.lock:
                            jpeg = state.latest_jpeg
                        if jpeg:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n")
                            self.wfile.write(jpeg)
                            self.wfile.write(b"\r\n")
                        time.sleep(0.04)
                except (BrokenPipeError, ConnectionResetError):
                    return
            self.send_error(404)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length).decode("utf-8") if length else ""
            data = parse_qs(raw)

            if path == "/enroll":
                iin = (data.get("iin") or [""])[0].strip()
                if not iin:
                    self._send_json({"ok": False, "message": "ИИН не указан"}, 400)
                    return
                with state.lock:
                    frame = None if state.latest_raw is None else state.latest_raw.copy()
                if frame is None:
                    self._send_json({"ok": False, "message": "Кадр ещё не готов"})
                    return
                ok = system.enroll_from_frame(frame, iin)
                msg = f"Добавлен ИИН {iin}" if ok else "Не удалось — встаньте перед камерой"
                with state.lock:
                    state.last_message = msg
                self._send_json({"ok": ok, "message": msg})
                return

            if path == "/screenshot":
                with state.lock:
                    jpeg = state.latest_jpeg
                if not jpeg:
                    self._send_json({"ok": False, "message": "Кадр ещё не готов"})
                    return
                filename = f"screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                Path(filename).write_bytes(jpeg)
                msg = f"Сохранено: {filename}"
                with state.lock:
                    state.last_message = msg
                self._send_json({"ok": True, "message": msg, "file": filename})
                return

            self.send_error(404)

    return Handler


def local_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


class ReuseHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Camera — live browser view")
    parser.add_argument("--source", type=str, default="0")
    parser.add_argument("--det-model", type=str, default="yolo11n.pt")
    parser.add_argument("--pose-model", type=str, default="yolo11n-pose.pt")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--no-fps", action="store_true")
    parser.add_argument("--people-only", action="store_true")
    parser.add_argument("--fight-threshold", type=int, default=3)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--show-window", action="store_true")

    face = parser.add_argument_group("face recognition (IIN)")
    face.add_argument("--faces-dir", default="known_faces")
    face.add_argument("--face-threshold", type=float, default=0.32)
    face.add_argument("--face-interval", type=float, default=0.5)
    face.add_argument("--debug-face", action="store_true")
    face.add_argument("--enroll-iin", metavar="IIN")
    face.add_argument("--face-provider", choices=["auto", "coreml", "cpu"], default="auto")

    args = parser.parse_args()

    system = DetectionSystem(
        detection_model=args.det_model,
        pose_model=args.pose_model,
        source=args.source,
        conf_threshold=args.conf,
        save_output=args.save,
        show_fps=not args.no_fps,
        fight_threshold=args.fight_threshold,
        known_faces_dir=args.faces_dir,
        face_threshold=args.face_threshold,
        face_provider=args.face_provider,
        face_interval=args.face_interval,
        debug_face=args.debug_face,
        enroll_iin=args.enroll_iin,
        detect_all_objects=not args.people_only,
    )
    system.show_window = args.show_window

    state = LiveState()
    runner = LiveDetectionRunner(system, state)
    threading.Thread(target=runner.run, daemon=True).start()

    try:
        server = ReuseHTTPServer((args.host, args.port), make_handler(state, system))
    except OSError as e:
        if e.errno == 98:
            print(f"❌ Порт {args.port} уже занят. Варианты:")
            print(f"   1) Остановить старый процесс: pkill -f detection_system_live.py")
            print(f"   2) Узнать кто занял:      ss -tlnp | grep :{args.port}")
            print(f"   3) Другой порт:           --port 8081")
        else:
            print(f"❌ Не удалось запустить веб-сервер на {args.host}:{args.port}: {e}")
        runner.stop()
        return

    ip = local_ip()
    print("=" * 56)
    print("  AI Camera Live")
    print("=" * 56)
    print(f"  Browser:  http://127.0.0.1:{args.port}/")
    print(f"  Network:  http://{ip}:{args.port}/")
    print(f"  Stream:   http://{ip}:{args.port}/live")
    print("  Stop: Ctrl+C")
    print("=" * 56)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n🛑 Stopping...")
    finally:
        runner.stop()
        server.shutdown()
        print("✅ Shutdown complete")


if __name__ == "__main__":
    main()
