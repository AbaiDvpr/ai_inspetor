#!/usr/bin/env python3
"""
Advanced Real-Time Detection System для колледжа
Features: Person detection, pose estimation, fight detection, motion analysis, IIN face recognition
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from insightface.app import FaceAnalysis
from ultralytics import YOLO

from security import resolve_face_providers


def is_stream_url(source: str) -> bool:
    return source.lower().startswith(("rtsp://", "rtmp://", "http://", "https://"))


def mask_source(source: str | int) -> str:
    if isinstance(source, int):
        return str(source)
    return re.sub(r"://([^:/@]+):([^@]+)@", r"://\1:***@", source)


def open_video_capture(source: str | int) -> cv2.VideoCapture:
    """Open webcam, RTSP/HTTP stream, or video file."""
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    if isinstance(source, int):
        if sys.platform == "darwin":
            cap = cv2.VideoCapture(source, cv2.CAP_AVFOUNDATION)
            if not cap.isOpened():
                cap = cv2.VideoCapture(source)
        else:
            cap = cv2.VideoCapture(source)
        return cap

    # RTSP / HTTP / file — FFMPEG works best on Linux/Windows
    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
    cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap = cv2.VideoCapture(source)
    if cap.isOpened() and is_stream_url(source):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def read_camera_frame(
    cap: cv2.VideoCapture,
    warmup: int = 30,
    *,
    is_stream: bool = False,
) -> tuple[bool, np.ndarray | None]:
    """Read a frame; streams and macOS webcams often need several attempts."""
    attempts = warmup * 3 if is_stream else warmup
    pause = 0.1 if is_stream else 0.05
    frame = None
    for _ in range(attempts):
        ret, frame = cap.read()
        if ret and frame is not None and frame.size > 0:
            return True, frame
        time.sleep(pause)
    return False, frame


def read_latest_frame(
    cap: cv2.VideoCapture,
    *,
    is_stream: bool = False,
    max_drain: int = 12,
) -> tuple[bool, np.ndarray | None]:
    """For RTSP: skip queued frames and process only the freshest one."""
    if not is_stream:
        ret, frame = cap.read()
        return ret, frame

    ret, frame = False, None
    for _ in range(max_drain):
        ok, f = cap.read()
        if not ok or f is None or f.size == 0:
            break
        ret, frame = ok, f
    return ret, frame


class DetectionSystem:
    def __init__(
        self,
        detection_model="yolo11n.pt",
        pose_model="yolo11n-pose.pt",
        source=0,
        conf_threshold=0.5,
        save_output=False,
        show_fps=True,
        fight_threshold=3,
        known_faces_dir="known_faces",
        face_threshold=0.38,
        face_provider="auto",
        face_interval=0.5,
        debug_face=False,
        enroll_iin: str | None = None,
        detect_all_objects=True,
        imgsz: int = 480,
        pose_every: int = 2,
        max_faces: int = 3,
    ):
        self.conf_threshold = conf_threshold
        self.source = source
        self.save_output = save_output
        self.show_fps = show_fps
        self.fight_threshold = fight_threshold
        self.detect_all_objects = detect_all_objects
        self.imgsz = imgsz
        self.pose_every = max(1, pose_every)
        self.max_faces = max(1, max_faces)
        self.frame_idx = 0
        self._last_fight = False
        self._last_aggression = 0
        self.known_faces_dir = known_faces_dir
        self.face_threshold = face_threshold
        self.face_interval = face_interval
        self.debug_face = debug_face
        self.enroll_iin = enroll_iin
        self.face_crop_head_ratio = 0.55
        self.face_crop_pad = 0.12
        self.face_min_crop_px = 64

        print("🔄 Loading models...")
        self.model_detect = YOLO(detection_model)
        self.model_pose = YOLO(pose_model)

        providers, self.face_backend = resolve_face_providers(face_provider)
        print(f"🔄 Loading InsightFace ({self.face_backend})...")
        self.face_analyzer = FaceAnalysis(name="buffalo_l", providers=providers)
        self.face_analyzer.prepare(ctx_id=0, det_size=(640, 640))

        self.known_embeddings: dict[str, list[np.ndarray]] = {}
        self._load_known_faces()
        self.identity_cache: dict[int, tuple[str, float, float]] = {}
        self._last_valid_boxes: list[Any] = []

        print("✅ Models loaded successfully")
        if self.known_embeddings:
            print(f"✅ Loaded IINs: {', '.join(sorted(self.known_embeddings))}")
        else:
            print(
                f"⚠️  No faces in '{known_faces_dir}/' — add photos "
                f"(920312345678.jpg) or use --enroll-iin YOUR_IIN and press E"
            )
        if self.enroll_iin:
            print(f"📷 Enroll mode: press E to save face as {self.enroll_iin}.jpg")
        if self.detect_all_objects:
            print("📦 Object detection: ON (phone, laptop, cup, bottle, ...)")
        else:
            print("📦 Object detection: OFF (--people-only)")
        print(f"⚡ Performance: imgsz={self.imgsz}, pose every {self.pose_every} frame(s), face cache {self.face_interval}s")

        self.prev_frame = None
        self.prev_keypoints = None
        self.motion_history = deque(maxlen=30)
        self.fps_counter = deque(maxlen=30)
        self.prev_time = time.time()
        self.writer = None

    def _load_known_faces(self) -> None:
        folder = Path(self.known_faces_dir)
        folder.mkdir(parents=True, exist_ok=True)

        for img_path in sorted(folder.glob("*.*")):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue

            iin = img_path.stem.split("_")[0]
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"❌ Cannot read image: {img_path.name}")
                continue

            faces = self.face_analyzer.get(img)
            if not faces:
                print(f"⚠️  No face in {img_path.name}")
                continue

            emb = faces[0].normed_embedding
            self.known_embeddings.setdefault(iin, []).append(emb)
            print(f"✅ Registered IIN {iin} from {img_path.name}")

    def _padded_box(self, box: Any, frame: np.ndarray) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
        w, h = x2 - x1, y2 - y1
        pad_x = int(w * self.face_crop_pad)
        pad_y = int(h * self.face_crop_pad)
        fh, fw = frame.shape[:2]
        return (
            max(0, x1 - pad_x),
            max(0, y1 - pad_y),
            min(fw, x2 + pad_x),
            min(fh, y2 + pad_y),
        )

    def _face_crops(self, frame: np.ndarray, box: Any) -> list[np.ndarray]:
        x1, y1, x2, y2 = self._padded_box(box, frame)
        h = max(y2 - y1, 1)
        regions = [
            (y1, y1 + int(h * self.face_crop_head_ratio)),
            (y1, y1 + int(h * 0.72)),
            (y1, y2),
        ]
        crops: list[np.ndarray] = []
        for ry1, ry2 in regions:
            crop = frame[ry1:ry2, x1:x2]
            if crop.size == 0:
                continue
            ch, cw = crop.shape[:2]
            if ch < self.face_min_crop_px or cw < self.face_min_crop_px:
                scale = max(self.face_min_crop_px / ch, self.face_min_crop_px / cw)
                crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
            crops.append(crop)
        return crops

    def _largest_face(self, faces: list) -> Any:
        return max(
            faces,
            key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
        )

    def _match_iin(self, embedding: np.ndarray) -> tuple[str, float]:
        best_iin = "Unknown"
        best_sim = -1.0
        for iin, embeddings in self.known_embeddings.items():
            for known in embeddings:
                sim = float(np.dot(embedding, known))
                if sim > best_sim:
                    best_sim = sim
                    best_iin = iin
        if best_sim < self.face_threshold:
            return "Unknown", best_sim
        return best_iin, best_sim

    def _recognize_person(self, frame: np.ndarray, box: Any, track_id: int) -> tuple[str, float]:
        if not self.known_embeddings:
            return "Unknown", 0.0

        now = time.time()
        cached = self.identity_cache.get(track_id)
        if cached and now < cached[2]:
            return cached[0], cached[1]

        best_iin, best_sim = "Unknown", 0.0
        try:
            for crop in self._face_crops(frame, box):
                faces = self.face_analyzer.get(crop)
                if not faces:
                    continue
                face = self._largest_face(faces)
                iin, sim = self._match_iin(face.normed_embedding)
                if sim > best_sim:
                    best_sim, best_iin = sim, iin
                if iin != "Unknown":
                    break
        except Exception:
            pass

        self.identity_cache[track_id] = (
            best_iin,
            best_sim,
            now + self.face_interval,
        )
        return best_iin, best_sim

    def enroll_from_frame(self, frame: np.ndarray, iin: str) -> bool:
        if not self._last_valid_boxes:
            det_results = self.model_detect(frame, conf=self.conf_threshold, classes=[0], verbose=False)
            self._last_valid_boxes = self._get_valid_persons(det_results[0].boxes)

        if not self._last_valid_boxes:
            print("⚠️  Человек не найден в кадре — встаньте перед камерой")
            return False

        box = max(
            self._last_valid_boxes,
            key=lambda b: float((b.xyxy[0][2] - b.xyxy[0][0]) * (b.xyxy[0][3] - b.xyxy[0][1])),
        )

        folder = Path(self.known_faces_dir)
        folder.mkdir(parents=True, exist_ok=True)
        out_path = folder / f"{iin}.jpg"

        for crop in self._face_crops(frame, box):
            faces = self.face_analyzer.get(crop)
            if not faces:
                continue
            face = self._largest_face(faces)
            x1, y1, x2, y2 = map(int, face.bbox)
            face_img = crop[max(0, y1) : y2, max(0, x1) : x2]
            if face_img.size == 0:
                face_img = crop
            cv2.imwrite(str(out_path), face_img)
            self.known_embeddings.setdefault(iin, []).append(face.normed_embedding)
            self.identity_cache.clear()
            print(f"✅ Добавлен ИИН {iin} → {out_path}")
            return True

        print("⚠️  Лицо не найдено — смотрите прямо в камеру")
        return False

    def _prompt_new_iin(self) -> str | None:
        print("\n📷 Новый человек — введите ИИН в терминале и нажмите Enter:")
        try:
            iin = input("ИИН: ").strip()
        except EOFError:
            return None
        if not iin:
            print("⚠️  ИИН не введён")
            return None
        return iin

    def _is_valid_person(self, box):
        """Фильтр, чтобы рука не считалась человеком"""
        if int(box.cls) != 0:
            return False

        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        width = x2 - x1
        height = y2 - y1
        area = width * height

        if area < 2500 or width < 40 or height < 50:
            return False
        aspect = height / width if width > 0 else 0.0
        if aspect < 0.35 or aspect > 6.0:
            return False

        return True

    def _get_valid_persons(self, boxes) -> list[Any]:
        if boxes is None:
            return []
        valid = [box for box in boxes if self._is_valid_person(box)]
        if valid:
            return valid
        return [
            box for box in boxes
            if int(box.cls) == 0 and float(box.conf) >= self.conf_threshold
        ]

    def _summarize_objects(self, boxes) -> dict[str, int]:
        if boxes is None:
            return {}
        counts: dict[str, int] = {}
        names = self.model_detect.names
        for box in boxes:
            if float(box.conf) < self.conf_threshold:
                continue
            cls_id = int(box.cls)
            name = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else names[cls_id]
            counts[name] = counts.get(name, 0) + 1
        return counts

    def _format_object_list(self, counts: dict[str, int], limit: int = 6) -> str:
        if not counts:
            return "net"
        parts = [f"{name} x{n}" for name, n in sorted(counts.items(), key=lambda x: -x[1])[:limit]]
        if len(counts) > limit:
            parts.append("...")
        return ", ".join(parts)

    def calculate_motion(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        motion_level = 0
        if self.prev_frame is not None:
            frame_delta = cv2.absdiff(self.prev_frame, gray)
            thresh = cv2.threshold(frame_delta, 30, 255, cv2.THRESH_BINARY)[1]
            motion_level = np.sum(thresh) / 255
            self.motion_history.append(motion_level)

        self.prev_frame = gray.copy()
        return motion_level

    def detect_fight(self, pose_results):
        if not hasattr(pose_results[0], "keypoints") or pose_results[0].keypoints is None:
            return False, 0

        kpts = pose_results[0].keypoints
        if kpts.xy is None or len(kpts.xy) < 2:
            return False, 0

        current_kpts = kpts.xy.cpu().numpy()
        aggression = 0

        if self.prev_keypoints is not None and len(self.prev_keypoints) >= 2:
            try:
                for i in range(min(len(current_kpts), len(self.prev_keypoints))):
                    if current_kpts[i].shape[0] > 10 and self.prev_keypoints[i].shape[0] > 10:
                        wrist_disp = np.linalg.norm(current_kpts[i][9:11] - self.prev_keypoints[i][9:11])
                        if wrist_disp > 35:
                            aggression += 1

                for i in range(len(current_kpts)):
                    for j in range(i + 1, len(current_kpts)):
                        dist = np.linalg.norm(
                            np.mean(current_kpts[i], axis=0) - np.mean(current_kpts[j], axis=0)
                        )
                        if dist < 250:
                            aggression += 2
            except Exception:
                pass

        self.prev_keypoints = current_kpts.copy()
        fight_detected = aggression >= self.fight_threshold
        return fight_detected, aggression

    def _draw_person_labels(
        self,
        frame: np.ndarray,
        person_iins: list[tuple[Any, str, float]],
    ) -> None:
        for box, iin, sim in person_iins:
            label = f"ИИН: {iin}" if iin != "Unknown" else "ИИН: неизвестен"
            if self.debug_face:
                label = f"{label} ({sim:.2f})"

            color = (0, 255, 0) if iin != "Unknown" else (0, 200, 255)
            x1, y1, x2, _ = map(int, box.xyxy[0].cpu().numpy())
            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 12, 24)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                color,
                2,
            )
            cv2.rectangle(frame, (x1, y1), (x2, int(box.xyxy[0][3])), color, 2)

    def draw_info_panel(self, frame, info_dict):
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (520, 340), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.35, frame, 0.65, 0)

        y_offset = 40
        for key, value in info_dict.items():
            if key == "fight" and value:
                cv2.putText(
                    frame,
                    "FIGHT DETECTED!",
                    (20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (0, 0, 255),
                    3,
                )
                y_offset += 45
            else:
                cv2.putText(
                    frame,
                    f"{key}: {value}",
                    (20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 255, 0),
                    2,
                )
                y_offset += 32
        return frame

    def process_frame(self, frame):
        self.frame_idx += 1
        track_kwargs: dict[str, Any] = {
            "persist": True,
            "tracker": "bytetrack.yaml",
            "conf": self.conf_threshold,
            "imgsz": self.imgsz,
            "verbose": False,
        }
        if not self.detect_all_objects:
            track_kwargs["classes"] = [0]

        det_results = self.model_detect.track(frame, **track_kwargs)
        annotated = det_results[0].plot()

        boxes = det_results[0].boxes
        object_counts = self._summarize_objects(boxes)
        valid_persons = self._get_valid_persons(boxes)
        self._last_valid_boxes = valid_persons
        person_count = len(valid_persons)

        # Face recognition is heavy — only on largest N people in frame
        face_targets = sorted(
            valid_persons,
            key=lambda b: float((b.xyxy[0][2] - b.xyxy[0][0]) * (b.xyxy[0][3] - b.xyxy[0][1])),
            reverse=True,
        )[: self.max_faces]
        face_ids = {
            int(box.id.item()) if box.id is not None else idx + 1
            for idx, box in enumerate(face_targets)
        }

        person_iins: list[tuple[Any, str, float]] = []
        for idx, box in enumerate(valid_persons):
            track_id = int(box.id.item()) if box.id is not None else idx + 1
            if track_id in face_ids:
                iin, sim = self._recognize_person(frame, box, track_id)
            else:
                cached = self.identity_cache.get(track_id)
                iin, sim = (cached[0], cached[1]) if cached else ("Unknown", 0.0)
            person_iins.append((box, iin, sim))

        motion_level = self.calculate_motion(frame)
        if self.frame_idx % self.pose_every == 0:
            pose_results = self.model_pose(
                frame, conf=self.conf_threshold, imgsz=self.imgsz, verbose=False
            )
            fight_detected, aggression = self.detect_fight(pose_results)
            self._last_fight = fight_detected
            self._last_aggression = aggression
        else:
            fight_detected = self._last_fight
            aggression = self._last_aggression

        self.fps_counter.append(1 / (time.time() - self.prev_time))
        self.prev_time = time.time()
        fps = int(np.mean(self.fps_counter))

        known_iins = [iin for _, iin, _ in person_iins if iin != "Unknown"]
        info_dict = {
            "People": person_count,
            "Objects": self._format_object_list(object_counts),
            "Motion": f"{int(motion_level)} px",
            "FPS": fps if self.show_fps else "N/A",
        }
        if known_iins:
            info_dict["ИИН"] = ", ".join(known_iins)
        elif person_count > 0:
            info_dict["ИИН"] = "неизвестен"
        if aggression > 0:
            info_dict["Aggression"] = aggression
        if fight_detected:
            info_dict["fight"] = True

        annotated = self.draw_info_panel(annotated, info_dict)
        self._draw_person_labels(annotated, person_iins)

        if person_count == 0 and not object_counts:
            cv2.putText(
                annotated,
                "Nichego ne naideno - pokazhi cheloveka ili predmet",
                (20, annotated.shape[0] - 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 165, 255),
                2,
            )

        if fight_detected:
            cv2.putText(
                annotated,
                "FIGHT!",
                (20, 200),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.8,
                (0, 0, 255),
                5,
            )
        elif aggression > 0:
            cv2.putText(
                annotated,
                f"Aggression: {aggression}",
                (20, 200),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 165, 255),
                2,
            )

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(
            annotated,
            timestamp,
            (annotated.shape[1] - 300, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
        )

        return annotated

    def run(self):
        source: str | int = self.source
        if isinstance(source, str) and source.isdigit():
            source = int(source)

        stream = isinstance(source, str) and is_stream_url(source)
        print(f"🚀 Starting video capture from: {mask_source(source)}")
        if stream:
            print("📡 RTSP mode: TCP, low buffer, skip old frames")

        cap = open_video_capture(source)

        if not cap.isOpened():
            if isinstance(source, int):
                print(
                    f"❌ Cannot open camera {source}. macOS: System Settings → "
                    "Privacy & Security → Camera → enable Terminal or Cursor, "
                    "then restart and run again."
                )
            else:
                print(f"❌ Cannot open stream: {mask_source(source)}")
                print("   Проверьте: IP, логин/пароль, RTSP включён, порт 554, VLC открывает поток")
            return

        if isinstance(source, int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        ret, frame = read_camera_frame(cap, is_stream=stream)
        if ret and frame is not None:
            if self.save_output:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"output_{timestamp}.mp4"
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                h, w = frame.shape[:2]
                self.writer = cv2.VideoWriter(filename, fourcc, 30, (w, h))
                print(f"📹 Recording to: {filename}")
        else:
            if stream:
                print(f"❌ Поток открылся, но кадры не приходят: {mask_source(source)}")
                print("   Попробуйте Channels/101 или /102, проверьте пароль (@ → %40)")
            else:
                print(
                    "❌ Камера не отдаёт кадры. macOS: Системные настройки → "
                    "Конфиденциальность → Камера → включите Terminal/Cursor, "
                    "закройте Zoom/FaceTime и перезапустите."
                )
            cap.release()
            return

        print("✅ Запущено. Q=выход, S=скриншот, E=добавить нового человека")

        stream_failures = 0
        try:
            while True:
                ret, frame = read_latest_frame(cap, is_stream=stream)
                if not ret or frame is None:
                    ret, frame = read_camera_frame(cap, warmup=10, is_stream=stream)
                if not ret or frame is None:
                    stream_failures += 1
                    if stream and stream_failures < 30:
                        print("⚠️ Потерян кадр, переподключение...")
                        cap.release()
                        time.sleep(1)
                        cap = open_video_capture(source)
                        continue
                    print("⚠️ Видеопоток остановлен")
                    break
                stream_failures = 0

                annotated_frame = self.process_frame(frame)

                if self.writer:
                    self.writer.write(annotated_frame)

                cv2.imshow("Advanced Detection System", annotated_frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("s"):
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = f"screenshot_{timestamp}.jpg"
                    cv2.imwrite(filename, annotated_frame)
                    print(f"📸 Screenshot saved: {filename}")
                if key == ord("e"):
                    iin = self.enroll_iin or self._prompt_new_iin()
                    if iin:
                        self.enroll_from_frame(frame, iin)
        except KeyboardInterrupt:
            print("\n🛑 Interrupted by user")
        finally:
            if self.writer:
                self.writer.release()
            cap.release()
            cv2.destroyAllWindows()
            print("✅ Cleanup complete")


def main():
    parser = argparse.ArgumentParser(
        description="Advanced Real-Time Detection System",
        epilog=(
            "Примеры:\n"
            "  Веб-камера:  python detection_system.py --source 0\n"
            "  IP-камера:   python detection_system.py --source "
            '"rtsp://admin:PASS@192.168.1.40:554/Streaming/Channels/102"\n'
            "  (@ в пароле → %40, например Merke2026%40)"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="0=webcam, или RTSP URL (rtsp://user:pass@IP:554/Streaming/Channels/102)",
    )
    parser.add_argument("--det-model", type=str, default="yolo11n.pt", help="Detection model")
    parser.add_argument("--pose-model", type=str, default="yolo11n-pose.pt", help="Pose model")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold (0.35 better for phone/small objects)")
    parser.add_argument("--save", action="store_true", help="Save output video")
    parser.add_argument("--no-fps", action="store_true", help="Hide FPS counter")
    parser.add_argument(
        "--people-only",
        action="store_true",
        help="Detect only people (no phone, laptop, etc.)",
    )
    parser.add_argument(
        "--fight-threshold",
        type=int,
        default=3,
        help="Aggression score to trigger FIGHT",
    )
    perf = parser.add_argument_group("performance (RTSP lag fix)")
    perf.add_argument("--imgsz", type=int, default=480, help="YOLO size (480=fast, 640=accurate)")
    perf.add_argument("--pose-every", type=int, default=2, help="Run pose/fight every N frames")
    perf.add_argument("--max-faces", type=int, default=3, help="Max people for IIN recognition per frame")

    face = parser.add_argument_group("face recognition (IIN)")
    face.add_argument("--faces-dir", default="known_faces", help="Reference photos directory")
    face.add_argument(
        "--face-threshold",
        type=float,
        default=0.35,
        help="Порог схожести лица (ниже = легче распознать)",
    )
    face.add_argument("--face-interval", type=float, default=1.0, help="Cache face result (seconds)")
    face.add_argument("--debug-face", action="store_true", help="Show similarity scores on screen")
    face.add_argument("--enroll-iin", metavar="IIN", help="Press E to save face from webcam")
    face.add_argument(
        "--face-provider",
        choices=["auto", "coreml", "cpu"],
        default="auto",
        help="ONNX runtime for InsightFace",
    )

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
        imgsz=args.imgsz,
        pose_every=args.pose_every,
        max_faces=args.max_faces,
    )

    system.run()


if __name__ == "__main__":
    main()
