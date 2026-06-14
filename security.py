#!/usr/bin/env python3
from __future__ import annotations

"""
College Security System v3.0
Person tracking, face recognition (IIN), motion & fight detection.
"""

import argparse
import logging
import time
import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from collections import deque
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO
from insightface.app import FaceAnalysis

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class Config:
    model: str = "yolo11n-pose.pt"
    imgsz: int = 640
    conf_threshold: float = 0.5
    person_conf: float = 0.6
    tracker: str = "bytetrack.yaml"

    motion_blur: int = 21
    motion_thresh: int = 30
    motion_log_threshold: float = 5000.0

    fight_wrist_speed: float = 120.0  # px/s (normalized)
    fight_close_dist: float = 350.0  # min px between people (also scaled by frame size)
    fight_close_ratio: float = 0.20  # fraction of frame diagonal for "close"
    fight_aggression_trigger: float = 2.5  # smoothed score; 5.0 = only violent motion
    fight_smooth_frames: int = 8
    fight_min_people: int = 2  # FIGHT only if at least this many people in frame

    face_sim_threshold: float = 0.38
    face_crop_head_ratio: float = 0.55
    face_crop_pad: float = 0.12
    face_recognize_interval: float = 0.5
    face_min_crop_px: int = 64
    debug_face: bool = False

    roi_path: str | None = None
    log_path: str = "events.csv"
    known_faces_dir: str = "known_faces"
    log_heartbeat_sec: float = 30.0

    display_width: int = 1280
    display_height: int = 720

    face_provider: str = "auto"  # auto | coreml | cpu
    enroll_iin: str | None = None  # press E to save face from camera


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def list_onnx_providers() -> list[str]:
    try:
        import onnxruntime as ort

        return ort.get_available_providers()
    except Exception:
        return []


def resolve_face_providers(mode: str = "auto") -> tuple[list[str], str]:
    """
    mode: auto | coreml | cpu
    Returns (provider list for InsightFace, human-readable label).
    """
    available = list_onnx_providers()
    mode = mode.lower().strip()

    if mode == "cpu":
        return ["CPUExecutionProvider"], "CPU"

    if mode == "coreml":
        if "CoreMLExecutionProvider" in available:
            return ["CoreMLExecutionProvider", "CPUExecutionProvider"], "CoreML"
        logger.warning(
            "CoreML requested but not available. Install: pip install onnxruntime. "
            "Available: %s",
            available,
        )
        return ["CPUExecutionProvider"], "CPU (CoreML unavailable)"

    # auto — prefer CoreML on Apple Silicon / macOS
    if "CoreMLExecutionProvider" in available:
        return ["CoreMLExecutionProvider", "CPUExecutionProvider"], "CoreML (auto)"

    return ["CPUExecutionProvider"], "CPU (auto)"


# ---------------------------------------------------------------------------
# Event logging (significant events only)
# ---------------------------------------------------------------------------

class EventLogger:
    HEADERS = [
        "timestamp",
        "event",
        "people",
        "motion",
        "aggression",
        "fight",
        "identities",
        "message",
    ]

    def __init__(
        self,
        log_path: str,
        heartbeat_sec: float = 30.0,
        motion_threshold: float = 5000.0,
    ):
        self.log_path = Path(log_path)
        self.heartbeat_sec = heartbeat_sec
        self.motion_threshold = motion_threshold
        self._last_heartbeat = 0.0
        self._last_state: tuple | None = None

        if not self.log_path.exists():
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(self.HEADERS)

    def _write(
        self,
        event: str,
        people: int,
        motion: float,
        aggression: float,
        fight: bool,
        identities: str,
        message: str = "",
    ) -> None:
        with open(self.log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [
                    datetime.now().isoformat(),
                    event,
                    people,
                    int(motion),
                    round(aggression, 2),
                    int(fight),
                    identities,
                    message,
                ]
            )

    def maybe_log(
        self,
        people: int,
        motion: float,
        aggression: float,
        fight: bool,
        identities: dict[int, str],
        *,
        force_fight: bool = False,
    ) -> None:
        id_str = ";".join(f"{tid}:{iin}" for tid, iin in sorted(identities.items()))
        state = (people, int(motion // 500), round(aggression, 1), fight, id_str)

        now = time.time()
        reasons: list[str] = []

        if force_fight or fight:
            reasons.append("fight")
        if self._last_state is None or self._last_state[0] != people:
            reasons.append("people_change")
        if self._last_state is None or self._last_state[3] != fight:
            if "fight" not in reasons and fight:
                reasons.append("fight_on")
        if self._last_state is None or self._last_state[4] != id_str:
            reasons.append("identity_change")
        if motion >= self.motion_threshold and (
            self._last_state is None or motion > self._last_state[1] * 500 + 2000
        ):
            reasons.append("high_motion")
        if aggression >= 3 and (self._last_state is None or aggression > self._last_state[2] + 1.5):
            reasons.append("aggression_spike")

        if reasons:
            self._write(
                "|".join(reasons),
                people,
                motion,
                aggression,
                fight,
                id_str,
            )
            self._last_state = state
        elif now - self._last_heartbeat >= self.heartbeat_sec:
            self._write("heartbeat", people, motion, aggression, fight, id_str)
            self._last_heartbeat = now
            self._last_state = state


# ---------------------------------------------------------------------------
# Detection pipeline
# ---------------------------------------------------------------------------

class DetectionSystem:
    def __init__(self, source: str | int, cfg: Config, event_logger: EventLogger):
        self.cfg = cfg
        self.source = source
        self.event_logger = event_logger

        self.roi_mask: np.ndarray | None = None
        if cfg.roi_path:
            self._load_roi(cfg.roi_path)

        logger.info("Loading YOLO %s...", cfg.model)
        self.model = YOLO(cfg.model)
        self.model(
            np.zeros((cfg.imgsz, cfg.imgsz, 3), dtype=np.uint8),
            imgsz=cfg.imgsz,
            verbose=False,
        )

        providers, self.face_backend = resolve_face_providers(cfg.face_provider)
        logger.info("InsightFace backend: %s | onnx providers: %s", self.face_backend, providers)
        self.face_analyzer = FaceAnalysis(name="buffalo_l", providers=providers)
        self.face_analyzer.prepare(ctx_id=0, det_size=(640, 640))

        self.known_embeddings: dict[str, list[np.ndarray]] = {}
        self._load_known_faces()

        self.prev_frame_gray: np.ndarray | None = None
        self.prev_keypoints: dict[int, np.ndarray] = {}
        self.prev_kpt_time: dict[int, float] = {}
        self.aggression_history: deque[float] = deque(maxlen=cfg.fight_smooth_frames)

        # track_id -> (iin, similarity, cache_expire_time) — only for successful matches
        self.identity_cache: dict[int, tuple[str, float, float]] = {}
        self._verify_known_faces()
        self.last_frame_time = time.time()

        self.fps_counter: deque[float] = deque(maxlen=30)
        self.prev_time = time.time()

        self._last_frame: np.ndarray | None = None
        self._last_valid_boxes: list[Any] = []
        self._last_no_person_log = 0.0
        self._last_min_pair_dist = 0.0

        if self.known_embeddings:
            logger.info("Loaded IINs: %s", ", ".join(sorted(self.known_embeddings)))
        else:
            logger.warning(
                "No faces in '%s' — add photos or run with --enroll-iin YOUR_IIN and press E",
                cfg.known_faces_dir,
            )
        if cfg.enroll_iin:
            logger.info("Enroll mode: press E to save face as %s.jpg", cfg.enroll_iin)

    def _load_roi(self, path: str) -> None:
        p = Path(path)
        if not p.exists():
            logger.warning("ROI mask not found: %s", p)
            return
        mask = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            logger.warning("Cannot read ROI mask: %s", p)
            return
        self.roi_mask = mask
        logger.info("ROI mask loaded: %s", p)

    def _load_known_faces(self) -> None:
        folder = Path(self.cfg.known_faces_dir)
        if not folder.exists():
            logger.warning("Known faces folder missing: %s", folder)
            return

        for img_path in sorted(folder.glob("*.*")):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue

            # 920312345678.jpg or 920312345678_front.jpg -> IIN 920312345678
            stem = img_path.stem
            iin = stem.split("_")[0] if "_" in stem else stem

            img = cv2.imread(str(img_path))
            if img is None:
                logger.error("Cannot read image: %s", img_path.name)
                continue

            try:
                faces = self.face_analyzer.get(img)
                if not faces:
                    logger.warning("No face in %s", img_path.name)
                    continue
                emb = faces[0].normed_embedding
                self.known_embeddings.setdefault(iin, []).append(emb)
                logger.info("Registered IIN %s from %s", iin, img_path.name)
            except Exception as e:
                logger.error("Failed %s: %s", img_path.name, e)

        total = sum(len(v) for v in self.known_embeddings.values())
        logger.info("Loaded %d embedding(s) for %d person(s)", total, len(self.known_embeddings))

    def _verify_known_faces(self) -> None:
        """Log match scores at startup so threshold can be tuned."""
        if not self.known_embeddings:
            return
        logger.info("Face match threshold: %.2f (use --face-threshold to tune)", self.cfg.face_sim_threshold)
        for iin, embeddings in self.known_embeddings.items():
            if len(embeddings) < 2:
                continue
            sim = float(np.dot(embeddings[0], embeddings[1]))
            logger.info("  %s: consistency between photos = %.3f", iin, sim)

    def _apply_roi(self, frame: np.ndarray) -> np.ndarray:
        if self.roi_mask is None:
            return frame
        if self.roi_mask.shape[:2] != frame.shape[:2]:
            mask = cv2.resize(self.roi_mask, (frame.shape[1], frame.shape[0]))
        else:
            mask = self.roi_mask
        return cv2.bitwise_and(frame, frame, mask=mask)

    def _padded_box(self, box: Any, frame: np.ndarray) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
        w, h = x2 - x1, y2 - y1
        pad_x = int(w * self.cfg.face_crop_pad)
        pad_y = int(h * self.cfg.face_crop_pad)
        fh, fw = frame.shape[:2]
        return (
            max(0, x1 - pad_x),
            max(0, y1 - pad_y),
            min(fw, x2 + pad_x),
            min(fh, y2 + pad_y),
        )

    def _face_crops(self, frame: np.ndarray, box: Any) -> list[np.ndarray]:
        """Several crops: head, upper body, full box — improves webcam matching."""
        x1, y1, x2, y2 = self._padded_box(box, frame)
        h = max(y2 - y1, 1)
        regions = [
            (y1, y1 + int(h * self.cfg.face_crop_head_ratio)),
            (y1, y1 + int(h * 0.72)),
            (y1, y2),
        ]
        crops: list[np.ndarray] = []
        for ry1, ry2 in regions:
            crop = frame[ry1:ry2, x1:x2]
            if crop.size == 0:
                continue
            ch, cw = crop.shape[:2]
            if ch < self.cfg.face_min_crop_px or cw < self.cfg.face_min_crop_px:
                scale = max(self.cfg.face_min_crop_px / ch, self.cfg.face_min_crop_px / cw)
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
        if best_sim < self.cfg.face_sim_threshold:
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
        except Exception as e:
            logger.debug("Face recognition failed track %s: %s", track_id, e)

        if self.cfg.debug_face or (best_iin == "Unknown" and best_sim > 0.25):
            logger.info(
                "Track %s → %s (sim=%.3f, need≥%.2f)",
                track_id,
                best_iin,
                best_sim,
                self.cfg.face_sim_threshold,
            )

        if best_iin != "Unknown":
            self.identity_cache[track_id] = (
                best_iin,
                best_sim,
                now + self.cfg.face_recognize_interval,
            )

        return best_iin, best_sim

    def enroll_from_frame(self, frame: np.ndarray, iin: str) -> bool:
        """Save face from current frame into known_faces/{iin}.jpg and reload."""
        if not self._last_valid_boxes:
            logger.warning("Enroll failed: no person in frame. Stand in front of the camera.")
            return False

        box = max(
            self._last_valid_boxes,
            key=lambda b: float((b.xyxy[0][2] - b.xyxy[0][0]) * (b.xyxy[0][3] - b.xyxy[0][1])),
        )

        folder = Path(self.cfg.known_faces_dir)
        folder.mkdir(parents=True, exist_ok=True)
        out_path = folder / f"{iin}.jpg"

        saved = False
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
            emb = face.normed_embedding
            self.known_embeddings[iin] = [emb]
            self.identity_cache.clear()
            logger.info("Enrolled IIN %s → %s", iin, out_path)
            saved = True
            break

        if not saved:
            logger.warning("Enroll failed: face not found. Look straight at the camera.")
        return saved

    def _is_valid_person(self, box: Any) -> bool:
        """Accept standing and seated/close-up poses (webcam head-and-shoulders)."""
        if int(box.cls) != 0 or float(box.conf) < self.cfg.person_conf:
            return False
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        w, h = x2 - x1, y2 - y1
        area = w * h
        if area < 2500 or w < 40 or h < 50:
            return False
        aspect = h / w if w > 0 else 0.0
        # Close webcam: box is often wider than tall (aspect 0.5–0.9)
        if aspect < 0.35 or aspect > 6.0:
            return False
        return True

    def _valid_tracked_indices(self, results: Any) -> list[int]:
        if not results or results[0].boxes is None:
            return []
        boxes = results[0].boxes
        ids = boxes.id
        if ids is None:
            return []

        indices = [i for i, box in enumerate(boxes) if self._is_valid_person(box)]

        # Fallback: YOLO sees person but strict geometry failed (common at a desk)
        if not indices:
            for i, box in enumerate(boxes):
                if int(box.cls) == 0 and float(box.conf) >= self.cfg.conf_threshold:
                    indices.append(i)
        return indices

    def _calculate_motion(self, frame: np.ndarray) -> float:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (self.cfg.motion_blur, self.cfg.motion_blur), 0)
        motion = 0.0
        if self.prev_frame_gray is not None:
            delta = cv2.absdiff(self.prev_frame_gray, gray)
            thresh = cv2.threshold(delta, self.cfg.motion_thresh, 255, cv2.THRESH_BINARY)[1]
            if self.roi_mask is not None:
                mask = self.roi_mask
                if mask.shape != thresh.shape:
                    mask = cv2.resize(mask, (thresh.shape[1], thresh.shape[0]))
                motion = float(np.sum(cv2.bitwise_and(thresh, thresh, mask=mask)) / 255.0)
            else:
                motion = float(np.sum(thresh) / 255.0)
        self.prev_frame_gray = gray
        return motion

    def _body_center(self, kpts: np.ndarray) -> np.ndarray | None:
        """Torso center from shoulders (more stable than mean of all points)."""
        if len(kpts) <= 6:
            return np.mean(kpts, axis=0)
        if np.any(kpts[5]) and np.any(kpts[6]):
            return (kpts[5] + kpts[6]) / 2.0
        return np.mean(kpts, axis=0)

    def _close_distance_limit(self, frame: np.ndarray) -> float:
        h, w = frame.shape[:2]
        diagonal = (w * w + h * h) ** 0.5
        return max(self.cfg.fight_close_dist, diagonal * self.cfg.fight_close_ratio)

    def _detect_fight(
        self,
        frame: np.ndarray,
        results: Any,
        valid_indices: list[int],
        people_count: int,
    ) -> tuple[bool, float, float, float]:
        """
        Returns: fight_flag, smoothed_aggression, frame_aggression, min_pair_distance_px
        """
        if people_count < self.cfg.fight_min_people or not valid_indices or not results[0].keypoints:
            self.aggression_history.append(0.0)
            self._last_min_pair_dist = 0.0
            return False, 0.0, 0.0, 0.0

        kpts = results[0].keypoints.xy.cpu().numpy()
        ids = results[0].boxes.id.cpu().numpy().astype(int)
        now = time.time()
        frame_dt = max(now - self.last_frame_time, 1e-3)
        self.last_frame_time = now
        close_limit = self._close_distance_limit(frame)

        track_ids = [int(ids[i]) for i in valid_indices if i < len(ids)]
        keypoints = [kpts[i] for i in valid_indices if i < len(kpts)]

        aggression = 0.0
        min_pair_dist = float("inf")

        for idx, (track_id, curr) in enumerate(zip(track_ids, keypoints)):
            if track_id in self.prev_keypoints:
                prev = self.prev_keypoints[track_id]
                dt = max(now - self.prev_kpt_time.get(track_id, now - frame_dt), 1e-3)
                if len(prev) > 10 and len(curr) > 10:
                    disp = np.linalg.norm(curr[9:11] - prev[9:11])
                    speed = disp / dt
                    if speed > self.cfg.fight_wrist_speed:
                        aggression += 1.0
            self.prev_keypoints[track_id] = curr.copy()
            self.prev_kpt_time[track_id] = now

            center_i = self._body_center(curr)
            if center_i is None:
                continue
            for j in range(idx + 1, len(keypoints)):
                center_j = self._body_center(keypoints[j])
                if center_j is None:
                    continue
                dist = float(np.linalg.norm(center_i - center_j))
                min_pair_dist = min(min_pair_dist, dist)
                if dist < close_limit:
                    aggression += 2.0
                elif dist < close_limit * 1.35:
                    aggression += 0.5

        if min_pair_dist == float("inf"):
            min_pair_dist = 0.0
        self._last_min_pair_dist = min_pair_dist

        active = set(track_ids)
        for tid in list(self.prev_keypoints.keys()):
            if tid not in active:
                del self.prev_keypoints[tid]
                self.prev_kpt_time.pop(tid, None)
                self.identity_cache.pop(tid, None)

        self.aggression_history.append(aggression)
        smoothed = float(np.mean(self.aggression_history))
        fight = smoothed >= self.cfg.fight_aggression_trigger
        return fight, smoothed, aggression, min_pair_dist

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        frame = self._apply_roi(frame)

        results = self.model.track(
            frame,
            persist=True,
            tracker=self.cfg.tracker,
            conf=self.cfg.conf_threshold,
            classes=[0],
            imgsz=self.cfg.imgsz,
            verbose=False,
        )

        valid_indices = self._valid_tracked_indices(results)
        boxes = results[0].boxes
        valid_boxes = [boxes[i] for i in valid_indices] if boxes is not None else []
        people_count = len(valid_boxes)

        motion = self._calculate_motion(frame)
        fight, aggression, raw_agg, pair_dist = self._detect_fight(
            frame, results, valid_indices, people_count
        )

        now = time.time()
        self.fps_counter.append(1.0 / (now - self.prev_time + 1e-6))
        self.prev_time = now
        fps = int(np.mean(self.fps_counter))

        annotated = results[0].plot()
        overlay = annotated.copy()
        cv2.rectangle(overlay, (10, 10), (520, 360), (0, 0, 0), -1)
        annotated = cv2.addWeighted(overlay, 0.45, annotated, 0.55, 0)

        identities: dict[int, str] = {}
        y = 28
        model_short = Path(self.cfg.model).stem
        cv2.putText(
            annotated,
            f"{model_short} @{self.cfg.imgsz} | {self.face_backend}",
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (180, 180, 180),
            1,
        )
        y = 48
        cv2.putText(
            annotated,
            f"People: {people_count}",
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 255, 0),
            2,
        )
        y += 35
        cv2.putText(
            annotated,
            f"Motion: {int(motion)} px",
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 255, 0),
            2,
        )
        y += 35
        cv2.putText(
            annotated,
            f"FPS: {fps}",
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 255, 0),
            2,
        )
        y += 35

        for box in valid_boxes:
            track_id = int(box.id.item()) if box.id is not None else -1
            if track_id >= 0:
                iin, sim = self._recognize_person(frame, box, track_id)
                identities[track_id] = iin
            else:
                iin, sim = "Unknown", 0.0
            if self.cfg.debug_face or iin == "Unknown":
                label = f"id:{track_id} | {iin} ({sim:.2f})"
            else:
                label = f"id:{track_id} | {iin}"
            color = (0, 255, 0) if iin != "Unknown" else (200, 200, 200)
            bx = int(box.xyxy[0][0])
            by = int(box.xyxy[0][1]) - 10
            cv2.putText(
                annotated,
                label,
                (bx, max(by, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                color,
                2,
            )

        close_lim = self._close_distance_limit(frame)
        aggr_color = (0, 0, 255) if fight else (0, 165, 255)
        cv2.putText(
            annotated,
            f"Aggression: {aggression:.1f}/{self.cfg.fight_aggression_trigger:.1f} "
            f"(raw {raw_agg:.0f}, smooth {self.cfg.fight_smooth_frames})",
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            aggr_color,
            2,
        )
        y += 28
        if people_count >= self.cfg.fight_min_people and pair_dist > 0:
            dist_note = "CLOSE" if pair_dist < close_lim else "far"
            cv2.putText(
                annotated,
                f"Pair dist: {int(pair_dist)}px ({dist_note}, need <{int(close_lim)})",
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 200, 255) if dist_note == "far" else (0, 255, 0),
                1,
            )
            y += 24
        elif people_count < self.cfg.fight_min_people:
            cv2.putText(
                annotated,
                f"Fight needs >={self.cfg.fight_min_people} people (now {people_count})",
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 200, 255),
                1,
            )
            y += 24
        if fight:
            cv2.putText(
                annotated,
                "FIGHT DETECTED",
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (0, 0, 255),
                4,
            )

        self._last_frame = frame
        self._last_valid_boxes = valid_boxes

        if self.cfg.debug_face and people_count == 0:
            t = time.time()
            if t - self._last_no_person_log >= 3.0:
                logger.info(
                    "No person detected — stand in frame (full upper body), face the camera"
                )
                self._last_no_person_log = t

        self.event_logger.maybe_log(
            people_count,
            motion,
            aggression,
            fight,
            identities,
            force_fight=fight,
        )
        return annotated

    def run(self) -> None:
        source: str | int = self.source
        if isinstance(source, str) and source.isdigit():
            source = int(source)

        logger.info("Starting source: %s", source)
        cap = open_video_capture(source, self.cfg.display_width, self.cfg.display_height)

        if not cap.isOpened():
            if isinstance(source, int):
                logger.error(
                    "Cannot open camera %s. macOS: System Settings → Privacy & Security → "
                    "Camera → enable Terminal or Cursor, then restart and run again.",
                    source,
                )
            else:
                logger.error("Cannot open video source: %s", source)
            return

        logger.info(
            "Running v3.0 | model=%s imgsz=%s | face=%s | fight_smooth=%d frames | fight_thr=%.1f",
            self.cfg.model,
            self.cfg.imgsz,
            self.face_backend,
            self.cfg.fight_smooth_frames,
            self.cfg.fight_aggression_trigger,
        )
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    logger.warning("End of stream or read failure")
                    break
                result = self.process_frame(frame)
                cv2.imshow("College Security System v3.0", result)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("s"):
                    fname = f"screenshot_{datetime.now():%Y%m%d_%H%M%S}.jpg"
                    cv2.imwrite(fname, result)
                    logger.info("Screenshot saved: %s", fname)
                if key == ord("e"):
                    iin = self.cfg.enroll_iin
                    if not iin:
                        logger.warning(
                            "Specify your IIN: python security.py --enroll-iin 920312345678 then press E"
                        )
                    elif self._last_frame is not None:
                        self.enroll_from_frame(self._last_frame, iin)
        except KeyboardInterrupt:
            logger.info("Stopped by user")
        finally:
            cap.release()
            cv2.destroyAllWindows()
            logger.info("Shutdown complete")


def open_video_capture(
    source: str | int,
    width: int,
    height: int,
) -> cv2.VideoCapture:
    """Open camera with AVFoundation on macOS (more reliable than default)."""
    if isinstance(source, int):
        cap = cv2.VideoCapture(source, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            cap = cv2.VideoCapture(source)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        return cap
    return cv2.VideoCapture(source)


def build_config(args: argparse.Namespace) -> Config:
    return Config(
        model=args.model,
        imgsz=args.imgsz,
        conf_threshold=args.conf,
        person_conf=args.person_conf,
        roi_path=args.roi,
        log_path=args.log,
        known_faces_dir=args.faces_dir,
        face_sim_threshold=args.face_threshold,
        face_recognize_interval=args.face_interval,
        face_provider=args.face_provider,
        debug_face=args.debug_face,
        enroll_iin=args.enroll_iin,
        fight_aggression_trigger=args.fight_threshold,
        fight_smooth_frames=args.fight_smooth,
        fight_wrist_speed=args.fight_wrist_speed,
        fight_close_dist=args.fight_close_dist,
        fight_close_ratio=args.fight_close_ratio,
        fight_min_people=args.fight_min_people,
        log_heartbeat_sec=args.heartbeat,
        display_width=args.width,
        display_height=args.height,
    )


def print_startup_banner(cfg: Config, face_backend: str) -> None:
    print()
    print("=" * 56)
    print("  College Security System v3.0")
    print("=" * 56)
    print(f"  YOLO model     : {cfg.model}")
    print(f"  Inference size : {cfg.imgsz}px")
    print(f"  Face backend   : {face_backend}")
    print(f"  Face threshold : {cfg.face_sim_threshold}")
    print(f"  Fight smooth   : {cfg.fight_smooth_frames} frames")
    print(f"  Fight threshold: {cfg.fight_aggression_trigger} (smoothed)")
    print(f"  Fight min people: {cfg.fight_min_people}")
    print(f"  Wrist speed    : {cfg.fight_wrist_speed} px/s")
    print(f"  Close distance : {cfg.fight_close_dist} px (+ {cfg.fight_close_ratio:.0%} of frame)")
    print("=" * 56)
    if cfg.enroll_iin:
        print(f"  Keys: Q = quit, S = screenshot, E = enroll face as {cfg.enroll_iin}")
    else:
        print("  Keys: Q = quit, S = screenshot, E = enroll (needs --enroll-iin)")
    print("=" * 56)
    print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="College Security System v3.0",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--source", default="0", help="Camera index, file path, or RTSP URL")

    perf = parser.add_argument_group("performance (YOLO)")
    perf.add_argument("--model", default="yolo11n-pose.pt", help="YOLO pose weights (n=fast, m=accurate)")
    perf.add_argument("--imgsz", type=int, default=640, help="YOLO inference size in pixels")

    detect = parser.add_argument_group("detection")
    detect.add_argument("--conf", type=float, default=0.5, help="YOLO confidence threshold")
    detect.add_argument("--person-conf", type=float, default=0.6, help="Extra filter for person boxes")
    detect.add_argument("--roi", help="Grayscale ROI mask path (white = active area)")

    face = parser.add_argument_group("face recognition (InsightFace)")
    face.add_argument("--faces-dir", default="known_faces", help="Reference photos directory")
    face.add_argument(
        "--face-threshold",
        type=float,
        default=0.38,
        help="Cosine similarity (lower=easier match; try 0.32-0.45)",
    )
    face.add_argument("--face-interval", type=float, default=0.5, help="Seconds to cache a successful match")
    face.add_argument(
        "--debug-face",
        action="store_true",
        help="Log similarity scores; show (0.XX) on screen when Unknown",
    )
    face.add_argument(
        "--enroll-iin",
        metavar="IIN",
        help="Your IIN: press E during run to save face from webcam to known_faces/",
    )
    face.add_argument(
        "--face-provider",
        choices=["auto", "coreml", "cpu"],
        default="auto",
        help="ONNX runtime: auto=CoreML on Mac if available, else CPU",
    )

    fight = parser.add_argument_group("fight detection")
    fight.add_argument(
        "--fight-threshold",
        type=float,
        default=2.5,
        help="Smoothed aggression for FIGHT (2.5=two close; 5.0=violent)",
    )
    fight.add_argument("--fight-smooth", type=int, default=8, help="Moving average window (frames)")
    fight.add_argument("--fight-min-people", type=int, default=2, help="Minimum people for fight detection")
    fight.add_argument("--fight-wrist-speed", type=float, default=120.0, help="Wrist speed threshold (px/s)")
    fight.add_argument(
        "--fight-close-dist",
        type=float,
        default=350.0,
        help="Min px distance for 'close' (also uses --fight-close-ratio)",
    )
    fight.add_argument(
        "--fight-close-ratio",
        type=float,
        default=0.20,
        help="Close distance as fraction of frame diagonal (wide room shots)",
    )

    other = parser.add_argument_group("logging & display")
    other.add_argument("--log", default="events.csv", help="Event CSV path")
    other.add_argument("--heartbeat", type=float, default=30.0, help="Heartbeat log interval (seconds)")
    other.add_argument("--width", type=int, default=1280, help="Camera capture width")
    other.add_argument("--height", type=int, default=720, help="Camera capture height")
    other.add_argument(
        "--list-providers",
        action="store_true",
        help="Print ONNX providers and exit (check CoreML support)",
    )

    args = parser.parse_args()

    if args.list_providers:
        providers = list_onnx_providers()
        print("ONNX Runtime available providers:")
        for p in providers:
            mark = " <-- used for faces (auto)" if p == "CoreMLExecutionProvider" else ""
            print(f"  - {p}{mark}")
        if not providers:
            print("  (none — install onnxruntime)")
        print()
        print("Tip: pip install onnxruntime   # Mac often includes CoreML")
        return

    cfg = build_config(args)
    _, face_backend = resolve_face_providers(cfg.face_provider)
    print_startup_banner(cfg, face_backend)

    event_logger = EventLogger(
        log_path=cfg.log_path,
        heartbeat_sec=cfg.log_heartbeat_sec,
        motion_threshold=cfg.motion_log_threshold,
    )
    system = DetectionSystem(source=args.source, cfg=cfg, event_logger=event_logger)
    system.run()


if __name__ == "__main__":
    main()
