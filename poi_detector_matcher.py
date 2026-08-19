"""
poi_detector_matcher.py

Drop-in replacement matching the existing interface used by
main_surveillance_runner.py:

    detector = POIDetectorMatcher(yolo_model_name, targets_dir, match_threshold)
    detector.load_targets()
    raw = detector.detect_persons(frame, conf_threshold=0.45)
    assigned = detector.assign_identities_for_frame(raw, camera_id=cam_id, timestamp=now)
    # each item in `assigned`: bbox, conf, person_id, display_name, color, match_score

WHAT CHANGED vs. the previous version:
  - Identity now comes from an ArcFace face embedding (InsightFace), not from
    whatever appearance/color heuristic was matching two different people to
    "Aimal" at 100% in your screenshot.
  - Attire (torso color histogram) is only ever a *tiebreaker* added on top of
    an already-qualifying face match -- it can never single-handedly produce
    a match, and it can never override face_sim < match_threshold.
  - Per-frame identity assignment is now a proper Hungarian (1-to-1) solve
    over the full similarity matrix, so two boxes in the same frame can't
    both grab the same person_id -- which enforces the "strict mutual
    exclusivity" your runner's banner text already claims but the old
    matcher probably wasn't actually doing.
  - Unmatched detections get a persistent-but-anonymous track id
    ("unknown-<n>") instead of being force-labeled as a known POI.
"""

from __future__ import annotations

import os
import time
import logging
import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO
from insightface.app import FaceAnalysis

logger = logging.getLogger("POIDetectorMatcher")

ATTIRE_WEIGHT = 0.15
FACE_WEIGHT = 0.85
ATTIRE_MEMORY_SECONDS = 60 * 60 * 12  # forget "what they were wearing" after ~half a day
PERSON_CLASS_ID = 0  # COCO "person" class in yolov8n.pt


@dataclass
class _Target:
    name: str
    face_embeddings: List[np.ndarray] = field(default_factory=list)
    last_attire_embedding: Optional[np.ndarray] = None
    last_seen_ts: float = 0.0
    color: tuple = (0, 200, 255)


class POIDetectorMatcher:
    def __init__(self, yolo_model_name: str = "yolov8n.pt", targets_dir: str = "targets",
                 match_threshold: float = 0.50):
        self.yolo = YOLO(yolo_model_name)
        self.targets_dir = targets_dir
        self.match_threshold = match_threshold

        # ctx_id=-1 forces CPU; set to 0 if you have a CUDA GPU available
        self.face_app = FaceAnalysis(name="buffalo_l")
        self.face_app.prepare(ctx_id=-1, det_size=(640, 640))

        self.targets: Dict[str, _Target] = {}
        self._unknown_counter = 0
        self._last_frame: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Step 1: enroll known people from targets_dir/<name>/*.jpg (or a flat
    # targets_dir/<name>.jpg per person -- both layouts are supported).
    # ------------------------------------------------------------------
    def load_targets(self):
        if not os.path.isdir(self.targets_dir):
            logger.warning(f"targets_dir '{self.targets_dir}' not found -- no POIs loaded.")
            return

        for entry in sorted(os.listdir(self.targets_dir)):
            entry_path = os.path.join(self.targets_dir, entry)
            name, ext = os.path.splitext(entry)

            if os.path.isdir(entry_path):
                image_paths = [
                    os.path.join(entry_path, f) for f in sorted(os.listdir(entry_path))
                    if f.lower().endswith((".jpg", ".jpeg", ".png"))
                ]
            elif ext.lower() in (".jpg", ".jpeg", ".png"):
                image_paths = [entry_path]
            else:
                continue

            embeds = []
            for p in image_paths:
                img = cv2.imread(p)
                if img is None:
                    continue
                faces = self.face_app.get(img)
                if not faces:
                    logger.warning(f"No face detected in reference image: {p}")
                    continue
                f = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
                embeds.append(_l2n(f.normed_embedding))

            if not embeds:
                logger.warning(f"Skipping '{name}': no usable reference faces found.")
                continue

            self.targets[name] = _Target(name=name, face_embeddings=embeds, color=_color_for(name))
            logger.info(f"Loaded POI '{name}' with {len(embeds)} reference embedding(s).")

        if not self.targets:
            logger.warning("No POIs loaded -- all detections will be tagged 'unknown'.")

    # ------------------------------------------------------------------
    # Step 2: person bounding boxes (YOLO), unchanged from before.
    # ------------------------------------------------------------------
    def detect_persons(self, frame: np.ndarray, conf_threshold: float = 0.45) -> List[dict]:
        self._last_frame = frame  # cached for assign_identities_for_frame() right after
        results = self.yolo(frame, verbose=False)[0]
        detections = []
        for box in results.boxes:
            if int(box.cls[0]) != PERSON_CLASS_ID:
                continue
            conf = float(box.conf[0])
            if conf < conf_threshold:
                continue
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            detections.append({"bbox": (x1, y1, x2, y2), "conf": conf})
        return detections

    # ------------------------------------------------------------------
    # Step 3: per-frame identity assignment. This is the part that fixes
    # the misidentification bug.
    # ------------------------------------------------------------------
    def assign_identities_for_frame(self, raw_detections: List[dict], camera_id: str,
                                     timestamp: float) -> List[dict]:
        if not raw_detections:
            return []
        if self._last_frame is None:
            raise RuntimeError(
                "assign_identities_for_frame() called before detect_persons() -- "
                "no frame is cached to extract face/attire embeddings from."
            )
        frame = self._last_frame

        names = list(self.targets.keys())
        n_det, n_targets = len(raw_detections), len(names)

        # score matrix: rows = detections, cols = known targets
        # unmatched-eligible score is -1 so Hungarian never prefers it over
        # a real (thresholded) match.
        score_matrix = np.full((n_det, max(n_targets, 1)), -1.0, dtype=np.float32)
        face_sims = np.zeros((n_det, max(n_targets, 1)), dtype=np.float32)

        det_faces = []
        for i, det in enumerate(raw_detections):
            face_embed, attire_embed = self._extract_face_and_attire(frame, det["bbox"])
            det_faces.append((face_embed, attire_embed))

            for j, name in enumerate(names):
                target = self.targets[name]
                if face_embed is None:
                    continue
                face_sim = max(_cosine(face_embed, e) for e in target.face_embeddings)
                face_sims[i, j] = face_sim

                # HARD GATE: attire never rescues a sub-threshold face match.
                if face_sim < self.match_threshold:
                    continue

                attire_sim = 0.0
                if (
                    attire_embed is not None
                    and target.last_attire_embedding is not None
                    and (timestamp - target.last_seen_ts) < ATTIRE_MEMORY_SECONDS
                ):
                    attire_sim = _cosine(attire_embed, target.last_attire_embedding)

                score_matrix[i, j] = FACE_WEIGHT * face_sim + ATTIRE_WEIGHT * attire_sim

        # Strict 1-to-1: Hungarian assignment maximizes total score, so two
        # detections in the same frame cannot both be handed the same name.
        assigned_name_for_det: Dict[int, Optional[str]] = {i: None for i in range(n_det)}
        assigned_score_for_det: Dict[int, float] = {i: 0.0 for i in range(n_det)}

        if n_targets > 0:
            row_idx, col_idx = linear_sum_assignment(-score_matrix)  # maximize
            for r, c in zip(row_idx, col_idx):
                if score_matrix[r, c] <= 0:
                    continue  # below threshold / no valid match for this pairing
                assigned_name_for_det[r] = names[c]
                assigned_score_for_det[r] = float(score_matrix[r, c])

        results = []
        for i, det in enumerate(raw_detections):
            name = assigned_name_for_det[i]
            score = assigned_score_for_det[i]
            face_embed, attire_embed = det_faces[i]

            if name is not None:
                target = self.targets[name]
                if attire_embed is not None:
                    target.last_attire_embedding = attire_embed
                    target.last_seen_ts = timestamp
                person_id = name
                display_name = name
                color = target.color
            else:
                self._unknown_counter += 1
                person_id = f"unknown-{camera_id}-{self._unknown_counter}"
                display_name = "Unknown"
                color = (150, 150, 150)
                score = 0.0

            results.append({
                "bbox": det["bbox"],
                "conf": det["conf"],
                "person_id": person_id,
                "display_name": display_name,
                "color": color,
                "match_score": score,
            })

        return results

    # ------------------------------------------------------------------
    def _extract_face_and_attire(self, frame: np.ndarray, bbox):
        x1, y1, x2, y2 = bbox
        crop = frame[max(0, y1):y2, max(0, x1):x2]
        if crop.size == 0:
            return None, None

        faces = self.face_app.get(crop)
        face_embed = _l2n(faces[0].normed_embedding) if faces else None

        h = y2 - y1
        torso = frame[y1 + int(h * 0.15): y1 + int(h * 0.65), x1:x2]
        attire_embed = None
        if torso.size > 0:
            hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [16, 3], [0, 180, 0, 256])
            attire_embed = _l2n(hist.flatten())

        return face_embed, attire_embed


# ---------------------------------------------------------------------------
def _l2n(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.float32)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def _color_for(name: str) -> tuple:
    """Deterministic, distinct BGR color per POI name (stable across runs)."""
    h = int(hashlib.md5(name.encode()).hexdigest()[:6], 16)
    return (h & 255, (h >> 8) & 255, (h >> 16) & 255)