"""
IMCITS / SENTRY Web Dashboard Server

Recorded-video version.
"""

from __future__ import annotations

import os
import sys
import time
import json
import shutil
import threading
import logging
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import cv2
from flask import Flask, request, jsonify, send_from_directory, Response
from flask_socketio import SocketIO

# Local project modules
HERE = os.path.dirname(os.path.abspath(__file__))

sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))

from live_camera_streamer import MultiCameraManager
from poi_detector_matcher import POIDetectorMatcher
from predictive_engine import TrajectoryPredictionEngine

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

logger = logging.getLogger("IMCITS-Server")


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

def _find_dir(dirname: str) -> str:
    """
    Look for a directory next to server.py first, then one level above.
    Supports both:

        project/
            server.py
            targets/
            web/

    and:

        project/
            src/
                server.py
            targets/
            web/
    """
    candidates = [
        os.path.join(HERE, dirname),
        os.path.abspath(os.path.join(HERE, "..", dirname)),
    ]

    for path in candidates:
        if os.path.isdir(path):
            return os.path.abspath(path)

    # Return the root-relative location even if it doesn't exist yet.
    return os.path.abspath(candidates[0])


STATIC_DIR = _find_dir("web")
TARGETS_DIR = _find_dir("targets")

os.makedirs(TARGETS_DIR, exist_ok=True)

logger.info(f"Serving dashboard from: {STATIC_DIR}")
logger.info(f"Reading/writing targets in: {TARGETS_DIR}")


# ---------------------------------------------------------------------------
# Flask / Socket.IO
# ---------------------------------------------------------------------------

app = Flask(__name__, static_folder=STATIC_DIR, static_url_path="")
app.config["SECRET_KEY"] = "imcits-dev"

socketio = SocketIO(
    app,
    cors_allowed_origins="*",
    async_mode="threading",
)


# ---------------------------------------------------------------------------
# Camera configuration
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Recorded video sources
# ---------------------------------------------------------------------------
# Cameras are no longer discovered from physical/RTSP devices — every
# camera is a recorded video file uploaded through the dashboard's
# "Upload video" button (see /api/cameras/upload below) and played back
# through live_camera_streamer.CameraStreamWorker in file-playback mode.

VIDEOS_DIR = _find_dir("videos")
os.makedirs(VIDEOS_DIR, exist_ok=True)

_ALLOWED_VIDEO_EXTENSIONS = {
    ".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".m4v", ".mpg", ".mpeg", ".webm",
}

logger.info(f"Storing uploaded camera videos in: {VIDEOS_DIR}")

_ALERT_COOLDOWN_SEC = 2.5
_STREAM_JPEG_QUALITY = 70
_STREAM_FRAME_INTERVAL = 0.08
_MAX_PLAUSIBLE_TRANSIT_SEC = 120.0


# ---------------------------------------------------------------------------
# POI matcher
# ---------------------------------------------------------------------------
#
# IMPORTANT:
# The current POIDetectorMatcher constructor accepts ONLY:
#
#   yolo_model_name
#   targets_dir
#   match_threshold
#
# buffalo_l is already selected internally by poi_detector_matcher.py.
# ---------------------------------------------------------------------------

_REID_MATCH_THRESHOLD = 0.45

detector = POIDetectorMatcher(
    yolo_model_name="yolov8n.pt",
    targets_dir=TARGETS_DIR,
    match_threshold=_REID_MATCH_THRESHOLD,
)

detector.load_targets()


# ---------------------------------------------------------------------------
# Camera manager
# ---------------------------------------------------------------------------

camera_manager = MultiCameraManager()


# ---------------------------------------------------------------------------
# Prediction engine
# ---------------------------------------------------------------------------

_PREDICTION_MODEL_PATH = os.path.join(
    os.path.dirname(TARGETS_DIR),
    "prediction_model.json",
)

prediction_engine = TrajectoryPredictionEngine(
    persist_path=_PREDICTION_MODEL_PATH
)


# ---------------------------------------------------------------------------
# Runtime state
# ---------------------------------------------------------------------------

engine_state = {
    "cameras": [],
    "tracking": False,
    "started": False,
}

_last_alert_time: Dict[str, float] = {}
_engine_lock = threading.RLock()

removed_camera_ids: set = set()

# person_id -> (last_camera_id, timestamp, match_score)
_last_target_sighting: Dict[str, Tuple[str, float, float]] = {}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _is_target_detection(det: dict) -> bool:
    """
    The current matcher does not return is_target.

    It returns:
        display_name = known target name
    or:
        display_name = "Unknown"
    """
    return (
        bool(det.get("display_name"))
        and det.get("display_name") != "Unknown"
    )


def _target_list() -> List[dict]:
    """
    Convert the current matcher.targets structure into the API format.

    Current POIDetectorMatcher stores:
        detector.targets[name] = _Target(...)
    """
    with _engine_lock:
        return [
            {
                "id": name,
                "name": target.name,
            }
            for name, target in sorted(detector.targets.items())
        ]


def _safe_target_folder_name(name: str) -> str:
    """
    Keep the target folder name equal to the POI name whenever possible.

    The current POIDetectorMatcher uses the directory basename as the
    target identity name, so changing spaces to underscores would silently
    change the person's identity. Only Windows-invalid filename characters
    are replaced.
    """
    cleaned = name.strip()

    invalid = '<>:"/\\|?*'
    cleaned = "".join(
        "_" if c in invalid else c
        for c in cleaned
    )

    # Windows does not allow a filename/folder to end in a space or dot.
    cleaned = cleaned.rstrip(" .")

    return cleaned or "target"


def _find_target_folder(name: str) -> Optional[str]:
    """
    Find the directory used by a target. The current matcher supports
    both a folder and a flat image file, so handle both.
    """
    folder = os.path.join(TARGETS_DIR, _safe_target_folder_name(name))

    if os.path.isdir(folder):
        return folder

    direct_candidates = [
        os.path.join(TARGETS_DIR, name + ".jpg"),
        os.path.join(TARGETS_DIR, name + ".jpeg"),
        os.path.join(TARGETS_DIR, name + ".png"),
    ]

    for path in direct_candidates:
        if os.path.isfile(path):
            return path

    return None


# ---------------------------------------------------------------------------
# Camera ID helper
# ---------------------------------------------------------------------------

def _unique_camera_id(base_name: str) -> str:
    """Turn a user-supplied camera name into a stable, unique camera id,
    e.g. 'Shahzeb Mobile' -> 'cam-shahzeb-mobile' (or '-2', '-3', ... if
    that id is already taken)."""
    slug = "".join(c.lower() if c.isalnum() else "-" for c in base_name).strip("-")
    while "--" in slug:
        slug = slug.replace("--", "-")
    slug = slug or "camera"

    existing_ids = {c["id"] for c in engine_state["cameras"]}
    cam_id = f"cam-{slug}"
    if cam_id not in existing_ids:
        return cam_id

    n = 2
    while f"cam-{slug}-{n}" in existing_ids:
        n += 1
    return f"cam-{slug}-{n}"


# Runtime camera topology
# ---------------------------------------------------------------------------

_TOPOLOGY_PATH = os.path.join(
    os.path.dirname(TARGETS_DIR),
    "topology.json",
)


class TopologyStore:
    def __init__(self, path: str):
        self._path = path
        self._lock = threading.RLock()

        # id -> {id, name, is_camera}
        self.nodes: Dict[str, dict] = {}

        # [{from, to}]
        self.edges: List[dict] = []

        self._load()

    def _load(self):
        if not os.path.isfile(self._path):
            return

        try:
            with open(self._path, "r", encoding="utf-8") as f:
                data = json.load(f)

            self.nodes = {
                n["id"]: n
                for n in data.get("nodes", [])
            }

            self.edges = data.get("edges", [])

        except Exception as exc:
            logger.warning(
                f"Could not load topology file {self._path}: {exc}"
            )

    def _save(self):
        try:
            with open(self._path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "nodes": list(self.nodes.values()),
                        "edges": self.edges,
                    },
                    f,
                    indent=2,
                )

        except Exception as exc:
            logger.warning(
                f"Could not save topology file {self._path}: {exc}"
            )

    def sync_cameras(self, cameras: List[dict]):
        """Full reconciliation against the currently live camera list:
        adds/updates a node for every camera passed in, and removes any
        *camera* node that ISN'T in that list (stale entries left over
        from a previous session, an old upload that was removed, or a
        server restart). Non-camera nodes (manually added, e.g. "Exit
        Gate") are never touched here."""
        with self._lock:
            live_ids = {cam["id"] for cam in cameras}

            for cam in cameras:
                self.nodes[cam["id"]] = {
                    "id": cam["id"],
                    "name": cam["name"],
                    "is_camera": True,
                }

            stale_camera_ids = [
                node_id
                for node_id, node in self.nodes.items()
                if node.get("is_camera") and node_id not in live_ids
            ]

            for node_id in stale_camera_ids:
                self.nodes.pop(node_id, None)
                self.edges = [
                    e for e in self.edges
                    if e["from"] != node_id and e["to"] != node_id
                ]

            self._save()

    def add_node(
        self,
        node_id: str,
        name: str,
        is_camera: bool = False,
    ) -> dict:
        with self._lock:
            node = {
                "id": node_id,
                "name": name,
                "is_camera": is_camera,
            }

            self.nodes[node_id] = node
            self._save()

            return node

    def remove_node(self, node_id: str):
        with self._lock:
            self.nodes.pop(node_id, None)

            self.edges = [
                e
                for e in self.edges
                if e["from"] != node_id
                and e["to"] != node_id
            ]

            self._save()

    def upsert_edge(
        self,
        from_id: str,
        to_id: str,
    ) -> dict:
        with self._lock:
            edge = {
                "from": from_id,
                "to": to_id,
            }

            self.edges = [
                e
                for e in self.edges
                if not (
                    e["from"] == from_id
                    and e["to"] == to_id
                )
            ]

            self.edges.append(edge)
            self._save()

            return edge

    def remove_edge(
        self,
        from_id: str,
        to_id: str,
    ):
        with self._lock:
            self.edges = [
                e
                for e in self.edges
                if not (
                    e["from"] == from_id
                    and e["to"] == to_id
                )
            ]

            self._save()

    def outgoing_candidates(
        self,
        from_id: str,
    ) -> List[str]:
        return [
            e["to"]
            for e in self.edges
            if e["from"] == from_id
        ]

    def as_dict(self) -> dict:
        enriched_edges = []

        for edge in self.edges:
            try:
                pred = prediction_engine.predict_next(
                    edge["from"],
                    [edge["to"]],
                )
            except Exception as exc:
                logger.debug(
                    f"Prediction lookup failed for topology edge "
                    f"{edge['from']} -> {edge['to']}: {exc}"
                )
                pred = None

            enriched_edges.append(
                {
                    "from": edge["from"],
                    "to": edge["to"],
                    "probability": (
                        pred["probability"] if pred else 0.0
                    ),
                    "eta": (
                        pred["eta"] if pred else None
                    ),
                    "eta_std": (
                        pred["eta_std"] if pred else None
                    ),
                    "observations": (
                        pred["observations"] if pred else 0
                    ),
                    "confident": (
                        pred["confident"] if pred else False
                    ),
                }
            )

        return {
            "nodes": list(self.nodes.values()),
            "edges": enriched_edges,
        }


topology = TopologyStore(_TOPOLOGY_PATH)

# On a fresh process start, engine_state["cameras"] is empty — no cameras
# have been (re-)uploaded yet this session. Reconcile immediately so any
# camera nodes left over from a previous run (or an old device-discovery
# session) don't linger as ghosts until someone happens to upload again.
# Manually-added non-camera nodes (e.g. "Exit Gate") are left untouched.
topology.sync_cameras(engine_state["cameras"])


# ---------------------------------------------------------------------------
# Prediction helpers
# ---------------------------------------------------------------------------

def predict_next_for_camera(
    camera_id: str,
) -> Optional[dict]:

    candidates = topology.outgoing_candidates(camera_id)

    if not candidates:
        return None

    try:
        result = prediction_engine.predict_next(
            camera_id,
            candidates,
        )
    except Exception as exc:
        logger.debug(
            f"Prediction failed for camera {camera_id}: {exc}"
        )
        return None

    if not result:
        return None

    to_node = topology.nodes.get(result["to"])

    return {
        "name": (
            to_node["name"]
            if to_node
            else result["to"]
        ),
        "eta": result.get("eta"),
        "eta_std": result.get("eta_std"),
        "probability": result.get("probability", 0.0),
        "observations": result.get("observations", 0),
        "confident": result.get("confident", False),
    }


def predict_top_paths_for_camera(
    camera_id: str,
    top_n: int = 3,
) -> List[dict]:

    candidates = topology.outgoing_candidates(camera_id)

    if not candidates:
        return []

    try:
        ranked = prediction_engine.full_distribution(
            camera_id,
            candidates,
        )
    except Exception as exc:
        logger.debug(
            f"Full prediction failed for camera {camera_id}: {exc}"
        )
        return []

    output = []

    for entry in ranked[:top_n]:
        to_node = topology.nodes.get(entry["to"])

        output.append(
            {
                "name": (
                    to_node["name"]
                    if to_node
                    else entry["to"]
                ),
                "probability": entry.get("probability", 0.0),
                "eta": entry.get("eta"),
                "observations": entry.get("observations", 0),
            }
        )

    return output


# ---------------------------------------------------------------------------
# Background detection loop
# ---------------------------------------------------------------------------

def detection_loop():

    logger.info("Detection loop started.")

    while True:

        try:

            if not engine_state["tracking"]:
                time.sleep(0.2)
                continue

            latest_frames = camera_manager.get_latest_frames()
            now = time.time()

            for cam_id, data in latest_frames.items():

                try:
                    cam_name, frame, fps, is_connected = data
                except Exception:
                    logger.warning(
                        f"Invalid frame data received for {cam_id}"
                    )
                    continue

                if (
                    frame is None
                    or not is_connected
                ):
                    continue

                h, w = frame.shape[:2]

                # Current matcher interface:
                # detect_persons(frame, conf_threshold=...)
                raw_detections = detector.detect_persons(
                    frame,
                    conf_threshold=0.55,
                )

                # IMPORTANT:
                # Current matcher accepts only raw_detections,
                # camera_id and timestamp.
                assigned = detector.assign_identities_for_frame(
                    raw_detections,
                    camera_id=cam_id,
                    timestamp=now,
                )

                for det in assigned:

                    # Current matcher does not have "is_target".
                    # Known POIs have a real display_name.
                    if not _is_target_detection(det):
                        continue

                    person_id = det["person_id"]

                    key = f"{person_id}_{cam_id}"

                    if (
                        now - _last_alert_time.get(key, 0)
                        < _ALERT_COOLDOWN_SEC
                    ):
                        continue

                    _last_alert_time[key] = now

                    # -------------------------------------------------------
                    # Feed a REAL camera-to-camera transition into the
                    # trajectory prediction engine.
                    # -------------------------------------------------------

                    previous = _last_target_sighting.get(person_id)

                    if previous is not None:

                        prev_cam, prev_ts, prev_conf = previous

                        if prev_cam != cam_id:

                            dt = now - prev_ts

                            if (
                                0 < dt
                                <= _MAX_PLAUSIBLE_TRANSIT_SEC
                            ):

                                confidence = min(
                                    prev_conf,
                                    det["match_score"],
                                )

                                try:
                                    prediction_engine.observe_transition(
                                        prev_cam,
                                        cam_id,
                                        dt,
                                        confidence,
                                        timestamp=now,
                                    )

                                    logger.info(
                                        f"[prediction-engine] "
                                        f"learned transition "
                                        f"{prev_cam} -> {cam_id} "
                                        f"in {dt:.1f}s "
                                        f"(confidence={confidence:.2f})"
                                    )

                                except Exception as exc:
                                    logger.warning(
                                        f"Could not record transition "
                                        f"{prev_cam} -> {cam_id}: {exc}"
                                    )

                    _last_target_sighting[person_id] = (
                        cam_id,
                        now,
                        det["match_score"],
                    )

                    x1, y1, x2, y2 = det["bbox"]

                    prediction = predict_next_for_camera(cam_id)

                    top_paths = predict_top_paths_for_camera(
                        cam_id,
                        top_n=3,
                    )

                    payload = {
                        "person_id": person_id,
                        "display_name": det["display_name"],
                        "camera_id": cam_id,
                        "camera_name": cam_name,

                        "confidence": round(
                            det["match_score"] * 100,
                            1,
                        ),

                        "bbox_pct": {
                            "x": round(x1 / w * 100, 2),
                            "y": round(y1 / h * 100, 2),
                            "w": round(
                                (x2 - x1) / w * 100,
                                2,
                            ),
                            "h": round(
                                (y2 - y1) / h * 100,
                                2,
                            ),
                        },

                        "predicted_next": (
                            prediction["name"]
                            if prediction
                            else None
                        ),

                        "predicted_eta_sec": (
                            prediction["eta"]
                            if prediction
                            else None
                        ),

                        "predicted_eta_std_sec": (
                            prediction["eta_std"]
                            if prediction
                            else None
                        ),

                        "predicted_probability": (
                            prediction["probability"]
                            if prediction
                            else None
                        ),

                        "predicted_observations": (
                            prediction["observations"]
                            if prediction
                            else 0
                        ),

                        "predicted_confident": (
                            prediction["confident"]
                            if prediction
                            else False
                        ),

                        "predicted_paths": top_paths,

                        "timestamp": datetime.fromtimestamp(
                            now
                        ).strftime("%H:%M:%S"),
                    }

                    socketio.emit(
                        "detection",
                        payload,
                    )

                    logger.info(
                        f"[{cam_name}] "
                        f"{det['display_name']} matched "
                        f"({payload['confidence']}%)"
                    )

            time.sleep(0.05)

        except Exception as exc:
            logger.exception(
                f"Detection loop error: {exc}"
            )
            time.sleep(0.5)

# def detection_loop():

#     logger.info("Detection loop started.")

#     while True:

#         try:

#             # =========================================================
#             # TRACKING OFF
#             # =========================================================

#             if not engine_state["tracking"]:
#                 time.sleep(0.05)
#                 continue

#             # =========================================================
#             # GET LATEST FRAMES
#             # =========================================================

#             latest_frames = camera_manager.get_latest_frames()
#             now = time.time()

#             # =========================================================
#             # PROCESS EACH CAMERA
#             # =========================================================

#             for cam_id, data in latest_frames.items():

#                 try:
#                     cam_name, frame, fps, is_connected = data

#                 except Exception:
#                     logger.warning(
#                         f"Invalid frame data received for {cam_id}"
#                     )
#                     continue

#                 # -----------------------------------------------------
#                 # Ignore unavailable cameras
#                 # -----------------------------------------------------

#                 if frame is None or not is_connected:
#                     continue

#                 try:

#                     h, w = frame.shape[:2]

#                     # =================================================
#                     # STEP 1
#                     # FAST YOLO PERSON DETECTION
#                     # =================================================

#                     raw_detections = detector.detect_persons(
#                         frame,
#                         conf_threshold=0.55,
#                     )

#                     # =================================================
#                     # STEP 2
#                     # SEND YOLO BOX IMMEDIATELY
#                     #
#                     # DO NOT WAIT FOR ARC/INSIGHTFACE.
#                     # =================================================

#                     for raw_det in raw_detections:

#                         try:

#                             x1, y1, x2, y2 = raw_det["bbox"]

#                             # -----------------------------------------
#                             # Keep coordinates inside frame
#                             # -----------------------------------------

#                             x1 = max(0, min(float(x1), w))
#                             y1 = max(0, min(float(y1), h))
#                             x2 = max(0, min(float(x2), w))
#                             y2 = max(0, min(float(y2), h))

#                             # -----------------------------------------
#                             # YOLO confidence
#                             # -----------------------------------------

#                             yolo_conf = raw_det.get(
#                                 "conf",
#                                 raw_det.get(
#                                     "confidence",
#                                     0.0,
#                                 ),
#                             )

#                             # -----------------------------------------
#                             # Fast bounding-box payload
#                             # -----------------------------------------

#                             fast_payload = {

#                                 # No identity yet
#                                 "person_id": None,

#                                 "display_name": "Detecting...",

#                                 "camera_id": cam_id,

#                                 "camera_name": cam_name,

#                                 "confidence": round(
#                                     float(yolo_conf) * 100,
#                                     1,
#                                 ),

#                                 "bbox_pct": {

#                                     "x": round(
#                                         x1 / w * 100,
#                                         2,
#                                     ),

#                                     "y": round(
#                                         y1 / h * 100,
#                                         2,
#                                     ),

#                                     "w": round(
#                                         (x2 - x1) / w * 100,
#                                         2,
#                                     ),

#                                     "h": round(
#                                         (y2 - y1) / h * 100,
#                                         2,
#                                     ),
#                                 },

#                                 "timestamp": datetime.fromtimestamp(
#                                     now
#                                 ).strftime("%H:%M:%S"),

#                                 # Tells frontend this is only
#                                 # a YOLO detection.
#                                 "detection_only": True,
#                             }

#                             # -----------------------------------------
#                             # SEND IMMEDIATELY
#                             # -----------------------------------------

#                             socketio.emit(
#                                 "detection",
#                                 fast_payload,
#                             )

#                         except Exception as exc:

#                             logger.debug(
#                                 f"[{cam_name}] "
#                                 f"Fast bounding-box error: {exc}"
#                             )

#                     # =================================================
#                     # STEP 3
#                     # FACE / IDENTITY ASSIGNMENT
#                     #
#                     # This happens AFTER the fast box is sent.
#                     # =================================================

#                     assigned = detector.assign_identities_for_frame(
#                         raw_detections,
#                         camera_id=cam_id,
#                         timestamp=now,
#                     )

#                     # =================================================
#                     # STEP 4
#                     # PROCESS RECOGNIZED PEOPLE
#                     # =================================================

#                     for det in assigned:

#                         # -------------------------------------------------
#                         # Only registered POIs continue into prediction
#                         # -------------------------------------------------

#                         if not det.get("is_target"):
#                             continue

#                         # -------------------------------------------------
#                         # Get identity
#                         # -------------------------------------------------

#                         person_id = det.get("person_id")

#                         if person_id is None:
#                             continue

#                         # -------------------------------------------------
#                         # Match confidence
#                         # -------------------------------------------------

#                         match_score = float(
#                             det.get(
#                                 "match_score",
#                                 0.0,
#                             )
#                         )

#                         # =================================================
#                         # ALERT / LOGGING COOLDOWN
#                         #
#                         # IMPORTANT:
#                         # This does NOT affect the YOLO bounding box.
#                         # =================================================

#                         key = f"{person_id}_{cam_id}"

#                         if (
#                             now
#                             - _last_alert_time.get(
#                                 key,
#                                 0,
#                             )
#                             < _ALERT_COOLDOWN_SEC
#                         ):
#                             continue

#                         _last_alert_time[key] = now

#                         # =================================================
#                         # CAMERA-TO-CAMERA TRANSITION
#                         # =================================================

#                         previous = _last_target_sighting.get(
#                             person_id
#                         )

#                         if previous is not None:

#                             prev_cam, prev_ts, prev_conf = previous

#                             # -------------------------------------------------
#                             # Camera actually changed
#                             # -------------------------------------------------

#                             if prev_cam != cam_id:

#                                 dt = now - prev_ts

#                                 # -------------------------------------------------
#                                 # Ignore impossible transition times
#                                 # -------------------------------------------------

#                                 if (
#                                     0 < dt
#                                     <= _MAX_PLAUSIBLE_TRANSIT_SEC
#                                 ):

#                                     confidence = min(
#                                         prev_conf,
#                                         match_score,
#                                     )

#                                     try:

#                                         prediction_engine.observe_transition(
#                                             prev_cam,
#                                             cam_id,
#                                             dt,
#                                             confidence,
#                                             timestamp=now,
#                                         )

#                                         logger.info(
#                                             f"[prediction-engine] "
#                                             f"learned transition "
#                                             f"{prev_cam} -> {cam_id} "
#                                             f"in {dt:.1f}s "
#                                             f"(confidence={confidence:.2f})"
#                                         )

#                                     except Exception as exc:

#                                         logger.warning(
#                                             f"Could not record transition "
#                                             f"{prev_cam} -> {cam_id}: "
#                                             f"{exc}"
#                                         )

#                         # -------------------------------------------------
#                         # Store latest sighting
#                         # -------------------------------------------------

#                         _last_target_sighting[person_id] = (
#                             cam_id,
#                             now,
#                             match_score,
#                         )

#                         # =================================================
#                         # RECOGNIZED PERSON BOUNDING BOX
#                         # =================================================

#                         x1, y1, x2, y2 = det["bbox"]

#                         x1 = max(
#                             0,
#                             min(float(x1), w),
#                         )

#                         y1 = max(
#                             0,
#                             min(float(y1), h),
#                         )

#                         x2 = max(
#                             0,
#                             min(float(x2), w),
#                         )

#                         y2 = max(
#                             0,
#                             min(float(y2), h),
#                         )

#                         # =================================================
#                         # TRAJECTORY PREDICTION
#                         # =================================================

#                         prediction = predict_next_for_camera(
#                             cam_id
#                         )

#                         top_paths = predict_top_paths_for_camera(
#                             cam_id,
#                             top_n=3,
#                         )

#                         # =================================================
#                         # RECOGNIZED PERSON PAYLOAD
#                         # =================================================

#                         payload = {

#                             "person_id": person_id,

#                             "display_name": det[
#                                 "display_name"
#                             ],

#                             "camera_id": cam_id,

#                             "camera_name": cam_name,

#                             "confidence": round(
#                                 match_score * 100,
#                                 1,
#                             ),

#                             "bbox_pct": {

#                                 "x": round(
#                                     x1 / w * 100,
#                                     2,
#                                 ),

#                                 "y": round(
#                                     y1 / h * 100,
#                                     2,
#                                 ),

#                                 "w": round(
#                                     (x2 - x1)
#                                     / w
#                                     * 100,
#                                     2,
#                                 ),

#                                 "h": round(
#                                     (y2 - y1)
#                                     / h
#                                     * 100,
#                                     2,
#                                 ),
#                             },

#                             "predicted_next": (
#                                 prediction["name"]
#                                 if prediction
#                                 else None
#                             ),

#                             "predicted_eta_sec": (
#                                 prediction["eta"]
#                                 if prediction
#                                 else None
#                             ),

#                             "predicted_eta_std_sec": (
#                                 prediction["eta_std"]
#                                 if prediction
#                                 else None
#                             ),

#                             "predicted_probability": (
#                                 prediction["probability"]
#                                 if prediction
#                                 else None
#                             ),

#                             "predicted_observations": (
#                                 prediction["observations"]
#                                 if prediction
#                                 else 0
#                             ),

#                             "predicted_confident": (
#                                 prediction["confident"]
#                                 if prediction
#                                 else False
#                             ),

#                             "predicted_paths": top_paths,

#                             "timestamp": datetime.fromtimestamp(
#                                 now
#                             ).strftime("%H:%M:%S"),

#                             # This is a recognized identity update.
#                             "detection_only": False,
#                         }

#                         # =================================================
#                         # SEND RECOGNIZED UPDATE
#                         # =================================================

#                         socketio.emit(
#                             "detection",
#                             payload,
#                         )

#                         logger.info(
#                             f"[{cam_name}] "
#                             f"{det['display_name']} matched "
#                             f"({payload['confidence']}%)"
#                         )

#                 except Exception as exc:

#                     logger.exception(
#                         f"[{cam_name}] "
#                         f"Detection processing error: {exc}"
#                     )

#             # =========================================================
#             # VERY SHORT LOOP DELAY
#             # =========================================================

#             time.sleep(0.01)

#         except Exception as exc:

#             logger.exception(
#                 f"Detection loop error: {exc}"
#             )

#             time.sleep(0.2)

# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------

@app.route("/")
def index():

    dashboard = os.path.join(
        STATIC_DIR,
        "sentry-dashboard.html",
    )

    if not os.path.isfile(dashboard):
        return (
            "Dashboard file not found: "
            "web/sentry-dashboard.html",
            404,
        )

    return send_from_directory(
        STATIC_DIR,
        "sentry-dashboard.html",
    )


# ---------------------------------------------------------------------------
# Camera API
# ---------------------------------------------------------------------------

@app.route("/api/cameras", methods=["GET"])
def api_cameras():
    return jsonify(engine_state["cameras"])


@app.route(
    "/api/cameras/upload",
    methods=["POST"],
)
def api_upload_camera():
    """
    Add a camera backed by an uploaded recorded video file.

    Expected multipart/form-data:
        name=<camera display name>
        video=<video file>
        loop=<"true"|"false">, optional, defaults to true
    """

    name = str(request.form.get("name", "")).strip()
    loop_flag = str(request.form.get("loop", "true")).strip().lower() != "false"
    file = request.files.get("video")

    if not name or file is None or not file.filename:
        return jsonify(
            {"error": "name and video file are required"}
        ), 400

    ext = os.path.splitext(file.filename)[1].lower()

    if ext not in _ALLOWED_VIDEO_EXTENSIONS:
        return jsonify(
            {
                "error":
                f"unsupported video format '{ext or '(none)'}'. "
                f"Allowed: {', '.join(sorted(_ALLOWED_VIDEO_EXTENSIONS))}"
            }
        ), 400

    with _engine_lock:

        cam_id = _unique_camera_id(name)
        dest_filename = f"{cam_id}_{int(time.time() * 1000)}{ext}"
        dest_path = os.path.join(VIDEOS_DIR, dest_filename)

        try:
            file.save(dest_path)
        except Exception as exc:
            logger.exception(f"Could not save uploaded video: {exc}")
            return jsonify(
                {"error": "failed to save uploaded video"}
            ), 500

        # Sanity-check the file actually opens as a video before wiring it
        # into a camera worker.
        probe = cv2.VideoCapture(dest_path)
        opened = probe.isOpened()
        probe.release()

        if not opened:
            try:
                os.remove(dest_path)
            except OSError:
                pass
            return jsonify(
                {"error": "could not open the uploaded file as a video"}
            ), 400

        camera_manager.add_camera(
            cam_id,
            name,
            dest_path,
            loop_video=loop_flag,
            playback_speed=1.0,
        )

        worker = camera_manager.workers[cam_id]
        worker.start()

        # Give the worker a brief moment to open the file and decode its
        # first frame before we report whether it's online.
        online = False
        for _ in range(30):
            if worker.is_connected:
                online = True
                break
            time.sleep(0.1)

        cam_entry = {
            "id": cam_id,
            "name": name,
            "source": dest_filename,
            "online": online,
        }

        engine_state["cameras"] = [
            c for c in engine_state["cameras"] if c["id"] != cam_id
        ] + [cam_entry]
        engine_state["started"] = True

        removed_camera_ids.discard(cam_id)

        topology.sync_cameras(engine_state["cameras"])

    return jsonify({"camera": cam_entry})


@app.route(
    "/api/cameras/<cam_id>",
    methods=["DELETE"],
)
def api_remove_camera(cam_id):

    with _engine_lock:

        if not any(
            c["id"] == cam_id
            for c in engine_state["cameras"]
        ):
            return jsonify(
                {"error": "unknown camera id"}
            ), 404

        engine_state["cameras"] = [
            c
            for c in engine_state["cameras"]
            if c["id"] != cam_id
        ]

        # Current MultiCameraManager implementation exposes
        # workers as a dictionary in the existing project.
        workers = getattr(
            camera_manager,
            "workers",
            {},
        )

        worker = workers.pop(
            cam_id,
            None,
        )

        video_path = None
        if worker is not None:
            video_path = getattr(worker, "source", None)

            try:
                worker.stop()
            except Exception as exc:
                logger.warning(
                    f"Error stopping camera worker "
                    f"for {cam_id}: {exc}"
                )

        # Clean up the uploaded video file itself, if we can find it and
        # it lives under our managed videos directory.
        if (
            video_path
            and isinstance(video_path, str)
            and os.path.isfile(video_path)
            and os.path.commonpath([os.path.abspath(video_path), VIDEOS_DIR]) == VIDEOS_DIR
        ):
            try:
                os.remove(video_path)
            except OSError as exc:
                logger.warning(
                    f"Could not delete video file for {cam_id}: {exc}"
                )

        topology.remove_node(cam_id)

        removed_camera_ids.add(cam_id)

    return jsonify(
        {
            "status": "removed",
            "id": cam_id,
        }
    )


# ---------------------------------------------------------------------------
# Topology API
# ---------------------------------------------------------------------------

@app.route(
    "/api/topology",
    methods=["GET"],
)
def api_topology_get():
    return jsonify(
        topology.as_dict()
    )


@app.route(
    "/api/topology/nodes",
    methods=["POST"],
)
def api_topology_add_node():

    body = request.json or {}

    name = str(
        body.get("name", "")
    ).strip()

    if not name:
        return jsonify(
            {"error": "name is required"}
        ), 400

    node_id = (
        "node-"
        + "".join(
            c.lower()
            if c.isalnum()
            else "-"
            for c in name
        ).strip("-")
    )

    if node_id in topology.nodes:
        return jsonify(
            {
                "error":
                "a node with that name already exists"
            }
        ), 400

    node = topology.add_node(
        node_id,
        name,
        is_camera=False,
    )

    return jsonify(node)


@app.route(
    "/api/topology/nodes/<node_id>",
    methods=["DELETE"],
)
def api_topology_remove_node(node_id):

    topology.remove_node(node_id)

    return jsonify(
        {"status": "removed"}
    )


@app.route(
    "/api/topology/edges",
    methods=["POST"],
)
def api_topology_upsert_edge():

    body = request.json or {}

    from_id = body.get("from")
    to_id = body.get("to")

    if (
        not from_id
        or not to_id
        or from_id == to_id
    ):
        return jsonify(
            {
                "error":
                "from and to are required "
                "and must differ"
            }
        ), 400

    if (
        from_id not in topology.nodes
        or to_id not in topology.nodes
    ):
        return jsonify(
            {"error": "unknown node id"}
        ), 400

    edge = topology.upsert_edge(
        from_id,
        to_id,
    )

    pred = prediction_engine.predict_next(
        from_id,
        [to_id],
    )

    return jsonify(
        {
            **edge,
            "probability": (
                pred["probability"]
                if pred
                else 0.0
            ),
            "eta": (
                pred["eta"]
                if pred
                else None
            ),
            "observations": (
                pred["observations"]
                if pred
                else 0
            ),
            "confident": (
                pred["confident"]
                if pred
                else False
            ),
        }
    )


@app.route(
    "/api/topology/edges",
    methods=["DELETE"],
)
def api_topology_remove_edge():

    body = request.json or {}

    from_id = body.get("from")
    to_id = body.get("to")

    if not from_id or not to_id:
        return jsonify(
            {
                "error":
                "from and to are required"
            }
        ), 400

    topology.remove_edge(
        from_id,
        to_id,
    )

    return jsonify(
        {"status": "removed"}
    )


# ---------------------------------------------------------------------------
# Prediction API
# ---------------------------------------------------------------------------

@app.route(
    "/api/predict/<cam_id>",
    methods=["GET"],
)
def api_predict(cam_id):

    if cam_id not in topology.nodes:
        return jsonify(
            {"error": "unknown camera id"}
        ), 404

    return jsonify(
        {
            "camera_id": cam_id,
            "predicted_paths":
                predict_top_paths_for_camera(
                    cam_id,
                    top_n=3,
                ),
        }
    )


# ---------------------------------------------------------------------------
# MJPEG camera stream
# ---------------------------------------------------------------------------

@app.route(
    "/api/stream/<cam_id>",
)
def api_stream(cam_id):

    def gen():

        while True:

            try:

                frames = (
                    camera_manager
                    .get_latest_frames()
                )

                data = frames.get(cam_id)

                if data:

                    _, frame, _, connected = data

                    if (
                        connected
                        and frame is not None
                    ):

                        ok, buf = cv2.imencode(
                            ".jpg",
                            frame,
                            [
                                cv2.IMWRITE_JPEG_QUALITY,
                                _STREAM_JPEG_QUALITY,
                            ],
                        )

                        if ok:
                            yield (
                                b"--frame\r\n"
                                b"Content-Type: image/jpeg\r\n"
                                b"\r\n"
                                + buf.tobytes()
                                + b"\r\n"
                            )

            except Exception as exc:
                logger.debug(
                    f"Stream error for {cam_id}: {exc}"
                )

            time.sleep(
                _STREAM_FRAME_INTERVAL
            )

    return Response(
        gen(),
        mimetype=(
            "multipart/x-mixed-replace; "
            "boundary=frame"
        ),
    )


# ---------------------------------------------------------------------------
# POI API
# ---------------------------------------------------------------------------

@app.route(
    "/api/targets",
    methods=["GET"],
)
def api_list_targets():

    return jsonify(
        _target_list()
    )


@app.route(
    "/api/targets",
    methods=["POST"],
)
def api_register_target():

    """
    Register a POI.

    Expected multipart/form-data:
        name=<person name>
        image=<reference image>

    The current POIDetectorMatcher loads:
        targets/<name>/*.jpg
    or:
        targets/<name>.jpg

    We therefore save the best YOLO person crop into:
        targets/<safe_name>/<timestamp>.jpg

    Then reload the matcher gallery.
    """

    name = str(
        request.form.get(
            "name",
            "",
        )
    ).strip()

    file = request.files.get("image")

    if not name or file is None:
        return jsonify(
            {
                "error":
                "name and image are required"
            }
        ), 400

    safe_name = _safe_target_folder_name(
        name
    )

    target_folder = os.path.join(
        TARGETS_DIR,
        safe_name,
    )

    os.makedirs(
        target_folder,
        exist_ok=True,
    )

    tmp_path = os.path.join(
        TARGETS_DIR,
        f"_upload_{int(time.time() * 1000)}.jpg",
    )

    try:

        file.save(tmp_path)

        img = cv2.imread(
            tmp_path
        )

        if img is None:
            return jsonify(
                {
                    "error":
                    "could not read the uploaded image"
                }
            ), 400

        # Use the CURRENT matcher API to detect the person.
        with _engine_lock:
            detections = detector.detect_persons(
                img,
                conf_threshold=0.50,
            )

        if not detections:
            return jsonify(
                {
                    "error":
                    "no person detected in this photo. "
                    "Upload a clear photo where the person "
                    "is visible."
                }
            ), 400

        # Highest-confidence detected person.
        best = max(
            detections,
            key=lambda d: d["conf"],
        )

        x1, y1, x2, y2 = best["bbox"]

        # Clamp coordinates to image dimensions.
        h, w = img.shape[:2]

        x1 = max(
            0,
            min(x1, w - 1),
        )
        y1 = max(
            0,
            min(y1, h - 1),
        )
        x2 = max(
            x1 + 1,
            min(x2, w),
        )
        y2 = max(
            y1 + 1,
            min(y2, h),
        )

        crop = img[
            y1:y2,
            x1:x2,
        ]

        if crop.size == 0:
            return jsonify(
                {
                    "error":
                    "detected person crop is empty"
                }
            ), 400

        crop_path = os.path.join(
            target_folder,
            f"reference_{int(time.time() * 1000)}.jpg",
        )

        if not cv2.imwrite(
            crop_path,
            crop,
        ):
            return jsonify(
                {
                    "error":
                    "failed to save reference image"
                }
            ), 500

        # Remove any old in-memory target with the same name
        # before reloading, so the registration is deterministic.
        with _engine_lock:

            detector.targets.pop(
                name,
                None,
            )

            # If a previous folder was named differently,
            # its old embeddings are removed from memory by
            # reloading the target dictionary below.
            #
            # load_targets() adds/overwrites targets but does
            # not clear deleted identities, so rebuild the
            # in-memory target dictionary from disk by clearing it.
            detector.targets.clear()

            detector.load_targets()

        return jsonify(
            {
                "status": "registered",
                "name": name,
                "reference": crop_path,
            }
        )

    except Exception as exc:

        logger.exception(
            f"POI registration failed: {exc}"
        )

        return jsonify(
            {
                "error":
                f"failed to register target: {exc}"
            }
        ), 500

    finally:

        if os.path.exists(
            tmp_path
        ):
            try:
                os.remove(
                    tmp_path
                )
            except OSError:
                pass


@app.route(
    "/api/targets/<path:target_id>",
    methods=["DELETE"],
)
def api_remove_target(target_id):

    """
    Remove a POI from both:
        1. detector.targets
        2. targets/<name>/ on disk
    """

    with _engine_lock:

        # Current matcher uses target name as identity key.
        target = detector.targets.get(
            target_id
        )

        if target is None:

            # Also allow a safe-folder name to be used.
            matched_name = None

            for name in detector.targets:
                if (
                    _safe_target_folder_name(name)
                    == target_id
                ):
                    matched_name = name
                    break

            if matched_name is None:
                return jsonify(
                    {
                        "error":
                        "target not found"
                    }
                ), 404

            target_id = matched_name
            target = detector.targets[target_id]

        display_name = target.name

        detector.targets.pop(
            target_id,
            None,
        )

        folder = os.path.join(
            TARGETS_DIR,
            _safe_target_folder_name(
                display_name
            ),
        )

        if os.path.isdir(folder):
            shutil.rmtree(
                folder,
                ignore_errors=True,
            )

        # Also remove flat-layout reference images.
        for ext in (
            ".jpg",
            ".jpeg",
            ".png",
        ):
            path = os.path.join(
                TARGETS_DIR,
                display_name + ext,
            )

            if os.path.isfile(path):
                try:
                    os.remove(path)
                except OSError:
                    pass

    return jsonify(
        {
            "status": "removed",
            "name": display_name,
        }
    )


# ---------------------------------------------------------------------------
# Tracking API
# ---------------------------------------------------------------------------

@app.route(
    "/api/tracking/start",
    methods=["POST"],
)
def api_start_tracking():

    if not engine_state["started"]:
        return jsonify(
            {
                "error":
                "upload at least one camera video first"
            }
        ), 400

    if not detector.targets:
        return jsonify(
            {
                "error":
                "no target registered yet — "
                "upload a reference photo first"
            }
        ), 400

    engine_state["tracking"] = True

    return jsonify(
        {"status": "tracking"}
    )


@app.route(
    "/api/tracking/stop",
    methods=["POST"],
)
def api_stop_tracking():

    engine_state["tracking"] = False

    return jsonify(
        {"status": "idle"}
    )


# ---------------------------------------------------------------------------
# Health / debug API
# ---------------------------------------------------------------------------

@app.route(
    "/api/status",
    methods=["GET"],
)
def api_status():

    return jsonify(
        {
            "tracking": engine_state["tracking"],
            "started": engine_state["started"],
            "camera_count": len(
                engine_state["cameras"]
            ),
            "target_count": len(
                detector.targets
            ),
            "targets": list(
                detector.targets.keys()
            ),
        }
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    threading.Thread(
        target=detection_loop,
        daemon=True,
        name="DetectionLoop",
    ).start()

    logger.info(
        "SENTRY bridge server starting "
        "on http://localhost:5000"
    )

    socketio.run(
        app,
        host="0.0.0.0",
        port=5000,
    )