"""
IMCITS — 3-Camera Sequential Trajectory Engine (Iriun-01 -> Laptop-01 -> Iriun-02)
==================================================================================
Camera 1: Shahzeb Mobile (cam-iriun-01)
Camera 2: Laptop Webcam  (cam-laptop-01)
Camera 3: Aimal Mobile   (cam-iriun-02)
"""
from __future__ import annotations

import os
import sys
import time
import logging
import cv2
import numpy as np
from typing import Dict, Optional, List
from datetime import datetime

# Local module imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from live_camera_streamer import MultiCameraManager
from poi_detector_matcher import POIDetectorMatcher
from camera_graph_tracker import CameraGraphTracker

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("IMCITS-Runner")

# ─── Exact 3-"Camera" Configuration, now backed by recorded video files ──────
# Point each role at the recorded video file that stands in for that feed.
# Paths are resolved relative to VIDEO_SOURCE_DIR unless already absolute.
VIDEO_SOURCE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "videos")

CAMERA_CANDIDATES = [
    {
        "id": "cam-iriun-01",
        "name": "Shahzeb Mobile",
        # Recorded stand-in for Camera 1
        "sources": ["cam-iriun-01.mp4"],
    },
    {
        "id": "cam-laptop-01",
        "name": "Laptop Webcam",
        # Recorded stand-in for Camera 2
        "sources": ["cam-laptop-01.mp4"],
    },
    {
        "id": "cam-iriun-02",
        "name": "Aimal Mobile",
        # Recorded stand-in for Camera 3
        "sources": ["cam-iriun-02.mp4"],
    },
]

# Loop each video file indefinitely so the 3-camera pipeline keeps running
# the same way it would against a live feed. Set to False to run each
# video once and mark that camera OFFLINE when it ends.
LOOP_VIDEOS = True
# 1.0 = real-time playback speed; 2.0 = double speed, 0.5 = half speed, etc.
PLAYBACK_SPEED = 1.0

_CAMERA_WARMUP_SECONDS = 1.0


# ─── Recorded Video File Probe ────────────────────────────────────────────────
def probe_video_file(path: str) -> bool:
    """Check that a recorded video file exists, opens, and yields at least
    one real (non-black) frame, without hanging."""
    try:
        if not os.path.isfile(path):
            return False

        cap = cv2.VideoCapture(path)
        if not cap or not cap.isOpened():
            return False

        got_frame = False
        for _ in range(10):
            ret, frame = cap.read()
            if ret and frame is not None and frame.size > 0:
                if float(frame.mean()) > 5.0:
                    got_frame = True
                    break

        cap.release()
        return got_frame
    except Exception:
        return False


def discover_cameras(candidates: list) -> list:
    """Assigns each camera role its recorded video file, resolving relative
    paths against VIDEO_SOURCE_DIR."""
    used_sources: set = set()
    resolved_cameras = []

    print("\n[Step 1/2] Locating recorded video sources (Shahzeb Mobile -> Laptop Webcam -> Aimal Mobile)...")

    for cam in candidates:
        cam_id = cam["id"]
        cam_name = cam["name"]
        found = None

        for src in cam["sources"]:
            resolved = src if os.path.isabs(src) else os.path.join(VIDEO_SOURCE_DIR, src)

            if resolved in used_sources:
                continue

            print(f"  [{cam_name}] Checking '{resolved}'...", end=" ", flush=True)
            if probe_video_file(resolved):
                print("✅ OK")
                found = resolved
                used_sources.add(resolved)
                break
            else:
                print("❌ not found / unreadable")

        if found is not None:
            resolved_cameras.append((cam_id, cam_name, found))
        else:
            logger.warning(f"[{cam_name}] No usable video file found. Camera set to OFFLINE.")

    return resolved_cameras


# ─── Main Execution ────────────────────────────────────────────────────────────
def main():
    print("=" * 78)
    print(" 🎥 IMCITS — Trajectory Predictor (Shahzeb Mobile ➔ Laptop Webcam ➔ Aimal Mobile)")
    print("=" * 78)

    # 1. Initialize Re-ID Identity Engine
    detector = POIDetectorMatcher(
        yolo_model_name="yolov8n.pt",
        targets_dir="targets",
        match_threshold=0.50
    )
    detector.load_targets()

    # 2. Initialize Camera Topology Graph (cam-iriun-01 ➔ cam-laptop-01 ➔ cam-iriun-02)
    tracker = CameraGraphTracker()
    tracker.setup_default_topology()

    # 3. Discover recorded video sources
    live_cameras = discover_cameras(CAMERA_CANDIDATES)

    if not live_cameras:
        print(f"\n [ERROR] No usable video files found in '{VIDEO_SOURCE_DIR}'!")
        print(" Place cam-iriun-01.mp4, cam-laptop-01.mp4, cam-iriun-02.mp4 there,")
        print(" or edit CAMERA_CANDIDATES in this file to point at your files.")
        sys.exit(1)

    # 4. Start Camera Workers (recorded-file playback)
    camera_manager = MultiCameraManager()
    for cam_id, cam_name, src in live_cameras:
        camera_manager.add_camera(
            cam_id, cam_name, src,
            loop_video=LOOP_VIDEOS,
            playback_speed=PLAYBACK_SPEED,
        )

    print(f"\n[Step 2/2] Starting {len(live_cameras)} recorded-video worker thread(s)...")
    camera_manager.start_all()

    print(f"  Warming up playback ({_CAMERA_WARMUP_SECONDS:.0f}s)...", end=" ", flush=True)
    time.sleep(_CAMERA_WARMUP_SECONDS)
    print("done.\n")

    print("=" * 78)
    print(" 🚀 RECORDED-VIDEO 3-CAMERA PERSON TRACKING & TRAJECTORY PREDICTION ACTIVE")
    print("    • Unique persistent Global IDs assigned to each person.")
    print("    • Real-time trajectory prediction forecasts next expected camera node.")
    print("    • Strict 1-to-1 mutual exclusivity enforced per frame.")
    print("    Press 'q' or 'ESC' on any window to exit.")
    print("=" * 78 + "\n")

    last_alert_time: Dict[str, float] = {}

    try:
        while True:
            latest_frames = camera_manager.get_latest_frames()

            for cam_id, (cam_name, frame, fps, is_connected) in latest_frames.items():
                if frame is None or not is_connected:
                    continue

                display_frame = frame.copy()
                h, w = display_frame.shape[:2]
                now = time.time()

                # Step A: Detect person bounding boxes using YOLO
                raw_detections = detector.detect_persons(frame, conf_threshold=0.45)

                # Step B: Assign Persistent Global Person IDs (Hungarian 1-to-1 matching)
                assigned_detections = detector.assign_identities_for_frame(
                    raw_detections, camera_id=cam_id, timestamp=now
                )

                # Step C: Compute Trajectory Predictions & Render Overlays
                for det in assigned_detections:
                    bbox = det["bbox"]
                    conf = det["conf"]
                    person_id = det["person_id"]
                    display_name = det["display_name"]
                    color = det["color"]
                    x1, y1, x2, y2 = bbox

                    # Update Trajectory Tracking & Predict Next Camera
                    track = tracker.record_sighting(
                        person_id=person_id,
                        camera_id=cam_id,
                        camera_name=cam_name,
                        confidence=det["match_score"]
                    )

                    next_cam_name = track.predicted_next_name or "End of Network"
                    eta_sec = track.predicted_transit_time
                    prob_percent = int(track.predicted_probability * 100)

                    # Draw Bounding Box with persistent color
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)

                    # Label Line 1: ID & Confidence
                    label1 = f"ID: {display_name} ({conf*100:.0f}%)"
                    # Label Line 2: Trajectory Prediction
                    label2 = f"Next -> {next_cam_name} (~{eta_sec:.0f}s | {prob_percent}%)"

                    # Render Text Pill 1 (Top of Box)
                    (tw1, th1), _ = cv2.getTextSize(label1, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                    cv2.rectangle(display_frame, (x1, max(0, y1 - 24)), (x1 + tw1 + 8, y1), color, -1)
                    cv2.putText(
                        display_frame, label1, (x1 + 4, max(16, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA
                    )

                    # Render Trajectory Prediction Pill 2 (Bottom of Box)
                    (tw2, th2), _ = cv2.getTextSize(label2, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                    cv2.rectangle(display_frame, (x1, y2), (x1 + tw2 + 8, y2 + 20), (30, 30, 30), -1)
                    cv2.putText(
                        display_frame, label2, (x1 + 4, y2 + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA
                    )

                    # Log Trajectory Prediction Console Alert (every 3.5 seconds per person)
                    if now - last_alert_time.get(f"{person_id}_{cam_id}", 0) >= 3.5:
                        last_alert_time[f"{person_id}_{cam_id}"] = now

                        path_str = " ➔ ".join(track.predicted_path_chain)
                        ts = datetime.fromtimestamp(now).strftime("%H:%M:%S")

                        print("=" * 78)
                        print(f" 🔮 [TRAJECTORY PREDICTION ALERT] [{ts}]")
                        print(f"  Person ID            : {display_name}")
                        print(f"  Current Location     : {cam_name} [{cam_id}]")
                        print(f"  PREDICTED NEXT CAM   : '{next_cam_name}' (ETA: ~{eta_sec:.0f}s | Prob: {prob_percent}%)")
                        print(f"  Forecasted Movement  : {path_str}")
                        print("=" * 78 + "\n")

                # Step D: Status Header Banner
                status_dot = (0, 255, 0) if is_connected else (0, 0, 255)
                banner = f"{cam_name} | FPS: {fps:.1f} | Active Persons: {len(assigned_detections)}"
                cv2.rectangle(display_frame, (0, 0), (w, 35), (25, 25, 25), -1)
                cv2.putText(
                    display_frame, banner, (12, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA
                )
                cv2.circle(display_frame, (w - 20, 18), 8, status_dot, -1)

                # Step E: OpenCV Live Video Display
                try:
                    win_title = f"IMCITS - {cam_name} (Src:{camera_manager.workers[cam_id].source})"
                    cv2.imshow(win_title, display_frame)
                except Exception:
                    pass

            # Keyboard Exit Check
            try:
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q'), ord('Q')):
                    print("\nStopping multi-camera tracking engine...")
                    break
            except Exception:
                time.sleep(0.04)

    except KeyboardInterrupt:
        print("\nSurveillance engine stopped by user.")
    finally:
        camera_manager.stop_all()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        print(" [SHUTDOWN] All camera streams closed.")


if __name__ == "__main__":
    main()