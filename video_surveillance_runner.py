"""
IMCITS — 4-Video Sequential Trajectory Engine (Recorded-File Mode)
===================================================================

Same detection / Re-ID / trajectory-prediction pipeline as
main_surveillance_runner.py, but sourced from 4 recorded video files
instead of live cameras. Matches the 4-node topology already defined in
camera_graph_tracker.CameraGraphTracker.setup_default_topology():

    cam-iriun-01 (Shahzeb Mobile)  -> cam-laptop-01 (Laptop Webcam)
    cam-laptop-01 (Laptop Webcam)  -> cam-iriun-02  (Aimal Mobile)
    cam-iriun-02  (Aimal Mobile)   -> cam-exit-01   (Exit Security Gate)

Put your 4 recordings in a `videos/` folder next to this script (or edit
the paths below) and run:

    python video_surveillance_runner.py
"""

from __future__ import annotations

import os
import sys
import time
import logging
import cv2
from typing import Dict
from datetime import datetime

# Local module imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from video_stream_worker import MultiVideoManager
from poi_detector_matcher import POIDetectorMatcher
from camera_graph_tracker import CameraGraphTracker

# ─── Configure Logging ───────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("IMCITS-VideoRunner")

# ─── 4-Video Configuration ───────────────────────────────────────────────
# camera_id / camera_name MUST match the node ids/names used in
# camera_graph_tracker.setup_default_topology() so trajectory prediction
# lines up correctly.
VIDEOS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "videos")

VIDEO_SOURCES = [
    {
        "id": "cam-iriun-01",
        "name": "Shahzeb Mobile",
        "path": os.path.join(VIDEOS_DIR, "camera1.mp4"),
    },
    {
        "id": "cam-laptop-01",
        "name": "Laptop Webcam",
        "path": os.path.join(VIDEOS_DIR, "camera2.mp4"),
    },
    {
        "id": "cam-iriun-02",
        "name": "Aimal Mobile",
        "path": os.path.join(VIDEOS_DIR, "camera3.mp4"),
    },
    {
        "id": "cam-exit-01",
        "name": "Exit Security Gate",
        "path": os.path.join(VIDEOS_DIR, "camera4.mp4"),
    },
]

# Set to False if you want each video to freeze/stop on its own last frame
# instead of looping back to the start.
LOOP_VIDEOS = True

# 1.0 = real-time playback speed (recommended so trajectory ETAs stay
# meaningful). Increase (e.g. 2.0) to fast-forward through a demo.
PLAYBACK_SPEED = 1.0

_WARMUP_SECONDS = 1.0


# ─── Validation ───────────────────────────────────────────────────────────
def validate_sources(sources: list) -> list:
    """Filters out configured videos whose file is missing, with a warning."""
    valid = []
    print("\n[Step 1/2] Checking recorded video sources...")
    for src in sources:
        path = src["path"]
        print(f"  [{src['name']}] {path} ...", end=" ", flush=True)
        if os.path.isfile(path):
            print("✅ FOUND")
            valid.append(src)
        else:
            print("❌ MISSING (skipped)")
            logger.warning(f"[{src['name']}] Video file not found: {path}")
    return valid


# ─── Main Execution ────────────────────────────────────────────────────────
def main():
    print("=" * 78)
    print(" 🎥 IMCITS — Trajectory Predictor (4 Recorded Videos)")
    print("=" * 78)

    # 1. Initialize Re-ID Identity Engine
    detector = POIDetectorMatcher(
        yolo_model_name="yolov8n.pt",
        targets_dir="targets",
        match_threshold=0.50,
    )
    detector.load_targets()

    # 2. Initialize Camera Topology Graph (4-node topology, unchanged)
    tracker = CameraGraphTracker()
    tracker.setup_default_topology()

    # 3. Validate video files
    live_sources = validate_sources(VIDEO_SOURCES)
    if not live_sources:
        print("\n [ERROR] No valid video files found! Check the 'videos/' folder / paths.")
        sys.exit(1)

    # 4. Start Video Workers
    video_manager = MultiVideoManager()
    for src in live_sources:
        video_manager.add_video(
            src["id"], src["name"], src["path"], loop=LOOP_VIDEOS, playback_speed=PLAYBACK_SPEED
        )

    print(f"\n[Step 2/2] Starting {len(live_sources)} video worker thread(s)...")
    video_manager.start_all()
    print(f"  Warming up streams ({_WARMUP_SECONDS:.0f}s)...", end=" ", flush=True)
    time.sleep(_WARMUP_SECONDS)
    print("done.\n")

    print("=" * 78)
    print(" 🚀 RECORDED-VIDEO 4-SOURCE PERSON TRACKING & TRAJECTORY PREDICTION ACTIVE")
    print("    • Unique persistent Global IDs assigned to each person.")
    print("    • Real-time trajectory prediction forecasts next expected camera node.")
    print("    • Strict 1-to-1 mutual exclusivity enforced per frame.")
    print("    Press 'q' or 'ESC' on any window to exit.")
    print("=" * 78 + "\n")

    last_alert_time: Dict[str, float] = {}

    try:
        while True:
            latest_frames = video_manager.get_latest_frames()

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

                    track = tracker.record_sighting(
                        person_id=person_id,
                        camera_id=cam_id,
                        camera_name=cam_name,
                        confidence=det["match_score"],
                    )

                    next_cam_name = track.predicted_next_name or "End of Network"
                    eta_sec = track.predicted_transit_time
                    prob_percent = int(track.predicted_probability * 100)

                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)

                    label1 = f"ID: {display_name} ({conf*100:.0f}%)"
                    (tw1, th1), _ = cv2.getTextSize(label1, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                    cv2.rectangle(display_frame, (x1, max(0, y1 - 24)), (x1 + tw1 + 8, y1), color, -1)
                    cv2.putText(
                        display_frame, label1, (x1 + 4, max(16, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA,
                    )

                    label2 = f"Next -> {next_cam_name} (~{eta_sec:.0f}s | {prob_percent}%)"
                    (tw2, th2), _ = cv2.getTextSize(label2, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                    cv2.rectangle(display_frame, (x1, y2), (x1 + tw2 + 8, y2 + 20), (30, 30, 30), -1)
                    cv2.putText(
                        display_frame, label2, (x1 + 4, y2 + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA,
                    )

                    if now - last_alert_time.get(f"{person_id}_{cam_id}", 0) >= 3.5:
                        last_alert_time[f"{person_id}_{cam_id}"] = now
                        path_str = " ➔ ".join(track.predicted_path_chain)
                        ts = datetime.fromtimestamp(now).strftime("%H:%M:%S")
                        print("=" * 78)
                        print(f" 🔮 [TRAJECTORY PREDICTION ALERT] [{ts}]")
                        print(f"    Person ID          : {display_name}")
                        print(f"    Current Location   : {cam_name} [{cam_id}]")
                        print(f"    PREDICTED NEXT CAM  : '{next_cam_name}' (ETA: ~{eta_sec:.0f}s | Prob: {prob_percent}%)")
                        print(f"    Forecasted Movement : {path_str}")
                        print("=" * 78 + "\n")

                status_dot = (0, 255, 0) if is_connected else (0, 0, 255)
                worker = video_manager.workers[cam_id]
                banner = (
                    f"{cam_name} | FPS: {fps:.1f} | Active Persons: {len(assigned_detections)} "
                    f"| Loop: {worker.loop_count}"
                )
                cv2.rectangle(display_frame, (0, 0), (w, 35), (25, 25, 25), -1)
                cv2.putText(
                    display_frame, banner, (12, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA,
                )
                cv2.circle(display_frame, (w - 20, 18), 8, status_dot, -1)

                try:
                    win_title = f"IMCITS - {cam_name} ({os.path.basename(worker.video_path)})"
                    cv2.imshow(win_title, display_frame)
                except Exception:
                    pass

            try:
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q'), ord('Q')):
                    print("\nStopping multi-video tracking engine...")
                    break
            except Exception:
                time.sleep(0.04)

    except KeyboardInterrupt:
        print("\nSurveillance engine stopped by user.")
    finally:
        video_manager.stop_all()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        print(" [SHUTDOWN] All video streams closed.")


if __name__ == "__main__":
    main()
