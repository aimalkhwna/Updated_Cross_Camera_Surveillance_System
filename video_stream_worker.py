"""
IMCITS — Recorded-Video Multi-Source Ingestion Worker
======================================================

Drop-in replacement for `live_camera_streamer.MultiCameraManager` that reads
from 4 recorded video files instead of live camera devices/RTSP streams.

Why not just call cv2.VideoCapture(path) directly in the main loop?
- Video files decode as fast as the disk/CPU allow, which is normally much
  faster than the video's real frame rate. If you don't pace playback, your
  "trajectory ETA / transit time" predictions become meaningless because the
  clock inside the pipeline no longer matches wall-clock time.
- This worker throttles each video to its own native FPS (read from the file
  itself), runs each source on its own thread (so 4 videos "play" concurrently,
  simulating 4 simultaneous camera feeds), and loops back to frame 0 when a
  video ends, so a demo can run indefinitely like a live feed would.

Public API intentionally mirrors live_camera_streamer.py:
    - VideoFileStreamWorker  (== CameraStreamWorker)
    - MultiVideoManager      (== MultiCameraManager)
so `main_surveillance_runner.py` needs only minimal changes to switch sources.
"""

from __future__ import annotations

import cv2
import time
import threading
import logging
import numpy as np
from queue import Queue, Empty
from typing import Dict, Optional, Tuple

logger = logging.getLogger(__name__)

# Fallback FPS if a video file reports 0 / bogus FPS metadata
_DEFAULT_FPS = 25.0


class VideoFileStreamWorker:
    """
    Background worker thread for a single recorded-video "camera" source.
    Paces frame delivery to the video's real FPS and loops on EOF.
    """

    def __init__(
        self,
        camera_id: str,
        camera_name: str,
        video_path: str,
        loop: bool = True,
        playback_speed: float = 1.0,
    ) -> None:
        self.camera_id = camera_id
        self.camera_name = camera_name
        self.video_path = video_path
        self.loop = loop
        # >1.0 = play faster than real time, <1.0 = slower
        self.playback_speed = max(0.01, playback_speed)

        self.running = False
        self.thread: Optional[threading.Thread] = None
        self.frame_queue: "Queue[np.ndarray]" = Queue(maxsize=2)
        self.last_frame: Optional[np.ndarray] = None
        self.fps: float = 0.0
        self.source_fps: float = _DEFAULT_FPS
        self.is_connected: bool = False
        self.total_frames: int = 0
        self.current_frame_index: int = 0
        self.loop_count: int = 0

    # ------------------------------------------------------------------ #
    def start(self) -> None:
        if self.running:
            return
        self.running = True
        self.thread = threading.Thread(
            target=self._playback_loop, daemon=True, name=f"VideoThread-{self.camera_id}"
        )
        self.thread.start()
        logger.info(
            f"Started video worker [{self.camera_id}] ({self.camera_name}) -> File: {self.video_path}"
        )

    def stop(self) -> None:
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        logger.info(f"Stopped video worker [{self.camera_id}] ({self.camera_name})")

    # ------------------------------------------------------------------ #
    def _open_cap(self) -> Optional[cv2.VideoCapture]:
        cap = cv2.VideoCapture(self.video_path)
        if not cap or not cap.isOpened():
            return None

        raw_fps = cap.get(cv2.CAP_PROP_FPS)
        self.source_fps = raw_fps if raw_fps and raw_fps > 1.0 else _DEFAULT_FPS
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return cap

    def _playback_loop(self) -> None:
        cap = self._open_cap()
        if not cap:
            self.is_connected = False
            logger.error(f"[{self.camera_id}] Could not open video file: {self.video_path}")
            self.running = False
            return

        self.is_connected = True
        frame_interval = 1.0 / (self.source_fps * self.playback_speed)

        frame_count = 0
        fps_window_start = time.time()

        while self.running:
            loop_start = time.time()

            ret, frame = cap.read()
            self.current_frame_index += 1

            if not ret or frame is None:
                # End of file
                if self.loop:
                    self.loop_count += 1
                    logger.info(
                        f"[{self.camera_id}] Video ended, looping (loop #{self.loop_count})."
                    )
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self.current_frame_index = 0
                    continue
                else:
                    logger.info(f"[{self.camera_id}] Video ended (no loop). Stopping worker.")
                    break

            self.last_frame = frame
            if not self.frame_queue.full():
                self.frame_queue.put(frame)
            else:
                try:
                    self.frame_queue.get_nowait()
                    self.frame_queue.put(frame)
                except Empty:
                    pass

            frame_count += 1
            elapsed_window = time.time() - fps_window_start
            if elapsed_window >= 1.0:
                self.fps = frame_count / elapsed_window
                frame_count = 0
                fps_window_start = time.time()

            # Pace playback to the source's real FPS (accounting for the
            # time already spent decoding/processing this iteration).
            elapsed = time.time() - loop_start
            sleep_time = frame_interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

        cap.release()
        self.is_connected = False

    def read_frame(self) -> Optional[np.ndarray]:
        """Returns the latest frame or None."""
        if self.last_frame is not None:
            return self.last_frame.copy()
        return None


class MultiVideoManager:
    """
    Manager for orchestrating multiple recorded-video stream workers.
    Same interface as live_camera_streamer.MultiCameraManager.
    """

    def __init__(self) -> None:
        self.workers: Dict[str, VideoFileStreamWorker] = {}

    def add_video(
        self,
        camera_id: str,
        camera_name: str,
        video_path: str,
        loop: bool = True,
        playback_speed: float = 1.0,
    ) -> None:
        if camera_id in self.workers:
            self.workers[camera_id].stop()
        worker = VideoFileStreamWorker(
            camera_id, camera_name, video_path, loop=loop, playback_speed=playback_speed
        )
        self.workers[camera_id] = worker

    def start_all(self) -> None:
        for w in self.workers.values():
            w.start()

    def stop_all(self) -> None:
        for w in self.workers.values():
            w.stop()

    def get_latest_frames(self) -> Dict[str, Tuple[str, Optional[np.ndarray], float, bool]]:
        """
        Returns {camera_id: (camera_name, frame, fps, is_connected)} for all sources.
        """
        results = {}
        for cid, w in self.workers.items():
            results[cid] = (w.camera_name, w.read_frame(), w.fps, w.is_connected)
        return results
