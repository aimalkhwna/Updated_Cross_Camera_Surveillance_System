"""
IMCITS — Live Multi-Camera Stream Ingestion Worker

Captures live frames concurrently from multiple video sources:
- DirectShow devices
- Device IDs
- RTSP / HTTP streams

Each camera gets its own background thread.
Only the newest frames are retained.
"""

from __future__ import annotations

import os
import cv2
import time
import threading
import logging
import numpy as np

from queue import Queue, Empty
from typing import Dict, Optional, Tuple, Union


logger = logging.getLogger(__name__)

_MIN_FRAME_BRIGHTNESS = 5.0
_WARMUP_READS = 10

_VIDEO_FILE_EXTENSIONS = (
    ".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".m4v", ".mpg", ".mpeg", ".webm"
)


def _is_video_file(source: Union[int, str]) -> bool:
    """True if `source` looks like a path to a recorded video file (as
    opposed to a device index or an RTSP/HTTP live stream)."""
    if not isinstance(source, str):
        return False
    if source.startswith(("rtsp://", "http://", "https://")):
        return False
    return os.path.splitext(source)[1].lower() in _VIDEO_FILE_EXTENSIONS


class CameraStreamWorker:
    """
    Background worker for a single LIVE camera stream.
    """

    def __init__(
        self,
        camera_id: str,
        camera_name: str,
        source: Union[int, str],
        loop_video: bool = True,
        playback_speed: float = 1.0,
    ) -> None:

        self.camera_id = camera_id
        self.camera_name = camera_name
        self.source = source

        # Recorded-file playback options (ignored for live device/RTSP sources)
        self.is_video_file: bool = _is_video_file(source)
        self.loop_video = loop_video
        self.playback_speed = max(0.01, playback_speed)

        self.running = False
        self.thread: Optional[threading.Thread] = None

        self.frame_queue: Queue[np.ndarray] = Queue(maxsize=2)

        self.last_frame: Optional[np.ndarray] = None

        self.fps: float = 0.0
        self.is_connected: bool = False

        self._blank_streak: int = 0
        self._video_native_fps: float = 0.0

    # ---------------------------------------------------------
    # START
    # ---------------------------------------------------------

    def start(self) -> None:

        if self.running:
            return

        self.running = True

        self.thread = threading.Thread(
            target=self._capture_loop,
            daemon=True,
            name=f"CamThread-{self.camera_id}",
        )

        self.thread.start()

        logger.info(
            f"Started camera worker "
            f"[{self.camera_id}] ({self.camera_name}) "
            f"-> Source: {self.source}"
        )

    # ---------------------------------------------------------
    # STOP
    # ---------------------------------------------------------

    def stop(self) -> None:

        self.running = False

        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)

        logger.info(
            f"Stopped camera worker "
            f"[{self.camera_id}] ({self.camera_name})"
        )

    # ---------------------------------------------------------
    # OPEN CAMERA
    # ---------------------------------------------------------

    def _open_cap(self) -> Optional[cv2.VideoCapture]:

        src = self.source

        if isinstance(src, str) and src.isdigit():
            src = int(src)

        cap = None

        # -----------------------------------------------------
        # Recorded video file
        # -----------------------------------------------------

        if isinstance(src, str) and self.is_video_file:

            if not os.path.isfile(src):
                logger.error(f"[{self.camera_id}] Video file not found: {src}")
                return None

            cap = cv2.VideoCapture(src)

            if cap and cap.isOpened():
                native_fps = cap.get(cv2.CAP_PROP_FPS)
                # Some codecs/containers report 0 or nonsense FPS; fall back
                # to a sane default rather than dividing by zero later.
                self._video_native_fps = native_fps if native_fps and native_fps > 1 else 25.0
                return cap

            return None

        # -----------------------------------------------------
        # Physical / virtual camera
        # -----------------------------------------------------

        if isinstance(src, int):

            # First try DirectShow
            cap = cv2.VideoCapture(
                src,
                cv2.CAP_DSHOW
            )

            # Fallback to MSMF
            if not cap or not cap.isOpened():

                if cap:
                    cap.release()

                cap = cv2.VideoCapture(
                    src,
                    cv2.CAP_MSMF
                )

            # Final fallback
            if not cap or not cap.isOpened():

                if cap:
                    cap.release()

                cap = cv2.VideoCapture(src)

        # -----------------------------------------------------
        # RTSP / HTTP
        # -----------------------------------------------------

        else:

            cap = cv2.VideoCapture(src)

        # -----------------------------------------------------
        # Verify
        # -----------------------------------------------------

        if cap and cap.isOpened():

            # Keep buffer small for low latency
            try:
                cap.set(
                    cv2.CAP_PROP_BUFFERSIZE,
                    1
                )
            except Exception:
                pass

            return cap

        return None

    # ---------------------------------------------------------
    # WARMUP
    # ---------------------------------------------------------

    def _flush_warmup(
        self,
        cap: cv2.VideoCapture
    ) -> None:

        # Warmup reads exist to let a physical camera's auto-exposure settle
        # and to flush its internal buffer. A recorded file has neither
        # problem and warming it up would just throw away real frames.
        if self.is_video_file:
            return

        for _ in range(_WARMUP_READS):

            cap.grab()

            time.sleep(0.03)

    # ---------------------------------------------------------
    # BLACK FRAME CHECK
    # ---------------------------------------------------------

    def _is_blank(
        self,
        frame: np.ndarray
    ) -> bool:

        return float(frame.mean()) < _MIN_FRAME_BRIGHTNESS

    # ---------------------------------------------------------
    # CAPTURE LOOP
    # ---------------------------------------------------------

    def _capture_loop(self) -> None:

        while self.running:

            cap = self._open_cap()

            if not cap:

                self.is_connected = False

                logger.warning(
                    f"[{self.camera_id}] "
                    f"Could not open source {self.source}. "
                    f"Retrying in 3s..."
                )

                time.sleep(3.0)

                continue

            # -------------------------------------------------
            # Warmup
            # -------------------------------------------------

            logger.debug(
                f"[{self.camera_id}] "
                f"Flushing {_WARMUP_READS} warmup frames..."
            )

            self._flush_warmup(cap)

            self.is_connected = True
            self._blank_streak = 0

            frame_count = 0
            start_time = time.time()

            # Target inter-frame delay for recorded playback, so a video
            # shot at (say) 30fps plays back at 30fps instead of as fast as
            # the decoder can chew through it.
            target_frame_interval = (
                (1.0 / self._video_native_fps) / self.playback_speed
                if self.is_video_file and self._video_native_fps > 0
                else 0.0
            )
            next_frame_due = time.time()

            # -------------------------------------------------
            # READ LOOP
            # -------------------------------------------------

            while self.running and cap.isOpened():

                ret, frame = cap.read()

                if not ret or frame is None:

                    if self.is_video_file:
                        if self.loop_video:
                            logger.info(
                                f"[{self.camera_id}] "
                                f"Reached end of video file, looping playback..."
                            )
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            next_frame_due = time.time()
                            continue
                        else:
                            logger.info(
                                f"[{self.camera_id}] "
                                f"Reached end of video file (loop_video=False). Stopping worker."
                            )
                            self.running = False
                            break

                    logger.warning(
                        f"Empty frame / read failure on "
                        f"[{self.camera_id}] "
                        f"({self.camera_name}). "
                        f"Reconnecting..."
                    )

                    break

                # -------------------------------------------------
                # Ignore black frames
                # -------------------------------------------------

                if self._is_blank(frame):

                    self._blank_streak += 1

                    if self._blank_streak % 30 == 1:

                        logger.debug(
                            f"[{self.camera_id}] "
                            f"Blank frame #{self._blank_streak}"
                        )

                    time.sleep(0.05)

                    continue

                self._blank_streak = 0

                # -------------------------------------------------
                # Pace recorded playback to the source video's real FPS
                # -------------------------------------------------

                if self.is_video_file and target_frame_interval > 0:
                    next_frame_due += target_frame_interval
                    delay = next_frame_due - time.time()
                    if delay > 0:
                        time.sleep(delay)
                    else:
                        # We've fallen behind (slow decode/processing) -
                        # don't try to "catch up" by bursting frames.
                        next_frame_due = time.time()

                # -------------------------------------------------
                # Save newest frame
                # -------------------------------------------------

                self.last_frame = frame

                # -------------------------------------------------
                # Queue newest frame
                # -------------------------------------------------

                if not self.frame_queue.full():

                    try:
                        self.frame_queue.put_nowait(frame)
                    except Exception:
                        pass

                else:

                    try:

                        self.frame_queue.get_nowait()

                    except Empty:
                        pass

                    try:

                        self.frame_queue.put_nowait(frame)

                    except Exception:
                        pass

                # -------------------------------------------------
                # FPS
                # -------------------------------------------------

                frame_count += 1

                elapsed = time.time() - start_time

                if elapsed >= 1.0:

                    self.fps = frame_count / elapsed

                    frame_count = 0
                    start_time = time.time()

            # -----------------------------------------------------
            # RELEASE
            # -----------------------------------------------------

            cap.release()

            self.is_connected = False

            if self.running:

                logger.info(
                    f"[{self.camera_id}] "
                    f"Reconnecting in 2s..."
                )

                time.sleep(2.0)

    # ---------------------------------------------------------
    # READ FRAME
    # ---------------------------------------------------------

    def read_frame(
        self
    ) -> Optional[np.ndarray]:

        if self.last_frame is not None:

            return self.last_frame.copy()

        return None


# =============================================================
# MULTI CAMERA MANAGER
# =============================================================

class MultiCameraManager:
    """
    Manages multiple LIVE camera workers.
    """

    def __init__(self) -> None:

        self.workers: Dict[
            str,
            CameraStreamWorker
        ] = {}

    # ---------------------------------------------------------
    # ADD CAMERA
    # ---------------------------------------------------------

    def add_camera(
        self,
        camera_id: str,
        camera_name: str,
        source: Union[int, str],
        loop_video: bool = True,
        playback_speed: float = 1.0,
    ) -> None:

        if camera_id in self.workers:

            self.workers[camera_id].stop()

        worker = CameraStreamWorker(
            camera_id,
            camera_name,
            source,
            loop_video=loop_video,
            playback_speed=playback_speed,
        )

        self.workers[camera_id] = worker

    # ---------------------------------------------------------
    # START ALL
    # ---------------------------------------------------------

    def start_all(self) -> None:

        for worker in self.workers.values():

            worker.start()

    # ---------------------------------------------------------
    # STOP ALL
    # ---------------------------------------------------------

    def stop_all(self) -> None:

        for worker in self.workers.values():

            worker.stop()

    # ---------------------------------------------------------
    # GET LATEST FRAMES
    # ---------------------------------------------------------

    def get_latest_frames(
        self
    ) -> Dict[
        str,
        Tuple[
            str,
            Optional[np.ndarray],
            float,
            bool
        ]
    ]:

        results = {}

        for camera_id, worker in self.workers.items():

            results[camera_id] = (
                worker.camera_name,
                worker.read_frame(),
                worker.fps,
                worker.is_connected,
            )

        return results