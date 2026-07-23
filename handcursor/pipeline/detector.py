"""LandmarkDetector stage: frame -> HandResult | None.

This is the FIREWALL. MediaPipe types enter here and must NOT leave. Everything
downstream sees only our own Point / HandResult (from handcursor.types). If
MediaPipe changes its API again, only this file changes.
"""

import time
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from handcursor.types import HandResult, Point

_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "hand_landmarker.task"


class LandmarkDetector:
    def __init__(self, num_hands: int = 1) -> None:
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(_MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def detect(self, frame_bgr) -> HandResult | None:
        # --- MediaPipe plumbing (done — same as the spike) ---
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        timestamp_ms = int(time.perf_counter() * 1000)   # must be monotonic increasing
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        # `result.hand_landmarks` is a list, one entry per detected hand.
        #   - no hand  -> [] (empty list)
        #   - one hand -> [ [lm0, lm1, ..., lm20] ]   (21 landmarks)
        # each lm has .x and .y already normalized to [0, 1].

        # Cross the firewall: MediaPipe result -> our HandResult | None.
        # "No hand" is the ABSENCE of a result (None), per the contract. Guarding
        # the empty case first is what makes the [0] index below safe.
        # (num_hands=1, so the first entry is the only hand we care about.)
        if not result.hand_landmarks:
            return None

        landmarks = result.hand_landmarks[0]          # the 21 landmarks
        points = [Point(lm.x, lm.y) for lm in landmarks]
        return HandResult(points=points)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "LandmarkDetector":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
