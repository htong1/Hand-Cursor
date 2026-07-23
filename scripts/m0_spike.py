"""M0 spike: webcam -> MediaPipe HandLandmarker (Tasks API) -> draw 21 landmarks.

Goal: SEE tracking work. No cursor, no smoothing, no gestures.

NOTE ON THE API: the Python-3.13 MediaPipe wheel ships ONLY the modern Tasks
API — the legacy `mp.solutions.hands` module (and its `drawing_utils`) is gone.
So we drive `vision.HandLandmarker` directly and draw the skeleton ourselves.
Drawing it by hand is a feature, not a chore: it makes the normalized [0,1]
coordinate space visible, and the `x * w, y * h` mapping below is a preview of
exactly what the final CursorController does — only with SCREEN dimensions
instead of frame dimensions.

Deliberately a single flat script. At M1 we carve its two jobs (capture,
detect+draw) into the Camera and LandmarkDetector stages.

Run from the repo root:  python scripts/m0_spike.py
Quit: ESC or 'q'.
"""

import time
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"

# The 21 landmarks form a fixed skeleton. These edges are MediaPipe's standard
# HAND_CONNECTIONS, which we used to get for free from the (now-absent) solutions
# module. Index order: 0=wrist, 4=thumb tip, 8=index tip, 12/16/20 the other tips.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),           # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),           # index
    (5, 9), (9, 10), (10, 11), (11, 12),      # middle
    (9, 13), (13, 14), (14, 15), (15, 16),    # ring
    (13, 17), (17, 18), (18, 19), (19, 20),   # pinky
    (0, 17),                                  # palm base
]


def draw_hand(frame_bgr, landmarks) -> None:
    """Draw one hand's skeleton. `landmarks` are normalized [0,1]; we scale to
    pixels here. This is the same normalized->pixel step the cursor stage will do."""
    h, w = frame_bgr.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame_bgr, pts[a], pts[b], (255, 255, 255), 2)
    for x, y in pts:
        cv2.circle(frame_bgr, (x, y), 4, (0, 0, 255), -1)


def main() -> None:
    if not MODEL_PATH.exists():
        raise SystemExit(f"Model not found at {MODEL_PATH}. Download hand_landmarker.task first.")

    # Tasks API builds the detector from an options object. Note the confidence
    # knobs: detection (palm found?), presence (still a hand?), tracking (are the
    # landmarks reliable?) — three gates that expose MediaPipe's staged pipeline.
    # VIDEO mode is synchronous: we hand it frames in order with a monotonic
    # timestamp, and it keeps tracking state between them. (LIVE_STREAM mode is
    # the async, frame-dropping upgrade we'd reach for later to shave latency.)
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    # On macOS, force the native AVFoundation backend. Left to auto-select,
    # OpenCV may pick FFMPEG, which can't drive the Mac camera and fails with
    # "Failed list devices for backend avfoundation". CAP_AVFOUNDATION skips
    # that guesswork. (CAMERA_INDEX 0 is usually the built-in cam; try 1 if it
    # grabs your Continuity/iPhone camera instead.)
    CAMERA_INDEX = 0
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        raise SystemExit(
            f"Could not open camera {CAMERA_INDEX}. Most likely another app holds it "
            "(quit Zoom / Slack / Photo Booth), or try a different CAMERA_INDEX."
        )

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        prev = time.perf_counter()
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                continue

            # Mirror so your hand moving right moves right on screen.
            frame_bgr = cv2.flip(frame_bgr, 1)

            # OpenCV decodes BGR; MediaPipe wants RGB. Wrong channels != error,
            # just quietly worse tracking.
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

            # VIDEO mode requires a monotonically increasing timestamp (ms).
            timestamp_ms = int(time.perf_counter() * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            for hand in result.hand_landmarks:   # list is empty when no hand is seen
                draw_hand(frame_bgr, hand)

            # FPS = latency budget. Watch it dip when a hand first appears (the
            # heavy palm detector fires) vs. steady tracking afterward.
            now = time.perf_counter()
            fps = 1.0 / (now - prev)
            prev = now
            cv2.putText(frame_bgr, f"{fps:4.1f} FPS", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

            cv2.imshow("M0 - hand tracking spike (ESC/q to quit)", frame_bgr)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
