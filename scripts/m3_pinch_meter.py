"""M3 diagnostic: watch the scale-invariant pinch ratio live.

No cursor control — this exists only to SEE the number so we can choose FSM
thresholds from real data instead of guessing. Two things to verify:
  1. The ratio DROPS when you pinch, RISES when you open.
  2. The ratio stays ~constant when you just move your hand nearer/farther while
     holding a fixed pose. That's scale invariance working.

Run from the repo root:  python scripts/m3_pinch_meter.py
Quit: focus this window, ESC or 'q'.
"""

import cv2

from handcursor.pipeline.camera import Camera
from handcursor.pipeline.detector import LandmarkDetector
from handcursor.pipeline.gestures import pinch_ratio
from handcursor.types import INDEX_MCP, INDEX_TIP, PINKY_MCP, THUMB_TIP


def _px(point, w, h):
    return (int(point.x * w), int(point.y * h))


def main() -> None:
    with Camera(index=0) as camera, LandmarkDetector() as detector:
        while True:
            frame = camera.read()
            if frame is None:
                continue
            h, w = frame.shape[:2]

            hand = detector.detect(frame)
            if hand is not None:
                p = hand.points
                ratio = pinch_ratio(hand)

                # GREEN line = the pinch span (thumb tip <-> index tip, the numerator).
                cv2.line(frame, _px(p[THUMB_TIP], w, h), _px(p[INDEX_TIP], w, h), (0, 255, 0), 2)
                # BLUE line = the palm-width ruler (5 <-> 17, the denominator).
                cv2.line(frame, _px(p[INDEX_MCP], w, h), _px(p[PINKY_MCP], w, h), (255, 150, 0), 2)

                cv2.putText(frame, f"pinch ratio: {ratio:.3f}", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 2)
                # A simple bar so the trend is obvious at a glance (assume ratio ~0..1.5).
                bar = int(min(ratio, 1.5) / 1.5 * (w - 20))
                cv2.rectangle(frame, (10, 55), (10 + bar, 80), (0, 255, 0), -1)
            else:
                cv2.putText(frame, "no hand", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 2)

            cv2.imshow("M3 - pinch ratio meter (ESC/q to quit)", frame)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
