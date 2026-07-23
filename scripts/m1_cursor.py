"""M1/M2: index fingertip (landmark 8) drives the real OS cursor.

The pipeline assembled:  Camera -> LandmarkDetector -> Normalizer -> CursorController

M2 adds the active region: the Normalizer stretches an inner rectangle of the
frame to the full screen. Smaller region = more amplification (small hand motion,
big cursor motion) but the cursor "runs ahead" of your finger. Larger region =
more direct/1:1 but you must move more. There's no universally right size — it's
a reach-vs-directness tradeoff, so DIAL IT and feel your sweet spot.

Run from the repo root:  python scripts/m1_cursor.py
Controls (focus this window):
    [ / ]   shrink / grow the active region  (more gain / more 1:1)
    ESC / q quit           (or take your hand out of frame to stop the cursor)
"""

import time

import cv2

from handcursor.pipeline.camera import Camera
from handcursor.pipeline.cursor import CursorController
from handcursor.pipeline.detector import LandmarkDetector
from handcursor.pipeline.normalizer import ActiveRegion, Normalizer
from handcursor.types import INDEX_TIP


def _square_region(margin: float) -> ActiveRegion:
    """A centered square active region with `margin` dead space on each side.
    margin=0.0 -> full frame (gain 1.0, M1 behaviour); margin=0.2 -> inner 60%."""
    return ActiveRegion(margin, 1.0 - margin, margin, 1.0 - margin)


def main() -> None:
    margin = 0.2                       # start at inner 60%
    normalizer = Normalizer(_square_region(margin))
    cursor = CursorController()

    with Camera(index=0) as camera, LandmarkDetector() as detector:
        prev = time.perf_counter()
        while True:
            frame = camera.read()
            if frame is None:
                continue
            fh, fw = frame.shape[:2]

            hand = detector.detect(frame)          # HandResult | None

            if hand is not None:
                control = hand.points[INDEX_TIP]   # raw fingertip, in [0,1]
                target = normalizer.normalize(control)  # active region -> full screen
                cursor.move_to(target)             # [0,1] -> screen px -> mouse

                # GREEN dot = raw fingertip. The gap between it and the OS cursor
                # is the amplification, made visible: at the center they coincide;
                # toward the edges the cursor runs ahead by the gain factor.
                cv2.circle(frame, (int(control.x * fw), int(control.y * fh)), 10, (0, 255, 0), -1)

            # The active region: inside this box you have control; outside, the
            # cursor clamps to the screen edge. This box stretches to fill the screen.
            region = _square_region(margin)
            cv2.rectangle(frame,
                          (int(region.x_min * fw), int(region.y_min * fh)),
                          (int(region.x_max * fw), int(region.y_max * fh)),
                          (255, 200, 0), 2)

            now = time.perf_counter()
            fps = 1.0 / (now - prev)
            prev = now
            span = 1.0 - 2.0 * margin              # region width/height in [0,1]
            gain = 1.0 / span if span > 0 else float("inf")
            status = "HAND" if hand is not None else "no hand"
            cv2.putText(frame, f"{fps:4.1f} FPS  |  {status}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, f"region {span*100:2.0f}%  gain {gain:.2f}x  ([ ] to change)",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 0), 2)

            cv2.imshow("M2 - active region (focus window; [ ] resize, ESC/q quit)", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            elif key == ord("["):                  # shrink region -> more gain
                margin = min(0.45, margin + 0.02)
                normalizer = Normalizer(_square_region(margin))
            elif key == ord("]"):                  # grow region -> toward 1:1
                margin = max(0.0, margin - 0.02)
                normalizer = Normalizer(_square_region(margin))

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
