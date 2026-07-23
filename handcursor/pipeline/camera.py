"""Camera stage: owns the webcam, hands out frames. First stage of the pipeline.

Responsibility boundary: this stage deals in *frames only*. It does NOT know
about MediaPipe, RGB, or landmarks — the detector owns that. It DOES apply the
horizontal mirror, because the mirror is an interaction concern ("my hand moving
right should move right"), and every downstream stage should see one consistent,
already-mirrored world.

Note it returns BGR frames (OpenCV's native order). The detector converts to RGB
internally — colour space is MediaPipe's concern, not the camera's.
"""

import cv2


class Camera:
    def __init__(self, index: int = 0, mirror: bool = True) -> None:
        # Force AVFoundation on macOS (see M0: auto-select can pick FFMPEG and fail).
        self._cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        if not self._cap.isOpened():
            raise RuntimeError(
                f"Could not open camera {index}. Another app may hold it "
                "(quit Zoom/Slack), or try a different index."
            )
        self._mirror = mirror

    def read(self):
        """Return the next mirrored BGR frame, or None if the grab failed."""
        ok, frame = self._cap.read()
        if not ok:
            return None
        if self._mirror:
            frame = cv2.flip(frame, 1)
        return frame

    def close(self) -> None:
        self._cap.release()

    # Support `with Camera() as cam:` so the device is always released, even on
    # a crash mid-loop — the teardown guarantee we talked about at M0.
    def __enter__(self) -> "Camera":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
