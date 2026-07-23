"""Normalizer stage: a normalized point -> a normalized point.

Both sides live in [0, 1] space. Its job is to remap WHERE your hand comfortably
goes (an inner "active region" of the frame) onto WHERE the cursor can go (the
full screen). The inner ~60% of the frame stretches to fill the whole screen, so
you don't have to jam your finger into the frame's corners (also where tracking
is worst).

At M1 this was the identity function; the seam was reserved so exactly this
change touches no other stage.

Deliberately a Point -> Point transform: choosing WHICH landmark drives the
cursor is the app's decision, so this stays a pure, trivially-testable mapping.
"""

from dataclasses import dataclass

from handcursor.types import Point


@dataclass(frozen=True)
class ActiveRegion:
    """The inner rectangle of the frame that maps to the full screen, in
    normalized [0, 1] frame coordinates.

    Default = full frame (identity, gain 1.0). We tested a shrunken region by
    feel (M2) and found that on this camera + seating, full-frame already reaches
    every screen corner comfortably, so amplification only cost precision. The
    region stays configurable — a different camera/mount, or a future calibration
    step, can opt into a smaller box — but the DEFAULT is no amplification."""
    x_min: float = 0.0
    x_max: float = 1.0
    y_min: float = 0.0
    y_max: float = 1.0


def _clamp01(v: float) -> float:
    """Pin a value into [0, 1]. Fingers stray outside the active region (into the
    margin); without this the cursor would fly off-screen or wrap."""
    return max(0.0, min(1.0, v))


class Normalizer:
    def __init__(self, region: ActiveRegion | None = None) -> None:
        self._region = region or ActiveRegion()

    def normalize(self, point: Point) -> Point:
        """Map `point` from the active region onto full [0, 1] screen space.

        YOUR PART: fill in out_x and out_y.
          * the active region spans self._region.x_min .. x_max on the x axis
          * a point AT x_min should become 0.0; a point AT x_max should become 1.0
          * so: out = (value - lo) / (hi - lo)     (then clamp — done for you)
          * same idea for y with y_min / y_max
        """
        r = self._region
        out_x = (point.x - r.x_min) / (r.x_max - r.x_min)
        out_y = (point.y - r.y_min) / (r.y_max - r.y_min)

        return Point(_clamp01(out_x), _clamp01(out_y))
