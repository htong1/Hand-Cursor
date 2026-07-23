"""CursorController stage: normalized Point -> screen pixels -> OS mouse.

This is the LAST stage and the ONLY one allowed to know a pixel dimension. The
whole pipeline stayed resolution-free precisely so this single conversion is the
only place a screen size appears. Swap to a bigger monitor and only this stage's
numbers change.

macOS: moving the cursor needs Accessibility permission (System Settings ->
Privacy & Security -> Accessibility -> your host app). Without it pynput runs but
silently does nothing.
"""

from pynput.mouse import Controller
from screeninfo import get_monitors

from handcursor.types import Point


class CursorController:
    def __init__(self) -> None:
        self._mouse = Controller()
        # For M1 we drive the primary monitor. get_monitors() also exposes .x/.y
        # offsets, which is what makes multi-monitor possible later.
        primary = next((m for m in get_monitors() if getattr(m, "is_primary", False)),
                       get_monitors()[0])
        self._x0 = primary.x            # top-left offset of this monitor
        self._y0 = primary.y
        self._width = primary.width     # logical points (matches pynput's units)
        self._height = primary.height

    def move_to(self, point: Point) -> None:
        """Map a normalized [0,1] point to a screen pixel and move the mouse.
        pixel = offset + normalized * size, per axis. The offset is 0 on a
        single primary monitor but makes this correct for multi-monitor later.
        """
        screen_x = self._x0 + point.x * self._width
        screen_y = self._y0 + point.y * self._height

        self._mouse.position = (screen_x, screen_y)
