"""GestureRecognizer stage: HandResult -> gesture events.

Grows over M3-M4. It starts with the scale-invariant PINCH METRIC, then we wrap
a finite state machine around it (OPEN -> PINCHING -> ...) so a pinch produces
exactly one click, not dozens.

The metric is the foundation, so we build and eyeball it first.
"""

import math

from handcursor.types import HandResult, INDEX_MCP, INDEX_TIP, PINKY_MCP, THUMB_TIP


def _distance(a, b) -> float:
    """Euclidean distance between two Points, in normalized [0,1] space."""
    return math.hypot(a.x - b.x, a.y - b.y)


def pinch_ratio(hand: HandResult) -> float:
    """How pinched the hand is, scale-invariant (depth cancels out).

        pinch_ratio = dist(thumb tip, index tip) / palm width

    Small when thumb & index touch; large when the hand is open. The SAME value
    whether the hand is near or far, because numerator and denominator both scale
    with apparent hand size.

    YOUR PART: return the ratio.
      * thumb tip  = hand.points[THUMB_TIP],  index tip = hand.points[INDEX_TIP]
      * palm width = distance between hand.points[INDEX_MCP] and hand.points[PINKY_MCP]
      * use the _distance() helper for both, then divide
    """
    p = hand.points
    return _distance(p[THUMB_TIP], p[INDEX_TIP]) / _distance(p[INDEX_MCP], p[PINKY_MCP])
