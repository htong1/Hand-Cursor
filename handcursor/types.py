"""The pipeline's data contracts — the shapes that flow between stages.

This module is the FIREWALL. Stages speak to each other only through the types
defined here, never through a library's own types (e.g. MediaPipe's
NormalizedLandmark). That's what lets us swap the detector — or survive MediaPipe
breaking its API again — without any other stage noticing.

Coordinate rule: every value here is normalized to [0, 1], origin top-left,
y pointing down (MediaPipe's native space). Pixels appear only at the very ends
of the pipeline (camera in, screen out), never in here.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Point:
    """One landmark in normalized [0, 1] space. frozen=True -> immutable:
    a point that's been measured shouldn't be mutated in place by a later stage."""
    x: float
    y: float


@dataclass(frozen=True)
class HandResult:
    """One detected hand: always exactly 21 landmarks, in MediaPipe index order.

    Design decision (see M1): the detector returns `HandResult | None`. "No hand
    in frame" is modeled by the ABSENCE of a result (None), not by a HandResult
    with an empty list. So if a HandResult exists, `points` is guaranteed full —
    the "present but empty" nonsense state is unrepresentable.
    """
    points: list[Point]   # len == 21


# Named landmark indices — so downstream code reads `points[INDEX_TIP]`, not
# `points[8]`. These are fixed by MediaPipe's hand model.
WRIST = 0
THUMB_TIP = 4
INDEX_MCP = 5      # base knuckle of the index finger
INDEX_TIP = 8
MIDDLE_MCP = 9     # base knuckle of the middle finger
MIDDLE_TIP = 12
RING_TIP = 16
PINKY_MCP = 17     # base knuckle of the pinky
PINKY_TIP = 20
