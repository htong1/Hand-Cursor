"""Pipeline stages. Each milestone fills in the next home:

    camera.py      Camera            (M1)  capture frames
    detector.py    LandmarkDetector  (M1)  wrap MediaPipe -> our landmark contract
    normalizer.py  Normalizer        (M1)  raw landmarks -> normalized [0,1] space
    smoother.py    Smoother          (M2)  EMA, then One-Euro filter
    gestures.py    GestureRecognizer (M3)  FSM over landmarks -> gesture events
    cursor.py      CursorController  (M1)  normalized point -> screen pixels -> OS mouse

Intentionally empty at M0: we don't design a stage's interface until we've
felt the shape of the real data flowing through it.
"""
