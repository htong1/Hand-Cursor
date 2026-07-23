"""Hand-tracking cursor: a decoupled pipeline of single-responsibility stages.

    Camera -> Landmark Detector -> Normalizer -> Smoother -> Gesture Recognizer -> Cursor Controller

Each stage talks to its neighbors only through a stable data contract, so any
stage can be reimplemented without touching the others. See handcursor/pipeline/.
"""
