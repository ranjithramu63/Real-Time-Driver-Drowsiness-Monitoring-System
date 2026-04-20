"""
detectors/eye_detector.py
─────────────────────────
Eye State Detector using MediaPipe Face Mesh landmarks.

Tracks:
  • Eye Aspect Ratio (EAR) for both eyes
  • Blink count, duration, frequency
  • PERCLOS percentage (proportion of time eyes are closed)
  • Consecutive closed eye frames
"""

import time
import numpy as np
import config

# ── MediaPipe landmark indices ─────────────────────────────────────────────────
# Left eye  (from driver perspective)
LEFT_EYE  = [362, 385, 387, 263, 373, 380]   # p1..p6
# Right eye
RIGHT_EYE = [33,  160, 158, 133, 153, 144]   # p1..p6


def _euclidean(p1, p2) -> float:
    """2-D Euclidean distance between two (x, y) tuples."""
    return float(np.linalg.norm(np.array(p1) - np.array(p2)))


def _ear(landmarks, eye_indices, img_w: int, img_h: int) -> float:
    """
    Calculate Eye Aspect Ratio for a given set of 6 landmark indices.

    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    """
    pts = [
        (landmarks[i].x * img_w, landmarks[i].y * img_h)
        for i in eye_indices
    ]
    # Vertical distances
    v1 = _euclidean(pts[1], pts[5])   # p2 – p6
    v2 = _euclidean(pts[2], pts[4])   # p3 – p5
    # Horizontal distance
    h  = _euclidean(pts[0], pts[3])   # p1 – p4
    return (v1 + v2) / (2.0 * h + 1e-6)


class EyeDetector:
    """
    Stateful eye-state detector.

    Call `update(face_landmarks, img_w, img_h)` each frame.
    Returns a dict with EAR, blink count, and drowsiness sub-score [0..1].
    """

    def __init__(self):
        self._consec_closed      = 0        # Frames eyes have been closed
        self._blink_count        = 0        # Total blinks this session
        self._blink_start        = None     # Timestamp of current blink start
        self._long_blink_count   = 0        # Blinks > BLINK_DURATION_WARN
        self._ear_history        = []       # Rolling EAR values for PERCLOS
        self._perclos_start      = time.time()
        self._closed_frame_times = []       # For PERCLOS
        self._score              = 0.0

    # ── Public ────────────────────────────────────────────────────────────────

    def update(self, face_landmarks, img_w: int, img_h: int) -> dict:
        """
        Process one frame.  Returns info dict.
        `face_landmarks` is a mediapipe NormalizedLandmarkList.
        """
        lm = face_landmarks.landmark

        left_ear  = _ear(lm, LEFT_EYE,  img_w, img_h)
        right_ear = _ear(lm, RIGHT_EYE, img_w, img_h)
        avg_ear   = (left_ear + right_ear) / 2.0

        now = time.time()
        eyes_closed = avg_ear < config.EAR_THRESHOLD

        # ── Blink / closure tracking ──
        if eyes_closed:
            self._consec_closed += 1
            if self._blink_start is None:
                self._blink_start = now
            self._closed_frame_times.append(now)
        else:
            if self._consec_closed >= config.EAR_CONSEC_FRAMES:
                self._blink_count += 1
                duration = now - (self._blink_start or now)
                if duration > config.BLINK_DURATION_WARN:
                    self._long_blink_count += 1
            self._consec_closed = 0
            self._blink_start   = None

        # ── PERCLOS calculation ───────────────────────────────────────────────
        # Remove timestamps older than PERCLOS_WINDOW seconds
        window_start = now - config.PERCLOS_WINDOW
        self._closed_frame_times = [
            t for t in self._closed_frame_times if t >= window_start
        ]
        # Approximate: each frame ≈ 1/30 s
        closed_seconds = len(self._closed_frame_times) / 30.0
        perclos = min(closed_seconds / config.PERCLOS_WINDOW, 1.0)

        # ── Drowsiness sub-score [0..1] ───────────────────────────────────────
        ear_score    = max(0.0, (config.EAR_THRESHOLD - avg_ear) / config.EAR_THRESHOLD)
        perclos_score = min(perclos / config.PERCLOS_THRESHOLD, 1.0)
        long_blink_score = min(self._long_blink_count / 5.0, 1.0)   # normalise to 5

        score = 0.5 * ear_score + 0.35 * perclos_score + 0.15 * long_blink_score
        self._score = float(np.clip(score, 0.0, 1.0))

        return {
            "ear":             avg_ear,
            "left_ear":        left_ear,
            "right_ear":       right_ear,
            "eyes_closed":     eyes_closed,
            "consec_closed":   self._consec_closed,
            "blink_count":     self._blink_count,
            "long_blinks":     self._long_blink_count,
            "perclos":         perclos,
            "score":           self._score,
        }

    def reset(self):
        self.__init__()
