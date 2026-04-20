"""
detectors/hand_detector.py
──────────────────────────
Hand & grip detector using MediaPipe Hands.

Monitors:
  • Hand presence (detected vs absent timer)
  • Wrist tremor (std-dev of position over a sliding window)
  • Grip inactivity (no movement for N seconds)
  • Drowsiness sub-score [0..1]
"""

import time
import collections
import numpy as np
import config

# MediaPipe Hand landmark indices (stable across all API versions)
WRIST = 0


class HandDetector:
    """
    Stateful hand/grip detector.

    Call `update(multi_hand_landmarks, img_w, img_h)` each frame.
    `multi_hand_landmarks` can be None if no hands detected.
    """

    _WINDOW_FRAMES = 30  # Sliding window for tremor calculation

    def __init__(self):
        self._wrist_positions: collections.deque = collections.deque(
            maxlen=self._WINDOW_FRAMES
        )
        self._last_moved_time  = time.time()
        self._last_seen_time   = time.time()
        self._hand_absent      = False
        self._prev_wrist       = None
        self._score            = 0.0

    def update(self, multi_hand_landmarks, img_w: int, img_h: int) -> dict:
        now = time.time()

        if not multi_hand_landmarks:
            absent_secs = now - self._last_seen_time
            score = min(absent_secs / config.HAND_ABSENT_SECS, 1.0)
            self._score = float(score)
            return {
                "hand_detected":  False,
                "absent_secs":    absent_secs,
                "tremor":         0.0,
                "inactive_secs":  0.0,
                "score":          self._score,
            }

        # Use first detected hand (primary hand on wheel)
        lm = multi_hand_landmarks[0].landmark
        wrist_x = lm[WRIST].x * img_w
        wrist_y = lm[WRIST].y * img_h
        wrist   = np.array([wrist_x, wrist_y])

        self._last_seen_time = now
        self._wrist_positions.append(wrist)

        # ── Tremor ────────────────────────────────────────────────────────────
        if len(self._wrist_positions) >= 5:
            pts = np.array(self._wrist_positions)
            tremor = float(np.std(pts, axis=0).max())
        else:
            tremor = 0.0

        # ── Grip inactivity ───────────────────────────────────────────────────
        if self._prev_wrist is not None:
            movement = float(np.linalg.norm(wrist - self._prev_wrist))
            if movement > 1.5:
                self._last_moved_time = now
        self._prev_wrist = wrist
        inactive_secs = now - self._last_moved_time

        # ── Sub-score [0..1] ──────────────────────────────────────────────────
        tremor_score   = min(tremor     / config.HAND_TREMOR_THRESHOLD, 1.0)
        inactive_score = min(inactive_secs / config.HAND_INACTIVE_SECS, 1.0)

        # Tremor is a warning sign; inactivity is another
        score = 0.6 * tremor_score + 0.4 * inactive_score
        self._score = float(np.clip(score, 0.0, 1.0))

        return {
            "hand_detected":  True,
            "absent_secs":    0.0,
            "tremor":         tremor,
            "inactive_secs":  inactive_secs,
            "score":          self._score,
        }

    def reset(self):
        self.__init__()
