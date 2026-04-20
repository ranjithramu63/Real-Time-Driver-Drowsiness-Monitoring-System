"""
detectors/pose_detector.py
──────────────────────────
Full-body posture detector using MediaPipe Pose.

Monitors:
  • Spine/torso angle from vertical (slouch detection)
  • Shoulder symmetry (lateral lean)
  • Drowsiness sub-score [0..1]
"""

import numpy as np
import config

# MediaPipe BlazePose landmark indices (stable across all API versions)
NOSE          = 0
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_HIP      = 23
RIGHT_HIP     = 24


def _angle_from_vertical(p1, p2) -> float:
    """
    Angle (degrees) of the vector p1→p2 from the vertical axis.
    p1 and p2 are (x, y) tuples in image coordinates.
    """
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    # Vertical vector is (0, 1) in image coords
    angle = np.degrees(np.arctan2(abs(dx), abs(dy)))
    return float(angle)


class PoseDetector:
    """
    Stateful body posture detector.

    Call `update(pose_landmarks, img_w, img_h)` each frame.
    """

    def __init__(self):
        self._score = 0.0

    def update(self, pose_landmarks, img_w: int, img_h: int) -> dict:
        lm = pose_landmarks.landmark

        def pt(idx):
            l = lm[idx]
            return (l.x * img_w, l.y * img_h)

        left_shoulder  = pt(LEFT_SHOULDER)
        right_shoulder = pt(RIGHT_SHOULDER)
        left_hip       = pt(LEFT_HIP)
        right_hip      = pt(RIGHT_HIP)

        # Mid-points
        mid_shoulder = (
            (left_shoulder[0] + right_shoulder[0]) / 2,
            (left_shoulder[1] + right_shoulder[1]) / 2,
        )
        mid_hip = (
            (left_hip[0] + right_hip[0]) / 2,
            (left_hip[1] + right_hip[1]) / 2,
        )

        # Spine angle from vertical (slouch)
        spine_angle = _angle_from_vertical(mid_hip, mid_shoulder)

        # Shoulder height difference (lateral lean)
        shoulder_diff = abs(left_shoulder[1] - right_shoulder[1])

        # ── Sub-score ─────────────────────────────────────────────────────────
        spine_score    = min(spine_angle   / config.SPINE_ANGLE_THRESHOLD,   1.0)
        shoulder_score = min(shoulder_diff / config.SHOULDER_DIFF_THRESHOLD, 1.0)

        score = 0.7 * spine_score + 0.3 * shoulder_score
        self._score = float(np.clip(score, 0.0, 1.0))

        return {
            "spine_angle":    spine_angle,
            "shoulder_diff":  shoulder_diff,
            "mid_shoulder":   mid_shoulder,
            "mid_hip":        mid_hip,
            "score":          self._score,
        }

    def reset(self):
        self.__init__()
