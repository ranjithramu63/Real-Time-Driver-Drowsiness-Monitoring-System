"""
detectors/head_pose.py
──────────────────────
Head Pose Estimator using MediaPipe Face Mesh + OpenCV solvePnP.

Computes:
  • Yaw   – left/right rotation
  • Pitch – up/down tilt (nodding)
  • Roll  – sideways tilt
  • Nod count within a sliding window
  • Drowsiness sub-score [0..1]
"""

import time
import math
import numpy as np
import cv2
import config

# ── 3-D reference points for a generic face model (unit: mm) ──────────────────
MODEL_POINTS_3D = np.array([
    (0.0,    0.0,    0.0),    # Nose tip            [1]
    (0.0,  -63.6, -12.5),    # Chin                [152]
    (-43.3,  32.7, -26.0),   # Left eye corner     [133]
    (43.3,   32.7, -26.0),   # Right eye corner    [362]
    (-28.9, -28.9, -24.1),   # Left mouth corner   [61]
    (28.9,  -28.9, -24.1),   # Right mouth corner  [291]
], dtype=np.float64)

# Corresponding MediaPipe landmark indices
LANDMARK_INDICES = [1, 152, 133, 362, 61, 291]


class HeadPoseDetector:
    """
    Stateful head-pose detector.

    Call `update(face_landmarks, img_w, img_h)` each frame.
    """

    def __init__(self):
        self._pitch_history  = []
        self._nod_count      = 0
        self._prev_pitch     = None
        self._nod_timestamps = []
        self._score          = 0.0

    # ── Camera matrix (approximated from image size) ──────────────────────────

    @staticmethod
    def _camera_matrix(img_w: int, img_h: int) -> np.ndarray:
        focal = img_w
        cx, cy = img_w / 2, img_h / 2
        return np.array([
            [focal, 0,     cx],
            [0,     focal, cy],
            [0,     0,      1],
        ], dtype=np.float64)

    # ── Update ────────────────────────────────────────────────────────────────

    def update(self, face_landmarks, img_w: int, img_h: int) -> dict:
        lm = face_landmarks.landmark

        # Extract 2-D image points
        img_points_2d = np.array([
            (lm[i].x * img_w, lm[i].y * img_h)
            for i in LANDMARK_INDICES
        ], dtype=np.float64)

        cam_matrix = self._camera_matrix(img_w, img_h)
        dist_coeffs = np.zeros((4, 1))  # No lens distortion assumed

        success, rot_vec, trans_vec = cv2.solvePnP(
            MODEL_POINTS_3D, img_points_2d,
            cam_matrix, dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not success:
            return self._null_result()

        # Convert rotation vector to Euler angles
        rot_mat, _ = cv2.Rodrigues(rot_vec)
        yaw, pitch, roll = self._rotation_matrix_to_euler(rot_mat)

        # ── Nod detection ─────────────────────────────────────────────────────
        now = time.time()
        if self._prev_pitch is not None:
            delta = pitch - self._prev_pitch
            if abs(delta) > 5:                         # Significant pitch change
                self._nod_timestamps.append(now)
        self._prev_pitch = pitch

        # Clear nod timestamps older than NOD_WINDOW
        window = now - config.NOD_WINDOW
        self._nod_timestamps = [t for t in self._nod_timestamps if t >= window]
        nod_count = len(self._nod_timestamps)

        # ── Sub-score [0..1] ──────────────────────────────────────────────────
        yaw_score   = min(abs(yaw)   / config.HEAD_YAW_THRESHOLD,   1.0)
        pitch_score = min(abs(pitch) / config.HEAD_PITCH_THRESHOLD, 1.0)
        roll_score  = min(abs(roll)  / config.HEAD_ROLL_THRESHOLD,  1.0)
        nod_score   = min(nod_count  / config.NOD_COUNT_THRESHOLD,  1.0)

        score = 0.35 * yaw_score + 0.35 * pitch_score + 0.15 * roll_score + 0.15 * nod_score
        self._score = float(np.clip(score, 0.0, 1.0))

        return {
            "yaw":       yaw,
            "pitch":     pitch,
            "roll":      roll,
            "nod_count": nod_count,
            "score":     self._score,
            "rot_vec":   rot_vec,
            "trans_vec": trans_vec,
        }

    def reset(self):
        self.__init__()

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _rotation_matrix_to_euler(R: np.ndarray):
        """Convert 3×3 rotation matrix to Euler angles (degrees)."""
        sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
        singular = sy < 1e-6

        if not singular:
            x = math.atan2(R[2, 1], R[2, 2])
            y = math.atan2(-R[2, 0], sy)
            z = math.atan2(R[1, 0], R[0, 0])
        else:
            x = math.atan2(-R[1, 2], R[1, 1])
            y = math.atan2(-R[2, 0], sy)
            z = 0

        return (
            math.degrees(y),   # Yaw
            math.degrees(x),   # Pitch
            math.degrees(z),   # Roll
        )

    @staticmethod
    def _null_result() -> dict:
        return {
            "yaw": 0.0, "pitch": 0.0, "roll": 0.0,
            "nod_count": 0, "score": 0.0,
            "rot_vec": None, "trans_vec": None,
        }
