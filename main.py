"""
main.py
────────
Real-Time Driver Drowsiness Monitoring System — Entry Point.
Uses the modern MediaPipe Tasks API (compatible with mediapipe 0.10.13+).

Run model downloader FIRST if models/ folder is empty:
    python setup_models.py

Then start the system:
    python main.py

Keyboard shortcuts:
  q  – Quit
  r  – Reset all statistics
  s  – Save screenshot to disk
  p  – Pause / Resume
"""

import os
import sys
import time
import datetime
import cv2
import numpy as np

# ── MediaPipe Tasks API ───────────────────────────────────────────────────────
import mediapipe as mp
from mediapipe.tasks                  import python as mp_python
from mediapipe.tasks.python           import vision as mp_vision
from mediapipe                        import Image as MpImage
from mediapipe                        import ImageFormat

import config
from detectors.eye_detector    import EyeDetector
from detectors.head_pose       import HeadPoseDetector
from detectors.pose_detector   import PoseDetector
from detectors.hand_detector   import HandDetector
from scoring.drowsiness_scorer import DrowsinessScorer
from alerts.alert_manager      import AlertManager
from ui.dashboard              import Dashboard


# ── Compatibility wrapper ─────────────────────────────────────────────────────
class _LmList:
    """
    Makes a Tasks-API landmark list (plain Python list of NormalizedLandmark)
    look like a Solutions-API NormalizedLandmarkList so existing detectors
    work without modification.

    Detectors access landmarks via:  face_lm.landmark[i].x
    Tasks API gives:                 result.face_landmarks[0][i].x
    """
    __slots__ = ("landmark",)

    def __init__(self, landmarks: list):
        self.landmark = landmarks   # list[NormalizedLandmark]


# ── Model paths ───────────────────────────────────────────────────────────────
_MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")

def _model(name: str) -> str:
    path = os.path.join(_MODELS_DIR, name)
    if not os.path.exists(path):
        print(f"\n[ERROR] Model file not found: {path}")
        print("  Please run:  python setup_models.py\n")
        sys.exit(1)
    return path


# ── Drawing helpers (cv2-based, no mp.solutions dependency) ───────────────────

# Face oval landmark indices (MediaPipe 468-point mesh)
_FACE_OVAL = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172,  58, 132,  93, 234, 127, 162,  21,  54, 103,  67, 109, 10,
]

# Left / right eye contour indices
_LEFT_EYE_CONTOUR  = [362, 382, 381, 380, 374, 373, 390, 249, 263,
                      466, 388, 387, 386, 385, 384, 398]
_RIGHT_EYE_CONTOUR = [ 33, 7, 163, 144, 145, 153, 154, 155, 133,
                       173, 157, 158, 159, 160, 161, 246]

# Pose skeleton connections (BlazePose 33 landmarks)
_POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (27, 29), (29, 31), (28, 30), (30, 32),
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
]

# Hand skeleton connections (21 landmarks)
_HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]


def _pts(landmarks, indices, w, h):
    return [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in indices]


def _draw_face(frame, landmarks, w, h):
    pts = _pts(landmarks, _FACE_OVAL, w, h)
    for i in range(len(pts) - 1):
        cv2.line(frame, pts[i], pts[i + 1], (0, 220, 100), 1)
    # Eye contours
    for contour_idx in (_LEFT_EYE_CONTOUR, _RIGHT_EYE_CONTOUR):
        eye_pts = _pts(landmarks, contour_idx, w, h)
        for i in range(len(eye_pts) - 1):
            cv2.line(frame, eye_pts[i], eye_pts[i + 1], (50, 200, 255), 1)
        cv2.line(frame, eye_pts[-1], eye_pts[0], (50, 200, 255), 1)


def _draw_pose(frame, landmarks, w, h):
    for a, b in _POSE_CONNECTIONS:
        if a < len(landmarks) and b < len(landmarks):
            pa = (int(landmarks[a].x * w), int(landmarks[a].y * h))
            pb = (int(landmarks[b].x * w), int(landmarks[b].y * h))
            cv2.line(frame, pa, pb, (0, 200, 100), 2)
    for lm in landmarks:
        cx, cy = int(lm.x * w), int(lm.y * h)
        cv2.circle(frame, (cx, cy), 3, (0, 255, 150), -1)


def _draw_hands(frame, multi_hand_landmarks, w, h):
    for hand_lms in multi_hand_landmarks:
        lms = hand_lms.landmark
        for a, b in _HAND_CONNECTIONS:
            pa = (int(lms[a].x * w), int(lms[a].y * h))
            pb = (int(lms[b].x * w), int(lms[b].y * h))
            cv2.line(frame, pa, pb, (200, 120, 0), 2)
        for lm in lms:
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame, (cx, cy), 3, (255, 160, 0), -1)


# ── Frame helpers ─────────────────────────────────────────────────────────────

def _resize(frame: np.ndarray) -> np.ndarray:
    return cv2.resize(frame, (config.FRAME_WIDTH, config.FRAME_HEIGHT))


def _to_mp_image(rgb: np.ndarray) -> MpImage:
    return MpImage(image_format=ImageFormat.SRGB, data=rgb)


# ── Main loop ─────────────────────────────────────────────────────────────────

def run():
    print("=" * 60)
    print("  Real-Time Driver Drowsiness Monitoring System")
    print("  Press 'q' quit | 'r' reset | 's' screenshot | 'p' pause")
    print("=" * 60)

    # ── Verify models exist ───────────────────────────────────────────────────
    face_model  = _model("face_landmarker.task")
    pose_model  = _model("pose_landmarker_full.task")
    hand_model  = _model("hand_landmarker.task")

    # ── Open webcam ───────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera index {config.CAMERA_INDEX}")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)

    # ── Build MediaPipe Tasks landmarkers ─────────────────────────────────────
    face_landmarker = mp_vision.FaceLandmarker.create_from_options(
        mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=face_model),
            num_faces=config.MP_FACE_MESH_MAX_FACES,
            min_face_detection_confidence=config.MP_FACE_MESH_MIN_DET_CONF,
            min_face_presence_confidence=config.MP_FACE_MESH_MIN_DET_CONF,
            min_tracking_confidence=config.MP_FACE_MESH_MIN_TRACK_CONF,
        )
    )

    pose_landmarker = mp_vision.PoseLandmarker.create_from_options(
        mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=pose_model),
            num_poses=1,
            min_pose_detection_confidence=config.MP_POSE_MIN_DET_CONF,
            min_pose_presence_confidence=config.MP_POSE_MIN_DET_CONF,
            min_tracking_confidence=config.MP_POSE_MIN_TRACK_CONF,
        )
    )

    hand_landmarker = mp_vision.HandLandmarker.create_from_options(
        mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=hand_model),
            num_hands=config.MP_HANDS_MAX_HANDS,
            min_hand_detection_confidence=config.MP_HANDS_MIN_DET_CONF,
            min_hand_presence_confidence=config.MP_HANDS_MIN_DET_CONF,
            min_tracking_confidence=config.MP_HANDS_MIN_TRACK_CONF,
        )
    )

    print("[INFO] All models loaded.")

    # ── Initialise detectors / scorer / alerts / HUD ─────────────────────────
    eye_det   = EyeDetector()
    head_det  = HeadPoseDetector()
    pose_det  = PoseDetector()
    hand_det  = HandDetector()
    scorer    = DrowsinessScorer()
    alerter   = AlertManager()
    dashboard = Dashboard()

    # Cached results (reused on skipped frames)
    last_eye_data   : dict = {}
    last_head_data  : dict = {}
    last_pose_data  : dict = {}
    last_hand_data  : dict = {}
    last_score_data : dict = {
        "score": 0.0, "label": "SAFE", "color": config.COLOR_SAFE,
        "eye_score": 0.0, "head_score": 0.0,
        "posture_score": 0.0, "hand_score": 0.0, "history": [],
    }
    last_alert_data : dict = {"level": 0, "flash_active": False, "alert_counts": {}}

    frame_idx   = 0
    fps_counter = 0
    fps         = 0.0
    fps_tick    = time.time()
    paused      = False

    # ── Frame loop ────────────────────────────────────────────────────────────
    while True:
        ret, raw_frame = cap.read()
        if not ret:
            print("[WARN] Frame capture failed. Retrying...")
            time.sleep(0.05)
            continue

        frame_idx   += 1
        fps_counter += 1

        # FPS
        now = time.time()
        if now - fps_tick >= 1.0:
            fps         = fps_counter / (now - fps_tick)
            fps_counter = 0
            fps_tick    = now

        # Pause
        if paused:
            cv2.putText(raw_frame, "PAUSED — press 'p' to resume",
                        (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 200, 255), 2, cv2.LINE_AA)
            cv2.imshow("Driver Drowsiness Monitor", raw_frame)
            key = cv2.waitKey(30) & 0xFF
            if   key == ord('q'): break
            elif key == ord('p'): paused = False
            continue

        # Resize & colour-convert
        frame = _resize(raw_frame)
        h, w  = frame.shape[:2]
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = _to_mp_image(rgb)

        # ── Run inference every FRAME_SKIP frames ─────────────────────────────
        if frame_idx % config.FRAME_SKIP == 0:

            # ── Face Landmarker ───────────────────────────────────────────────
            face_res = face_landmarker.detect(mp_img)
            if face_res.face_landmarks:
                face_lm = _LmList(face_res.face_landmarks[0])
                last_eye_data  = eye_det.update(face_lm, w, h)
                last_head_data = head_det.update(face_lm, w, h)
                _draw_face(frame, face_res.face_landmarks[0], w, h)
            else:
                last_eye_data  = {}
                last_head_data = {}

            # ── Pose Landmarker ───────────────────────────────────────────────
            pose_res = pose_landmarker.detect(mp_img)
            if pose_res.pose_landmarks:
                pose_lm = _LmList(pose_res.pose_landmarks[0])
                last_pose_data = pose_det.update(pose_lm, w, h)
                _draw_pose(frame, pose_res.pose_landmarks[0], w, h)
            else:
                last_pose_data = {}

            # ── Hand Landmarker ───────────────────────────────────────────────
            hand_res = hand_landmarker.detect(mp_img)
            hand_compat = [_LmList(lm) for lm in hand_res.hand_landmarks]
            last_hand_data = hand_det.update(hand_compat, w, h)
            if hand_compat:
                _draw_hands(frame, hand_compat, w, h)

            # ── Score ─────────────────────────────────────────────────────────
            last_score_data = scorer.update(
                eye_score     = last_eye_data.get("score",  0.0),
                head_score    = last_head_data.get("score", 0.0),
                posture_score = last_pose_data.get("score", 0.0),
                hand_score    = last_hand_data.get("score", 0.0),
            )

            # ── Alerts ────────────────────────────────────────────────────────
            last_alert_data = alerter.update(last_score_data.get("level", 0))

        # ── HUD ───────────────────────────────────────────────────────────────
        annotated = dashboard.draw(
            frame,
            eye_data   = last_eye_data,
            head_data  = last_head_data,
            pose_data  = last_pose_data,
            hand_data  = last_hand_data,
            score_data = last_score_data,
            alert_data = last_alert_data,
            fps        = fps,
        )

        cv2.imshow("Driver Drowsiness Monitor", annotated)

        # ── Key handling ──────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("[INFO] Quitting...")
            break
        elif key == ord('r'):
            eye_det.reset(); head_det.reset()
            pose_det.reset(); hand_det.reset()
            scorer.reset(); alerter.reset()
            print("[INFO] Stats reset.")
        elif key == ord('s'):
            ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            path = f"screenshot_{ts}.png"
            cv2.imwrite(path, annotated)
            print(f"[INFO] Screenshot saved → {path}")
        elif key == ord('p'):
            paused = True
            print("[INFO] Paused.")

    # ── Cleanup ───────────────────────────────────────────────────────────────
    cap.release()
    face_landmarker.close()
    pose_landmarker.close()
    hand_landmarker.close()
    cv2.destroyAllWindows()
    print("[INFO] Session ended.")


if __name__ == "__main__":
    run()
