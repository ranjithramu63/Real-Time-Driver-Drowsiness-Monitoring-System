# ─────────────────────────────────────────────────────────────────────────────
# config.py  –  Central configuration for the Drowsiness Monitoring System
# ─────────────────────────────────────────────────────────────────────────────

# ── Camera ────────────────────────────────────────────────────────────────────
CAMERA_INDEX        = 0          # 0 = default webcam
FRAME_WIDTH         = 640
FRAME_HEIGHT        = 480
FRAME_SKIP          = 2          # Process every Nth frame (speed optimisation)

# ── Eye / EAR ─────────────────────────────────────────────────────────────────
EAR_THRESHOLD       = 0.25       # Below this → eye considered closed
EAR_CONSEC_FRAMES   = 3          # Consecutive closed frames before counting
BLINK_DURATION_WARN = 0.4        # Seconds; single blink longer than this = drowsy signal
PERCLOS_WINDOW      = 60         # Seconds of history for PERCLOS calculation
PERCLOS_THRESHOLD   = 0.15       # 15 % of time eyes closed → alert

# ── Head Pose ─────────────────────────────────────────────────────────────────
HEAD_YAW_THRESHOLD   = 25        # Degrees left/right
HEAD_PITCH_THRESHOLD = 20        # Degrees up/down (nodding)
HEAD_ROLL_THRESHOLD  = 25        # Degrees tilt
NOD_COUNT_THRESHOLD  = 3         # Nods within NOD_WINDOW seconds
NOD_WINDOW           = 5         # Seconds

# ── Posture ───────────────────────────────────────────────────────────────────
SPINE_ANGLE_THRESHOLD   = 15     # Degrees from vertical
SHOULDER_DIFF_THRESHOLD = 30     # Pixel difference L/R shoulder height

# ── Hand / Grip ───────────────────────────────────────────────────────────────
HAND_TREMOR_THRESHOLD = 2.5      # Pixels; std-dev over window
HAND_INACTIVE_SECS    = 5        # Seconds without movement = loose grip
HAND_ABSENT_SECS      = 8        # Seconds without detection = hand absent

# ── Drowsiness Scoring Weights (must sum to 1.0) ──────────────────────────────
WEIGHT_EYE     = 0.40
WEIGHT_HEAD    = 0.30
WEIGHT_POSTURE = 0.20
WEIGHT_HAND    = 0.10

# ── Alert Levels ──────────────────────────────────────────────────────────────
ALERT_LEVEL_CAUTION   = 0.40     # Yellow
ALERT_LEVEL_WARNING   = 0.60     # Orange
ALERT_LEVEL_EMERGENCY = 0.80     # Red

# ── Smoothing ─────────────────────────────────────────────────────────────────
EMA_ALPHA = 0.25                 # Exponential moving average weight (0=fully smooth)

# ── Colours (BGR) ─────────────────────────────────────────────────────────────
COLOR_SAFE      = (0,   200,  60)    # Green
COLOR_CAUTION   = (0,   220, 255)    # Yellow
COLOR_WARNING   = (0,   140, 255)    # Orange
COLOR_EMERGENCY = (0,    30, 255)    # Red
COLOR_TEXT      = (255, 255, 255)    # White
COLOR_BG        = (20,   20,  20)    # Dark background

# ── MediaPipe ─────────────────────────────────────────────────────────────────
MP_FACE_MESH_MAX_FACES     = 1
MP_FACE_MESH_REFINE        = True
MP_FACE_MESH_MIN_DET_CONF  = 0.5
MP_FACE_MESH_MIN_TRACK_CONF= 0.5

MP_POSE_MIN_DET_CONF       = 0.5
MP_POSE_MIN_TRACK_CONF     = 0.5

MP_HANDS_MAX_HANDS         = 2
MP_HANDS_MIN_DET_CONF      = 0.5
MP_HANDS_MIN_TRACK_CONF    = 0.5
