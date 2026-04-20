"""
ui/dashboard.py
───────────────
Real-Time Dashboard Renderer.

Draws onto the live OpenCV frame:
  ┌─────────────────────────────────────────────────────┐
  │  [Webcam Feed with landmarks]                       │
  │                                                     │
  │  ╔═══════════════════╗   ┌───────────────────────┐  │
  │  ║  STATUS BADGE     ║   │ EYE  ████░░░░  0.62   │  │
  │  ║  DROWSINESS SCORE ║   │ HEAD ██░░░░░░  0.30   │  │
  │  ╚═══════════════════╝   │ POS  █░░░░░░░  0.15   │  │
  │                          │ HAND ░░░░░░░░  0.05   │  │
  │  EAR: 0.31  FPS: 28     │ TOT  ███░░░░░  0.42   │  │
  │  Yaw:  5°  Pitch: -2°   └───────────────────────┘  │
  └─────────────────────────────────────────────────────┘

Optionally draws an emergency full-screen red flash overlay.
"""

import cv2
import numpy as np
import config

# ── Layout constants ───────────────────────────────────────────────────────────
_PANEL_W      = 260          # Width of the right-side info panel
_BAR_H        = 14           # Height of score bars
_BAR_MAX_W    = 180          # Max width of score bars
_FONT         = cv2.FONT_HERSHEY_SIMPLEX
_FONT_SMALL   = 0.42
_FONT_MED     = 0.55
_FONT_LARGE   = 0.80
_THICKNESS_1  = 1
_THICKNESS_2  = 2


def _put_text(img, text, pos, scale=_FONT_SMALL, color=config.COLOR_TEXT,
              thickness=_THICKNESS_1):
    cv2.putText(img, text, pos, _FONT, scale, color, thickness, cv2.LINE_AA)


def _draw_bar(img, x, y, value: float, color, label: str):
    """Draw a labelled progress bar for a score value in [0..1]."""
    filled_w = int(_BAR_MAX_W * max(0.0, min(value, 1.0)))
    # Background track
    cv2.rectangle(img, (x, y), (x + _BAR_MAX_W, y + _BAR_H), (50, 50, 50), -1)
    # Filled portion
    if filled_w > 0:
        cv2.rectangle(img, (x, y), (x + filled_w, y + _BAR_H), color, -1)
    # Border
    cv2.rectangle(img, (x, y), (x + _BAR_MAX_W, y + _BAR_H), (100, 100, 100), 1)
    # Label left
    _put_text(img, label, (x - 55, y + _BAR_H - 2), _FONT_SMALL, config.COLOR_TEXT)
    # Value right
    _put_text(img, f"{value:.2f}", (x + _BAR_MAX_W + 4, y + _BAR_H - 2),
              _FONT_SMALL, config.COLOR_TEXT)


def _score_color(score: float):
    """Return BGR colour matching the drowsiness score."""
    if score >= config.ALERT_LEVEL_EMERGENCY:
        return config.COLOR_EMERGENCY
    if score >= config.ALERT_LEVEL_WARNING:
        return config.COLOR_WARNING
    if score >= config.ALERT_LEVEL_CAUTION:
        return config.COLOR_CAUTION
    return config.COLOR_SAFE


class Dashboard:
    """
    Renders the HUD overlay onto a frame.

    Call `draw(frame, eye_data, head_data, pose_data, hand_data,
                score_data, alert_data, fps)` each frame.
    Returns the annotated frame.
    """

    def draw(
        self,
        frame: np.ndarray,
        eye_data:   dict,
        head_data:  dict,
        pose_data:  dict,
        hand_data:  dict,
        score_data: dict,
        alert_data: dict,
        fps: float,
    ) -> np.ndarray:

        h, w = frame.shape[:2]

        # ── Emergency full-screen flash ────────────────────────────────────────
        if alert_data.get("flash_active"):
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 180), -1)
            cv2.addWeighted(overlay, 0.30, frame, 0.70, 0, frame)

        # ── Semi-transparent dark background panel (right side) ───────────────
        panel_x = w - _PANEL_W - 10
        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x - 8, 5), (w - 5, h - 5),
                      (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        # ── Score bars ────────────────────────────────────────────────────────
        bar_x     = panel_x + 58
        bar_y_start = 20
        row_h     = 28

        bars = [
            ("EYE",  score_data.get("eye_score",     0.0), _score_color(score_data.get("eye_score",  0.0))),
            ("HEAD", score_data.get("head_score",    0.0), _score_color(score_data.get("head_score", 0.0))),
            ("POS",  score_data.get("posture_score", 0.0), _score_color(score_data.get("posture_score", 0.0))),
            ("HAND", score_data.get("hand_score",    0.0), _score_color(score_data.get("hand_score", 0.0))),
        ]

        for i, (lbl, val, col) in enumerate(bars):
            _draw_bar(frame, bar_x, bar_y_start + i * row_h, val, col, lbl)

        # Total score bar (highlighted)
        total_score = score_data.get("score", 0.0)
        total_color = score_data.get("color", config.COLOR_SAFE)
        sep_y = bar_y_start + len(bars) * row_h + 4
        cv2.line(frame, (panel_x - 5, sep_y), (w - 8, sep_y), (80, 80, 80), 1)
        _draw_bar(frame, bar_x, sep_y + 6, total_score, total_color, "TOT ")

        # ── Status badge ─────────────────────────────────────────────────────
        badge_y = sep_y + 40
        label   = score_data.get("label", "SAFE")
        badge_w = 200
        badge_h = 36
        badge_x = panel_x - 5

        # Filled badge background
        cv2.rectangle(frame, (badge_x, badge_y),
                      (badge_x + badge_w, badge_y + badge_h),
                      total_color, -1)
        cv2.rectangle(frame, (badge_x, badge_y),
                      (badge_x + badge_w, badge_y + badge_h),
                      (200, 200, 200), 1)

        # Badge text – centred
        (tw, th), _ = cv2.getTextSize(label, _FONT, _FONT_LARGE, _THICKNESS_2)
        tx = badge_x + (badge_w - tw) // 2
        ty = badge_y + badge_h - (badge_h - th) // 2
        cv2.putText(frame, label, (tx, ty), _FONT, _FONT_LARGE,
                    (0, 0, 0), _THICKNESS_2 + 1, cv2.LINE_AA)
        cv2.putText(frame, label, (tx, ty), _FONT, _FONT_LARGE,
                    config.COLOR_TEXT, _THICKNESS_2, cv2.LINE_AA)

        # ── Metric readouts ───────────────────────────────────────────────────
        mx = panel_x
        my = badge_y + badge_h + 20

        ear  = eye_data.get("ear",   0.0)
        yaw  = head_data.get("yaw",  0.0) if head_data else 0.0
        pitch= head_data.get("pitch",0.0) if head_data else 0.0
        roll = head_data.get("roll", 0.0) if head_data else 0.0

        eye_state = "CLOSED" if eye_data.get("eyes_closed") else "OPEN"
        eye_col   = config.COLOR_EMERGENCY if eye_data.get("eyes_closed") else config.COLOR_SAFE

        self._info_row(frame, mx, my,      "EAR",        f"{ear:.3f}")
        self._info_row(frame, mx, my + 20, "Eye",        eye_state,  eye_col)
        self._info_row(frame, mx, my + 40, "Blinks",     str(eye_data.get("blink_count", 0)))
        self._info_row(frame, mx, my + 60, "PERCLOS",    f"{eye_data.get('perclos', 0)*100:.1f}%")
        self._info_row(frame, mx, my + 80, "Yaw",        f"{yaw:+.1f}\u00b0")
        self._info_row(frame, mx, my + 100,"Pitch",      f"{pitch:+.1f}\u00b0")
        self._info_row(frame, mx, my + 120,"Roll",       f"{roll:+.1f}\u00b0")

        pose_angle = pose_data.get("spine_angle", 0.0) if pose_data else 0.0
        self._info_row(frame, mx, my + 140, "Spine",    f"{pose_angle:.1f}\u00b0")

        hand_det = hand_data.get("hand_detected", False) if hand_data else False
        self._info_row(frame, mx, my + 160, "Hand",
                       "Detected" if hand_det else "ABSENT",
                       config.COLOR_SAFE if hand_det else config.COLOR_EMERGENCY)
        tremor = hand_data.get("tremor", 0.0) if hand_data else 0.0
        self._info_row(frame, mx, my + 180, "Tremor",   f"{tremor:.1f}px")

        # ── FPS ───────────────────────────────────────────────────────────────
        _put_text(frame, f"FPS: {fps:.1f}", (10, h - 12),
                  _FONT_MED, (180, 180, 180), _THICKNESS_1)

        # ── Score mini-graph ──────────────────────────────────────────────────
        history = score_data.get("history", [])
        self._draw_graph(frame, history, panel_x, my + 200, badge_w, 50)

        # ── Alert hint ────────────────────────────────────────────────────────
        level = alert_data.get("level", 0)
        if level >= 1:
            hint_msgs = {
                1: "Attention needed!",
                2: "Stay alert!",
                3: "PULL OVER NOW!",
            }
            hint_col = {
                1: config.COLOR_CAUTION,
                2: config.COLOR_WARNING,
                3: config.COLOR_EMERGENCY,
            }
            msg = hint_msgs[level]
            col = hint_col[level]
            # Flash text
            (tw, _), _ = cv2.getTextSize(msg, _FONT, _FONT_LARGE, _THICKNESS_2)
            tx = (w - _PANEL_W - tw) // 2
            ty = h // 2
            # Shadow
            cv2.putText(frame, msg, (tx + 2, ty + 2), _FONT, _FONT_LARGE,
                        (0, 0, 0), _THICKNESS_2 + 2, cv2.LINE_AA)
            cv2.putText(frame, msg, (tx, ty), _FONT, _FONT_LARGE,
                        col, _THICKNESS_2, cv2.LINE_AA)

        return frame

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _info_row(img, x, y, key, value, val_color=None):
        """Render a key: value info row."""
        _put_text(img, f"{key}:", (x, y), _FONT_SMALL, (160, 160, 160))
        col = val_color if val_color else config.COLOR_TEXT
        _put_text(img, value, (x + 75, y), _FONT_SMALL, col)

    @staticmethod
    def _draw_graph(img, history: list, x: int, y: int, w: int, h: int):
        """Render a mini line-graph of the score history."""
        if len(history) < 2:
            return
        # Background
        cv2.rectangle(img, (x, y), (x + w, y + h), (25, 25, 25), -1)
        cv2.rectangle(img, (x, y), (x + w, y + h), (70, 70, 70), 1)

        # Threshold lines
        for thresh, col in [
            (config.ALERT_LEVEL_CAUTION,   config.COLOR_CAUTION),
            (config.ALERT_LEVEL_WARNING,   config.COLOR_WARNING),
            (config.ALERT_LEVEL_EMERGENCY, config.COLOR_EMERGENCY),
        ]:
            ty = y + h - int(thresh * h)
            cv2.line(img, (x, ty), (x + w, ty), col, 1)

        # Score line
        n     = len(history)
        step  = w / max(n - 1, 1)
        pts   = []
        for i, s in enumerate(history):
            px = int(x + i * step)
            py = int(y + h - s * h)
            pts.append((px, py))

        for i in range(1, len(pts)):
            col = _score_color(history[i])
            cv2.line(img, pts[i - 1], pts[i], col, 1)
