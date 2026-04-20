"""
scoring/drowsiness_scorer.py
─────────────────────────────
Multi-factor Drowsiness Scorer.

Combines sub-scores from eye, head, posture, and hand detectors
using configurable weights and EMA temporal smoothing.

Drowsiness Score = w_eye * eye_score
                 + w_head * head_score
                 + w_posture * posture_score
                 + w_hand * hand_score
"""

import numpy as np
import config
from utils.filters import EMAFilter


class DrowsinessScorer:
    """
    Aggregates detector sub-scores into a single composite drowsiness
    score in [0.0, 1.0].

    Attributes
    ----------
    score : float
        Current smoothed composite score.
    level : int
        0=Safe, 1=Caution, 2=Warning, 3=Emergency
    label : str
        Human-readable status label.
    """

    _LEVEL_MAP = [
        (config.ALERT_LEVEL_EMERGENCY, 3, "EMERGENCY", config.COLOR_EMERGENCY),
        (config.ALERT_LEVEL_WARNING,   2, "WARNING",   config.COLOR_WARNING),
        (config.ALERT_LEVEL_CAUTION,   1, "CAUTION",   config.COLOR_CAUTION),
        (0.0,                          0, "SAFE",       config.COLOR_SAFE),
    ]

    def __init__(self):
        self._ema  = EMAFilter(alpha=config.EMA_ALPHA, initial=0.0)
        self.score = 0.0
        self.level = 0
        self.label = "SAFE"
        self.color = config.COLOR_SAFE

        # History for trend display
        self._history: list[float] = []
        self._MAX_HISTORY = 100

    # ── Public ────────────────────────────────────────────────────────────────

    def update(
        self,
        eye_score:     float,
        head_score:    float,
        posture_score: float,
        hand_score:    float,
    ) -> dict:
        """
        Compute and return the composite drowsiness score for this frame.

        Parameters are sub-scores in [0.0, 1.0] from each detector.
        Missing detectors should pass 0.0.
        """
        raw = (
            config.WEIGHT_EYE     * eye_score
            + config.WEIGHT_HEAD    * head_score
            + config.WEIGHT_POSTURE * posture_score
            + config.WEIGHT_HAND    * hand_score
        )
        raw = float(np.clip(raw, 0.0, 1.0))

        # Smooth over time
        self.score = self._ema.update(raw)

        # Determine alert level
        self.level, self.label, self.color = self._classify(self.score)

        # Update history
        self._history.append(self.score)
        if len(self._history) > self._MAX_HISTORY:
            self._history.pop(0)

        return {
            "score":         self.score,
            "raw_score":     raw,
            "level":         self.level,
            "label":         self.label,
            "color":         self.color,
            "eye_score":     eye_score,
            "head_score":    head_score,
            "posture_score": posture_score,
            "hand_score":    hand_score,
            "history":       list(self._history),
        }

    def reset(self):
        self.__init__()

    # ── Private ───────────────────────────────────────────────────────────────

    @staticmethod
    def _classify(score: float):
        """Return (level, label, color) tuple for the given score."""
        for threshold, level, label, color in DrowsinessScorer._LEVEL_MAP:
            if score >= threshold:
                return level, label, color
        return 0, "SAFE", config.COLOR_SAFE
