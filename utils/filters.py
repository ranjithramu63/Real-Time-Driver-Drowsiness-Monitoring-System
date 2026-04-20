"""
utils/filters.py
────────────────
Temporal smoothing utilities.

Classes:
  • EMAFilter    – Exponential Moving Average
  • KalmanFilter1D – Simple 1-D Kalman filter for angle smoothing
"""

import numpy as np


class EMAFilter:
    """
    Exponential Moving Average filter.

    value_t = alpha * raw + (1 - alpha) * value_{t-1}

    Parameters
    ----------
    alpha : float
        Smoothing factor in (0, 1].
        Higher → faster response, less smoothing.
        Lower  → slower response, more smoothing.
    initial : float
        Seed value.
    """

    def __init__(self, alpha: float = 0.25, initial: float = 0.0):
        self.alpha = alpha
        self.value = initial

    def update(self, raw: float) -> float:
        self.value = self.alpha * raw + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self, initial: float = 0.0):
        self.value = initial


class KalmanFilter1D:
    """
    Minimal 1-D Kalman filter for smoothing noisy scalar measurements
    (e.g., head-pose angles).

    Parameters
    ----------
    process_variance : float
        How much the true state is expected to change each step (Q).
    measurement_variance : float
        How noisy the measurements are (R).
    initial_estimate : float
        Starting estimate.
    initial_error : float
        Starting estimation error.
    """

    def __init__(
        self,
        process_variance: float    = 1e-3,
        measurement_variance: float = 0.1,
        initial_estimate: float    = 0.0,
        initial_error: float       = 1.0,
    ):
        self.Q = process_variance
        self.R = measurement_variance
        self.x = initial_estimate   # State estimate
        self.P = initial_error      # Estimation error covariance

    def update(self, measurement: float) -> float:
        # Prediction
        P_pred = self.P + self.Q

        # Update (Kalman gain)
        K = P_pred / (P_pred + self.R)

        # Corrected estimate
        self.x = self.x + K * (measurement - self.x)
        self.P = (1.0 - K) * P_pred

        return self.x

    def reset(self, initial: float = 0.0):
        self.x = initial
        self.P = 1.0
