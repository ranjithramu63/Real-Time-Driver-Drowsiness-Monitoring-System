"""
alerts/alert_manager.py
────────────────────────
Alert Manager – handles escalating alert levels.

Levels:
  0 – Safe      : No action
  1 – Caution   : On-screen text flash (yellow)
  2 – Warning   : On-screen text + audio beep (orange)
  3 – Emergency : Full-screen red flash + continuous alarm + on-screen banner

Audio is generated via winsound (Windows built-in) with a fallback to
printing a terminal bell if unavailable.
"""

import time
import threading
import platform
import config


class AlertManager:
    """
    Stateful alert manager.

    Call `update(level)` each frame.  The manager throttles alerts to
    avoid spamming audio and tracks alert history.
    """

    # Audio beep parameters (freq Hz, duration ms)
    _BEEP_CAUTION   = (880,  200)
    _BEEP_WARNING   = (1100, 400)
    _BEEP_EMERGENCY = (1400, 800)

    def __init__(self):
        self._current_level   = 0
        self._last_beep_time  = 0.0
        self._beep_interval   = {1: 3.0, 2: 1.5, 3: 0.5}  # seconds between beeps
        self._alert_count     = {0: 0, 1: 0, 2: 0, 3: 0}
        self._emergency_flash = False   # Toggle for full-screen red flash
        self._flash_toggle    = False
        self._flash_last_time = 0.0
        self._is_windows      = platform.system() == "Windows"

        self._overlay_active  = False   # Whether dashboard should draw overlay
        self._overlay_alpha   = 0.0     # Overlay opacity for animation

    # ── Public ────────────────────────────────────────────────────────────────

    def update(self, level: int) -> dict:
        """
        Process new alert level.  Returns state dict for the UI renderer.
        """
        self._current_level = level
        now = time.time()

        if level > 0:
            self._alert_count[level] += 1

        # ── Flash toggle for emergency overlay ────────────────────────────────
        if level == 3:
            if now - self._flash_last_time > 0.25:
                self._flash_toggle    = not self._flash_toggle
                self._flash_last_time = now
        else:
            self._flash_toggle = False

        # ── Audio beep (non-blocking) ─────────────────────────────────────────
        interval = self._beep_interval.get(level, 999)
        if level > 0 and (now - self._last_beep_time) >= interval:
            self._last_beep_time = now
            threading.Thread(
                target=self._play_beep,
                args=(level,),
                daemon=True,
            ).start()

        return {
            "level":        level,
            "flash_active": self._flash_toggle and level == 3,
            "alert_counts": dict(self._alert_count),
        }

    def reset(self):
        self.__init__()

    # ── Private ───────────────────────────────────────────────────────────────

    def _play_beep(self, level: int):
        """Play a system beep matching the alert level."""
        try:
            if self._is_windows:
                import winsound
                freq, dur = {
                    1: self._BEEP_CAUTION,
                    2: self._BEEP_WARNING,
                    3: self._BEEP_EMERGENCY,
                }.get(level, (0, 0))
                if freq:
                    winsound.Beep(freq, dur)
            else:
                # Unix fallback – terminal bell
                print("\a", end="", flush=True)
        except Exception:
            pass   # Never crash on audio failure
