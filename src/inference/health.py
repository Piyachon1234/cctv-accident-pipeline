"""Runtime health monitoring: stalled streams, repeated processing errors, recovery.

A CCTV accident detector that silently stops is worse than one that false-alarms, so every
failure mode below raises a ``system_health`` alert through the AlertDispatcher.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Dict, List, Optional

from src.inference.alert_dispatcher import AlertDispatcher

logger = logging.getLogger("cctv.health")


class HealthMonitor:
    """Thread-safe heartbeat / error tracker with an optional background watchdog."""

    def __init__(
        self,
        dispatcher: AlertDispatcher,
        stall_seconds: float = 60.0,
        max_consecutive_errors: int = 10,
        check_interval: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.dispatcher = dispatcher
        self.stall_seconds = float(stall_seconds)
        self.max_consecutive_errors = max(1, int(max_consecutive_errors))
        self.check_interval = float(check_interval)
        self._clock = clock
        self._lock = threading.Lock()
        self._last_heartbeat: Dict[str, float] = {}
        self._consecutive_errors: Dict[str, int] = {}
        self._stalled: Dict[str, bool] = {}
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def heartbeat(self, camera_id: str) -> None:
        """Record that a frame was received; announces recovery from a stall."""
        recovered = False
        with self._lock:
            self._last_heartbeat[camera_id] = self._clock()
            if self._stalled.get(camera_id):
                self._stalled[camera_id] = False
                recovered = True
        if recovered:
            self.dispatcher.dispatch_system_event(
                "stream_recovered", "Frames are flowing again", camera_id=camera_id, severity="info"
            )

    def record_success(self, camera_id: str) -> None:
        with self._lock:
            self._consecutive_errors[camera_id] = 0

    def record_error(self, camera_id: str, exc: BaseException) -> bool:
        """Count a processing failure. Returns True once the error budget is exhausted."""
        with self._lock:
            n = self._consecutive_errors.get(camera_id, 0) + 1
            self._consecutive_errors[camera_id] = n
        exhausted = n >= self.max_consecutive_errors
        if n == 1 or exhausted:
            self.dispatcher.dispatch_system_event(
                "processing_errors" if exhausted else "processing_error",
                f"{n} consecutive frame processing failure(s): {type(exc).__name__}: {exc}",
                camera_id=camera_id,
                severity="critical" if exhausted else "warning",
                details={"consecutive_errors": n},
            )
        return exhausted

    def check_stalls(self) -> List[str]:
        """Alert for every camera silent for longer than ``stall_seconds``."""
        now = self._clock()
        newly_stalled: List[str] = []
        with self._lock:
            for cam, last in self._last_heartbeat.items():
                if now - last > self.stall_seconds and not self._stalled.get(cam):
                    self._stalled[cam] = True
                    newly_stalled.append(cam)
        for cam in newly_stalled:
            self.dispatcher.dispatch_system_event(
                "stream_stalled",
                f"No frames received for more than {self.stall_seconds:.0f}s",
                camera_id=cam,
                severity="critical",
            )
        return newly_stalled

    def finish_camera(self, camera_id: str) -> None:
        """Stop watching a camera (clean end of a finite video) so it is not reported as stalled."""
        with self._lock:
            self._last_heartbeat.pop(camera_id, None)
            self._stalled.pop(camera_id, None)
            self._consecutive_errors.pop(camera_id, None)

    def start(self) -> None:
        """Start the background watchdog thread (live RTSP use)."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="health-watchdog", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _loop(self) -> None:
        while not self._stop.wait(self.check_interval):
            try:
                self.check_stalls()
            except Exception:  # pragma: no cover
                logger.exception("Health watchdog check failed")
