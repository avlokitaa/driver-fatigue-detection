"""
CSV telemetry & incident logger for conference evaluation and post-session reporting.
"""

import csv
from datetime import datetime
from pathlib import Path
import time
from fatigue_detector import FatigueStatus


class SessionLogger:
    """Logs frame telemetry and drowsiness events to CSV and prints a session summary on exit."""

    def __init__(self, logs_dir: Path):
        logs_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_path = logs_dir / f"session_{stamp}.csv"

        self._start_time = time.monotonic()
        self._last_write_time = 0.0
        self._frame_count = 0
        self._fps_sum = 0.0
        self._alarm_triggers = 0
        self._prev_alarm_active = False
        self._max_perclos = 0.0

        self._file = open(self.csv_path, mode="w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow([
            "timestamp_iso",
            "elapsed_sec",
            "ear",
            "mor",
            "pitch",
            "perclos_pct",
            "eye_state",
            "mouth_state",
            "head_state",
            "yawns_in_window",
            "overall_status",
            "alarm_active",
            "fps",
        ])

    def log(self, status: FatigueStatus, fps: float) -> None:
        now = time.monotonic()
        self._frame_count += 1
        self._fps_sum += fps
        if status.perclos > self._max_perclos:
            self._max_perclos = status.perclos

        # Count rising edge of alarms
        is_new_alarm = status.alarm_active and not self._prev_alarm_active
        if is_new_alarm:
            self._alarm_triggers += 1
        self._prev_alarm_active = status.alarm_active

        # Write at 5 Hz (every 0.2s) or immediately on any alarm edge to keep CSV compact
        if is_new_alarm or (now - self._last_write_time) >= 0.2:
            self._last_write_time = now
            self._writer.writerow([
                datetime.now().isoformat(timespec="milliseconds"),
                f"{now - self._start_time:.2f}",
                f"{status.ear:.4f}",
                f"{status.mor:.4f}",
                f"{status.pitch:.4f}",
                f"{status.perclos:.1f}",
                status.eye_state,
                status.mouth_state,
                status.head_state,
                status.yawns_in_window,
                status.overall_status,
                int(status.alarm_active),
                f"{fps:.1f}",
            ])

    def close_and_summarize(self) -> None:
        duration = max(0.01, time.monotonic() - self._start_time)
        mean_fps = (self._fps_sum / self._frame_count) if self._frame_count else 0.0
        self._file.close()

        print("\n" + "=" * 54)
        print("  DRIVER FATIGUE DETECTION - SESSION SUMMARY")
        print("=" * 54)
        print(f"  Duration          : {duration:.1f} s ({self._frame_count} frames)")
        print(f"  Mean Throughput   : {mean_fps:.1f} FPS (CPU)")
        print(f"  Peak PERCLOS (60s): {self._max_perclos:.1f}%")
        print(f"  Alerts Triggered  : {self._alarm_triggers}")
        print(f"  Telemetry Log     : {self.csv_path}")
        print("=" * 54 + "\n")