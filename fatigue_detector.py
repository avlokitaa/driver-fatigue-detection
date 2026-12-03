"""
Temporal decision engine combining EAR, MOR, Head-Nod Pitch, NHTSA PERCLOS,
low-light detection + screen-flash fill light, missing-face verification, and auto-calibration.
"""

from collections import deque
from dataclasses import dataclass
import time
import numpy as np


@dataclass
class FatigueStatus:
    face_detected: bool
    ear: float
    mor: float
    pitch: float
    perclos: float                 # Percentage of slow eye closure over rolling 60s window
    brightness: float
    eye_state: str                 # "OPEN" | "CLOSED" | "N/A"
    mouth_state: str               # "NORMAL" | "YAWNING" | "N/A"
    head_state: str                # "UPRIGHT" | "NODDING" | "N/A"
    yawns_in_window: int
    overall_status: str            # "NORMAL" | "WARNING" | "DROWSINESS ALERT" | "LOW LIGHT ALERT" | "NO FACE ALERT" | "STANDBY" | "CALIBRATING"
    banner_message: str
    alarm_active: bool
    yawn_alarm_active: bool
    no_face_alert_active: bool     # True when face is missing and driver must confirm status
    is_low_light: bool             # True when ambient lighting is too dim
    screen_flash_active: bool      # True when bright screen halo is illuminating the driver
    is_standby: bool               # True when driver selected "I Am Not Driving"
    is_calibrating: bool
    calibration_progress: float    # 0.0 to 1.0


class FatigueDetector:
    """Multi-cue temporal fatigue detector with low-light flash illumination and driver verification."""

    def __init__(
        self,
        ear_threshold: float = 0.23,
        mor_threshold: float = 0.46,
        head_pitch_threshold: float = 0.62,
        low_light_threshold: float = 55.0,
        low_light_seconds: float = 1.5,
        eye_closed_seconds: float = 1.5,
        head_nod_seconds: float = 1.5,
        no_face_grace_seconds: float = 1.5,
        yawn_min_seconds: float = 1.0,
        yawn_window_seconds: float = 180.0,
        yawn_count_threshold: int = 2,
        perclos_window_seconds: float = 60.0,
        perclos_alert_percent: float = 25.0,
        recovery_seconds: float = 0.5,
        calibration_seconds: float = 3.0,
    ):
        self.ear_threshold = ear_threshold
        self.mor_threshold = mor_threshold
        self.head_pitch_threshold = head_pitch_threshold
        self.low_light_threshold = low_light_threshold
        self.low_light_seconds = low_light_seconds
        self.eye_closed_seconds = eye_closed_seconds
        self.head_nod_seconds = head_nod_seconds
        self.no_face_grace_seconds = no_face_grace_seconds
        self.yawn_min_seconds = yawn_min_seconds
        self.yawn_window_seconds = yawn_window_seconds
        self.yawn_count_threshold = yawn_count_threshold
        self.perclos_window_seconds = perclos_window_seconds
        self.perclos_alert_percent = perclos_alert_percent
        self.recovery_seconds = recovery_seconds
        self.calibration_seconds = calibration_seconds

        # Temporal timers & history buffers
        self._eye_closed_start: float | None = None
        self._head_nod_start: float | None = None
        self._no_face_start: float | None = None
        self._low_light_start: float | None = None
        self._yawn_start: float | None = None
        self._yawn_counted_for_current_open: bool = False
        self._yawn_timestamps: deque[float] = deque()
        self._perclos_samples: deque[tuple[float, bool]] = deque()
        self._first_valid_face_time: float | None = None

        # Alarm & driver state flags
        self._alarm_active: bool = False
        self._yawn_alarm_latched: bool = False
        self._no_face_alert_active: bool = False
        self._low_light_alert_active: bool = False
        self._manual_flash_override: bool | None = None
        self._is_standby: bool = False
        self._waiting_for_face_to_calibrate: bool = False
        self._normal_since: float | None = None
        self._recent_yawn_banner_until: float = 0.0

        # Auto-calibration state
        self._calibrating_until: float | None = None
        self._cal_ear_samples: list[float] = []
        self._cal_mor_samples: list[float] = []
        self._cal_pitch_samples: list[float] = []

    def toggle_screen_flash(self) -> None:
        """Manually toggles the bright screen-flash illumination halo on or off."""
        currently_on = self.is_flash_active
        self._manual_flash_override = not currently_on

    @property
    def is_flash_active(self) -> bool:
        if self._manual_flash_override is not None:
            return self._manual_flash_override
        return self._low_light_alert_active

    def start_calibration(self) -> None:
        """Starts a 3-second baseline calibration and clears stale PERCLOS buffers."""
        self._calibrating_until = time.monotonic() + self.calibration_seconds
        self._cal_ear_samples.clear()
        self._cal_mor_samples.clear()
        self._cal_pitch_samples.clear()
        self._perclos_samples.clear()
        self._first_valid_face_time = None
        self._no_face_alert_active = False
        self._no_face_start = None
        self._is_standby = False
        self.acknowledge_alarm()
        self._alarm_active = False

    def set_not_driving(self) -> None:
        """Driver confirmed they are not currently driving; pauses alerts in standby mode."""
        self._is_standby = True
        self._no_face_alert_active = False
        self._no_face_start = None
        self._waiting_for_face_to_calibrate = False
        self._calibrating_until = None
        self._eye_closed_start = None
        self._head_nod_start = None
        self._yawn_start = None
        self._perclos_samples.clear()
        self._first_valid_face_time = None
        self.acknowledge_alarm()
        self._alarm_active = False

    def set_adjusting_and_calibrating(self) -> None:
        """Driver confirmed they are working/adjusting; clears alert and queues calibration."""
        self._is_standby = False
        self._no_face_alert_active = False
        self._no_face_start = None
        self._perclos_samples.clear()
        self._first_valid_face_time = None
        self._waiting_for_face_to_calibrate = True
        self._alarm_active = False

    def resume_driving(self) -> None:
        """Exits standby mode and resumes active monitoring."""
        self._is_standby = False
        self._no_face_alert_active = False
        self._no_face_start = None
        self._perclos_samples.clear()
        self._first_valid_face_time = None

    def acknowledge_alarm(self) -> None:
        """Dismisses the yawn alarm and resets PERCLOS when the user confirms they are awake."""
        self._yawn_alarm_latched = False
        self._yawn_timestamps.clear()
        self._perclos_samples.clear()
        self._first_valid_face_time = None
        self._yawn_start = None
        self._yawn_counted_for_current_open = False
        self._recent_yawn_banner_until = 0.0
        self._normal_since = None
        if (
            self._eye_closed_start is None
            and self._head_nod_start is None
            and not self._no_face_alert_active
            and not self._low_light_alert_active
        ):
            self._alarm_active = False

    def _compute_perclos(self, current_time: float) -> float:
        while self._perclos_samples and (current_time - self._perclos_samples[0][0]) > self.perclos_window_seconds:
            self._perclos_samples.popleft()
        if not self._perclos_samples:
            return 0.0
        closed_count = sum(1 for _, is_closed in self._perclos_samples if is_closed)
        return (closed_count / len(self._perclos_samples)) * 100.0

    def _evaluate_lighting(self, brightness: float, current_time: float) -> None:
        """Checks ambient brightness and activates low-light alert + auto screen flash if too dark."""
        effective_threshold = (
            self.low_light_threshold + 12.0 if self._low_light_alert_active else self.low_light_threshold
        )
        if brightness < effective_threshold:
            if self._low_light_start is None:
                self._low_light_start = current_time
            elif (current_time - self._low_light_start) >= self.low_light_seconds:
                self._low_light_alert_active = True
        else:
            self._low_light_start = None
            self._low_light_alert_active = False

    def update(
        self,
        ear: float | None,
        mor: float | None,
        pitch: float | None = None,
        brightness: float = 128.0,
        now: float | None = None,
    ) -> FatigueStatus:
        current_time = time.monotonic() if now is None else now
        pitch_val = 0.5 if pitch is None else pitch

        if not self._yawn_alarm_latched:
            while self._yawn_timestamps and (current_time - self._yawn_timestamps[0]) > self.yawn_window_seconds:
                self._yawn_timestamps.popleft()

        if not self._is_standby:
            self._evaluate_lighting(brightness, current_time)
        else:
            self._low_light_start = None
            self._low_light_alert_active = False

        flash_on = self.is_flash_active and not self._is_standby

        # ------------------------------------------------------------------
        # CASE A: NO FACE DETECTED
        # ------------------------------------------------------------------
        if ear is None or mor is None:
            self._eye_closed_start = None
            self._head_nod_start = None
            self._yawn_start = None
            self._yawn_counted_for_current_open = False
            perclos = self._compute_perclos(current_time)

            if self._is_standby:
                return FatigueStatus(
                    face_detected=False,
                    ear=0.0,
                    mor=0.0,
                    pitch=0.0,
                    perclos=perclos,
                    brightness=brightness,
                    eye_state="N/A",
                    mouth_state="N/A",
                    head_state="N/A",
                    yawns_in_window=len(self._yawn_timestamps),
                    overall_status="STANDBY",
                    banner_message="STANDBY MODE: NOT DRIVING (Monitoring Paused)",
                    alarm_active=False,
                    yawn_alarm_active=False,
                    no_face_alert_active=False,
                    is_low_light=False,
                    screen_flash_active=False,
                    is_standby=True,
                    is_calibrating=False,
                    calibration_progress=0.0,
                )

            if self._waiting_for_face_to_calibrate:
                return FatigueStatus(
                    face_detected=False,
                    ear=0.0,
                    mor=0.0,
                    pitch=0.0,
                    perclos=perclos,
                    brightness=brightness,
                    eye_state="N/A",
                    mouth_state="N/A",
                    head_state="N/A",
                    yawns_in_window=len(self._yawn_timestamps),
                    overall_status="CALIBRATING",
                    banner_message="ADJUST CAMERA: POSITION FACE IN FRAME TO START CALIBRATION...",
                    alarm_active=False,
                    yawn_alarm_active=False,
                    no_face_alert_active=False,
                    is_low_light=self._low_light_alert_active,
                    screen_flash_active=flash_on,
                    is_standby=False,
                    is_calibrating=True,
                    calibration_progress=0.0,
                )

            if self._no_face_start is None:
                self._no_face_start = current_time
            elif (current_time - self._no_face_start) >= self.no_face_grace_seconds:
                self._no_face_alert_active = True
                self._alarm_active = True

            if self._low_light_alert_active and self._no_face_alert_active:
                status_label = "LOW LIGHT ALERT"
                banner = "TOO DARK & NO FACE! TURN ON LIGHT OR CONFIRM STATUS"
            elif self._low_light_alert_active:
                status_label = "LOW LIGHT ALERT"
                banner = "LOW LIGHT DETECTED! TURN ON CABIN LIGHT (Screen Flash Active)"
            elif self._no_face_alert_active:
                status_label = "NO FACE ALERT"
                banner = "ALERT: FACE NOT DETECTED! CONFIRM IF YOU ARE DRIVING"
            elif self._yawn_alarm_latched:
                status_label = "DROWSINESS ALERT"
                banner = "YAWN ALARM - CONFIRM YOU ARE AWAKE"
            else:
                status_label = "NO FACE"
                banner = "FACE NOT DETECTED..."

            any_alert = (
                self._alarm_active
                or self._yawn_alarm_latched
                or self._no_face_alert_active
                or self._low_light_alert_active
            )
            return FatigueStatus(
                face_detected=False,
                ear=0.0,
                mor=0.0,
                pitch=0.0,
                perclos=perclos,
                brightness=brightness,
                eye_state="N/A",
                mouth_state="N/A",
                head_state="N/A",
                yawns_in_window=len(self._yawn_timestamps),
                overall_status=status_label,
                banner_message=banner,
                alarm_active=any_alert,
                yawn_alarm_active=self._yawn_alarm_latched,
                no_face_alert_active=self._no_face_alert_active,
                is_low_light=self._low_light_alert_active,
                screen_flash_active=flash_on,
                is_standby=False,
                is_calibrating=False,
                calibration_progress=0.0,
            )

        # ------------------------------------------------------------------
        # CASE B: FACE DETECTED
        # ------------------------------------------------------------------
        self._no_face_start = None
        if self._no_face_alert_active:
            self._no_face_alert_active = False
            if not self._yawn_alarm_latched and not self._low_light_alert_active:
                self._alarm_active = False

        if self._is_standby:
            return FatigueStatus(
                face_detected=True,
                ear=ear,
                mor=mor,
                pitch=pitch_val,
                perclos=self._compute_perclos(current_time),
                brightness=brightness,
                eye_state="PAUSED",
                mouth_state="PAUSED",
                head_state="PAUSED",
                yawns_in_window=len(self._yawn_timestamps),
                overall_status="STANDBY",
                banner_message="STANDBY MODE: NOT DRIVING (Click 'Resume Driving' or press R)",
                alarm_active=False,
                yawn_alarm_active=False,
                no_face_alert_active=False,
                is_low_light=False,
                screen_flash_active=False,
                is_standby=True,
                is_calibrating=False,
                calibration_progress=0.0,
            )

        if self._waiting_for_face_to_calibrate:
            self._waiting_for_face_to_calibrate = False
            self.start_calibration()

        if self._calibrating_until is not None:
            remaining = self._calibrating_until - current_time
            if remaining > 0:
                self._cal_ear_samples.append(ear)
                self._cal_mor_samples.append(mor)
                self._cal_pitch_samples.append(pitch_val)
                progress = 1.0 - (remaining / self.calibration_seconds)
                return FatigueStatus(
                    face_detected=True,
                    ear=ear,
                    mor=mor,
                    pitch=pitch_val,
                    perclos=0.0,
                    brightness=brightness,
                    eye_state="CALIBRATING",
                    mouth_state="CALIBRATING",
                    head_state="CALIBRATING",
                    yawns_in_window=0,
                    overall_status="CALIBRATING",
                    banner_message=f"CALIBRATING BASELINE... LOOK STRAIGHT AHEAD ({remaining:.1f}s)",
                    alarm_active=False,
                    yawn_alarm_active=False,
                    no_face_alert_active=False,
                    is_low_light=self._low_light_alert_active,
                    screen_flash_active=flash_on,
                    is_standby=False,
                    is_calibrating=True,
                    calibration_progress=min(1.0, max(0.0, progress)),
                )
            else:
                if len(self._cal_ear_samples) >= 10:
                    base_ear = float(np.median(self._cal_ear_samples))
                    base_mor = float(np.median(self._cal_mor_samples))
                    base_pitch = float(np.median(self._cal_pitch_samples))
                    self.ear_threshold = round(max(0.15, min(0.32, base_ear * 0.76)), 3)
                    self.mor_threshold = round(max(0.35, min(0.65, base_mor + 0.30)), 3)
                    self.head_pitch_threshold = round(max(0.55, min(0.75, base_pitch + 0.09)), 3)
                self._calibrating_until = None
                self._perclos_samples.clear()
                self._first_valid_face_time = current_time

        if self._first_valid_face_time is None:
            self._first_valid_face_time = current_time

        # 1. Eye closure & PERCLOS evaluation (ignores normal quick blinks < 0.4s)
        is_eye_closed = ear < self.ear_threshold
        prolonged_eye_closure = False
        is_slow_closure = False

        if is_eye_closed:
            eye_state = "CLOSED"
            if self._eye_closed_start is None:
                self._eye_closed_start = current_time
            closed_duration = current_time - self._eye_closed_start
            if closed_duration >= 0.4:
                is_slow_closure = True
            if closed_duration >= self.eye_closed_seconds:
                prolonged_eye_closure = True
        else:
            eye_state = "OPEN"
            self._eye_closed_start = None

        self._perclos_samples.append((current_time, is_slow_closure))
        perclos = self._compute_perclos(current_time)

        # Require at least 10 seconds of active tracking before PERCLOS can trigger an alert
        warmed_up = (current_time - self._first_valid_face_time) >= 10.0
        high_perclos = warmed_up and len(self._perclos_samples) >= 100 and perclos >= self.perclos_alert_percent

        # 2. Head-nod (pitch drop) evaluation
        prolonged_head_nod = False
        if pitch_val > self.head_pitch_threshold:
            head_state = "NODDING"
            if self._head_nod_start is None:
                self._head_nod_start = current_time
            elif (current_time - self._head_nod_start) >= self.head_nod_seconds:
                prolonged_head_nod = True
        else:
            head_state = "UPRIGHT"
            self._head_nod_start = None

        # 3. Yawn evaluation
        if mor > self.mor_threshold:
            mouth_state = "YAWNING"
            if self._yawn_start is None:
                self._yawn_start = current_time
                self._yawn_counted_for_current_open = False
            elif (
                not self._yawn_counted_for_current_open
                and (current_time - self._yawn_start) >= self.yawn_min_seconds
            ):
                self._yawn_timestamps.append(current_time)
                self._yawn_counted_for_current_open = True
                self._recent_yawn_banner_until = current_time + 2.5
        else:
            mouth_state = "NORMAL"
            self._yawn_start = None
            self._yawn_counted_for_current_open = False

        yawns_count = len(self._yawn_timestamps)
        if yawns_count >= self.yawn_count_threshold:
            self._yawn_alarm_latched = True

        # 4. Alarm triggering & hysteresis recovery
        raw_alert_condition = (
            prolonged_eye_closure
            or prolonged_head_nod
            or high_perclos
            or self._yawn_alarm_latched
            or self._low_light_alert_active
        )

        if raw_alert_condition:
            self._alarm_active = True
            self._normal_since = None
        elif self._alarm_active:
            if self._normal_since is None:
                self._normal_since = current_time
            elif (current_time - self._normal_since) >= self.recovery_seconds:
                self._alarm_active = False
                self._normal_since = None

        # 5. Status & Banner Message
        if self._alarm_active:
            if prolonged_eye_closure:
                overall_status = "DROWSINESS ALERT"
                banner_message = "DROWSINESS ALERT: EYES CLOSED"
            elif prolonged_head_nod:
                overall_status = "DROWSINESS ALERT"
                banner_message = "DROWSINESS ALERT: HEAD NOD DETECTED"
            elif self._yawn_alarm_latched:
                overall_status = "DROWSINESS ALERT"
                banner_message = f"DROWSINESS ALERT: {yawns_count} YAWNS DETECTED"
            elif high_perclos:
                overall_status = "DROWSINESS ALERT"
                banner_message = f"DROWSINESS ALERT: HIGH PERCLOS ({perclos:.0f}%)"
            else:
                overall_status = "LOW LIGHT ALERT"
                banner_message = "LOW LIGHT ALERT! TURN ON CABIN LIGHT (Screen Flash Active)"
        elif current_time < self._recent_yawn_banner_until or yawns_count > 0 or head_state == "NODDING":
            overall_status = "WARNING"
            if current_time < self._recent_yawn_banner_until:
                banner_message = "YAWN DETECTED"
            elif head_state == "NODDING":
                banner_message = "HEAD PITCH WARNING"
            else:
                banner_message = ""
        else:
            overall_status = "NORMAL"
            banner_message = "SCREEN FLASH FILL-LIGHT ACTIVE ([L] to toggle)" if flash_on else ""

        return FatigueStatus(
            face_detected=True,
            ear=ear,
            mor=mor,
            pitch=pitch_val,
            perclos=perclos,
            brightness=brightness,
            eye_state=eye_state,
            mouth_state=mouth_state,
            head_state=head_state,
            yawns_in_window=yawns_count,
            overall_status=overall_status,
            banner_message=banner_message,
            alarm_active=self._alarm_active,
            yawn_alarm_active=self._yawn_alarm_latched,
            no_face_alert_active=False,
            is_low_light=self._low_light_alert_active,
            screen_flash_active=flash_on,
            is_standby=False,
            is_calibrating=False,
            calibration_progress=1.0,
        )