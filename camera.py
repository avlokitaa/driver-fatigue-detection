"""
Webcam acquisition, HD display scaling, ambient brightness estimation,
low-light CLAHE contrast enhancement, and FPS monitoring.
"""

import time
import cv2
import numpy as np


class WebcamStream:
    """Manages OpenCV VideoCapture at HD resolution with brightness estimation and CPU-friendly inference scaling."""

    def __init__(
        self,
        camera_index: int = 0,
        capture_width: int = 1280,
        capture_height: int = 720,
        inference_width: int = 640,
        flip_horizontal: bool = True,
    ):
        self.camera_index = camera_index
        self.inference_width = inference_width
        self.flip_horizontal = flip_horizontal
        self.cap = cv2.VideoCapture(self.camera_index)

        if not self.cap.isOpened():
            raise RuntimeError(
                f"Unable to access webcam at index {self.camera_index}. "
                "Verify camera permissions and ensure no other application is using it."
            )

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, capture_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, capture_height)

        self._clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        self._prev_time = time.monotonic()
        self._fps = 0.0

    def enhance_low_light_rgb(self, rgb_frame: np.ndarray) -> np.ndarray:
        """Applies fast CLAHE luminance equalization to improve MediaPipe landmark tracking in dim rooms."""
        lab = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        l_eq = self._clahe.apply(l_chan)
        merged = cv2.merge((l_eq, a_chan, b_chan))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)

    def read(self) -> tuple[bool, np.ndarray | None, np.ndarray | None, float, float]:
        """
        Captures a full-resolution BGR frame for display, a resized RGB frame for inference,
        and computes ambient brightness (0-255) and smoothed FPS.

        Returns:
            (success, display_bgr_frame, inference_rgb_frame, brightness, current_fps)
        """
        ret, frame = self.cap.read()
        if not ret or frame is None:
            return False, None, None, 0.0, self._fps

        if self.flip_horizontal:
            frame = cv2.flip(frame, 1)

        h, w = frame.shape[:2]
        if w > self.inference_width:
            scale = self.inference_width / float(w)
            inf_h = int(h * scale)
            inf_bgr = cv2.resize(frame, (self.inference_width, inf_h), interpolation=cv2.INTER_AREA)
        else:
            inf_bgr = frame

        gray = cv2.cvtColor(inf_bgr, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray))
        rgb_frame = cv2.cvtColor(inf_bgr, cv2.COLOR_BGR2RGB)

        now = time.monotonic()
        dt = now - self._prev_time
        self._prev_time = now
        if dt > 0:
            instant_fps = 1.0 / dt
            self._fps = instant_fps if self._fps == 0.0 else (0.9 * self._fps + 0.1 * instant_fps)

        return True, frame, rgb_frame, brightness, self._fps

    def release(self) -> None:
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()