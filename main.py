"""
Main application entry point for Real-Time Driver Fatigue Detection.
Run with: python main.py
Press 'f' to toggle fullscreen, 'SPACE' or click button to dismiss yawn alarm, 'q' or 'ESC' to exit.
"""

import sys
import cv2
import numpy as np

from alarm import AlarmManager
from camera import WebcamStream
from config import AppConfig
from face_landmarks import FaceLandmarkDetector, FacialLandmarks
from fatigue_detector import FatigueDetector, FatigueStatus
from feature_extraction import compute_average_ear, compute_mor


def scale_landmarks_to_display(
    landmarks: FacialLandmarks,
    inf_shape: tuple[int, int],
    disp_shape: tuple[int, int],
) -> FacialLandmarks:
    """Scales landmark coordinates from the inference frame resolution to the HD display frame."""
    inf_h, inf_w = inf_shape
    disp_h, disp_w = disp_shape
    if (inf_w, inf_h) == (disp_w, disp_h):
        return landmarks

    scale = np.array([disp_w / float(inf_w), disp_h / float(inf_h)], dtype=np.float64)
    return FacialLandmarks(
        right_eye=landmarks.right_eye * scale,
        left_eye=landmarks.left_eye * scale,
        mouth_top=landmarks.mouth_top * scale,
        mouth_bottom=landmarks.mouth_bottom * scale,
        mouth_left=landmarks.mouth_left * scale,
        mouth_right=landmarks.mouth_right * scale,
    )


def get_awake_button_rect(frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
    """Returns (x1, y1, x2, y2) for the 'Are You Awake?' confirmation button."""
    btn_w, btn_h = 360, 56
    x1 = (frame_w - btn_w) // 2
    y1 = (frame_h // 2) + 10
    return x1, y1, x1 + btn_w, y1 + btn_h


def draw_awake_prompt(frame: np.ndarray, is_hovered: bool) -> tuple[int, int, int, int]:
    """Draws the centered 'Are You Awake?' modal card and clickable button."""
    h, w = frame.shape[:2]
    card_w, card_h = 460, 190
    cx1 = (w - card_w) // 2
    cy1 = (h - card_h) // 2 - 10
    cx2, cy2 = cx1 + card_w, cy1 + card_h

    # Dark modal background with red alert border
    overlay = frame.copy()
    cv2.rectangle(overlay, (cx1, cy1), (cx2, cy2), (18, 18, 28), -1)
    cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)
    cv2.rectangle(frame, (cx1, cy1), (cx2, cy2), (0, 0, 255), 3)

    # Prompt title & subtitle
    cv2.putText(
        frame,
        "ARE YOU AWAKE?",
        (cx1 + 92, cy1 + 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        (0, 215, 255),
        2,
    )
    cv2.putText(
        frame,
        "Repeated yawning detected. Confirm alertness:",
        (cx1 + 38, cy1 + 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (230, 230, 230),
        1,
    )

    # Clickable button
    bx1, by1, bx2, by2 = get_awake_button_rect(w, h)
    btn_color = (0, 200, 70) if is_hovered else (0, 155, 50)
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), btn_color, -1)
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), (255, 255, 255), 2)

    cv2.putText(
        frame,
        "I'M AWAKE - TURN OFF ALARM",
        (bx1 + 26, by1 + 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        frame,
        "(Click button or press SPACE)",
        (cx1 + 115, by2 + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (190, 190, 190),
        1,
    )
    return bx1, by1, bx2, by2


def draw_overlays(
    frame: np.ndarray,
    landmarks: FacialLandmarks | None,
    status: FatigueStatus,
    fps: float,
    cfg: AppConfig,
    mouse_pos: tuple[int, int],
) -> tuple[int, int, int, int] | None:
    """Draws eye/mouth landmarks, status HUD, and optional awake prompt onto the frame."""
    h, w = frame.shape[:2]

    # Draw eye contours and mouth crosshairs when face is detected
    if landmarks is not None:
        eye_color = (0, 0, 255) if status.eye_state == "CLOSED" else (0, 255, 0)
        mouth_color = (0, 165, 255) if status.mouth_state == "YAWNING" else (0, 255, 0)

        cv2.polylines(frame, [landmarks.right_eye.astype(np.int32)], isClosed=True, color=eye_color, thickness=2)
        cv2.polylines(frame, [landmarks.left_eye.astype(np.int32)], isClosed=True, color=eye_color, thickness=2)

        cv2.line(
            frame,
            tuple(landmarks.mouth_top.astype(np.int32)),
            tuple(landmarks.mouth_bottom.astype(np.int32)),
            mouth_color,
            2,
        )
        cv2.line(
            frame,
            tuple(landmarks.mouth_left.astype(np.int32)),
            tuple(landmarks.mouth_right.astype(np.int32)),
            mouth_color,
            2,
        )

    # Semi-transparent top-left telemetry panel
    overlay = frame.copy()
    cv2.rectangle(overlay, (14, 14), (320, 235), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    status_colors = {
        "NORMAL": (0, 220, 0),
        "WARNING": (0, 200, 255),
        "DROWSINESS ALERT": (0, 0, 255),
        "NO FACE": (180, 180, 180),
    }
    status_color = status_colors.get(status.overall_status, (255, 255, 255))

    cv2.putText(frame, f"STATUS: {status.overall_status}", (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2)
    cv2.putText(frame, f"EAR: {status.ear:.3f} (th: {cfg.EAR_THRESHOLD:.2f})", (24, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1)
    cv2.putText(frame, f"MOR: {status.mor:.3f} (th: {cfg.MOR_THRESHOLD:.2f})", (24, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1)
    cv2.putText(frame, f"Eyes: {status.eye_state}", (24, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1)
    cv2.putText(frame, f"Mouth: {status.mouth_state}", (24, 158), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1)
    cv2.putText(
        frame,
        f"Yawns ({int(cfg.YAWN_WINDOW_SECONDS)}s): {status.yawns_in_window}/{cfg.YAWN_COUNT_THRESHOLD}",
        (24, 186),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (255, 255, 255),
        1,
    )
    cv2.putText(frame, f"FPS: {fps:.1f} ({w}x{h})", (24, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.putText(frame, "[F] Fullscreen  [Q] Quit", (24, 228), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

    # Interactive 'Are You Awake?' modal button when yawn alarm is active
    button_rect = None
    if status.yawn_alarm_active:
        bx1, by1, bx2, by2 = get_awake_button_rect(w, h)
        mx, my = mouse_pos
        is_hovered = (bx1 <= mx <= bx2) and (by1 <= my <= by2)
        button_rect = draw_awake_prompt(frame, is_hovered)

    # Bottom warning banner when active
    if status.banner_message:
        banner_color = (0, 0, 220) if status.alarm_active else (0, 140, 255)
        cv2.rectangle(frame, (0, h - 52), (w, h), banner_color, -1)
        cv2.putText(
            frame,
            status.banner_message,
            (24, h - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.78,
            (255, 255, 255),
            2,
        )

    return button_rect


def set_fullscreen(window_name: str, enable: bool) -> None:
    """Switches an OpenCV WINDOW_NORMAL window between fullscreen and windowed modes."""
    mode = cv2.WINDOW_FULLSCREEN if enable else cv2.WINDOW_NORMAL
    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, mode)


def main() -> None:
    cfg = AppConfig()
    camera = None
    detector = None
    alarm = None

    try:
        camera = WebcamStream(
            camera_index=cfg.CAMERA_INDEX,
            capture_width=cfg.CAPTURE_WIDTH,
            capture_height=cfg.CAPTURE_HEIGHT,
            inference_width=cfg.INFERENCE_WIDTH,
            flip_horizontal=cfg.FLIP_HORIZONTAL,
        )
        detector = FaceLandmarkDetector(
            model_path=cfg.FACE_LANDMARKER_MODEL_PATH,
            right_eye_indices=cfg.RIGHT_EYE_INDICES,
            left_eye_indices=cfg.LEFT_EYE_INDICES,
            mouth_top_idx=cfg.MOUTH_TOP_INDEX,
            mouth_bottom_idx=cfg.MOUTH_BOTTOM_INDEX,
            mouth_left_idx=cfg.MOUTH_LEFT_INDEX,
            mouth_right_idx=cfg.MOUTH_RIGHT_INDEX,
            max_num_faces=cfg.MAX_NUM_FACES,
            min_detection_confidence=cfg.MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=cfg.MIN_TRACKING_CONFIDENCE,
            min_presence_confidence=cfg.MIN_PRESENCE_CONFIDENCE,
        )
        fatigue_engine = FatigueDetector(
            ear_threshold=cfg.EAR_THRESHOLD,
            mor_threshold=cfg.MOR_THRESHOLD,
            eye_closed_seconds=cfg.EYE_CLOSED_SECONDS,
            yawn_min_seconds=cfg.YAWN_MIN_SECONDS,
            yawn_window_seconds=cfg.YAWN_WINDOW_SECONDS,
            yawn_count_threshold=cfg.YAWN_COUNT_THRESHOLD,
            recovery_seconds=cfg.RECOVERY_SECONDS,
        )
        alarm = AlarmManager(
            sound_path=cfg.ALARM_SOUND_PATH,
            fallback_freq_hz=cfg.ALARM_FREQUENCY_HZ,
        )

        # Shared UI interaction state for mouse hover & click
        ui_state: dict[str, object] = {
            "mouse_pos": (-1, -1),
            "button_rect": None,
        }

        def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
            ui_state["mouse_pos"] = (x, y)
            if event == cv2.EVENT_LBUTTONDOWN and ui_state["button_rect"] is not None:
                bx1, by1, bx2, by2 = ui_state["button_rect"]  # type: ignore[misc]
                if bx1 <= x <= bx2 and by1 <= y <= by2:
                    fatigue_engine.acknowledge_alarm()
                    alarm.stop()

        window_name = "Real-Time Driver Fatigue Detection"
        is_fullscreen = cfg.START_FULLSCREEN
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        if not is_fullscreen:
            cv2.resizeWindow(window_name, cfg.CAPTURE_WIDTH, cfg.CAPTURE_HEIGHT)
        set_fullscreen(window_name, is_fullscreen)
        cv2.setMouseCallback(window_name, on_mouse)

        while True:
            ok, bgr_frame, rgb_frame, fps = camera.read()
            if not ok or bgr_frame is None or rgb_frame is None:
                print("[ERROR] Failed to read frame from webcam. Exiting.")
                break

            landmarks = detector.detect(rgb_frame)
            display_landmarks = None
            if landmarks is not None:
                _, _, avg_ear = compute_average_ear(landmarks.right_eye, landmarks.left_eye)
                mor = compute_mor(
                    landmarks.mouth_top,
                    landmarks.mouth_bottom,
                    landmarks.mouth_left,
                    landmarks.mouth_right,
                )
                status = fatigue_engine.update(avg_ear, mor)
                display_landmarks = scale_landmarks_to_display(
                    landmarks, rgb_frame.shape[:2], bgr_frame.shape[:2]
                )
            else:
                status = fatigue_engine.update(None, None)

            if status.alarm_active:
                alarm.start()
            else:
                alarm.stop()

            ui_state["button_rect"] = draw_overlays(
                bgr_frame,
                display_landmarks,
                status,
                fps,
                cfg,
                ui_state["mouse_pos"],  # type: ignore[arg-type]
            )
            cv2.imshow(window_name, bgr_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (32, 13) and status.yawn_alarm_active:  # SPACE or Enter
                fatigue_engine.acknowledge_alarm()
                alarm.stop()
            elif key in (ord("f"), ord("F")):
                is_fullscreen = not is_fullscreen
                set_fullscreen(window_name, is_fullscreen)
            elif key in (ord("q"), ord("Q"), 27):  # 'q' or ESC
                break

    except RuntimeError as exc:
        print(f"[FATAL] {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        if alarm is not None:
            alarm.cleanup()
        if detector is not None:
            detector.close()
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()