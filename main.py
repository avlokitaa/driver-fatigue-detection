"""
Main application entry point for Real-Time Driver Fatigue Detection.
Hotkeys & Interactions:
  [L]     Toggle Screen-Flash fill light manually (also triggers automatically in dim light)
  [C]     3-second personal baseline auto-calibration
  [F]     Toggle fullscreen / windowed mode
  [SPACE] Dismiss 'Are You Awake?' yawn alarm (or click button)
  [1 / 2] When Face Not Detected: [1] I Am Not Driving | [2] Adjusting & Calibrating
  [R]     Resume driving from Standby mode (or click button)
  [Q/ESC] Quit and print session summary
"""

from collections import deque
import sys
import cv2
import numpy as np

from alarm import AlarmManager
from camera import WebcamStream
from config import AppConfig
from face_landmarks import FaceLandmarkDetector, FacialLandmarks
from fatigue_detector import FatigueDetector, FatigueStatus
from feature_extraction import compute_average_ear, compute_head_pitch_ratio, compute_mor
from session_logger import SessionLogger

Rect = tuple[int, int, int, int]


def point_in_rect(x: int, y: int, rect: Rect | None) -> bool:
    if rect is None:
        return False
    x1, y1, x2, y2 = rect
    return (x1 <= x <= x2) and (y1 <= y <= y2)


def scale_landmarks_to_display(
    landmarks: FacialLandmarks,
    inf_shape: tuple[int, int],
    disp_shape: tuple[int, int],
) -> FacialLandmarks:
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
        forehead=landmarks.forehead * scale,
        nose_tip=landmarks.nose_tip * scale,
        chin=landmarks.chin * scale,
    )


def apply_screen_flash_halo(frame: np.ndarray, border_px: int) -> None:
    """
    Turns the perimeter of the screen into a bright warm-white ring light
    to illuminate the driver's face when ambient light is too dim.
    """
    h, w = frame.shape[:2]
    b = min(border_px, h // 4, w // 4)
    # Warm-white BGR (245, 252, 255) maximizes monitor backlight luminance without harsh blue glare
    flash_bgr = (245, 252, 255)
    cv2.rectangle(frame, (0, 0), (w, b), flash_bgr, -1)
    cv2.rectangle(frame, (0, h - b), (w, h), flash_bgr, -1)
    cv2.rectangle(frame, (0, 0), (b, h), flash_bgr, -1)
    cv2.rectangle(frame, (w - b, 0), (w, h), flash_bgr, -1)


def get_awake_button_rect(frame_w: int, frame_h: int) -> Rect:
    btn_w, btn_h = 360, 56
    x1 = (frame_w - btn_w) // 2
    y1 = (frame_h // 2) + 10
    return x1, y1, x1 + btn_w, y1 + btn_h


def get_no_face_button_rects(frame_w: int, frame_h: int) -> tuple[Rect, Rect]:
    btn_w, btn_h = 285, 56
    gap = 24
    total_w = btn_w * 2 + gap
    start_x = (frame_w - total_w) // 2
    y1 = (frame_h // 2) + 14
    btn1 = (start_x, y1, start_x + btn_w, y1 + btn_h)
    btn2 = (start_x + btn_w + gap, y1, start_x + btn_w * 2 + gap, y1 + btn_h)
    return btn1, btn2


def get_resume_button_rect(frame_w: int, frame_h: int) -> Rect:
    btn_w, btn_h = 310, 52
    x1 = (frame_w - btn_w) // 2
    y1 = (frame_h // 2) + 12
    return x1, y1, x1 + btn_w, y1 + btn_h


def draw_awake_prompt(frame: np.ndarray, is_hovered: bool) -> Rect:
    h, w = frame.shape[:2]
    card_w, card_h = 460, 190
    cx1 = (w - card_w) // 2
    cy1 = (h - card_h) // 2 - 10
    cx2, cy2 = cx1 + card_w, cy1 + card_h

    overlay = frame.copy()
    cv2.rectangle(overlay, (cx1, cy1), (cx2, cy2), (18, 18, 28), -1)
    cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)
    cv2.rectangle(frame, (cx1, cy1), (cx2, cy2), (0, 0, 255), 3)

    cv2.putText(frame, "ARE YOU AWAKE?", (cx1 + 92, cy1 + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 215, 255), 2)
    cv2.putText(
        frame,
        "Repeated yawning detected. Confirm alertness:",
        (cx1 + 38, cy1 + 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (230, 230, 230),
        1,
    )

    bx1, by1, bx2, by2 = get_awake_button_rect(w, h)
    btn_color = (0, 200, 70) if is_hovered else (0, 155, 50)
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), btn_color, -1)
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), (255, 255, 255), 2)

    cv2.putText(frame, "I'M AWAKE - TURN OFF ALARM", (bx1 + 26, by1 + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    cv2.putText(frame, "(Click button or press SPACE)", (cx1 + 115, by2 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (190, 190, 190), 1)
    return bx1, by1, bx2, by2


def draw_no_face_prompt(frame: np.ndarray, mouse_pos: tuple[int, int]) -> tuple[Rect, Rect]:
    h, w = frame.shape[:2]
    card_w, card_h = 650, 205
    cx1 = (w - card_w) // 2
    cy1 = (h - card_h) // 2 - 10
    cx2, cy2 = cx1 + card_w, cy1 + card_h

    overlay = frame.copy()
    cv2.rectangle(overlay, (cx1, cy1), (cx2, cy2), (18, 18, 28), -1)
    cv2.addWeighted(overlay, 0.90, frame, 0.10, 0, frame)
    cv2.rectangle(frame, (cx1, cy1), (cx2, cy2), (0, 140, 255), 3)

    cv2.putText(
        frame,
        "FACE NOT DETECTED ON SCREEN",
        (cx1 + 92, cy1 + 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.88,
        (0, 200, 255),
        2,
    )
    cv2.putText(
        frame,
        "Are you currently working/driving? Select an option to proceed:",
        (cx1 + 52, cy1 + 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (235, 235, 235),
        1,
    )

    btn1, btn2 = get_no_face_button_rects(w, h)
    mx, my = mouse_pos

    b1_hover = point_in_rect(mx, my, btn1)
    b1_color = (70, 70, 210) if b1_hover else (50, 50, 165)
    cv2.rectangle(frame, (btn1[0], btn1[1]), (btn1[2], btn1[3]), b1_color, -1)
    cv2.rectangle(frame, (btn1[0], btn1[1]), (btn1[2], btn1[3]), (255, 255, 255), 2)
    cv2.putText(frame, "[1] I AM NOT DRIVING", (btn1[0] + 28, btn1[1] + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)

    b2_hover = point_in_rect(mx, my, btn2)
    b2_color = (0, 185, 95) if b2_hover else (0, 140, 70)
    cv2.rectangle(frame, (btn2[0], btn2[1]), (btn2[2], btn2[3]), b2_color, -1)
    cv2.rectangle(frame, (btn2[0], btn2[1]), (btn2[2], btn2[3]), (255, 255, 255), 2)
    cv2.putText(frame, "[2] ADJUSTING & CALIBRATING", (btn2[0] + 10, btn2[1] + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)

    cv2.putText(
        frame,
        "(Click an option above or press [1] or [2] on keyboard)",
        (cx1 + 125, btn1[3] + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (190, 190, 190),
        1,
    )
    return btn1, btn2


def draw_standby_prompt(frame: np.ndarray, mouse_pos: tuple[int, int]) -> Rect:
    h, w = frame.shape[:2]
    card_w, card_h = 460, 165
    cx1 = (w - card_w) // 2
    cy1 = (h - card_h) // 2 - 10
    cx2, cy2 = cx1 + card_w, cy1 + card_h

    overlay = frame.copy()
    cv2.rectangle(overlay, (cx1, cy1), (cx2, cy2), (24, 28, 36), -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
    cv2.rectangle(frame, (cx1, cy1), (cx2, cy2), (180, 180, 180), 2)

    cv2.putText(frame, "STANDBY: NOT DRIVING", (cx1 + 68, cy1 + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (220, 220, 220), 2)
    cv2.putText(frame, "Fatigue alerts are paused while off-duty.", (cx1 + 62, cy1 + 74), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (195, 195, 195), 1)

    btn = get_resume_button_rect(w, h)
    hover = point_in_rect(mouse_pos[0], mouse_pos[1], btn)
    color = (210, 130, 0) if hover else (170, 100, 0)
    cv2.rectangle(frame, (btn[0], btn[1]), (btn[2], btn[3]), color, -1)
    cv2.rectangle(frame, (btn[0], btn[1]), (btn[2], btn[3]), (255, 255, 255), 2)
    cv2.putText(frame, "[R] RESUME DRIVING", (btn[0] + 45, btn[1] + 33), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    return btn


def draw_live_waveform(
    frame: np.ndarray,
    ear_history: deque[float],
    mor_history: deque[float],
    ear_thresh: float,
    mor_thresh: float,
) -> None:
    h, w = frame.shape[:2]
    gw, gh = 310, 115
    gx1 = w - gw - 16
    gy1 = h - gh - 64
    gx2, gy2 = gx1 + gw, gy1 + gh

    overlay = frame.copy()
    cv2.rectangle(overlay, (gx1, gy1), (gx2, gy2), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.70, frame, 0.30, 0, frame)
    cv2.rectangle(frame, (gx1, gy1), (gx2, gy2), (90, 90, 90), 1)

    cv2.putText(frame, "LIVE SIGNAL (EAR: Green | MOR: Orange)", (gx1 + 8, gy1 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (210, 210, 210), 1)

    def val_to_y(val: float) -> int:
        clamped = max(0.0, min(1.0, val))
        return int(gy2 - 8 - clamped * (gh - 28))

    ear_th_y = val_to_y(ear_thresh)
    mor_th_y = val_to_y(mor_thresh)
    cv2.line(frame, (gx1 + 4, ear_th_y), (gx2 - 4, ear_th_y), (0, 130, 0), 1)
    cv2.line(frame, (gx1 + 4, mor_th_y), (gx2 - 4, mor_th_y), (0, 110, 180), 1)

    if len(ear_history) >= 2:
        step = (gw - 12) / float(max(1, ear_history.maxlen - 1))  # type: ignore[operator]
        ear_pts = np.array(
            [[int(gx1 + 6 + i * step), val_to_y(v)] for i, v in enumerate(ear_history)],
            dtype=np.int32,
        )
        mor_pts = np.array(
            [[int(gx1 + 6 + i * step), val_to_y(v)] for i, v in enumerate(mor_history)],
            dtype=np.int32,
        )
        cv2.polylines(frame, [ear_pts], isClosed=False, color=(0, 240, 0), thickness=2)
        cv2.polylines(frame, [mor_pts], isClosed=False, color=(0, 165, 255), thickness=2)


def draw_overlays(
    frame: np.ndarray,
    landmarks: FacialLandmarks | None,
    status: FatigueStatus,
    detector_engine: FatigueDetector,
    fps: float,
    cfg: AppConfig,
    mouse_pos: tuple[int, int],
    ear_history: deque[float],
    mor_history: deque[float],
) -> dict[str, Rect | None]:
    h, w = frame.shape[:2]
    hitboxes: dict[str, Rect | None] = {
        "awake_btn": None,
        "not_driving_btn": None,
        "calibrating_btn": None,
        "resume_btn": None,
    }

    # Activate bright screen-flash ring light when ambient light is too dim or toggled via [L]
    if status.screen_flash_active:
        apply_screen_flash_halo(frame, cfg.SCREEN_FLASH_BORDER_PX)

    # Draw facial landmark guides
    if landmarks is not None:
        eye_color = (0, 0, 255) if status.eye_state == "CLOSED" else (0, 255, 0)
        mouth_color = (0, 165, 255) if status.mouth_state == "YAWNING" else (0, 255, 0)
        head_color = (0, 0, 255) if status.head_state == "NODDING" else (255, 200, 0)

        cv2.polylines(frame, [landmarks.right_eye.astype(np.int32)], isClosed=True, color=eye_color, thickness=2)
        cv2.polylines(frame, [landmarks.left_eye.astype(np.int32)], isClosed=True, color=eye_color, thickness=2)

        cv2.line(frame, tuple(landmarks.mouth_top.astype(np.int32)), tuple(landmarks.mouth_bottom.astype(np.int32)), mouth_color, 2)
        cv2.line(frame, tuple(landmarks.mouth_left.astype(np.int32)), tuple(landmarks.mouth_right.astype(np.int32)), mouth_color, 2)

        cv2.line(frame, tuple(landmarks.forehead.astype(np.int32)), tuple(landmarks.chin.astype(np.int32)), head_color, 1)
        cv2.circle(frame, tuple(landmarks.nose_tip.astype(np.int32)), 4, head_color, -1)

    # Top-left telemetry HUD
    overlay = frame.copy()
    cv2.rectangle(overlay, (14, 14), (375, 320), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    status_colors = {
        "NORMAL": (0, 220, 0),
        "WARNING": (0, 200, 255),
        "DROWSINESS ALERT": (0, 0, 255),
        "LOW LIGHT ALERT": (0, 165, 255),
        "NO FACE ALERT": (0, 140, 255),
        "CALIBRATING": (255, 200, 0),
        "STANDBY": (190, 190, 190),
        "NO FACE": (180, 180, 180),
    }
    status_color = status_colors.get(status.overall_status, (255, 255, 255))

    light_tag = "DIM (FLASH ON)" if status.screen_flash_active else "OK"
    light_color = (0, 215, 255) if status.is_low_light else (180, 255, 180)

    cv2.putText(frame, f"STATUS: {status.overall_status}", (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.60, status_color, 2)
    cv2.putText(frame, f"EAR: {status.ear:.3f} (th: {detector_engine.ear_threshold:.2f})", (24, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 1)
    cv2.putText(frame, f"MOR: {status.mor:.3f} (th: {detector_engine.mor_threshold:.2f})", (24, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 1)
    cv2.putText(frame, f"Pitch: {status.pitch:.3f} (th: {detector_engine.head_pitch_threshold:.2f})", (24, 124), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 1)
    cv2.putText(frame, f"PERCLOS (60s): {status.perclos:.1f}%", (24, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 230, 255), 1)
    cv2.putText(frame, f"Light: {status.brightness:.0f}/255 [{light_tag}]", (24, 176), cv2.FONT_HERSHEY_SIMPLEX, 0.50, light_color, 1)
    cv2.putText(frame, f"Eyes: {status.eye_state} | Head: {status.head_state}", (24, 202), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1)
    cv2.putText(frame, f"Mouth: {status.mouth_state}", (24, 228), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 1)
    cv2.putText(
        frame,
        f"Yawns ({int(cfg.YAWN_WINDOW_SECONDS)}s): {status.yawns_in_window}/{cfg.YAWN_COUNT_THRESHOLD}",
        (24, 254),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (255, 255, 255),
        1,
    )
    cv2.putText(frame, f"FPS: {fps:.1f} ({w}x{h})", (24, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1)
    cv2.putText(frame, "[L] Flash  [C] Calibrate  [F] Full  [Q] Quit", (24, 304), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (170, 220, 255), 1)

    # Live scrolling signal graph
    draw_live_waveform(frame, ear_history, mor_history, detector_engine.ear_threshold, detector_engine.mor_threshold)

    # Calibration progress bar
    if status.is_calibrating and status.face_detected:
        bar_w = int(420 * status.calibration_progress)
        bx = (w - 420) // 2
        by = (h // 2) + 40
        cv2.rectangle(frame, (bx, by), (bx + 420, by + 24), (40, 40, 40), -1)
        cv2.rectangle(frame, (bx, by), (bx + bar_w, by + 24), (255, 200, 0), -1)
        cv2.rectangle(frame, (bx, by), (bx + 420, by + 24), (255, 255, 255), 2)

    # Active Modal Prompts (priority: Missing Face -> Standby -> Yawn Awake Prompt)
    if status.no_face_alert_active:
        b1, b2 = draw_no_face_prompt(frame, mouse_pos)
        hitboxes["not_driving_btn"] = b1
        hitboxes["calibrating_btn"] = b2
    elif status.is_standby:
        hitboxes["resume_btn"] = draw_standby_prompt(frame, mouse_pos)
    elif status.yawn_alarm_active:
        bx1, by1, bx2, by2 = get_awake_button_rect(w, h)
        is_hovered = point_in_rect(mouse_pos[0], mouse_pos[1], (bx1, by1, bx2, by2))
        hitboxes["awake_btn"] = draw_awake_prompt(frame, is_hovered)

    # Bottom warning banner when active
    if status.banner_message:
        banner_color = (0, 0, 220) if status.alarm_active else (0, 140, 255)
        if status.is_low_light and not (status.yawn_alarm_active or status.no_face_alert_active):
            banner_color = (0, 125, 225)
        if status.is_calibrating:
            banner_color = (180, 120, 0)
        elif status.is_standby:
            banner_color = (85, 85, 95)
        cv2.rectangle(frame, (0, h - 52), (w, h), banner_color, -1)
        cv2.putText(frame, status.banner_message, (24, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255, 255, 255), 2)

    return hitboxes


def set_fullscreen(window_name: str, enable: bool) -> None:
    mode = cv2.WINDOW_FULLSCREEN if enable else cv2.WINDOW_NORMAL
    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, mode)


def main() -> None:
    cfg = AppConfig()
    camera = None
    detector = None
    alarm = None
    logger = None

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
            forehead_idx=cfg.FOREHEAD_INDEX,
            nose_tip_idx=cfg.NOSE_TIP_INDEX,
            chin_idx=cfg.CHIN_INDEX,
            max_num_faces=cfg.MAX_NUM_FACES,
            min_detection_confidence=cfg.MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=cfg.MIN_TRACKING_CONFIDENCE,
            min_presence_confidence=cfg.MIN_PRESENCE_CONFIDENCE,
        )
        fatigue_engine = FatigueDetector(
            ear_threshold=cfg.EAR_THRESHOLD,
            mor_threshold=cfg.MOR_THRESHOLD,
            head_pitch_threshold=cfg.HEAD_PITCH_THRESHOLD,
            low_light_threshold=cfg.LOW_LIGHT_THRESHOLD,
            low_light_seconds=cfg.LOW_LIGHT_SECONDS,
            eye_closed_seconds=cfg.EYE_CLOSED_SECONDS,
            head_nod_seconds=cfg.HEAD_NOD_SECONDS,
            no_face_grace_seconds=cfg.NO_FACE_GRACE_SECONDS,
            yawn_min_seconds=cfg.YAWN_MIN_SECONDS,
            yawn_window_seconds=cfg.YAWN_WINDOW_SECONDS,
            yawn_count_threshold=cfg.YAWN_COUNT_THRESHOLD,
            perclos_window_seconds=cfg.PERCLOS_WINDOW_SECONDS,
            perclos_alert_percent=cfg.PERCLOS_ALERT_PERCENT,
            recovery_seconds=cfg.RECOVERY_SECONDS,
            calibration_seconds=cfg.CALIBRATION_SECONDS,
        )
        alarm = AlarmManager(
            sound_path=cfg.ALARM_SOUND_PATH,
            fallback_freq_hz=cfg.ALARM_FREQUENCY_HZ,
        )
        logger = SessionLogger(cfg.LOGS_DIR)

        ear_history: deque[float] = deque(maxlen=120)
        mor_history: deque[float] = deque(maxlen=120)

        ui_state: dict[str, object] = {
            "mouse_pos": (-1, -1),
            "hitboxes": {},
        }

        def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
            ui_state["mouse_pos"] = (x, y)
            if event != cv2.EVENT_LBUTTONDOWN:
                return

            hitboxes: dict[str, Rect | None] = ui_state["hitboxes"]  # type: ignore[assignment]
            if point_in_rect(x, y, hitboxes.get("not_driving_btn")):
                fatigue_engine.set_not_driving()
                alarm.stop()
            elif point_in_rect(x, y, hitboxes.get("calibrating_btn")):
                fatigue_engine.set_adjusting_and_calibrating()
                alarm.stop()
            elif point_in_rect(x, y, hitboxes.get("resume_btn")):
                fatigue_engine.resume_driving()
            elif point_in_rect(x, y, hitboxes.get("awake_btn")):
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
            ok, bgr_frame, rgb_frame, brightness, fps = camera.read()
            if not ok or bgr_frame is None or rgb_frame is None:
                print("[ERROR] Failed to read frame from webcam. Exiting.")
                break

            # Boost contrast via CLAHE when ambient lighting is dim or Screen Flash is active
            inference_rgb = (
                camera.enhance_low_light_rgb(rgb_frame)
                if fatigue_engine.is_flash_active
                else rgb_frame
            )

            landmarks = detector.detect(inference_rgb)
            display_landmarks = None
            if landmarks is not None:
                _, _, avg_ear = compute_average_ear(landmarks.right_eye, landmarks.left_eye)
                mor = compute_mor(
                    landmarks.mouth_top,
                    landmarks.mouth_bottom,
                    landmarks.mouth_left,
                    landmarks.mouth_right,
                )
                pitch = compute_head_pitch_ratio(
                    landmarks.forehead,
                    landmarks.nose_tip,
                    landmarks.chin,
                )
                status = fatigue_engine.update(avg_ear, mor, pitch, brightness=brightness)
                ear_history.append(avg_ear)
                mor_history.append(mor)
                display_landmarks = scale_landmarks_to_display(
                    landmarks, rgb_frame.shape[:2], bgr_frame.shape[:2]
                )
            else:
                status = fatigue_engine.update(None, None, None, brightness=brightness)

            logger.log(status, fps)

            if status.alarm_active:
                alarm.start()
            else:
                alarm.stop()

            ui_state["hitboxes"] = draw_overlays(
                bgr_frame,
                display_landmarks,
                status,
                fatigue_engine,
                fps,
                cfg,
                ui_state["mouse_pos"],  # type: ignore[arg-type]
                ear_history,
                mor_history,
            )
            cv2.imshow(window_name, bgr_frame)

            key = cv2.waitKey(1) & 0xFF
            if status.no_face_alert_active:
                if key == ord("1"):
                    fatigue_engine.set_not_driving()
                    alarm.stop()
                elif key == ord("2"):
                    fatigue_engine.set_adjusting_and_calibrating()
                    alarm.stop()
            elif status.is_standby and key in (ord("r"), ord("R")):
                fatigue_engine.resume_driving()
            elif key in (32, 13) and status.yawn_alarm_active:  # SPACE or Enter
                fatigue_engine.acknowledge_alarm()
                alarm.stop()
            elif key in (ord("l"), ord("L")):
                fatigue_engine.toggle_screen_flash()
            elif key in (ord("c"), ord("C")):
                fatigue_engine.start_calibration()
            elif key in (ord("f"), ord("F")):
                is_fullscreen = not is_fullscreen
                set_fullscreen(window_name, is_fullscreen)
            elif key in (ord("q"), ord("Q"), 27):  # 'q' or ESC
                break

    except RuntimeError as exc:
        print(f"[FATAL] {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        if logger is not None:
            logger.close_and_summarize()
        if alarm is not None:
            alarm.cleanup()
        if detector is not None:
            detector.close()
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()