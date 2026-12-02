"""
Configuration parameters for Real-Time Driver Fatigue Detection.
Includes thresholds for EAR, MOR, Head Pitch (Nodding), PERCLOS, No-Face Grace, Low-Light Flash, and Auto-Calibration.
"""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AppConfig:
    # Base directory
    BASE_DIR: Path = Path(__file__).resolve().parent

    # Camera & Window settings
    CAMERA_INDEX: int = 0
    CAPTURE_WIDTH: int = 1280          # Crisp 16:9 HD display resolution for fullscreen
    CAPTURE_HEIGHT: int = 720
    INFERENCE_WIDTH: int = 640         # Downscaled width for fast CPU MediaPipe inference
    FLIP_HORIZONTAL: bool = True
    START_FULLSCREEN: bool = False

    # MediaPipe Face Landmarker (Tasks API) settings
    FACE_LANDMARKER_MODEL_PATH: Path = BASE_DIR / "models" / "face_landmarker.task"
    MAX_NUM_FACES: int = 1
    MIN_DETECTION_CONFIDENCE: float = 0.5
    MIN_TRACKING_CONFIDENCE: float = 0.5
    MIN_PRESENCE_CONFIDENCE: float = 0.5

    # Eye & Mouth Landmark Indices (indices 0-467 match canonical 468-point topology)
    RIGHT_EYE_INDICES: tuple[int, ...] = (33, 160, 158, 133, 153, 144)
    LEFT_EYE_INDICES: tuple[int, ...] = (362, 385, 387, 263, 373, 380)
    MOUTH_TOP_INDEX: int = 13
    MOUTH_BOTTOM_INDEX: int = 14
    MOUTH_LEFT_INDEX: int = 78
    MOUTH_RIGHT_INDEX: int = 308

    # Head-Pose / Pitch Landmark Indices (Forehead=10, Nose Tip=1, Chin=152)
    FOREHEAD_INDEX: int = 10
    NOSE_TIP_INDEX: int = 1
    CHIN_INDEX: int = 152

    # Detection thresholds (overridden dynamically when user runs Auto-Calibration)
    EAR_THRESHOLD: float = 0.23
    MOR_THRESHOLD: float = 0.46
    HEAD_PITCH_THRESHOLD: float = 0.62    # Higher ratio = nose dropping closer to chin (head nod)

    # Low-Light Detection & Screen-Flash Fill Light settings
    LOW_LIGHT_THRESHOLD: float = 55.0     # Mean grayscale brightness (0-255); below this triggers alert + flash
    LOW_LIGHT_SECONDS: float = 1.5        # Sustained dark frames required before triggering low-light alert
    SCREEN_FLASH_BORDER_PX: int = 135     # Thickness of bright white illumination halo around video feed

    # Temporal conditions (in seconds, independent of FPS fluctuations)
    EYE_CLOSED_SECONDS: float = 1.5       # Prolonged eye closure alert
    HEAD_NOD_SECONDS: float = 1.5         # Prolonged downward head nod alert
    NO_FACE_GRACE_SECONDS: float = 1.5    # Grace period before triggering missing-face prompt
    YAWN_MIN_SECONDS: float = 1.0         # Minimum duration to register a yawn
    YAWN_WINDOW_SECONDS: float = 180.0    # Rolling window (3 minutes) for repeated yawns
    YAWN_COUNT_THRESHOLD: int = 2         # Yawns within window to trigger awake prompt
    PERCLOS_WINDOW_SECONDS: float = 60.0  # NHTSA standard 60s rolling window for PERCLOS
    PERCLOS_ALERT_PERCENT: float = 25.0   # Alert if eyes are closed >= 25% of the last 60s
    RECOVERY_SECONDS: float = 0.5         # Sustained normal state required to clear eye/nod alarm
    CALIBRATION_SECONDS: float = 3.0      # Duration for personal baseline calibration

    # Audio & Logging settings
    ALARM_SOUND_PATH: Path = BASE_DIR / "assets" / "alarm.wav"
    ALARM_FREQUENCY_HZ: int = 880
    LOGS_DIR: Path = BASE_DIR / "logs"