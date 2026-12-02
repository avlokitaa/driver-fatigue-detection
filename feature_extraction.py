"""
Geometric feature extraction functions for Eye Aspect Ratio (EAR),
Mouth Opening Ratio (MOR), and Head Pitch Ratio (nodding cue).
"""

import numpy as np


def compute_ear(eye_points: np.ndarray) -> float:
    """Computes Eye Aspect Ratio (EAR) from 6 ordered 2D eye landmarks."""
    if eye_points.shape != (6, 2):
        raise ValueError(f"Expected eye_points of shape (6, 2), got {eye_points.shape}")

    vertical_1 = np.linalg.norm(eye_points[1] - eye_points[5])
    vertical_2 = np.linalg.norm(eye_points[2] - eye_points[4])
    horizontal = np.linalg.norm(eye_points[0] - eye_points[3])

    if horizontal < 1e-6:
        return 0.0

    return float((vertical_1 + vertical_2) / (2.0 * horizontal))


def compute_average_ear(right_eye: np.ndarray, left_eye: np.ndarray) -> tuple[float, float, float]:
    """Computes right EAR, left EAR, and their arithmetic mean."""
    right_ear = compute_ear(right_eye)
    left_ear = compute_ear(left_eye)
    avg_ear = (right_ear + left_ear) / 2.0
    return right_ear, left_ear, avg_ear


def compute_mor(
    mouth_top: np.ndarray,
    mouth_bottom: np.ndarray,
    mouth_left: np.ndarray,
    mouth_right: np.ndarray,
) -> float:
    """Computes Mouth Opening Ratio (MOR) from inner lips and mouth corners."""
    vertical = np.linalg.norm(mouth_top - mouth_bottom)
    horizontal = np.linalg.norm(mouth_left - mouth_right)

    if horizontal < 1e-6:
        return 0.0

    return float(vertical / horizontal)


def compute_head_pitch_ratio(
    forehead: np.ndarray,
    nose_tip: np.ndarray,
    chin: np.ndarray,
) -> float:
    """
    Computes normalized vertical nose position between forehead and chin:
        Pitch Ratio = ||nose_tip - forehead|| / ||chin - forehead||

    When looking straight ahead, ratio is ~0.48 - 0.55.
    When head nods downward, foreshortening shifts nose_tip closer to chin (> 0.62).
    """
    face_height = np.linalg.norm(chin - forehead)
    if face_height < 1e-6:
        return 0.5

    upper_dist = np.linalg.norm(nose_tip - forehead)
    return float(upper_dist / face_height)