import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np


def get_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def ema_smooth(
    prev_point: Optional[Tuple[float, float]],
    curr_point: Tuple[float, float],
    alpha: float = 0.4,
) -> Tuple[float, float]:
    if prev_point is None:
        return (float(curr_point[0]), float(curr_point[1]))
    sx = alpha * float(curr_point[0]) + (1.0 - alpha) * float(prev_point[0])
    sy = alpha * float(curr_point[1]) + (1.0 - alpha) * float(prev_point[1])
    return (sx, sy)


def compute_track_speed(
    trail: Sequence[Tuple[float, float, float]],
    body_length_px: float,
    min_step_px: float = 1.5,
    max_speed_bl_s: float = 15.0,
    min_duration: float = 0.25,
    min_points: int = 3,
) -> Optional[Tuple[float, float]]:
    if len(trail) < min_points:
        return None

    total_duration = trail[-1][2] - trail[0][2]
    if total_duration <= 0.0 or total_duration < min_duration:
        return None

    safe_bl = max(float(body_length_px), 1.0)
    max_speed_px_s = max_speed_bl_s * safe_bl

    total_dist = 0.0
    valid_duration = 0.0

    for i in range(len(trail) - 1):
        dt = trail[i + 1][2] - trail[i][2]
        if dt <= 0.0:
            continue
        step_dist = get_distance(trail[i][:2], trail[i + 1][:2])
        if step_dist < min_step_px:
            valid_duration += dt
            continue
        if (step_dist / dt) > max_speed_px_s:
            continue
        total_dist += step_dist
        valid_duration += dt

    if valid_duration <= 0.0:
        return None

    speed_px_s = total_dist / valid_duration
    speed_bl_s = speed_px_s / safe_bl
    return (speed_px_s, speed_bl_s)


def summarize_group_stress(
    fish_speeds_bl_s: Sequence[float],
    fish_speeds_px_s: Sequence[float],
    freezing_threshold_bl: float = 0.25,
    panic_threshold_bl: float = 2.5,
    ratio_alert: float = 0.40,
    pixels_per_cm: Optional[float] = None,
) -> Dict[str, object]:
    n = len(fish_speeds_bl_s)
    if n == 0 or len(fish_speeds_px_s) == 0:
        result: Dict[str, object] = {
            "active_fish_count": 0,
            "median_speed_bl_s": 0.0,
            "mean_speed_bl_s": 0.0,
            "p90_speed_bl_s": 0.0,
            "median_speed_px_s": 0.0,
            "mean_speed_px_s": 0.0,
            "p90_speed_px_s": 0.0,
            "freezing_ratio": 0.0,
            "panic_ratio": 0.0,
            "status": "NO_DATA",
        }
        if pixels_per_cm and pixels_per_cm > 0.0:
            result["median_speed_cm_s"] = 0.0
            result["mean_speed_cm_s"] = 0.0
            result["p90_speed_cm_s"] = 0.0
        return result

    arr_bl = np.asarray(fish_speeds_bl_s, dtype=float)
    arr_px = np.asarray(fish_speeds_px_s, dtype=float)

    freezing_ratio = float(np.mean(arr_bl < freezing_threshold_bl))
    panic_ratio = float(np.mean(arr_bl > panic_threshold_bl))

    is_freezing = freezing_ratio >= ratio_alert
    is_panic = panic_ratio >= ratio_alert
    if is_freezing and is_panic:
        status = "MIXED_STRESS"
    elif is_panic:
        status = "PANIC_ALERT"
    elif is_freezing:
        status = "LETHARGIC_ALERT"
    else:
        status = "NORMAL"

    result = {
        "active_fish_count": int(n),
        "median_speed_bl_s": float(np.median(arr_bl)),
        "mean_speed_bl_s": float(np.mean(arr_bl)),
        "p90_speed_bl_s": float(np.percentile(arr_bl, 90)),
        "median_speed_px_s": float(np.median(arr_px)),
        "mean_speed_px_s": float(np.mean(arr_px)),
        "p90_speed_px_s": float(np.percentile(arr_px, 90)),
        "freezing_ratio": freezing_ratio,
        "panic_ratio": panic_ratio,
        "status": status,
    }

    if pixels_per_cm and pixels_per_cm > 0.0:
        result["median_speed_cm_s"] = float(result["median_speed_px_s"]) / pixels_per_cm
        result["mean_speed_cm_s"] = float(result["mean_speed_px_s"]) / pixels_per_cm
        result["p90_speed_cm_s"] = float(result["p90_speed_px_s"]) / pixels_per_cm

    return result
