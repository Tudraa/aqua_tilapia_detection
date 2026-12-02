import sys
from pathlib import Path
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from utils import (
    compute_track_speed,
    ema_smooth,
    get_distance,
    summarize_group_stress,
)


def test_ema_smooth():
    assert ema_smooth(None, (10.0, 20.0), alpha=0.4) == (10.0, 20.0)
    sx, sy = ema_smooth((10.0, 20.0), (20.0, 30.0), alpha=0.4)
    assert sx == pytest.approx(14.0)
    assert sy == pytest.approx(24.0)


def test_stationary_fish_with_jitter_has_zero_speed():
    # Simulated stationary fish at (300, 200) with +/- 1.0 px jitter every 1/30s
    trail = []
    for i in range(30):
        t = i / 30.0
        jitter = 1.0 if i % 2 == 0 else 0.0
        trail.append((300.0 + jitter, 200.0 + jitter, t))

    result = compute_track_speed(
        trail,
        body_length_px=56.0,
        min_step_px=1.5,
        max_speed_bl_s=15.0,
        min_duration=0.25,
        min_points=3,
    )
    assert result is not None
    speed_px_s, speed_bl_s = result
    assert speed_px_s == pytest.approx(0.0)
    assert speed_bl_s == pytest.approx(0.0)


def test_constant_velocity_video_time_accurate():
    # Fish moving 112 px/s (= 2.0 BL/s for 56 px fish) at 30 Hz
    bl = 56.0
    v_true = 112.0
    trail = [(100.0 + v_true * (i / 30.0), 200.0, i / 30.0) for i in range(31)]

    result = compute_track_speed(
        trail,
        body_length_px=bl,
        min_step_px=1.5,
        max_speed_bl_s=15.0,
        min_duration=0.25,
        min_points=3,
    )
    assert result is not None
    speed_px_s, speed_bl_s = result
    assert speed_px_s == pytest.approx(112.0, rel=1e-3)
    assert speed_bl_s == pytest.approx(2.0, rel=1e-3)


def test_outlier_id_swap_jump_filtered():
    # Stationary fish with one impossible 200 px teleportation jump in 1/30s (6000 px/s >> 15 BL/s)
    bl = 56.0
    trail = [(100.0, 100.0, i / 30.0) for i in range(15)]
    trail.append((300.0, 100.0, 15 / 30.0))  # ID swap jump
    for i in range(16, 30):
        trail.append((300.0, 100.0, i / 30.0))

    result = compute_track_speed(
        trail,
        body_length_px=bl,
        min_step_px=1.5,
        max_speed_bl_s=15.0,
        min_duration=0.25,
        min_points=3,
    )
    assert result is not None
    speed_px_s, speed_bl_s = result
    assert speed_px_s == pytest.approx(0.0)
    assert speed_bl_s == pytest.approx(0.0)


def test_short_or_zero_duration_trail_returns_none():
    assert compute_track_speed([], 56.0) is None
    assert compute_track_speed([(0.0, 0.0, 1.0)], 56.0) is None
    assert compute_track_speed([(0.0, 0.0, 1.0), (5.0, 0.0, 1.0), (10.0, 0.0, 1.0)], 56.0) is None
    # Too short duration (< 0.25s)
    short_trail = [(0.0, 0.0, 0.0), (5.0, 0.0, 0.03), (10.0, 0.0, 0.06)]
    assert compute_track_speed(short_trail, 56.0, min_duration=0.25) is None


def test_summarize_group_stress_detects_all_states_including_mixed():
    # Normal: all fish around 1.0 BL/s
    normal = summarize_group_stress(
        fish_speeds_bl_s=[0.8, 1.0, 1.1, 0.9, 1.2],
        fish_speeds_px_s=[45.0, 56.0, 62.0, 50.0, 67.0],
    )
    assert normal["status"] == "NORMAL"
    assert normal["freezing_ratio"] == pytest.approx(0.0)
    assert normal["panic_ratio"] == pytest.approx(0.0)
    assert normal["median_speed_bl_s"] == pytest.approx(1.0)

    # Panic: >= 40% fish above 2.5 BL/s
    panic = summarize_group_stress(
        fish_speeds_bl_s=[3.2, 3.8, 4.1, 1.0, 0.9],
        fish_speeds_px_s=[180.0, 213.0, 230.0, 56.0, 50.0],
    )
    assert panic["status"] == "PANIC_ALERT"
    assert panic["panic_ratio"] == pytest.approx(0.6)

    # Lethargic: >= 40% fish below 0.25 BL/s
    lethargic = summarize_group_stress(
        fish_speeds_bl_s=[0.0, 0.05, 0.1, 0.9, 1.0],
        fish_speeds_px_s=[0.0, 2.8, 5.6, 50.0, 56.0],
    )
    assert lethargic["status"] == "LETHARGIC_ALERT"
    assert lethargic["freezing_ratio"] == pytest.approx(0.6)

    # Mixed stress: half panic + half freezing (mean looks "normal", but status MUST be MIXED_STRESS!)
    mixed = summarize_group_stress(
        fish_speeds_bl_s=[0.0, 0.0, 0.1, 3.5, 4.0, 4.5],
        fish_speeds_px_s=[0.0, 0.0, 5.6, 196.0, 224.0, 252.0],
        pixels_per_cm=10.0,
    )
    assert mixed["status"] == "MIXED_STRESS"
    assert mixed["freezing_ratio"] == pytest.approx(0.5)
    assert mixed["panic_ratio"] == pytest.approx(0.5)
    assert mixed["median_speed_cm_s"] == pytest.approx(10.08, rel=1e-2)

    # Empty active fish
    empty = summarize_group_stress([], [])
    assert empty["status"] == "NO_DATA"
    assert empty["active_fish_count"] == 0

