import sys
from pathlib import Path
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import data_handler


def test_matplotlib_uses_agg_backend():
    import matplotlib
    assert matplotlib.get_backend().lower() == "agg"


def test_save_csv_and_headless_plots(tmp_path):
    positions = [
        (0.033, 1, 100.5, 200.5, 56.0, 34.0, 0.0, 0.0),
        (0.500, 1, 130.0, 205.0, 56.0, 34.0, 64.0, 1.14),
        (0.500, 2, 300.0, 250.0, 52.0, 32.0, 10.0, 0.19),
    ]
    pos_csv = tmp_path / "fish_positions.csv"
    data_handler.save_fish_positions_to_csv(positions, str(pos_csv))
    assert pos_csv.is_file()
    df_pos = pd.read_csv(pos_csv)
    assert list(df_pos.columns) == [
        "timestamp",
        "fish_id",
        "x_coordinate",
        "y_coordinate",
        "width",
        "height",
        "speed_px_s",
        "speed_bl_s",
    ]
    assert len(df_pos) == 3

    metrics = [
        {
            "timestamp": 1.0,
            "active_fish_count": 10,
            "median_speed_bl_s": 0.9,
            "mean_speed_bl_s": 1.0,
            "p90_speed_bl_s": 1.6,
            "median_speed_px_s": 50.4,
            "mean_speed_px_s": 56.0,
            "p90_speed_px_s": 89.6,
            "freezing_ratio": 0.1,
            "panic_ratio": 0.0,
            "status": "NORMAL",
        },
        {
            "timestamp": 2.0,
            "active_fish_count": 10,
            "median_speed_bl_s": 3.1,
            "mean_speed_bl_s": 3.0,
            "p90_speed_bl_s": 4.2,
            "median_speed_px_s": 173.6,
            "mean_speed_px_s": 168.0,
            "p90_speed_px_s": 235.2,
            "freezing_ratio": 0.0,
            "panic_ratio": 0.7,
            "status": "PANIC_ALERT",
        },
    ]
    metrics_csv = tmp_path / "speed_metrics.csv"
    data_handler.save_speed_metrics_to_csv(metrics, str(metrics_csv))
    assert metrics_csv.is_file()

    speed_png = tmp_path / "average_speed_over_time.png"
    traj_png = tmp_path / "fish_trajectories.png"
    data_handler.plot_average_speed(metrics, str(speed_png))
    data_handler.plot_fish_trajectories(str(pos_csv), str(traj_png))
    assert speed_png.is_file() and speed_png.stat().st_size > 1000
    assert traj_png.is_file() and traj_png.stat().st_size > 1000

