import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def _ensure_parent(path_str: str) -> None:
    parent = Path(path_str).parent
    if str(parent):
        parent.mkdir(parents=True, exist_ok=True)


def save_fish_positions_to_csv(fish_positions_log, output_csv: str) -> None:
    if not fish_positions_log:
        return
    _ensure_parent(output_csv)
    first = fish_positions_log[0]
    if len(first) == 8:
        columns = [
            "timestamp",
            "fish_id",
            "x_coordinate",
            "y_coordinate",
            "width",
            "height",
            "speed_px_s",
            "speed_bl_s",
        ]
    else:
        columns = ["timestamp", "fish_id", "x_coordinate", "y_coordinate"]

    df = pd.DataFrame(fish_positions_log, columns=columns)
    df.to_csv(output_csv, index=False)
    print(f"📝 Fish positions saved to {output_csv}")


def save_speed_metrics_to_csv(metrics_log, output_csv: str) -> None:
    if not metrics_log:
        return
    _ensure_parent(output_csv)
    df = pd.DataFrame(metrics_log)
    df.to_csv(output_csv, index=False)
    print(f"📝 Speed & stress metrics saved to {output_csv}")


def plot_average_speed(
    speed_log,
    output_graph_speed: str,
    freezing_threshold_bl: float = 0.25,
    panic_threshold_bl: float = 2.5,
    ratio_alert: float = 0.40,
) -> None:
    if not speed_log:
        return
    _ensure_parent(output_graph_speed)

    # Support both new List[dict] metrics and legacy List[Tuple[float, float]]
    if isinstance(speed_log[0], dict):
        df = pd.DataFrame(speed_log)
        times = df["timestamp"].to_numpy() - df["timestamp"].iloc[0]

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

        ax1.plot(times, df["median_speed_bl_s"], marker="o", color="#1f77b4", linewidth=2, label="Median (BL/s)")
        ax1.plot(times, df["mean_speed_bl_s"], linestyle="--", color="#2ca02c", linewidth=1.5, label="Mean (BL/s)")
        ax1.plot(times, df["p90_speed_bl_s"], marker="^", color="#d62728", linewidth=1.5, alpha=0.85, label="P90 / Burst (BL/s)")
        ax1.axhline(freezing_threshold_bl, color="#ff7f0e", linestyle=":", linewidth=1.2, label=f"Freezing threshold ({freezing_threshold_bl} BL/s)")
        ax1.axhline(panic_threshold_bl, color="#d62728", linestyle=":", linewidth=1.2, label=f"Panic threshold ({panic_threshold_bl} BL/s)")
        ax1.set_title("Tilapia Group Speed & Stress Analysis Over Time")
        ax1.set_ylabel("Speed (BL/s)")
        ax1.grid(True, alpha=0.35)
        ax1.legend(loc="upper right", fontsize=8, ncol=2)

        ax2.plot(times, df["freezing_ratio"] * 100.0, marker="s", color="#ff7f0e", linewidth=2, label="Freezing / Stationary (%)")
        ax2.plot(times, df["panic_ratio"] * 100.0, marker="d", color="#d62728", linewidth=2, label="Panic / Fast (%)")
        ax2.axhline(ratio_alert * 100.0, color="#444444", linestyle="--", linewidth=1.2, label=f"Stress Alert ({ratio_alert * 100:.0f}%)")
        ax2.set_xlabel("Video Time (s)")
        ax2.set_ylabel("Active Fish (%)")
        ax2.set_ylim(-5, 105)
        ax2.grid(True, alpha=0.35)
        ax2.legend(loc="upper right", fontsize=8)

        fig.tight_layout()
        fig.savefig(output_graph_speed, dpi=150)
        plt.close(fig)
    else:
        times = [t - speed_log[0][0] for t, _ in speed_log]
        speeds = [s for _, s in speed_log]
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(times, speeds, marker="o", color="blue", linewidth=2)
        ax.set_title("Average Speed Over Time")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Average Speed (px/s)")
        ax.grid(True)
        fig.tight_layout()
        fig.savefig(output_graph_speed, dpi=150)
        plt.close(fig)

    print(f"📊 Speed & stress graph saved to {output_graph_speed}")


def plot_fish_trajectories(output_csv: str, output_graph_trajectory: str) -> None:
    if not os.path.exists(output_csv):
        return
    _ensure_parent(output_graph_trajectory)
    df_positions = pd.read_csv(output_csv)
    if df_positions.empty:
        return

    unique_ids = df_positions["fish_id"].unique()
    fig, ax = plt.subplots(figsize=(12, 8))
    for fish_id in unique_ids:
        fish_data = df_positions[df_positions["fish_id"] == fish_id]
        label = f"Fish ID {fish_id}" if len(unique_ids) <= 15 else None
        ax.plot(
            fish_data["x_coordinate"],
            fish_data["y_coordinate"],
            marker=".",
            markersize=3,
            linewidth=1.2,
            alpha=0.8,
            label=label,
        )

    ax.set_title(f"Fish Trajectories ({len(unique_ids)} tracked IDs)")
    ax.set_xlabel("X Coordinate (px)")
    ax.set_ylabel("Y Coordinate (px)")
    if len(unique_ids) <= 15:
        ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.35)
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(output_graph_trajectory, dpi=150)
    plt.close(fig)
    print(f"📊 Fish trajectories graph saved to {output_graph_trajectory}")
