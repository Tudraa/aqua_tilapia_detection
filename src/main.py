import argparse
from pathlib import Path

from data_handler import plot_average_speed, plot_fish_trajectories
from video_processor import VideoProcessor

REPO_ROOT = Path(__file__).resolve().parent.parent

# Defaults
TRACK_TIME_WINDOW = 1.0  # seconds
SKIP_FRAME = 1
IMGSZ = 480
CONF_THRESHOLD = 0.25
FREEZING_THRESHOLD_BL = 0.25
PANIC_THRESHOLD_BL = 2.5
RATIO_ALERT = 0.40


def parse_args():
    parser = argparse.ArgumentParser(
        description="Aqua Tilapia Detection, Tracking, Speed & Stress Analysis"
    )
    parser.add_argument(
        "--video",
        type=str,
        default=str(REPO_ROOT / "assets" / "video_shorter.mp4"),
        help="Path to input video file",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(REPO_ROOT / "models" / "best.pt"),
        help="Path to YOLO model weights (.pt)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(REPO_ROOT / "result"),
        help="Directory for CSV, plots, and optional inference video",
    )
    parser.add_argument(
        "--save-video",
        action="store_true",
        help="Save annotated inference video to <output-dir>/output_inference.mp4",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run headless without opening an OpenCV window",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Inference device (default: auto)",
    )
    parser.add_argument("--skip-frame", type=int, default=SKIP_FRAME, help="Frames to skip between processed frames")
    parser.add_argument("--track-window", type=float, default=TRACK_TIME_WINDOW, help="Speed window in video seconds")
    parser.add_argument("--imgsz", type=int, default=IMGSZ, help="YOLO input image size")
    parser.add_argument("--conf", type=float, default=CONF_THRESHOLD, help="YOLO confidence threshold")
    parser.add_argument("--pixels-per-cm", type=float, default=None, help="Optional calibration factor for cm/s output")
    parser.add_argument("--freezing-threshold", type=float, default=FREEZING_THRESHOLD_BL, help="Freezing threshold in BL/s")
    parser.add_argument("--panic-threshold", type=float, default=PANIC_THRESHOLD_BL, help="Panic threshold in BL/s")
    parser.add_argument("--ratio-alert", type=float, default=RATIO_ALERT, help="Fraction of active fish to trigger stress alert")
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    output_csv = str(out_dir / "fish_positions.csv")
    output_metrics_csv = str(out_dir / "speed_metrics.csv")
    output_graph_speed = str(out_dir / "average_speed_over_time.png")
    output_graph_trajectory = str(out_dir / "fish_trajectories.png")
    output_video = str(out_dir / "output_inference.mp4") if args.save_video else None

    processor = VideoProcessor(
        model_path=args.model,
        video_path=args.video,
        csv_output_path=output_csv,
        metrics_output_path=output_metrics_csv,
        output_video_path=output_video,
        skip_frame=args.skip_frame,
        track_time_window=args.track_window,
        imgsz=args.imgsz,
        conf_threshold=args.conf,
        device=args.device,
        display=not args.no_display,
        freezing_threshold_bl=args.freezing_threshold,
        panic_threshold_bl=args.panic_threshold,
        ratio_alert=args.ratio_alert,
        pixels_per_cm=args.pixels_per_cm,
    )

    _, speed_log = processor.process_video()

    plot_average_speed(
        speed_log,
        output_graph_speed,
        freezing_threshold_bl=args.freezing_threshold,
        panic_threshold_bl=args.panic_threshold,
        ratio_alert=args.ratio_alert,
    )
    plot_fish_trajectories(output_csv, output_graph_trajectory)


if __name__ == "__main__":
    main()
