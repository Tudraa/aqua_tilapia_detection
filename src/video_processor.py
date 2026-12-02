import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from data_handler import save_fish_positions_to_csv, save_speed_metrics_to_csv
from sort import Sort
from utils import compute_track_speed, ema_smooth, summarize_group_stress

STATUS_COLORS = {
    "NORMAL": (0, 220, 0),
    "PANIC_ALERT": (0, 0, 255),
    "LETHARGIC_ALERT": (0, 165, 255),
    "MIXED_STRESS": (255, 0, 255),
    "NO_DATA": (180, 180, 180),
}


def resolve_device(device: str = "auto"):
    if device == "auto":
        return 0 if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        return 0 if torch.cuda.is_available() else "cpu"
    return device


class VideoProcessor:
    def __init__(
        self,
        model_path: str,
        video_path: str,
        csv_output_path: str,
        metrics_output_path: Optional[str] = None,
        output_video_path: Optional[str] = None,
        max_age: int = 10,
        min_hits: int = 2,
        iou_threshold: float = 0.2,
        skip_frame: int = 1,
        track_time_window: float = 1.0,
        imgsz: int = 480,
        conf_threshold: float = 0.25,
        device: str = "auto",
        display: bool = True,
        ema_alpha: float = 0.4,
        min_step_px: float = 1.5,
        max_speed_bl_s: float = 15.0,
        min_track_duration: float = 0.25,
        freezing_threshold_bl: float = 0.25,
        panic_threshold_bl: float = 2.5,
        ratio_alert: float = 0.40,
        pixels_per_cm: Optional[float] = None,
    ):
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        if not os.path.isfile(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")

        self.device = resolve_device(device)
        self.model = YOLO(model_path)
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open video file: {video_path}")

        raw_fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if raw_fps <= 0.0:
            print("⚠️ Video FPS metadata missing or invalid; falling back to 30.0 FPS.")
            raw_fps = 30.0
        self.src_fps = raw_fps
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self.tracker = Sort(
            max_age=max_age,
            min_hits=min_hits,
            iou_threshold=iou_threshold,
        )
        self.skip_frame = max(0, int(skip_frame))
        self.track_time_window = float(track_time_window)
        self.imgsz = int(imgsz)
        self.conf_threshold = float(conf_threshold)
        self.display = bool(display)

        self.ema_alpha = float(ema_alpha)
        self.min_step_px = float(min_step_px)
        self.max_speed_bl_s = float(max_speed_bl_s)
        self.min_track_duration = float(min_track_duration)
        self.freezing_threshold_bl = float(freezing_threshold_bl)
        self.panic_threshold_bl = float(panic_threshold_bl)
        self.ratio_alert = float(ratio_alert)
        self.pixels_per_cm = pixels_per_cm

        self.object_tracks: Dict[int, List[Tuple[float, float, float]]] = {}
        self.smoothed_pos: Dict[int, Tuple[float, float]] = {}
        self.body_lengths: Dict[int, List[float]] = {}
        self.speed_log: List[Dict[str, object]] = []
        self.fish_positions_log: List[Tuple[float, int, float, float, float, float, float, float]] = []

        self.last_log_time = 0.0
        self.frame_count = 0
        self.processed_count = 0

        self.csv_output_path = csv_output_path
        self.metrics_output_path = metrics_output_path
        self.output_video_path = output_video_path

    def _init_writer(self) -> Tuple[Optional[cv2.VideoWriter], Optional[str]]:
        if not self.output_video_path:
            return None, None
        out_path = Path(self.output_video_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path = str(out_path.with_name(f"{out_path.stem}_raw{out_path.suffix}"))
        out_fps = self.src_fps / (self.skip_frame + 1)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(raw_path, fourcc, out_fps, (self.width, self.height))
        if not writer.isOpened():
            raise RuntimeError(f"Failed to initialize VideoWriter at {raw_path}")
        return writer, raw_path

    def _finalize_video(self, raw_path: Optional[str]) -> None:
        if not raw_path or not self.output_video_path:
            return
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-i",
                    raw_path,
                    "-vcodec",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    self.output_video_path,
                ],
                capture_output=True,
                text=True,
            )
            if proc.returncode == 0:
                os.remove(raw_path)
                print(f"🎬 Inference video (H.264) saved to {self.output_video_path}")
                return
            print(f"⚠️ ffmpeg re-encode failed, keeping mp4v output: {proc.stderr.splitlines()[-1] if proc.stderr else ''}")

        shutil.move(raw_path, self.output_video_path)
        print(f"🎬 Inference video (mp4v) saved to {self.output_video_path}")

    def process_video(self):
        writer, raw_video_path = self._init_writer()
        wall_start = time.time()
        print(
            f"▶️ Processing {self.width}x{self.height} @ {self.src_fps:.2f} fps "
            f"({self.total_frames} frames, skip={self.skip_frame}, device={self.device})"
        )

        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print(
                        f"✅ Video ended ({self.processed_count} frames processed in {time.time() - wall_start:.1f}s)."
                    )
                    break

                self.frame_count += 1
                if self.frame_count % (self.skip_frame + 1) != 0:
                    continue

                self.processed_count += 1
                video_time = self.frame_count / self.src_fps
                frame = self._process_frame(frame, video_time)

                if writer is not None:
                    writer.write(frame)

                if self.display:
                    cv2.imshow("Fish Movement Tracker (SORT)", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        print("🛑 Interrupted by user.")
                        break
        finally:
            self.cap.release()
            if writer is not None:
                writer.release()
            if self.display:
                cv2.destroyAllWindows()

        self._finalize_video(raw_video_path)
        save_fish_positions_to_csv(self.fish_positions_log, self.csv_output_path)
        if self.metrics_output_path:
            save_speed_metrics_to_csv(self.speed_log, self.metrics_output_path)

        return self.fish_positions_log, self.speed_log

    def _draw_hud(self, frame: np.ndarray, summary: Dict[str, object]) -> None:
        status = str(summary["status"])
        color = STATUS_COLORS.get(status, (255, 255, 255))

        overlay = frame.copy()
        cv2.rectangle(overlay, (8, 8), (470, 108), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        cv2.putText(
            frame,
            f"Status: {status}  |  Active Fish: {summary['active_fish_count']}",
            (16, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            color,
            2,
        )

        speed_line = (
            f"Median: {summary['median_speed_bl_s']:.2f} BL/s "
            f"| P90: {summary['p90_speed_bl_s']:.2f} BL/s"
        )
        if "median_speed_cm_s" in summary:
            speed_line += f" ({summary['median_speed_cm_s']:.1f} cm/s)"

        cv2.putText(
            frame,
            speed_line,
            (16, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (240, 240, 240),
            1,
        )
        cv2.putText(
            frame,
            f"Freezing (<{self.freezing_threshold_bl} BL/s): {summary['freezing_ratio'] * 100:.0f}%  "
            f"| Panic (>{self.panic_threshold_bl} BL/s): {summary['panic_ratio'] * 100:.0f}%",
            (16, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (220, 220, 220),
            1,
        )

    def _process_frame(self, frame: np.ndarray, now: float) -> np.ndarray:
        results = self.model(
            frame,
            device=self.device,
            verbose=False,
            imgsz=self.imgsz,
            conf=self.conf_threshold,
        )[0]

        detections = []
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            detections.append([x1, y1, x2, y2, conf])

        detections_np = np.array(detections, dtype=float) if detections else np.empty((0, 5))
        tracked_objects = self.tracker.update(detections_np)

        active_speeds_bl: List[float] = []
        active_speeds_px: List[float] = []

        for x1, y1, x2, y2, raw_id in tracked_objects:
            obj_id = int(raw_id)
            w = max(float(x2 - x1), 1.0)
            h = max(float(y2 - y1), 1.0)
            raw_cx = (float(x1) + float(x2)) / 2.0
            raw_cy = (float(y1) + float(y2)) / 2.0

            sx, sy = ema_smooth(self.smoothed_pos.get(obj_id), (raw_cx, raw_cy), alpha=self.ema_alpha)
            self.smoothed_pos[obj_id] = (sx, sy)

            bl_hist = self.body_lengths.setdefault(obj_id, [])
            bl_hist.append(max(w, h))
            if len(bl_hist) > 30:
                del bl_hist[:-30]
            body_len_px = float(np.median(bl_hist))

            trail = self.object_tracks.setdefault(obj_id, [])
            trail.append((sx, sy, now))
            trail = [pt for pt in trail if now - pt[2] <= self.track_time_window]
            self.object_tracks[obj_id] = trail

            speed_res = compute_track_speed(
                trail,
                body_length_px=body_len_px,
                min_step_px=self.min_step_px,
                max_speed_bl_s=self.max_speed_bl_s,
                min_duration=self.min_track_duration,
                min_points=3,
            )

            speed_px_s = 0.0
            speed_bl_s = 0.0
            if speed_res is not None:
                speed_px_s, speed_bl_s = speed_res
                active_speeds_px.append(speed_px_s)
                active_speeds_bl.append(speed_bl_s)

            self.fish_positions_log.append(
                (now, obj_id, round(sx, 2), round(sy, 2), round(w, 1), round(h, 1), round(speed_px_s, 2), round(speed_bl_s, 3))
            )

            # Visual overlay
            if speed_res is None:
                box_color = (255, 255, 0)
            elif speed_bl_s > self.panic_threshold_bl:
                box_color = (0, 0, 255)
            elif speed_bl_s < self.freezing_threshold_bl:
                box_color = (0, 165, 255)
            else:
                box_color = (0, 255, 0)

            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), box_color, 1)
            cv2.putText(
                frame,
                f"ID {obj_id}",
                (int(x1), max(int(y1) - 6, 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (200, 255, 255),
                1,
            )

            for i in range(1, len(trail)):
                p1 = (int(round(trail[i - 1][0])), int(round(trail[i - 1][1])))
                p2 = (int(round(trail[i][0])), int(round(trail[i][1])))
                cv2.line(frame, p1, p2, (0, 255, 0), 2)

            if speed_res is not None:
                cv2.putText(
                    frame,
                    f"{speed_bl_s:.2f} BL/s",
                    (int(x1), int(y2) + 14),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    box_color,
                    1,
                )

        summary = summarize_group_stress(
            fish_speeds_bl_s=active_speeds_bl,
            fish_speeds_px_s=active_speeds_px,
            freezing_threshold_bl=self.freezing_threshold_bl,
            panic_threshold_bl=self.panic_threshold_bl,
            ratio_alert=self.ratio_alert,
            pixels_per_cm=self.pixels_per_cm,
        )
        self._draw_hud(frame, summary)

        if active_speeds_bl and (now - self.last_log_time >= 1.0 or not self.speed_log):
            entry = {"timestamp": round(now, 3), **summary}
            self.speed_log.append(entry)
            self.last_log_time = now

        return frame
