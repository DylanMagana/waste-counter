"""Waste detection and counting using YOLO."""

import argparse
import datetime
import shutil
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog

import cv2
import numpy as np
from ultralytics import YOLO

from reporting import DetectionRecord, write_report1, write_detection_log
from video_io import (
    SUMMARY_HEADER_H,
    build_summary_frame,
    draw_polygon_zone,
    footer_height,
    save_crop,
    select_polygon,
)

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_PATH = "models/bestV2.pt"
DEFAULT_OUTPUT_DIR = Path("outputs/waste")
FRAME_SKIP = 4
CONFIDENCE = 0.45
BUCKET_SECONDS = 1


def _create_output_dirs(base: Path, classes: list[str]) -> dict[str, Path]:
    dirs: dict[str, Path] = {
        "bytype": base / "output_detections",
        "_all-detections": base / "output_detections" / "_all-detections",
        "report": base / "output_reports",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    for cls in classes:
        (dirs["bytype"] / cls).mkdir(parents=True, exist_ok=True)
    return dirs


def main() -> None:
    parser = argparse.ArgumentParser(description="Waste counting and classification")
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    args = parser.parse_args()
    output_dir: Path = args.output.resolve()

    print("Step 1/3: Please select input...")
    root = tk.Tk()
    root.withdraw()
    input_video = filedialog.askopenfilename(
        title="Select input video",
        filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv"), ("All files", "*.*")],
    )
    root.destroy()
    if not input_video:
        raise SystemExit("No video selected.")
    print("Input selected!")

    run_time = datetime.datetime.now()
    work_dir = output_dir.with_name(f".{output_dir.name}.tmp")
    if work_dir.exists():
        shutil.rmtree(work_dir)

    # ── Load model ────────────────────────────────────────────────────────────
    model = YOLO(MODEL_PATH)
    CLASSES = list(model.names.values())
    dirs = _create_output_dirs(work_dir, CLASSES)

    # ── Video setup ───────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(input_video)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    ret, first_frame = cap.read()
    if not ret:
        raise RuntimeError(f"Cannot read video: {input_video}")
    print("\nStep 2/3: Please define detection zone...")
    polygon = select_polygon(first_frame)
    print("Detection zone defined!")
    print("\nStep 3/3: Processing video...")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    summary_h = height + SUMMARY_HEADER_H + footer_height(len(CLASSES))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    summary_writer = cv2.VideoWriter(
        str(work_dir / "summary.mp4"), fourcc, fps, (width, summary_h)
    )

    # ── Counters ──────────────────────────────────────────────────────────────
    det_counter = 0
    counts_bytype = {c: 0 for c in CLASSES}
    crossed_ids: set[int] = set()
    bucket_counts: dict[int, dict[str, int]] = {}
    records: list[DetectionRecord] = []
    last_annotated: np.ndarray | None = None
    frame_idx = 0

    # ── Frame loop ────────────────────────────────────────────────────────────
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            elapsed_sec = frame_idx / fps

            if frame_idx % (FRAME_SKIP + 1) == 0:
                t0 = time.perf_counter()
                result = next(iter(model.track(
                    source=frame,
                    conf=CONFIDENCE,
                    persist=True,
                    stream=False,
                    verbose=False,
                )))
                infer_time = time.perf_counter() - t0

                if result.boxes is not None and result.boxes.id is not None:
                    ids = result.boxes.id.cpu().numpy().astype(int)
                    xyxy = result.boxes.xyxy.cpu().numpy()
                    clss = result.boxes.cls.cpu().numpy().astype(int)
                    cnfs = result.boxes.conf.cpu().numpy()
                else:
                    ids = np.array([], dtype=int)
                    xyxy = np.zeros((0, 4), dtype=float)
                    clss = np.array([], dtype=int)
                    cnfs = np.array([], dtype=float)

                for track_id, box, cls_idx, conf in zip(ids, xyxy, clss, cnfs):
                    x1, y1, x2, y2 = box
                    center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

                    inside = cv2.pointPolygonTest(polygon, center, False) >= 0
                    if inside and track_id not in crossed_ids:
                        crossed_ids.add(track_id)
                        det_counter += 1
                        names = result.names or {}
                        label = names.get(int(cls_idx), "unknown")
                        counts_bytype[label] = counts_bytype.get(label, 0) + 1

                        fname = f"waste_{det_counter:05d}.png"
                        save_crop(
                            frame, box, width, height,
                            [dirs["bytype"] / label, dirs["_all-detections"]],
                            fname,
                        )

                        bucket = int(elapsed_sec // BUCKET_SECONDS) * BUCKET_SECONDS
                        bucket_counts.setdefault(bucket, {}).setdefault(label, 0)
                        bucket_counts[bucket][label] += 1

                        rel_path = (dirs["bytype"] / label / fname).relative_to(work_dir)
                        records.append(DetectionRecord(
                            filename=str(rel_path),
                            track_id=int(track_id),
                            video_time_s=elapsed_sec,
                            inference_time_s=infer_time,
                            label=label,
                            conf_score=float(conf),
                        ))

                # ── Annotate frame ────────────────────────────────────────────
                last_annotated = draw_polygon_zone(result.plot(), polygon)

            if last_annotated is not None:
                summary_frame = build_summary_frame(
                    last_annotated, counts_bytype, run_time, input_video, str(output_dir),
                )
                summary_writer.write(summary_frame)

            frame_idx += 1
            pct = frame_idx / total if total > 0 else 0.0
            filled = int(40 * pct)
            bar = "❚" * filled + "-" * (40 - filled)
            print(f"\r{frame_idx}/{total} frames processed ; {bar} {pct:5.1%} ", end="", flush=True)
    finally:
        cap.release()
        summary_writer.release()
    print()

    # ── Reports ───────────────────────────────────────────────────────────────
    total_secs = int(total / fps)
    write_report1(dirs["report"] / "detection_summary.csv", bucket_counts, total_secs, BUCKET_SECONDS, CLASSES)
    write_detection_log(dirs["report"] / "detection_log.csv", records)

    # ── Swap temp dir → final output ──────────────────────────────────────────
    if output_dir.exists():
        try:
            shutil.rmtree(output_dir)
        except PermissionError as e:
            print(f"\n[WARNING] Could not remove old output dir: {e}")
            print("Close any programs using files in that folder, then re-run.")
            print(f"New results are available at: {work_dir}")
            raise SystemExit(1)
    shutil.move(str(work_dir), str(output_dir))

    print(f"\nWaste items counted: {det_counter}")
    for cls, count in counts_bytype.items():
        print(f"-> {cls}: {count}")
    print(f"\nOutput saved to: {output_dir}\n\n")


if __name__ == "__main__":
    main()
