import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass
class DetectionRecord:
    filename: str
    track_id: int
    video_time_s: float
    inference_time_s: float
    label: str
    conf_score: float


def _format_time(seconds: int) -> str:
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def write_report1(
    path: Path,
    bucket_counts: dict[int, dict[str, int]],
    total_secs: int,
    bucket_secs: int,
    classes: list[str],
) -> None:
    fieldnames = ["time", "total_detections", *classes, "total"]
    buckets = range(0, total_secs + bucket_secs, bucket_secs)

    total_detections = 0
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for b in buckets:
            counts = bucket_counts.get(b, {})
            row_total = sum(counts.get(c, 0) for c in classes)
            total_detections += row_total
            row: dict[str, object] = {
                "time": _format_time(b),
                "total_detections": total_detections,
            }
            for c in classes:
                row[c] = counts.get(c, 0)
            row["total"] = row_total
            writer.writerow(row)


def write_detection_log(path: Path, records: list[DetectionRecord]) -> None:
    fieldnames = ["filename", "track_id", "video_time_s", "inference_time_s", "label", "conf_score"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow({
                "filename": r.filename,
                "track_id": r.track_id,
                "video_time_s": round(r.video_time_s, 3),
                "inference_time_s": round(r.inference_time_s, 4),
                "label": r.label,
                "conf_score": round(r.conf_score, 4),
            })
