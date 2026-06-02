# Waste Counter

Video-based waste detection and counting using YOLO object tracking. Processes a video file, lets you define a polygon detection zone, then counts and classifies waste items that enter the zone.

## Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Place your trained YOLO model at `models/bestV2.pt`.

## Usage

```bash
python main.py
```

A file dialog will prompt you to select an input video. Then you'll draw a polygon detection zone on the first frame. Processing begins automatically.

### Options

| Flag | Description | Default |
|------|-------------|---------|
| `-o`, `--output` | Output directory | `outputs/waste` |

### Controls (polygon selection)

| Key | Action |
|-----|--------|
| Left-click | Add vertex |
| R | Reset vertices |
| Enter/Space | Confirm (≥3 points) |
| ESC | Cancel |

## Output

```
outputs/waste/
├── summary.mp4                    # Annotated video with counts overlay
├── output_detections/
│   ├── _all-detections/           # All cropped detections
│   ├── film-plastic/              # Crops by class
│   ├── foam-plastic/
│   └── hard-plastic/
└── output_reports/
    ├── detection_summary.csv      # Counts by time bucket
    └── detection_log.csv          # Per-detection log
```

## Configuration

Edit constants at the top of `main.py`:

| Constant | Description | Default |
|----------|-------------|---------|
| `MODEL_PATH` | Path to YOLO model | `models/bestV2.pt` |
| `FRAME_SKIP` | Frames to skip between inferences (0 = every frame) | `4` |
| `CONFIDENCE` | Detection confidence threshold | `0.45` |
| `BUCKET_SECONDS` | Time bucket width for summary report | `1` |

## Project Structure

```
main.py          # Entry point — video processing loop
reporting.py     # CSV report generation
video_io.py      # Polygon UI, summary frame rendering, crop saving
requirements.txt # Python dependencies
models/          # YOLO model weights (.gitignored)
inputs/          # Input videos (.gitignored)
outputs/         # Detection results (.gitignored)
```
