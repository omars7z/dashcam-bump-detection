# Road Bump Detection and Tracking System

AI-powered road analytics for **dashcam** and **drone** footage. Detects **Marked Bump** and **Unmarked Bump** instances using two computer-vision architectures, tracks bumps across video frames, and serves results via a **Streamlit** dashboard — structured like [Basketball_Project](https://github.com/Aliayman38/Basketball_Project).

---

## What it does

- Detects road bumps (marked & unmarked) in static images
- Tracks bumps in video with persistent IDs (YOLO11 + ByteTrack)
- Frame-by-frame detection with Faster R-CNN (two-stage)
- Built-in dashcam sample videos for quick demos
- CLI pipeline and interactive web UI
- Exports annotated videos to `runs/` and `output_video/`

---

## Tech stack

| Component | Technology |
|-----------|------------|
| One-stage detection | YOLO11 (Ultralytics) |
| Two-stage detection | Faster R-CNN ResNet50-FPN (torchvision) |
| Video tracking | ByteTrack (`bytetrack.yaml`) |
| Web dashboard | Streamlit |
| Video I/O | OpenCV |

---

## Project structure

```
dashcam/
├── main.py                      # Run full pipeline from CLI
├── dashcam_webapp/app.py        # Streamlit dashboard
├── detection/                   # YOLO11 & Faster R-CNN wrappers
├── tracking/                    # Video processor + ByteTrack
├── src/                         # Pipeline, paths, visualization
├── config/settings.yaml         # Confidence, paths, class names
├── models/weights/              # yolo_best.pt, frcnn_best.pth
├── input_video/                 # Drop your .mp4 files here (CLI)
├── output_video/                # Latest CLI output copy
├── samples/videos/              # Built-in dashcam demo clips
├── samples/images/              # Sample preview frames
├── runs/                        # Timestamped pipeline outputs
└── scripts/generate_samples.py  # Create demo dashcam footage
```

---

## Installation

```bash
cd dashcam
python -m venv venv
venv\Scripts\activate          # Windows

pip install -r requirements.txt
```

Place trained weights:

```
models/weights/yolo_best.pt
models/weights/frcnn_best.pth   # optional
```

Without custom YOLO weights, the app falls back to **yolo11n.pt** (demo / COCO classes).

Generate sample dashcam videos:

```bash
python scripts/generate_samples.py
```

---

## How to run

### Option 1 — Web dashboard (recommended)

```bash
streamlit run dashcam_webapp/app.py
```

Open **http://localhost:8501** → choose model → pick a sample video or upload → **Run Tracking**.

Shortcut:

```bash
python app.py
```

### Option 2 — Command line

Edit variables at the top of `main.py`, then:

```bash
python main.py
```

```python
VIDEO_PATH = "samples/videos/dashcam_road_drive.mp4"
MODEL = "yolo"       # "yolo" | "frcnn"
CONFIDENCE = 0.3
```

Outputs land in `runs/<timestamp>/` and a copy in `output_video/`.

---

## Classes

| YOLO ID | FRCNN ID | Label |
|---------|----------|-------|
| 0 | 1 | Marked Bump |
| 1 | 2 | Unmarked Bump |
| — | 0 | Background (FRCNN only) |

---

## Dashcam object detection (train & test)

**Recommended:** YOLO11 + [RoadEye dataset](https://huggingface.co/datasets/AkumaDachi/RoadEye_Yolo_Aug) (road/pothole, YOLO format).

```powershell
python scripts/download_road_dataset.py --max-per-split 500
python scripts/train_yolo.py --epochs 30
python scripts/test_detection.py --video samples/videos/dashcam_road_drive.mp4
streamlit run dashcam_webapp/app.py
```

See **[docs/DASHCAM_DETECTION.md](docs/DASHCAM_DETECTION.md)** for the full guide.

---

## Requirements

- Python 3.9 – 3.11
- NVIDIA GPU + CUDA recommended (CPU supported)
