# Dashcam object detection — setup & testing

## Recommended stack (best for your project)

| Choice | Why |
|--------|-----|
| **YOLO11** | Fast, one-stage, built-in **ByteTrack** for video IDs — already in this repo |
| **RoadEye dataset** | Public dashcam/road images, YOLO boxes, ~12k images — [Hugging Face](https://huggingface.co/datasets/AkumaDachi/RoadEye_Yolo_Aug) |
| **Not basketball data** | [Basketball_Project](https://github.com/Aliayman38/Basketball_Project) is a different domain |

Class note: public sets usually label **`pothole`** (one class). Your coursework **Marked / Unmarked Bump** needs your own labels later; start with `pothole` to get detection working on roads.

---

## One-command pipeline (Steps 1–3)

```powershell
.\venv\Scripts\Activate.ps1
python scripts/run_bump_pipeline.py --epochs 12
```

Or double-click `run_training.bat`.

---

## Step 1 — Install

```powershell
cd c:\Users\user\Documents\Uni\computervision\dashcam
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## Step 2 — Download road dataset

```powershell
python scripts/download_road_dataset.py --max-per-split 500
```

(`--max-per-split` keeps the first run smaller; omit for full dataset.)

If Hugging Face fails, export any **pothole** dataset from [Roboflow Universe](https://universe.roboflow.com/) as YOLO format into `data/road_damage/`.

---

## Step 3 — Train YOLO11

```powershell
python scripts/train_yolo.py --epochs 30 --model yolo11n.pt
```

Weights are copied to **`models/weights/yolo_best.pt`** (used automatically by the app).

GPU recommended; on CPU use fewer epochs: `--epochs 10`.

---

## Step 4 — Test detection

**CLI (fast check):**

```powershell
python scripts/test_detection.py --video samples/videos/dashcam_road_drive.mp4 --conf 0.25
```

Output: `runs/test_<timestamp>/tracking_output.mp4`

**Full pipeline:**

```powershell
python main.py
```

**Web UI:**

```powershell
streamlit run dashcam_webapp/app.py
```

1. Model → **YOLO11**
2. Input → **Video**
3. **Built-in dashcam sample** → pick a clip
4. **Run Tracking**

---

## Step 5 — Your own dashcam video

1. Copy `.mp4` into `input_video/my_drive.mp4`
2. Edit `main.py`: `VIDEO_PATH = "input_video/my_drive.mp4"`
3. Run `python main.py` or upload in Streamlit

---

## Demo mode (no training)

Without `models/weights/yolo_best.pt`, the app uses **yolo11n.pt** (COCO: cars, people, etc.) — useful to test the UI only, **not** for bumps/potholes.

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| No detections on synthetic samples | Procedural `samples/` videos have no real potholes — use `input_video/` real footage or train first |
| PyTorch DLL error | Reinstall torch inside `venv`: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121` |
| Slow video | Use `yolo11n.pt`, shorter clips, or GPU |
