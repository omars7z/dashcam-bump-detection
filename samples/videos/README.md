# Sample dashcam videos

Large `.mp4` files are not stored in Git. After cloning, run:

```bash
python scripts/download_real_dashcam.py --max-seconds 45
```

This downloads 3 forward-facing real dashcam clips (`real_dashcam_01_city_forward.mp4`, etc.).

Train YOLO weights are also excluded; run `python scripts/run_bump_pipeline.py` or place `yolo_best.pt` in `models/weights/`.
