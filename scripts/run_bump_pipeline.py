"""
Run full bump-detection pipeline: dataset -> train YOLO + Faster R-CNN -> test.

Usage:
    python scripts/run_bump_pipeline.py
    python scripts/run_bump_pipeline.py --epochs-yolo 12 --epochs-frcnn 10
    python scripts/run_bump_pipeline.py --yolo-only
    python scripts/run_bump_pipeline.py --frcnn-only --skip-test
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_VENV_PY = ROOT / "venv" / "Scripts" / "python.exe"
PYTHON = str(_VENV_PY) if _VENV_PY.is_file() else sys.executable
YOLO_WEIGHTS = ROOT / "models" / "weights" / "yolo_best.pt"
FRCNN_WEIGHTS = ROOT / "models" / "weights" / "frcnn_best.pth"
TEST_VIDEO = ROOT / "samples" / "videos" / "real_dashcam_01_city_forward.mp4"


def run(cmd: list[str], desc: str) -> None:
    print(f"\n{'='*60}\n{desc}\n{'='*60}")
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs-yolo", type=int, default=12)
    parser.add_argument("--epochs-frcnn", type=int, default=10)
    parser.add_argument("--max-frames", type=int, default=80)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--yolo-only", action="store_true")
    parser.add_argument("--frcnn-only", action="store_true")
    parser.add_argument("--test-model", choices=["yolo", "frcnn", "both"], default="both")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    train_yolo = not args.frcnn_only
    train_frcnn = not args.yolo_only

    if not TEST_VIDEO.is_file():
        run([PYTHON, "scripts/download_real_dashcam.py", "--max-seconds", "50"], "Download real dashcam clip")

    run(
        [PYTHON, "scripts/build_bump_dataset.py", "--max-frames", str(args.max_frames)],
        "Step 1 — Build Marked / Unmarked Bump dataset",
    )

    if not args.skip_train:
        if train_yolo:
            cmd = [
                PYTHON,
                "scripts/train_yolo.py",
                "--epochs",
                str(args.epochs_yolo),
                "--model",
                "yolov8n.pt",
            ]
            if args.device:
                cmd.extend(["--device", args.device])
            run(cmd, "Step 2a — Train YOLO (one-stage + tracking)")

        if train_frcnn:
            cmd = [
                PYTHON,
                "scripts/train_frcnn.py",
                "--epochs",
                str(args.epochs_frcnn),
                "--batch-size",
                "2",
            ]
            if args.device:
                cmd.extend(["--device", args.device])
            run(cmd, "Step 2b — Train Faster R-CNN (two-stage)")

    if args.skip_test:
        print("\nSkipped testing.")
        print(f"  YOLO:  {YOLO_WEIGHTS}")
        print(f"  FRCNN: {FRCNN_WEIGHTS}")
        return

    models_to_test = []
    if args.test_model in ("yolo", "both") and train_yolo and YOLO_WEIGHTS.is_file():
        models_to_test.append("yolo")
    if args.test_model in ("frcnn", "both") and train_frcnn and FRCNN_WEIGHTS.is_file():
        models_to_test.append("frcnn")

    if not models_to_test:
        print("No trained weights found for testing.")
        sys.exit(1)

    for m in models_to_test:
        run(
            [
                PYTHON,
                "scripts/test_detection.py",
                "--video",
                str(TEST_VIDEO),
                "--model",
                m,
                "--conf",
                "0.25",
            ],
            f"Step 3 — Test {m.upper()} on dashcam video",
        )

    print("\nAll steps done.")
    print(f"  YOLO weights:  {YOLO_WEIGHTS}")
    print(f"  FRCNN weights: {FRCNN_WEIGHTS}")
    print("  Web UI: streamlit run dashcam_webapp/app.py")


if __name__ == "__main__":
    main()
