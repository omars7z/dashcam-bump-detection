"""
Road Bump Detection — Streamlit web dashboard.

Run:
    streamlit run dashcam_webapp/app.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.paths import (
    INPUT_VIDEO_DIR,
    SAMPLES_IMAGES_DIR,
    SAMPLES_VIDEOS_DIR,
    ensure_project_dirs,
    frcnn_weights_available,
    resolve_yolo_weights,
)
from src.pipeline import load_image_bgr, process_image, process_video
from src.visualization import bgr_to_rgb

SCRIPTS_DIR = ROOT / "scripts"
_VENV_PY = ROOT / "venv" / "Scripts" / "python.exe"
PYTHON = str(_VENV_PY) if _VENV_PY.is_file() else sys.executable


def list_sample_videos() -> list[Path]:
    if not SAMPLES_VIDEOS_DIR.is_dir():
        return []
    forward = sorted(SAMPLES_VIDEOS_DIR.glob("real_dashcam_*_forward.mp4"))
    if not forward:
        forward = sorted(SAMPLES_VIDEOS_DIR.glob("real_dashcam_*.mp4"))
    if forward:
        return forward
    return sorted(p for p in SAMPLES_VIDEOS_DIR.glob("real_*.mp4"))


def list_sample_images() -> list[Path]:
    if not SAMPLES_IMAGES_DIR.is_dir():
        return []
    return sorted(
        p for p in SAMPLES_IMAGES_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )


def ensure_real_videos() -> bool:
    if list(SAMPLES_VIDEOS_DIR.glob("real_*.mp4")):
        return True
    dl = SCRIPTS_DIR / "download_real_dashcam.py"
    if not dl.is_file():
        return False
    try:
        subprocess.run([sys.executable, str(dl)], cwd=str(ROOT), check=True)
        return bool(list(SAMPLES_VIDEOS_DIR.glob("real_*.mp4")))
    except (subprocess.CalledProcessError, OSError):
        return False


def get_model_choices() -> list[str]:
    choices = ["YOLO11 (One-Stage)"]
    if frcnn_weights_available():
        choices.append("Faster R-CNN (Two-Stage)")
    return choices


def get_torch_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def render_sidebar_status(yolo_custom: bool) -> str:
    device = get_torch_device()
    st.caption(f"PyTorch device: `{device}`")
    if yolo_custom:
        st.success("YOLO: `models/weights/yolo_best.pt`")
    else:
        st.warning(
            "YOLO: demo **yolo11n.pt** — does NOT detect bumps. "
            "Train on `data/bumps/` then add **models/weights/yolo_best.pt**."
        )
    if frcnn_weights_available():
        st.success("Faster R-CNN: `models/weights/frcnn_best.pth`")
    else:
        st.info("Faster R-CNN: add `models/weights/frcnn_best.pth`")
    return device


def main() -> None:
    st.set_page_config(page_title="Road Bump Detection", page_icon="🛣️", layout="wide")
    ensure_project_dirs()

    st.title("Road Bump Detection and Tracking System")
    st.markdown(
        "Forward **dashcam** view of the road — detect **Marked Bump** vs **Unmarked Bump** "
        "on the street surface. Clips are real driving footage (max **50 seconds**)."
    )

    if not list_sample_videos():
        st.info(
            "No **real** dashcam clips yet. Click **Download real dashcam videos** in the sidebar "
            "(~20–40 MB total), or put your own `.mp4` in `input_video/`."
        )

    yolo_path, yolo_custom = resolve_yolo_weights()

    with st.sidebar:
        st.header("Configuration")
        model_choice = st.selectbox("Model", get_model_choices())
        conf_threshold = st.slider("Confidence threshold", 0.1, 1.0, 0.3, 0.05)
        input_type = st.radio("Input type", ["Image", "Video"], horizontal=True)
        st.divider()
        st.subheader("Sample data")
        samples = list_sample_videos() if input_type == "Video" else list_sample_images()
        for p in samples:
            st.caption(f"• {p.name}")
        if st.button("Train YOLO + Faster R-CNN", use_container_width=True):
            with st.spinner("Dataset + YOLO + FRCNN training (CPU: 15-30 min)…"):
                subprocess.run(
                    [
                        PYTHON,
                        str(SCRIPTS_DIR / "run_bump_pipeline.py"),
                        "--epochs-yolo",
                        "8",
                        "--epochs-frcnn",
                        "8",
                        "--skip-test",
                    ],
                    cwd=str(ROOT),
                )
            st.rerun()
        if st.button("Train Faster R-CNN only", use_container_width=True):
            with st.spinner("Training Faster R-CNN on bump dataset…"):
                subprocess.run(
                    [PYTHON, str(SCRIPTS_DIR / "train_frcnn.py"), "--epochs", "10"],
                    cwd=str(ROOT),
                )
            st.rerun()
        if st.button("Download real dashcam videos", use_container_width=True, type="primary"):
            with st.spinner("Downloading real CC-licensed dashcam footage…"):
                subprocess.run([PYTHON, str(SCRIPTS_DIR / "download_real_dashcam.py")], cwd=str(ROOT))
            st.rerun()
        st.caption("Or copy your `.mp4` into `input_video/`")
        st.divider()
        device = render_sidebar_status(yolo_custom)

    use_yolo = model_choice.startswith("YOLO")
    model_key = "yolo" if use_yolo else "frcnn"
    source_options = ["Built-in real dashcam sample", "From input_video/ folder", "Upload your own file"]
    source_mode = st.radio("Data source", source_options, horizontal=True)
    use_builtin = source_mode.startswith("Built-in")
    use_input_folder = source_mode.startswith("From input")

    if input_type == "Image":
        st.subheader("Image detection")
        image_bgr = None
        if use_builtin:
            images = list_sample_images()
            if images:
                pick = st.selectbox("Sample image", images, format_func=lambda p: p.name)
                image_bgr = load_image_bgr(pick)
            else:
                st.warning("Run: `python scripts/generate_samples.py`")
        else:
            up = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"])
            if up:
                image_bgr = load_image_bgr(up.getvalue())

        if image_bgr is not None:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Original**")
                st.image(bgr_to_rgb(image_bgr), use_container_width=True)
            with c2:
                st.markdown("**Detection result**")
                ph = st.empty()
            if st.button("Run Detection", type="primary", use_container_width=True):
                try:
                    annotated, ms = process_image(
                        image_bgr, model=model_key, conf=conf_threshold, device=device
                    )
                    ph.image(annotated, use_container_width=True)
                    st.success(f"Inference time: **{ms:.1f} ms**")
                except Exception as exc:
                    st.error(str(exc))
    else:
        st.subheader("Video tracking / detection")
        video_path = None
        uploaded_vid = None
        if use_builtin:
            videos = list_sample_videos()
            if videos:
                video_path = st.selectbox(
                    "Forward dashcam sample (road ahead)",
                    videos,
                    format_func=lambda p: p.stem.replace("real_dashcam_", "").replace("_", " "),
                )
                st.video(str(video_path))
            else:
                st.warning("No real videos yet — use sidebar **Download real dashcam videos**.")
        elif use_input_folder:
            INPUT_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
            folder_vids = sorted(INPUT_VIDEO_DIR.glob("*.mp4"))
            if folder_vids:
                video_path = st.selectbox("Your video (input_video/)", folder_vids, format_func=lambda p: p.name)
                st.video(str(video_path))
            else:
                st.warning(f"Put `.mp4` files in: `{INPUT_VIDEO_DIR}`")
        else:
            uploaded_vid = st.file_uploader("Upload .mp4", type=["mp4"])
            if uploaded_vid:
                st.video(uploaded_vid)

        if (video_path or uploaded_vid) and st.button("Run Tracking", type="primary", use_container_width=True):
            cleanup_in = False
            if video_path:
                input_path = str(video_path)
            else:
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                tmp.write(uploaded_vid.getvalue())
                input_path = tmp.name
                cleanup_in = True
            output_path = tempfile.mktemp(suffix=".mp4")
            progress = st.progress(0.0)
            try:
                process_video(
                    input_path,
                    output_path,
                    model=model_key,
                    conf=conf_threshold,
                    device=device,
                    on_progress=progress.progress,
                )
                progress.progress(1.0)
                st.markdown("**Processed output**")
                data = Path(output_path).read_bytes()
                st.video(data)
                st.download_button("Download result", data, "bump_tracking_output.mp4", "video/mp4")
            except Exception as exc:
                st.error(str(exc))
            finally:
                for p in (input_path if cleanup_in else None, output_path):
                    if p and os.path.isfile(p):
                        try:
                            os.remove(p)
                        except OSError:
                            pass


if __name__ == "__main__":
    main()
