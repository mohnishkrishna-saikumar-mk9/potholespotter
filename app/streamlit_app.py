"""PotholeSpotter web app. Run from the project root:  streamlit run app/streamlit_app.py

Four pages (SPEC Section 6): Detect - Image, Detect - Video, Results, About.
All the real work lives in src/; this file only handles the screen.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

# Streamlit runs this file directly, so add the project root to the import path for `src`.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import (CLASS_NAMES, DAMAGE_SCALE, DAMAGE_WEIGHTS, DEFAULT_CONFIDENCE,  # noqa: E402
                        DEFAULT_FRAME_STEP, GITHUB_URL, MAX_VIDEO_SECONDS, MODEL_PATH)
from src.detector import detect, draw, load_model  # noqa: E402
from src.report import count_by_class, summary, to_csv, to_rows  # noqa: E402
from src.scoring import health_score  # noqa: E402
from src.video import process_video, video_info  # noqa: E402

RESULTS = ROOT / "results"
MAX_UPLOAD_MB = 200  # Streamlit's default upload limit

st.set_page_config(page_title="PotholeSpotter", page_icon="🛣️", layout="wide")


@st.cache_resource  # load the model once per server, not on every click
def get_model():
    return load_model(ROOT / MODEL_PATH)


def show_score(info: dict) -> None:
    """Big coloured score + Good/Fair/Poor label."""
    st.markdown(f"### Road health: :{info['colour']}[{info['score']:.0f} / 100 - {info['band']}]")


def counts_table(counts: dict[str, int]) -> pd.DataFrame:
    return pd.DataFrame({"damage type": list(counts), "count": list(counts.values())})


# ---------------------------------------------------------------- sidebar
st.sidebar.title("🛣️ PotholeSpotter")
page = st.sidebar.radio("Page", ["Detect - Image", "Detect - Video", "Results", "About"])
st.sidebar.divider()
conf = st.sidebar.slider("Confidence threshold", 0.05, 0.95, DEFAULT_CONFIDENCE, 0.05,
                         help="Boxes the model is less sure about than this are hidden.")
frame_step = st.sidebar.slider("Video: check every Nth frame", 1, 15, DEFAULT_FRAME_STEP,
                               help="Higher = faster on CPU, but may miss damage seen only briefly.")


def model_or_stop():
    try:
        return get_model()
    except FileNotFoundError as e:
        st.error(f"{e}")
        st.stop()


# ---------------------------------------------------------------- pages
def page_image() -> None:
    st.title("Detect road damage in a photo")
    up = st.file_uploader("Upload a road photo", type=["jpg", "jpeg", "png"])
    if not up:
        st.info("Upload a photo taken from a car or bike, looking at the road ahead.")
        return
    image = cv2.imdecode(np.frombuffer(up.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        st.error("That file could not be read as an image.")
        return

    with st.spinner("Detecting..."):
        dets = detect(model_or_stop(), image, conf)
    info = summary(dets, health_score(dets, image.shape[1], image.shape[0]))

    left, right = st.columns([3, 2])
    left.image(cv2.cvtColor(draw(image, dets), cv2.COLOR_BGR2RGB), width="stretch")
    with right:
        show_score(info)
        st.write(f"**{info['total']}** detections at confidence ≥ {conf:.2f}")
        st.dataframe(counts_table(info["counts"]), hide_index=True, width="stretch")
        st.download_button("Download report (CSV)", to_csv(to_rows([(0, dets)])),
                           file_name=f"{Path(up.name).stem}_report.csv", mime="text/csv")
    if not dets:
        st.caption("No damage found. Try lowering the confidence threshold in the sidebar.")


def page_video() -> None:
    st.title("Detect road damage in a video")
    st.write(f"Videos up to **{MAX_VIDEO_SECONDS} seconds**. The model checks every "
             f"**{frame_step}th** frame (change it in the sidebar) to stay fast on a CPU.")
    up = st.file_uploader("Upload a dashcam video", type=["mp4", "mov", "avi", "mkv", "webm"])
    if not up:
        return
    if up.size > MAX_UPLOAD_MB * 1024 * 1024:
        st.error(f"File is too big ({up.size / 1e6:.0f} MB). Please trim it to under {MAX_VIDEO_SECONDS} s.")
        return

    tmp = Path(tempfile.mkdtemp())
    src = tmp / f"input{Path(up.name).suffix}"
    src.write_bytes(up.getvalue())
    try:
        fps, n, w, h = video_info(src)
    except ValueError:
        st.error("That file could not be opened as a video.")
        return
    if n / fps > MAX_VIDEO_SECONDS:
        st.error(f"This video is {n / fps:.0f} s long. Please trim it to {MAX_VIDEO_SECONDS} s or less.")
        return

    if not st.button(f"Analyse video ({n / fps:.0f} s, {w}x{h})", type="primary"):
        return
    model = model_or_stop()
    bar = st.progress(0.0, text="Processing frames...")
    result = process_video(model, src, tmp / "annotated", conf=conf, frame_step=frame_step,
                           progress=lambda p: bar.progress(p, text=f"Processing frames... {p:.0%}"))
    bar.empty()

    info = summary(result.all_detections, result.score)
    left, right = st.columns([3, 2])
    with left:
        st.video(str(result.output_path))
        st.download_button("Download annotated video", result.output_path.read_bytes(),
                           file_name=f"{Path(up.name).stem}_annotated.webm", mime="video/webm")
    with right:
        show_score(info)
        st.caption("Average of the scores of every processed frame.")
        st.write(f"**{info['total']}** detections in {len(result.frames)} processed frames "
                 "(the same pothole seen in several frames is counted each time)")
        st.dataframe(counts_table(info["counts"]), hide_index=True, width="stretch")
        st.download_button("Download report (CSV)", to_csv(to_rows(result.frames)),
                           file_name=f"{Path(up.name).stem}_report.csv", mime="text/csv")

    # damage count over time: one row per processed frame, one column per class
    timeline = pd.DataFrame([{"second": f / result.fps, **count_by_class(dets)} for f, dets in result.frames])
    st.subheader("Damage seen over time")
    st.line_chart(timeline, x="second", y=list(CLASS_NAMES.values()))


def page_results() -> None:
    st.title("How good is the model?")
    exp = RESULTS / "experiments.md"
    if exp.exists():
        with st.expander("Full experiment write-up (results/experiments.md)", expanded=True):
            st.markdown(exp.read_text(encoding="utf-8"))
    run_dirs = sorted(d for d in RESULTS.iterdir() if d.is_dir() and (d / "results.png").exists())
    for run in run_dirs:
        st.subheader(f"Run {run.name}")
        a, b = st.columns(2)
        a.image(str(run / "results.png"), caption="Training curves (loss going down, mAP going up)")
        b.image(str(run / "confusion_matrix_normalized.png"), caption="Confusion matrix (normalised)")

    st.subheader("Where the model fails")
    fails = sorted((RESULTS / "failures").glob("failure_*.jpg")) if (RESULTS / "failures").exists() else []
    if not fails:
        st.info("Failure examples will appear here after the Phase 3 run (results/failures/).")
        return
    reasons = {}
    csv_path = RESULTS / "failures" / "failures.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path).fillna("")
        groups = df["group"] if "group" in df else [""] * len(df)
        reasons = {f: f"{g}: {r}" if g else r for f, g, r in zip(df["file"], groups, df["reason"])}
    st.caption("Thick green = damage the model missed. Thick red = false alarm. "
               "Thin boxes = correct matches. Full grouped table: results/failures/README.md")
    cols = st.columns(3)
    for i, f in enumerate(fails):
        cols[i % 3].image(str(f), caption=reasons.get(f.name, "") or f.name, width="stretch")


def page_about() -> None:
    st.title("About PotholeSpotter")
    st.write("A YOLO object detector, fine-tuned on road photos, that finds potholes and three kinds of "
             "cracks in photos and dashcam video, then scores how healthy the road is.")
    st.subheader("What it detects")
    st.table(pd.DataFrame({
        "class": list(CLASS_NAMES.values()),
        "what it looks like": ["crack running along the direction of travel",
                               "crack running across the road",
                               "web of connected cracks, like crocodile skin",
                               "a hole or missing chunk of road surface"],
        "weight in score": [f"{DAMAGE_WEIGHTS[i]:g}" for i in CLASS_NAMES]}))
    st.subheader("How the road health score works")
    st.markdown(f"""
Each detected box adds **weight × (box area ÷ image area)** to a damage total.
Potholes weigh 3, alligator cracks 2, other cracks 1, because they are worse for vehicles.

**score = max(0, 100 − {DAMAGE_SCALE:.0f} × damage total)**. So a pothole covering 10% of the
picture costs 3 × 0.10 × {DAMAGE_SCALE:.0f} = 30 points.

| score | label |
|---|---|
| 80-100 | 🟢 Good |
| 50-79 | 🟠 Fair |
| 0-49 | 🔴 Poor |

For a video, the score is the average over the frames the model checked.
The score depends on what the model detects, so it inherits the model's mistakes. It is a quick
indicator, not an engineering survey.
""")
    st.subheader("Data and licences")
    st.markdown("""
- **RDD2022** (Road Damage Detection 2022, 47k images from 6 countries), YOLO copy on Kaggle
  `sreekaraditya/rdd2022-yolo-crackscan-v2`. CC BY-SA 4.0.
- **BharatPotHole** (Indian dashcam potholes), Kaggle `surbhisaswatimohanty/bharatpothole`. Used for testing only.
- **pothole-videos**, Kaggle `arnavsan7x24/pothole-videos`. Demo clips.
- Model: **Ultralytics YOLO26 nano** (AGPL-3.0), trained on a free Kaggle T4 GPU.
""")
    if GITHUB_URL:
        st.markdown(f"Code: [{GITHUB_URL}]({GITHUB_URL})")


{"Detect - Image": page_image, "Detect - Video": page_video,
 "Results": page_results, "About": page_about}[page]()
