"""Deepfake Detection Web App (Streamlit).

Run locally:   streamlit run app.py
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from deepfake_detector import (AGGREGATIONS, IMAGE_EXTS, MODEL_REGISTRY, VIDEO_EXTS, FaceDetector,
                               analyze_image, analyze_video, draw_faces, load_classifier, load_image_rgb,
                               verdict)

st.set_page_config(page_title="Deepfake Detector", page_icon=None, layout="wide")

st.markdown("""<style>
.block-container {max-width: 1400px; padding-top: 2rem;}
button[data-baseweb="tab"] {border-radius: 8px 8px 0 0; padding: 0 14px; transition: background .15s, color .15s;}
button[data-baseweb="tab"]:hover {background: #f2f6fc; color: #257de0;}
[data-testid="stFileUploaderDropzone"] {border-radius: 12px; transition: border-color .15s, background .15s;}
[data-testid="stFileUploaderDropzone"]:hover {border-color: #257de0; background: #f5f9ff;}
.stButton button, [data-testid="stBaseButton-secondary"] {transition: transform .1s, box-shadow .15s;}
.stButton button:hover {transform: translateY(-1px); box-shadow: 0 2px 8px rgba(11,11,11,.08);}
.cmp-wrap {overflow-x: auto; -webkit-overflow-scrolling: touch;}
.cmp {width: 100%; min-width: 560px; border-collapse: separate; border-spacing: 0 8px; font-size: .95rem;}
.cmp th {text-align: left; color: #666; font-weight: 600; font-size: .75rem; text-transform: uppercase;
         letter-spacing: .05em; padding: 0 14px; border: none;}
.cmp td {background: #fff; padding: 14px; border: none; border-top: 1px solid #e7e7e7;
         border-bottom: 1px solid #e7e7e7; vertical-align: middle; transition: background .15s;}
.cmp td:first-child {border-left: 1px solid #e7e7e7; border-radius: 10px 0 0 10px;}
.cmp td:last-child {border-right: 1px solid #e7e7e7; border-radius: 0 10px 10px 0;}
.cmp tr.row:hover td {background: #f9f9f9;}
.cmp tr.ours td {background: #eef5fe; border-color: #84b9f3;}
.cmp tr.ours:hover td {background: #e3effd;}
.cmp tr.ours td:first-child {border-left: 4px solid #257de0;}
.cmp td.num {font-variant-numeric: tabular-nums; color: #191919;}
.tag {display: inline-block; font-size: .68rem; font-weight: 700; padding: 2px 8px; border-radius: 999px;
      margin-right: 8px; letter-spacing: .04em; vertical-align: middle;}
.tag-ours {background: #257de0; color: #fff;}
.tag-pre {background: #efefef; color: #666;}
.model-name {font-weight: 600; color: #191919; vertical-align: middle;}
.model-sub {color: #666; font-size: .8rem; margin-top: 4px;}
.pct {font-variant-numeric: tabular-nums; font-weight: 600; color: #191919; margin-bottom: 6px;}
.bar {position: relative; height: 8px; background: #e7e7e7; border-radius: 4px; min-width: 120px;}
.bar span {display: block; height: 100%; background: #257de0; border-radius: 4px;}
.bar i {position: absolute; top: -4px; bottom: -4px; width: 2px; background: #191919; border-radius: 1px;}
.badge {display: inline-flex; align-items: center; gap: 6px; font-weight: 700; font-size: .8rem;
        padding: 4px 12px; border-radius: 999px; white-space: nowrap;}
.badge-FAKE {background: #fdecec; color: #b42324;}
.badge-REAL {background: #e6f6e9; color: #006c10;}
.badge-UNCERTAIN {background: #fff4d6; color: #7a5300;}
.notice {display: flex; gap: 12px; align-items: flex-start; padding: 14px 18px; border-radius: 12px;
         background: #fff8e6; border: 1px solid #f6d48a; color: #191919; line-height: 1.5; margin-top: 4px;}
.notice .icon {font-size: 1.25rem; line-height: 1.2; color: #b07800;}
</style>""", unsafe_allow_html=True)

VERDICT_STYLE = {
    "FAKE": ("", "error", "Likely AI-manipulated"),
    "UNCERTAIN": ("", "warning", "Uncertain - inspect manually"),
    "REAL": ("", "success", "Likely real"),
}


# --------------------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner="Loading model from HuggingFace (first run only)...")
def get_classifier(name: str):
    return load_classifier(name)


@st.cache_resource
def get_detector(margin: float, min_conf: float):
    return FaceDetector(margin=margin, min_confidence=min_conf)


# --------------------------------------------------------------------------- sidebar
st.sidebar.title("Settings")
_models = list(MODEL_REGISTRY)
model_name = st.sidebar.selectbox("Classifier", _models, index=0,
                                  help="'Ours' was trained in this project and scored best in our evaluation.")
threshold = st.sidebar.slider("Fake threshold", 0.05, 0.95, 0.5, 0.05,
                              help="P(fake) at or above this counts as fake.")
band = st.sidebar.slider("Uncertain band (+/-)", 0.0, 0.3, 0.1, 0.05,
                         help="Scores within this distance of the threshold are reported as UNCERTAIN.")
with st.sidebar.expander("Face detection"):
    margin = st.slider("Crop margin", 0.0, 0.8, 0.25, 0.05, help="Extra context around each face.")
    min_conf = st.slider("Min detector confidence", 0.1, 0.9, 0.5, 0.05)
with st.sidebar.expander("Video"):
    n_frames = st.slider("Frames to sample", 4, 48, 16, 4)
    aggregation = st.selectbox("Aggregate frame scores with", AGGREGATIONS)
    max_seconds = st.slider("Analyse first N seconds", 5, 120, 30, 5)

detector = get_detector(margin, min_conf)
st.sidebar.caption(f"Face detector backend: **{detector.backend}**")


def show_verdict(p: float, label: str = "Overall"):
    v = verdict(p, threshold, band)
    icon, kind, text = VERDICT_STYLE[v]
    getattr(st, kind)(f"**{v}** - {text}  |  {label} P(fake) = **{p:.1%}**")
    st.progress(min(max(p, 0.0), 1.0), text=f"P(fake) {p:.1%}  (threshold {threshold:.0%})")


BENCHMARK_ACC = {"Ours": "89%", "prithivMLmods": "47%", "dima806": "45%"}  # reports/REPORT.md, 100 DFDC videos


def compare_table_html(rows, threshold: float) -> str:
    """Comparison table: ours highlighted, P(fake) as a bar with a threshold tick, verdict badges."""
    icons = {"FAKE": "&#10005;", "REAL": "&#10003;", "UNCERTAIN": "!"}
    body = []
    for r in rows:
        name = r["model"]
        ours = name.startswith("Ours")
        short = name.split(": ", 1)[-1]
        acc = next((v for k, v in BENCHMARK_ACC.items() if k in name), None)
        tag = '<span class="tag tag-ours">OURS</span>' if ours else '<span class="tag tag-pre">PRE-TRAINED</span>'
        sub = f'<div class="model-sub">{acc} accuracy on DFDC test</div>' if acc else ""
        p = 0.0 if np.isnan(r["p"]) else r["p"]
        body.append(
            f'<tr class="row{" ours" if ours else ""}">'
            f'<td>{tag}<span class="model-name">{short}</span>{sub}</td>'
            f'<td><div class="pct">{p:.1%}</div><div class="bar"><span style="width:{p * 100:.1f}%"></span>'
            f'<i style="left:{threshold * 100:.0f}%"></i></div></td>'
            f'<td><span class="badge badge-{r["verdict"]}">{icons[r["verdict"]]} {r["verdict"]}</span></td>'
            f'<td class="num">{r["faces"]}</td></tr>')
    return ('<div class="cmp-wrap"><table class="cmp"><thead><tr><th>Model</th><th>P(fake)</th>'
            '<th>Verdict</th><th>Faces</th></tr></thead><tbody>' + "".join(body) + "</tbody></table></div>")


def face_gallery(faces, cols: int = 6):
    columns = st.columns(cols)
    for i, f in enumerate(faces):
        with columns[i % cols]:
            st.image(f.crop, width="stretch")
            small = " | small face, less reliable" if min(f.crop.shape[:2]) < 64 else ""
            st.caption(f"Face {i + 1}: {verdict(f.p_fake, threshold, band)} | {f.p_fake:.1%}{small}")


# --------------------------------------------------------------------------- UI
st.title("Deepfake Detector")
st.write("Upload an image or a short video. Faces are detected, cropped, and each crop is scored by a "
         "pre-trained Vision Transformer from HuggingFace for the probability that it is **AI-manipulated**.")

tab_img, tab_vid, tab_cmp, tab_about = st.tabs(["Image", "Video", "Compare models", "How it works"])

# ---- Image ------------------------------------------------------------------
with tab_img:
    up = st.file_uploader("Upload an image", type=[e[1:] for e in IMAGE_EXTS], key="img")
    if up:
        rgb = load_image_rgb(up.getvalue())
        clf = get_classifier(model_name)
        with st.spinner("Analysing..."):
            res = analyze_image(rgb, detector, clf)
        show_verdict(res.p_fake, "Image")
        if res.used_full_image:
            st.info("No face detected - the whole image was classified instead. These models are trained on "
                    "face crops, so treat this score with caution.")
        c1, c2 = st.columns([3, 2])
        with c1:
            st.image(draw_faces(rgb, res.faces, threshold) if not res.used_full_image else rgb,
                     caption=f"{len(res.faces) if not res.used_full_image else 0} face(s) detected",
                     width="stretch")
        with c2:
            st.subheader("Face crops")
            face_gallery(res.faces, cols=2)
            st.caption(f"Model: `{clf.model_id}` | labels: {clf.labels}")

# ---- Video ------------------------------------------------------------------
with tab_vid:
    upv = st.file_uploader("Upload a short video (under 1 min recommended)", type=[e[1:] for e in VIDEO_EXTS],
                           key="vid")
    if upv:
        st.video(upv)
        suffix = Path(upv.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(upv.getvalue())
            path = tmp.name
        try:
            clf = get_classifier(model_name)
            bar = st.progress(0.0, text="Starting...")
            vres = analyze_video(path, detector, clf, n_frames=n_frames, aggregation=aggregation,
                                 threshold=threshold, max_seconds=max_seconds,
                                 progress=lambda p, msg: bar.progress(min(p, 1.0), text=msg))
            bar.empty()
        except Exception as exc:
            st.error(f"Could not analyse video: {exc}")
            vres = None
        finally:
            os.unlink(path)

        if vres:
            show_verdict(vres.p_fake, f"Video ({vres.aggregation} of {len(vres.scores)} frames)")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Duration", f"{vres.duration_sec:.1f}s")
            m2.metric("Frames analysed", len(vres.frames))
            m3.metric("Frames flagged fake", f"{vres.frac_flagged:.0%}")
            m4.metric("Frames without face", vres.frames_without_faces)

            df = pd.DataFrame({
                "time (s)": [f.t_sec for f in vres.frames],
                "frame": [f.frame_idx for f in vres.frames],
                "P(fake)": [f.result.p_fake for f in vres.frames],
                "faces": [0 if f.result.used_full_image else len(f.result.faces) for f in vres.frames],
            })
            st.subheader("Suspicion over time")
            line = alt.Chart(df).mark_line(color="#257de0", strokeWidth=2).encode(
                x=alt.X("time (s):Q"), y=alt.Y("P(fake):Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")))
            pts = alt.Chart(df).mark_circle(size=80, color="#257de0").encode(
                x="time (s):Q", y="P(fake):Q",
                tooltip=[alt.Tooltip("time (s):Q", format=".2f"), "frame:Q",
                         alt.Tooltip("P(fake):Q", format=".1%"), "faces:Q"])
            rule = alt.Chart(pd.DataFrame({"y": [threshold]})).mark_rule(
                color="#666666", strokeDash=[4, 4]).encode(y="y:Q")
            st.altair_chart((line + pts + rule).properties(height=260), width="stretch")
            st.caption("Dashed line = fake threshold. Hover a point for its frame details.")

            st.subheader("Most suspicious frames")
            top = sorted(vres.frames, key=lambda f: f.result.p_fake, reverse=True)[:6]
            cols = st.columns(len(top) or 1)
            for c, f in zip(cols, top):
                with c:
                    img = f.frame if f.result.used_full_image else draw_faces(f.frame, f.result.faces, threshold)
                    st.image(img, width="stretch")
                    st.caption(f"t={f.t_sec:.1f}s | {f.result.p_fake:.1%}")
            with st.expander("Per-frame table"):
                st.dataframe(df.style.format({"P(fake)": "{:.1%}", "time (s)": "{:.2f}"}),
                             width="stretch")

# ---- Compare ----------------------------------------------------------------
with tab_cmp:
    st.write("Run **every** registered model on the same image and compare their opinions.")
    upc = st.file_uploader("Upload an image", type=[e[1:] for e in IMAGE_EXTS], key="cmp")
    if upc:
        rgb = load_image_rgb(upc.getvalue())
        left, right = st.columns([2, 3], gap="large")  # stacks vertically on mobile
        with left:
            with st.container(border=True):
                st.image(rgb, width="stretch", caption=upc.name)
        rows = []
        with right, st.spinner("Running all models..."):
            for name in MODEL_REGISTRY:
                r = analyze_image(rgb, detector, get_classifier(name))
                rows.append({"model": name, "p": r.p_fake, "verdict": verdict(r.p_fake, threshold, band),
                             "faces": 0 if r.used_full_image else len(r.faces)})
            st.markdown(compare_table_html(rows, threshold), unsafe_allow_html=True)
            if len({r["verdict"] for r in rows}) > 1:
                ours = next((r for r in rows if r["model"].startswith("Ours")), None)
                extra = (f" Our model, which scored best on the DFDC benchmark, says <b>{ours['verdict']}</b>."
                         if ours else "")
                st.markdown(
                    '<div class="notice"><span class="icon">&#9888;</span><div><b>The models disagree.</b> '
                    "This image is hard, or unlike the data at least one model was trained on." + extra +
                    "</div></div>", unsafe_allow_html=True)

# ---- About ------------------------------------------------------------------
with tab_about:
    st.markdown(f"""
### Pipeline
1. **Decode** the image, or sample *N* evenly spaced frames from the video (OpenCV).
2. **Detect faces** with {detector.backend} and crop each with a {margin:.0%} margin (blending artifacts often sit at the face border).
3. **Classify** each crop with a pre-trained ViT from HuggingFace -> softmax -> P(fake).
4. **Aggregate**: image = max over faces; video = *{aggregation}* over frames (frames with no face are ignored when possible).
5. **Verdict**: FAKE if P >= threshold + band, REAL if P <= threshold - band, otherwise UNCERTAIN.

### Limitations - read before trusting a result
- Models are trained on specific datasets; new generators, heavy compression, filters, or low resolution can fool them.
- A high score is **evidence, not proof**. Don't use this tool to make accusations about real people.
- Scores are not calibrated probabilities. See `reports/REPORT.md` for measured accuracy.
""")
