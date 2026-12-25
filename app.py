from pathlib import Path

code = r'''import os
import tempfile
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

# Optional PDF and Explainable AI modules
try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    )
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

try:
    from detectors.explainability import generate_heatmap, overlay_heatmap
    EXPLAINABILITY_AVAILABLE = True
except ImportError:
    EXPLAINABILITY_AVAILABLE = False


# ============================================================
# PAGE + PATHS
# ============================================================
st.set_page_config(
    page_title="TruthLensAI | Media Intelligence",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "truthlens_model_v3.pth"


# ============================================================
# PREMIUM DARK UI
# ============================================================
st.markdown("""
<style>
:root {
    --bg: #080E1C;
    --panel: #111C30;
    --line: #263653;
    --accent: #52D9F5;
    --muted: #9AAEC8;
}
.stApp {
    background:
        radial-gradient(ellipse at 85% 0%, #162C49 0%, transparent 40%),
        #080E1C;
    color: #F1F5F9;
}
[data-testid="stSidebar"] {
    background: #0D1627;
    border-right: 1px solid #263653;
}
[data-testid="stHeader"] { background: transparent; }
.block-container {
    max-width: 1440px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}
h1, h2, h3 { letter-spacing: -0.035em; }
.brand {
    display: flex; align-items: center; gap: 12px;
    padding: 12px 0 20px;
}
.brand-icon {
    display: grid; place-items: center;
    width: 46px; height: 46px; border-radius: 14px;
    background: linear-gradient(135deg, #52D9F5, #5471FF);
    color: #071120; font-size: 25px; font-weight: 900;
}
.brand-name { font-size: 23px; font-weight: 800; color: #F8FAFC; }
.eyebrow {
    font-size: 11px; font-weight: 700;
    letter-spacing: 2.4px; color: #52D9F5;
}
.hero {
    position: relative; overflow: hidden; padding: 32px;
    border: 1px solid #355778; border-radius: 22px;
    background:
        radial-gradient(circle at 90% 20%, #244E76 0%, transparent 35%),
        linear-gradient(120deg, #10243D, #172443);
    margin-bottom: 22px;
}
.hero h1 {
    font-size: clamp(30px, 4vw, 48px);
    line-height: 1.1; margin: 12px 0; color: #FFFFFF;
}
.hero p { color: #B9CBE0; font-size: 16px; max-width: 700px; }
[data-testid="stMetric"] {
    background: #111C30; border: 1px solid #263653;
    border-radius: 16px; padding: 18px;
    transition: border-color .2s, transform .2s;
}
[data-testid="stMetric"]:hover {
    border-color: #52D9F5; transform: translateY(-3px);
}
[data-testid="stFileUploader"] {
    background: #111C30; border: 1px dashed #416181;
    border-radius: 18px; padding: 16px;
}
[data-testid="stFileUploaderDropzone"] {
    background: #17243B; border-radius: 12px;
}
div.stButton > button, div.stDownloadButton > button {
    background: linear-gradient(100deg, #126AAB, #4F46E5);
    color: white; border: 1px solid #5B8FE5;
    border-radius: 12px; min-height: 46px; width: 100%;
    font-weight: 700; transition: transform .2s, box-shadow .2s;
}
div.stButton > button:hover, div.stDownloadButton > button:hover {
    color: white; border-color: #8CEBFF;
    transform: translateY(-2px); box-shadow: 0 6px 22px #2863B850;
}
.result-card {
    background: #111C30; border: 1px solid #355778;
    border-radius: 18px; padding: 22px; margin: 12px 0;
}
.result-label { font-size: 34px; font-weight: 800; margin: 8px 0; }
.small-note { color: #9AAEC8; font-size: 13px; }
[data-testid="stSidebar"] [role="radiogroup"] label {
    padding: 9px 10px; border-radius: 10px;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: #1C2D48;
}
@media (prefers-reduced-motion: reduce) {
    * { transition: none !important; }
}
</style>
""", unsafe_allow_html=True)


def hero(title, subtitle):
    st.markdown(f"""
    <div class="hero">
        <div class="eyebrow">TRUTHLENSAI / WORKSPACE</div>
        <h1>{title}</h1>
        <p>{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# MODEL
# ============================================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225],
    ),
])


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}\n"
            "Place truthlens_model_v3.pth inside the models folder."
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    classes = checkpoint["classes"]
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, classes


def image_tensor(image):
    return transform(image.convert("RGB")).unsqueeze(0)


def predict_image(image):
    model, classes = load_model()
    tensor = image_tensor(image)
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor), dim=1)[0]
    index = int(probabilities.argmax().item())
    return str(classes[index]), float(probabilities[index].item() * 100)


def explain_image(image):
    if not EXPLAINABILITY_AVAILABLE:
        raise ImportError(
            "Could not import detectors.explainability. "
            "Check that detectors/explainability.py exists."
        )
    model, classes = load_model()
    tensor = image_tensor(image)
    prediction, confidence = predict_image(image)
    class_index = list(classes).index(prediction)
    heatmap = generate_heatmap(model, tensor, class_index)
    overlay = overlay_heatmap(image, heatmap)
    return prediction, confidence, overlay


# ============================================================
# VIDEO ANALYSIS + PDF
# ============================================================
def analyze_video(uploaded_video, max_frames=12):
    suffix = Path(uploaded_video.name).suffix or ".mp4"
    temp_path = None
    cap = None
    frame_results = []

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
            temp.write(uploaded_video.getbuffer())
            temp_path = temp.name

        cap = cv2.VideoCapture(temp_path)
        if not cap.isOpened():
            raise ValueError("Video could not be opened. Try another MP4 file.")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            raise ValueError("No readable frames were found in this video.")

        sample_interval = max(total_frames // max_frames, 1)
        frame_number = 0
        sampled = 0

        while sampled < max_frames:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_number % sample_interval == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_frame = Image.fromarray(rgb)
                prediction, confidence = predict_image(pil_frame)
                frame_results.append({
                    "Frame": frame_number,
                    "Prediction": str(prediction).upper(),
                    "Confidence (%)": round(float(confidence), 2),
                })
                sampled += 1

            frame_number += 1

        if not frame_results:
            raise ValueError("No frames could be analyzed.")

    finally:
        if cap is not None:
            cap.release()
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

    fake_count = sum(x["Prediction"] == "FAKE" for x in frame_results)
    real_count = sum(x["Prediction"] == "REAL" for x in frame_results)

    if fake_count > real_count:
        overall = "FAKE"
    elif real_count > fake_count:
        overall = "REAL"
    else:
        overall = "INCONCLUSIVE"

    average_confidence = float(np.mean([
        x["Confidence (%)"] for x in frame_results
    ]))
    return overall, frame_results, fake_count, real_count, average_confidence


def generate_video_pdf(overall, results, fake_count, real_count, avg_confidence):
    if not PDF_AVAILABLE:
        raise ImportError("ReportLab is not installed. Run: pip install reportlab")

    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=36,
        leftMargin=36,
        topMargin=40,
        bottomMargin=36,
    )
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("TruthLensAI - Video Analysis Report", styles["Title"]))
    story.append(Spacer(1, 14))
    story.append(Paragraph(f"<b>Overall model result:</b> {overall}", styles["Heading2"]))
    story.append(Paragraph(f"Frames analyzed: {len(results)}", styles["BodyText"]))
    story.append(Paragraph(f"REAL frame predictions: {real_count}", styles["BodyText"]))
    story.append(Paragraph(f"FAKE frame predictions: {fake_count}", styles["BodyText"]))
    story.append(Paragraph(
        f"Average frame confidence: {avg_confidence:.2f}%", styles["BodyText"]
    ))
    story.append(Spacer(1, 18))

    table_data = [["Frame number", "Prediction", "Confidence"]]
    for item in results:
        table_data.append([
            str(item["Frame"]),
            item["Prediction"],
            f'{item["Confidence (%)"]:.2f}%',
        ])

    table = Table(table_data, repeatRows=1, colWidths=[150, 150, 150])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#B8C7D9")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#EEF3F8")]),
        ("PADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(table)
    story.append(Spacer(1, 18))
    story.append(Paragraph(
        "Important: This report contains automated model estimates from a limited "
        "sample of video frames. It does not prove whether a video is authentic "
        "or manipulated. Results may be wrong and should be independently checked.",
        styles["Italic"],
    ))

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


# ============================================================
# SESSION STATE
# ============================================================
if "history" not in st.session_state:
    st.session_state.history = []


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================
with st.sidebar:
    st.markdown("""
    <div class="brand">
        <div class="brand-icon">◈</div>
        <div>
            <div class="brand-name">TruthLensAI</div>
            <div class="eyebrow">MEDIA INTELLIGENCE</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()
    st.caption("WORKSPACE")
    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Image Scanner",
            "Video Scanner",
            "Explainable AI",
            "Scan History",
            "Model Analytics",
            "Image Generator",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("CURRENT ENGINE")
    st.write("**ResNet18 · V3**")
    if MODEL_PATH.exists():
        st.success("Model file available")
    else:
        st.error("Model file missing")


# ============================================================
# DASHBOARD
# ============================================================
if page == "Dashboard":
    hero(
        "Media Intelligence",
        "A workspace for AI-assisted image and video authenticity analysis.",
    )
    a, b, c = st.columns(3)
    a.metric("V3 test accuracy", "81.70%")
    b.metric("Test images", "989")
    c.metric("Session scans", len(st.session_state.history))

    st.subheader("Analysis workspace")
    left, right = st.columns(2)
    with left:
        st.markdown("### 🖼️ Image Scanner")
        st.write("Upload a JPG or PNG image and get a model prediction.")
    with right:
        st.markdown("### 🎞️ Video Scanner")
        st.write("Sample selected video frames and compare their predictions.")

    st.info(
        "The reported V3 test accuracy is 81.70% on the project's 989-image "
        "test set. A model prediction is an estimate, not proof of authenticity."
    )


# ============================================================
# IMAGE SCANNER
# ============================================================
elif page == "Image Scanner":
    hero("Image Scanner", "Upload an image to inspect its predicted class.")
    uploaded = st.file_uploader(
        "Upload an image", type=["jpg", "jpeg", "png"], key="image_scan_upload"
    )

    if uploaded is None:
        st.info("Upload a JPG or PNG image to start.")
    else:
        try:
            image = Image.open(uploaded).convert("RGB")
        except Exception:
            st.error("This image could not be opened.")
            st.stop()

        left, right = st.columns(2, gap="large")
        with left:
            st.subheader("Input preview")
            st.image(image, use_container_width=True)
            st.caption(f"{uploaded.name} · {image.width} × {image.height} px")

        with right:
            st.subheader("Analysis console")
            st.write("Engine: **ResNet18 V3**")
            if st.button("Run authenticity scan", type="primary"):
                try:
                    with st.spinner("Analyzing image..."):
                        prediction, confidence = predict_image(image)

                    prediction = prediction.upper()
                    st.session_state.history.append({
                        "Type": "Image",
                        "Filename": uploaded.name,
                        "Prediction": prediction,
                        "Confidence (%)": round(confidence, 2),
                    })

                    result_color = "#FB7185" if prediction == "FAKE" else "#34D399"
                    st.markdown(f"""
                    <div class="result-card">
                        <div class="eyebrow">PREDICTED CLASS</div>
                        <div class="result-label" style="color:{result_color}">
                            {prediction}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    st.metric("Model confidence", f"{confidence:.2f}%")
                    st.progress(min(max(confidence / 100, 0.0), 1.0))
                    st.caption(
                        "Confidence is the model's score for its selected class; "
                        "it is not a probability that the image is truly fake or real."
                    )
                except Exception as exc:
                    st.error(f"Scan failed: {exc}")


# ============================================================
# VIDEO SCANNER
# ============================================================
elif page == "Video Scanner":
    hero(
        "Video Scanner",
        "Analyze a limited sample of frames from an MP4 video.",
    )
    uploaded_video = st.file_uploader(
        "Upload an MP4 video",
        type=["mp4", "mov", "avi"],
        key="video_scan_upload",
    )

    if uploaded_video is None:
        st.info("Upload a video to begin frame sampling.")
    else:
        st.video(uploaded_video)
        if st.button("Analyze video frames", type="primary"):
            try:
                with st.spinner("Sampling and analyzing video frames..."):
                    overall, results, fake_count, real_count, avg_confidence = (
                        analyze_video(uploaded_video)
                    )

                st.session_state.video_report = {
                    "overall": overall,
                    "results": results,
                    "fake_count": fake_count,
                    "real_count": real_count,
                    "avg_confidence": avg_confidence,
                    "filename": uploaded_video.name,
                }
                st.session_state.history.append({
                    "Type": "Video",
                    "Filename": uploaded_video.name,
                    "Prediction": overall,
                    "Confidence (%)": round(avg_confidence, 2),
                })
            except Exception as exc:
                st.error(f"Video analysis failed: {exc}")

        report = st.session_state.get("video_report")
        if report and report.get("filename") == uploaded_video.name:
            st.subheader("Video analysis result")
            st.metric("Overall sampled-frame result", report["overall"])
            x, y, z = st.columns(3)
            x.metric("REAL frames", report["real_count"])
            y.metric("FAKE frames", report["fake_count"])
            z.metric("Average confidence", f'{report["avg_confidence"]:.2f}%')

            results_df = pd.DataFrame(report["results"])
            st.subheader("Frame-by-frame results")
            st.dataframe(results_df, use_container_width=True)

            st.subheader("Prediction distribution")
            st.bar_chart(
                pd.DataFrame({
                    "Frame count": [
                        report["real_count"], report["fake_count"]
                    ]
                }, index=["REAL", "FAKE"])
            )

            st.subheader("Frame confidence")
            st.line_chart(
                results_df.set_index("Frame")[["Confidence (%)"]]
            )

            csv_data = results_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download CSV report",
                data=csv_data,
                file_name="TruthLensAI_Video_Report.csv",
                mime="text/csv",
            )

            if PDF_AVAILABLE:
                pdf_data = generate_video_pdf(
                    report["overall"],
                    report["results"],
                    report["fake_count"],
                    report["real_count"],
                    report["avg_confidence"],
                )
                st.download_button(
                    "Download Professional PDF Report",
                    data=pdf_data,
                    file_name="TruthLensAI_Video_Report.pdf",
                    mime="application/pdf",
                )
            else:
                st.warning("PDF export needs ReportLab. Install it with: pip install reportlab")

            st.caption(
                "Only up to 12 frames are sampled. The app does not analyze every "
                "frame or audio. The overall label is a simple majority of sampled "
                "frame predictions and is not proof of authenticity."
            )


# ============================================================
# EXPLAINABLE AI
# ============================================================
elif page == "Explainable AI":
    hero(
        "Explainable AI",
        "View a Grad-CAM heatmap showing image regions that influenced the model.",
    )
    if not EXPLAINABILITY_AVAILABLE:
        st.error(
            "Explainability module was not found. Ensure this file exists: "
            "detectors/explainability.py"
        )
    else:
        uploaded = st.file_uploader(
            "Upload an image for visual explanation",
            type=["jpg", "jpeg", "png"],
            key="explain_upload",
        )
        if uploaded is not None:
            image = Image.open(uploaded).convert("RGB")
            st.image(image, caption="Input image", use_container_width=True)
            if st.button("Generate visual explanation", type="primary"):
                try:
                    with st.spinner("Generating Grad-CAM heatmap..."):
                        prediction, confidence, overlay = explain_image(image)
                    col1, col2 = st.columns(2)
                    with col1:
                        st.image(image, caption="Original image", use_container_width=True)
                    with col2:
                        st.image(
                            overlay,
                            caption="Grad-CAM overlay",
                            use_container_width=True,
                        )
                    st.metric("Model prediction", prediction.upper())
                    st.metric("Model confidence", f"{confidence:.2f}%")
                    st.caption(
                        "The heatmap highlights regions that influenced this model "
                        "prediction. It does not prove that those regions are fake "
                        "or that the image is authentic."
                    )
                except Exception as exc:
                    st.error(f"Could not generate explanation: {exc}")


# ============================================================
# SCAN HISTORY
# ============================================================
elif page == "Scan History":
    hero("Scan History", "Review scans performed during this app session.")
    if st.session_state.history:
        history_df = pd.DataFrame(st.session_state.history)
        st.dataframe(history_df, use_container_width=True)
        st.download_button(
            "Download scan history CSV",
            data=history_df.to_csv(index=False).encode("utf-8"),
            file_name="TruthLensAI_Scan_History.csv",
            mime="text/csv",
        )
        if st.button("Clear session history"):
            st.session_state.history = []
            st.rerun()
    else:
        st.info("No scans yet. Run an image or video scan first.")


# ============================================================
# MODEL ANALYTICS
# ============================================================
elif page == "Model Analytics":
    hero("Model Analytics", "Compare the previously recorded test results.")
    analytics_df = pd.DataFrame({
        "Model": ["V1 - Custom CNN", "V2 - Improved CNN", "V3 - ResNet18"],
        "Accuracy (%)": [79.98, 75.94, 81.70],
    })
    st.bar_chart(analytics_df.set_index("Model"))
    st.dataframe(analytics_df, use_container_width=True)
    st.metric("Best reported test accuracy", "81.70%")
    st.caption(
        "These are the project's previously recorded test results. "
        "They are not recalculated when this dashboard opens."
    )


# ============================================================
# IMAGE GENERATOR - UI PLACEHOLDER
# ============================================================
elif page == "Image Generator":
    hero(
        "Image Generator",
        "Create a prompt and prepare it for a connected image-generation service.",
    )
    st.info(
        "Image generation needs an external provider and an API key. "
        "This page currently provides the prompt interface only; it does not "
        "generate an image until a provider is connected."
    )
    prompt = st.text_area(
        "Describe the image you want to create",
        placeholder="Example: A futuristic city at sunrise, cinematic lighting...",
        height=130,
    )
    style = st.selectbox(
        "Visual style",
        ["Photorealistic", "Cinematic", "Digital art", "3D illustration", "Anime-inspired"],
    )
    if st.button("Prepare prompt"):
        if prompt.strip():
            prepared_prompt = f"{prompt.strip()}. Visual style: {style}."
            st.success("Prompt prepared.")
            st.code(prepared_prompt)
        else:
            st.warning("Enter an image description first.")


# ============================================================
# FOOTER
# ============================================================
st.divider()
st.markdown(
    '<p class="small-note">TruthLensAI · Research prototype · '
    'AI predictions can be incorrect. Verify important media independently.</p>',
    unsafe_allow_html=True,
)
'''
path = Path("/mnt/data/app.py")
print(f"Created {path} ({len(code.splitlines())} lines)")

