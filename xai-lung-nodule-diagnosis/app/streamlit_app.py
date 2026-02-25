"""
streamlit_app.py
================
XAI-Enabled CNN Lung Nodule Diagnosis — Streamlit Web Application

Design Theme: Strict Black & White (hospital / clinical aesthetic)
  • Background  : #000000
  • Primary text: #FFFFFF
  • Accent bars : #FFFFFF (borders only)
  • No colour elements outside Grad-CAM heatmap (which is a scientific output)

Features:
  1. Upload a CT slice (PNG, JPG, JPEG)
  2. Display the original image
  3. Run model inference → show BENIGN / MALIGNANT + confidence
  4. Display Grad-CAM heatmap overlay
  5. Download a PDF diagnostic report

Author : Final Year B.E. Computer Science Project
Run    : streamlit run app/streamlit_app.py
"""

import os
import sys
import io
import datetime
import numpy as np
from PIL import Image

# ── Environment & System Settings ─────────────────────────────────────────────
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

# ── Ensure project root on Python path ────────────────────────────────────────
APP_DIR      = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(APP_DIR)
sys.path.insert(0, PROJECT_ROOT)

import streamlit as st

# ─────────────────────────────────────────────────────────────────────────────
# Page config (MUST be first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title = "XAI Lung Nodule Diagnosis",
    page_icon  = "🫁",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)


# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS — STRICT Black & White Theme
# ─────────────────────────────────────────────────────────────────────────────
CUSTOM_CSS = """
<style>
/* ── Root & body ─────────────────────────────────────────────────────── */
:root {
    --bg-primary   : #000000;
    --bg-secondary : #0d0d0d;
    --bg-card      : #111111;
    --text-primary : #FFFFFF;
    --text-secondary: #CCCCCC;
    --text-muted   : #888888;
    --border       : #333333;
    --border-bright: #FFFFFF;
    --hover        : #1a1a1a;
    --success      : #FFFFFF;
    --danger       : #FFFFFF;
}

html, body, [data-testid="stAppViewContainer"] {
    background-color: var(--bg-primary) !important;
    color: var(--text-primary) !important;
}

[data-testid="stSidebar"] {
    background-color: var(--bg-secondary) !important;
    border-right: 1px solid var(--border) !important;
}

[data-testid="stHeader"] {
    background-color: var(--bg-primary) !important;
}

/* ── Typography ──────────────────────────────────────────────────────── */
h1, h2, h3, h4, h5, h6,
.stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
    color: var(--text-primary) !important;
    font-family: 'Courier New', monospace;
    letter-spacing: 0.05em;
}

p, li, label, div, span {
    color: var(--text-secondary) !important;
}

/* ── File uploader ───────────────────────────────────────────────────── */
[data-testid="stFileUploader"] {
    background-color: var(--bg-card) !important;
    border: 1px dashed var(--border-bright) !important;
    border-radius: 4px !important;
    padding: 12px !important;
}

[data-testid="stFileUploader"] * {
    color: var(--text-primary) !important;
}

/* ── Buttons ─────────────────────────────────────────────────────────── */
.stButton > button,
.stDownloadButton > button {
    background-color: var(--bg-primary) !important;
    color            : var(--text-primary) !important;
    border           : 1.5px solid var(--border-bright) !important;
    border-radius    : 2px !important;
    font-family      : 'Courier New', monospace !important;
    font-size        : 0.85rem !important;
    letter-spacing   : 0.08em !important;
    padding          : 0.45rem 1.2rem !important;
    transition       : background-color 0.2s ease !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background-color: var(--hover) !important;
    color           : var(--text-primary) !important;
}

.stButton > button:active,
.stDownloadButton > button:active {
    background-color: #222222 !important;
}

/* ── Metric boxes ────────────────────────────────────────────────────── */
[data-testid="stMetric"] {
    background-color: var(--bg-card) !important;
    border          : 1px solid var(--border) !important;
    border-radius   : 4px !important;
    padding         : 16px !important;
}

[data-testid="stMetricLabel"] p,
[data-testid="stMetricValue"] {
    color: var(--text-primary) !important;
}

/* ── Info / warning boxes ────────────────────────────────────────────── */
[data-testid="stAlert"] {
    background-color: var(--bg-card) !important;
    border          : 1px solid var(--border) !important;
    color           : var(--text-primary) !important;
}

/* ── Hide Streamlit branding ─────────────────────────────────────────── */
#MainMenu, footer, header { visibility: hidden; }

/* ── Divider ─────────────────────────────────────────────────────────── */
hr {
    border: none !important;
    border-top: 1px solid var(--border) !important;
}

/* ── Image captions ──────────────────────────────────────────────────── */
.stImage > div > div > p {
    color: var(--text-muted) !important;
    font-size: 0.75rem !important;
    text-align: center !important;
}

/* ── Sidebar widgets ─────────────────────────────────────────────────── */
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span {
    color: var(--text-secondary) !important;
}

/* ── Progress bar ────────────────────────────────────────────────────── */
[data-testid="stProgress"] > div > div {
    background-color: #FFFFFF !important;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Model Loading (using st.session_state to avoid hashing recursion errors)
# ─────────────────────────────────────────────────────────────────────────────

def _get_model():
    """Load the model into session state (once per session)."""
    if "trained_model" not in st.session_state:
        from src.inference.predict import load_model
        st.session_state.trained_model = load_model()
    return st.session_state.trained_model


def _run_prediction(pil_image):
    """Run prediction + optional Grad-CAM on a PIL image."""
    from src.inference.predict import predict_single
    model = _get_model()
    
    # 🧪 ISOLATION TEST: Set to False to test pure prediction
    run_gradcam = False 
    
    return predict_single(pil_image, model=model, run_gradcam=run_gradcam)


# ─────────────────────────────────────────────────────────────────────────────
# PDF Report generator
# ─────────────────────────────────────────────────────────────────────────────

def generate_pdf_report(
    label: str,
    confidence: float,
    timestamp: str,
    original_img: np.ndarray,
    gradcam_img: np.ndarray,
) -> bytes:
    """
    Generate a minimal B&W PDF diagnostic report using fpdf2.

    Returns
    -------
    bytes — PDF file content ready for download.
    """
    try:
        from fpdf import FPDF

        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()

        # ── Header ────────────────────────────────────────────────────────
        pdf.set_font("Courier", "B", 16)
        pdf.cell(0, 10, "XAI Lung Nodule Diagnostic Report", ln=True, align="C")
        pdf.set_font("Courier", "", 10)
        pdf.cell(0, 6, "Powered by ResNet50 + Grad-CAM", ln=True, align="C")
        pdf.ln(4)
        pdf.set_draw_color(0, 0, 0)
        pdf.line(10, pdf.get_y(), 200, pdf.get_y())
        pdf.ln(6)

        # ── Patient / Scan Info ───────────────────────────────────────────
        pdf.set_font("Courier", "B", 12)
        pdf.cell(0, 8, "Scan Information", ln=True)
        pdf.set_font("Courier", "", 10)
        pdf.cell(60, 6, "Report Generated :", border=0)
        pdf.cell(0,  6, timestamp, ln=True)
        pdf.cell(60, 6, "Analysis Model   :", border=0)
        pdf.cell(0,  6, "ResNet50 (ImageNet pretrained, fine-tuned on LIDC-IDRI)", ln=True)
        pdf.cell(60, 6, "XAI Method       :", border=0)
        pdf.cell(0,  6, "Grad-CAM (conv5_block3_out)", ln=True)
        pdf.ln(4)

        # ── Prediction Result ─────────────────────────────────────────────
        pdf.set_font("Courier", "B", 12)
        pdf.cell(0, 8, "Prediction Result", ln=True)
        pdf.set_font("Courier", "B", 14)
        pdf.cell(0, 10, f"  {label}", ln=True)
        pdf.set_font("Courier", "", 10)
        pdf.cell(0, 6, f"  Confidence Score: {confidence*100:.1f}%", ln=True)
        pdf.ln(4)

        # ── Images ────────────────────────────────────────────────────────
        # Save images to in-memory bytes buffers
        orig_buf = io.BytesIO()
        Image.fromarray(original_img).save(orig_buf, format="PNG")
        orig_buf.seek(0)

        cam_buf = io.BytesIO()
        Image.fromarray(gradcam_img).save(cam_buf, format="PNG")
        cam_buf.seek(0)

        # Write temp files (fpdf2 requires file paths for images)
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_orig, \
             tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_cam:

            tmp_orig.write(orig_buf.read())
            tmp_cam.write(cam_buf.read())
            tmp_orig_path = tmp_orig.name
            tmp_cam_path  = tmp_cam.name

        pdf.set_font("Courier", "B", 12)
        pdf.cell(0, 8, "CT Slice & Grad-CAM Heatmap", ln=True)
        pdf.set_font("Courier", "", 9)
        pdf.cell(95, 6, "  Original CT Slice", ln=False)
        pdf.cell(0,  6, "  Grad-CAM Heatmap Overlay", ln=True)

        pdf.image(tmp_orig_path, x=10,  y=pdf.get_y(), w=85, h=85)
        pdf.image(tmp_cam_path,  x=110, y=pdf.get_y(), w=85, h=85)
        pdf.ln(90)

        # ── Disclaimer ────────────────────────────────────────────────────
        pdf.set_font("Courier", "I", 8)
        pdf.multi_cell(0, 5,
            "DISCLAIMER: This report is generated by an AI model for research "
            "and educational purposes only. It is NOT a substitute for professional "
            "medical diagnosis. Please consult a qualified radiologist or oncologist "
            "for clinical decisions.",
        )

        # Clean up temp files
        os.unlink(tmp_orig_path)
        os.unlink(tmp_cam_path)

        return bytes(pdf.output())

    except ImportError:
        # fpdf2 not installed — return a plain-text fallback as bytes
        text = (
            f"XAI Lung Nodule Diagnostic Report\n"
            f"Generated: {timestamp}\n\n"
            f"Prediction : {label}\n"
            f"Confidence : {confidence*100:.1f}%\n\n"
            "Install fpdf2 for PDF reports: pip install fpdf2\n"
        )
        return text.encode("utf-8")


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🫁  XAI Lung Nodule")
    st.markdown("---")
    st.markdown(
        """
**System Info**
- Model: ResNet50 (ImageNet)
- XAI: Grad-CAM
- Input: 224×224 RGB CT slice
- Output: BENIGN / MALIGNANT

**Label Convention**
- Rating 1–3 → **BENIGN**
- Rating 4–5 → **MALIGNANT**
        """
    )
    st.markdown("---")
    st.markdown(
        "<small style='color:#555'>Final Year B.E. CS Project<br>"
        "LIDC-IDRI Dataset (Kaggle)</small>",
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main Content
# ─────────────────────────────────────────────────────────────────────────────

# ── Title ──────────────────────────────────────────────────────────────────
st.markdown(
    "<h1 style='text-align:center; font-family:Courier New; "
    "letter-spacing:0.1em; font-size:1.6rem;'>"
    "XAI-ENABLED CNN FRAMEWORK<br>"
    "<span style='font-size:1rem; font-weight:400; color:#888;'>"
    "Automated Lung Nodule Diagnosis via CT Imaging</span></h1>",
    unsafe_allow_html=True,
)
st.markdown("<hr>", unsafe_allow_html=True)

# ── Model warning if not trained ───────────────────────────────────────────
from src.utils.config import MODEL_SAVE_PATH
if not os.path.isfile(MODEL_SAVE_PATH):
    st.warning(
        "⚠️  No trained model found. "
        "Please run `python src/models/train.py` to train the model first.\n\n"
        f"Expected path: `{MODEL_SAVE_PATH}`"
    )

# ── Upload section ─────────────────────────────────────────────────────────
st.markdown("### 📂  Upload CT Slice")
uploaded_file = st.file_uploader(
    label       = "Upload a lung CT slice image (PNG, JPG, JPEG)",
    type        = ["png", "jpg", "jpeg"],
    label_visibility = "collapsed",
)

if uploaded_file is not None:
    # Load PIL image
    pil_image = Image.open(uploaded_file)
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d  %H:%M:%S")

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── Run inference ──────────────────────────────────────────────────────
    with st.spinner("Analysing CT slice … running ResNet50 + Grad-CAM …"):
        try:
            label, confidence, gradcam_overlay, original_rgb = _run_prediction(pil_image)
            inference_ok = True
        except FileNotFoundError as exc:
            st.error(str(exc))
            inference_ok = False
        except Exception as exc:
            st.error(f"Inference error: {exc}")
            inference_ok = False

    if inference_ok:
        # ── Prediction banner ──────────────────────────────────────────────
        st.markdown("### 🔬  Diagnosis Result")

        col_pred, col_conf, col_ts = st.columns([2, 2, 3])

        with col_pred:
            st.metric(
                label = "Prediction",
                value = label,
            )

        with col_conf:
            st.metric(
                label = "Confidence",
                value = f"{confidence * 100:.1f}%",
            )

        with col_ts:
            st.metric(
                label = "Analysed At",
                value = timestamp.split("  ")[1],
                delta = timestamp.split("  ")[0],
                delta_color = "off",
            )

        # Visual confidence bar
        st.markdown(
            f"<div style='background:#111; border:1px solid #333; border-radius:4px; "
            f"margin:8px 0; padding:4px;'>"
            f"<div style='background:#fff; height:6px; width:{confidence*100:.1f}%; "
            f"border-radius:2px;'></div></div>",
            unsafe_allow_html=True,
        )

        st.markdown("<hr>", unsafe_allow_html=True)

        # ── Image columns ──────────────────────────────────────────────────
        st.markdown("### 🖼️  Visual Analysis")
        col_orig, col_cam = st.columns(2)

        with col_orig:
            st.image(
                original_rgb,
                caption  = "Original CT Slice (224 × 224)",
                use_container_width = True,
                clamp    = True,
            )

        with col_cam:
            st.image(
                gradcam_overlay,
                caption  = "Grad-CAM Heatmap Overlay (conv5_block3_out)",
                use_container_width = True,
                clamp    = True,
            )

        # ── Grad-CAM explanation ───────────────────────────────────────────
        with st.expander("ℹ️  What is Grad-CAM?", expanded=False):
            st.markdown(
                """
**Grad-CAM (Gradient-weighted Class Activation Mapping)** visualises
which regions of the CT image most influenced the model's prediction.

- **Hot regions (yellow/red)** → areas the model considers diagnostically
  significant for this classification.
- **Cool regions (blue)** → less relevant to the current prediction.

The heatmap is generated from the last convolutional layer of ResNet50
(`conv5_block3_out`), providing feature-level spatial explanations
without modifying the model.
                """
            )

        st.markdown("<hr>", unsafe_allow_html=True)

        # ── PDF report download ────────────────────────────────────────────
        st.markdown("### 📄  Download Report")
        pdf_bytes = generate_pdf_report(
            label        = label,
            confidence   = confidence,
            timestamp    = timestamp,
            original_img = original_rgb,
            gradcam_img  = gradcam_overlay,
        )

        file_label  = label.lower()
        report_name = f"xai_report_{file_label}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"

        st.download_button(
            label    = "⬇  DOWNLOAD PDF REPORT",
            data     = pdf_bytes,
            file_name = report_name,
            mime     = "application/pdf",
        )

        st.markdown(
            "<p style='font-size:0.72rem; color:#444; margin-top:4px;'>"
            "Report includes original CT slice, Grad-CAM overlay, prediction, "
            "and confidence score.</p>",
            unsafe_allow_html=True,
        )

else:
    # ── Empty state ────────────────────────────────────────────────────────
    st.markdown(
        """
<div style='
    margin: 48px auto;
    max-width: 420px;
    text-align: center;
    border: 1px solid #222;
    border-radius: 4px;
    padding: 48px 32px;
    color: #888;
    font-family: Courier New, monospace;
'>
    <div style='font-size: 3rem; margin-bottom: 16px;'>🫁</div>
    <div style='font-size: 1rem; letter-spacing:0.1em; margin-bottom:8px;
                color:#ccc;'>AWAITING CT SLICE</div>
    <div style='font-size: 0.8rem; line-height:1.6;'>
        Upload a PNG or JPG CT slice above<br>
        to begin automated nodule analysis.
    </div>
</div>
""",
        unsafe_allow_html=True,
    )
