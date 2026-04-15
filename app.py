"""
app.py — Streamlit front-end for the Automated Document Scanner & OCR System.

Features:
  • Upload any image (JPG / PNG / BMP / TIFF)
  • Displays pipeline steps: original → edges → warped → scanned
  • Extracts text via Tesseract OCR
  • Sidebar with usage instructions and tips
  • Graceful error handling for missing / non-document images
"""

import io
import cv2
import numpy as np
import streamlit as st
from PIL import Image

from utils import (
    preprocess_image,
    detect_edges,
    find_document_contour,
    apply_perspective_transform,
    enhance_scan,
    extract_text,
)

# ─────────────────────────────────────────────────────────────────────────────
# Page configuration
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DocScan AI – Document Scanner & OCR",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS — professional dark theme with refined compact layout
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Global ── */
html, body, [data-testid="stAppViewContainer"] {
    background: #0d1117;
    color: #c9d1d9;
    font-family: 'Inter', sans-serif;
}
[data-testid="stAppViewContainer"] > .main { padding-top: 1.5rem; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #161b22;
    border-right: 1px solid #30363d;
}
[data-testid="stSidebar"] * { color: #c9d1d9 !important; }
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
    color: #e6edf3 !important; font-weight: 600 !important;
}

/* ── Hero ── */
.hero-wrap {
    text-align: center;
    padding: 1.2rem 0 0.6rem;
    border-bottom: 1px solid #21262d;
    margin-bottom: 1.5rem;
}
.hero-title {
    font-size: 2.2rem;
    font-weight: 800;
    background: linear-gradient(90deg, #7c3aed, #3b82f6, #10b981);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -0.5px;
    margin: 0;
}
.hero-subtitle {
    color: #8b949e;
    font-size: 0.92rem;
    margin-top: 4px;
}
.hero-badges { margin-top: 0.6rem; display:flex; justify-content:center; gap:8px; flex-wrap:wrap; }
.badge {
    display: inline-block;
    background: #21262d;
    border: 1px solid #30363d;
    border-radius: 20px;
    padding: 3px 12px;
    font-size: 0.72rem;
    font-weight: 600;
    color: #8b949e;
    letter-spacing: 0.4px;
}
.badge.v { color: #7ee787; border-color: #238636; background: rgba(35,134,54,0.1); }
.badge.p { color: #79c0ff; border-color: #1f6feb; background: rgba(31,111,235,0.1); }

/* ── Section cards ── */
.section-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 1rem 1.2rem 1rem;
    margin-bottom: 1rem;
}
.section-card:hover { border-color: #58a6ff; transition: border-color 0.2s; }

/* ── Step header ── */
.step-header { display:flex; align-items:center; gap:10px; margin-bottom:0.75rem; }
.step-num {
    background: linear-gradient(135deg, #7c3aed, #1d4ed8);
    color: #fff;
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 1px;
    text-transform: uppercase;
    padding: 3px 9px;
    border-radius: 4px;
    white-space: nowrap;
}
.step-title {
    font-size: 0.95rem;
    font-weight: 600;
    color: #e6edf3;
    margin: 0;
}

/* ── Image caption ── */
.img-cap {
    text-align: center;
    font-size: 0.72rem;
    color: #6e7681;
    margin-top: 4px;
    font-weight: 500;
    letter-spacing: 0.3px;
}

/* ── Metric strip ── */
.metric-strip {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    margin-top: 0.5rem;
}
.metric-pill {
    background: #21262d;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 4px 10px;
    font-size: 0.72rem;
    color: #8b949e;
}
.metric-pill span { color: #c9d1d9; font-weight: 600; margin-left: 4px; }

/* ── Banners ── */
.banner {
    border-radius: 6px;
    padding: 0.6rem 0.9rem;
    font-size: 0.82rem;
    margin: 0.5rem 0;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.banner-ok  { background:rgba(35,134,54,0.12); border-left:3px solid #238636; color:#7ee787; }
.banner-err { background:rgba(248,81,73,0.12); border-left:3px solid #f85149; color:#ffa198; }
.banner-inf { background:rgba(31,111,235,0.12); border-left:3px solid #1f6feb; color:#79c0ff; }

/* ── OCR box ── */
.ocr-box {
    background: #0d1117;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 0.9rem 1.1rem;
    font-family: 'SFMono-Regular', Consolas, monospace;
    font-size: 0.8rem;
    color: #7ee787;
    white-space: pre-wrap;
    max-height: 260px;
    overflow-y: auto;
    line-height: 1.6;
}

/* ── Divider ── */
.section-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, #30363d, transparent);
    margin: 0.8rem 0;
}

/* ── Pipeline tracker ── */
.pipeline {
    display: flex;
    align-items: center;
    gap: 0;
    margin: 0.8rem 0 1.2rem;
    overflow-x: auto;
}
.p-step {
    display: flex;
    flex-direction: column;
    align-items: center;
    font-size: 0.65rem;
    color: #6e7681;
    min-width: 70px;
}
.p-step.done .p-dot { background:#238636; border-color:#2ea043; }
.p-step.done .p-label { color:#7ee787; }
.p-step.active .p-dot { background:#1f6feb; border-color:#388bfd; }
.p-step.active .p-label { color:#79c0ff; }
.p-dot {
    width: 10px; height: 10px;
    background: #21262d;
    border: 2px solid #30363d;
    border-radius: 50%;
    margin-bottom: 4px;
}
.p-line { flex:1; height:1px; background:#30363d; min-width:20px; }
.p-label { font-weight: 600; text-align:center; }

/* ── Upload area ── */
[data-testid="stFileUploader"] {
    border: 1px dashed #30363d !important;
    border-radius: 8px !important;
    background: #161b22 !important;
}

/* ── Button ── */
div[data-testid="stButton"] > button {
    background: linear-gradient(135deg, #7c3aed, #1d4ed8);
    color: #fff;
    border: none;
    border-radius: 8px;
    padding: 0.6rem 1.5rem;
    font-size: 0.9rem;
    font-weight: 600;
    width: 100%;
    transition: opacity 0.2s;
}
div[data-testid="stButton"] > button:hover { opacity: 0.85; }

/* ── Download button ── */
div[data-testid="stDownloadButton"] > button {
    background: #21262d !important;
    border: 1px solid #30363d !important;
    color: #c9d1d9 !important;
    border-radius: 6px !important;
    font-size: 0.8rem !important;
    padding: 0.4rem 0.9rem !important;
}

/* ── Slider ── */
label { color: #8b949e !important; font-size: 0.82rem !important; }
hr { border-color: #21262d !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _to_pil(arr: np.ndarray) -> Image.Image:
    if arr.ndim == 2:
        return Image.fromarray(arr)
    return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))


def _thumb(arr: np.ndarray, max_w: int = 480) -> Image.Image:
    """Return a PIL image resized to max_w width for compact display."""
    pil = _to_pil(arr)
    w, h = pil.size
    if w > max_w:
        pil = pil.resize((max_w, int(h * max_w / w)), Image.LANCZOS)
    return pil


def _draw_contour_overlay(image_bgr: np.ndarray, pts: np.ndarray) -> np.ndarray:
    overlay = image_bgr.copy()
    pts_int = pts.astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(overlay, [pts_int], isClosed=True, color=(46, 204, 113), thickness=3)
    for pt in pts.astype(np.int32):
        cv2.circle(overlay, tuple(pt), 8, (52, 152, 219), -1)
        cv2.circle(overlay, tuple(pt), 8, (255, 255, 255), 2)
    return overlay


def _step_header(num: str, title: str):
    st.markdown(
        f'<div class="step-header">'
        f'<span class="step-num">{num}</span>'
        f'<p class="step-title">{title}</p>'
        f'</div>',
        unsafe_allow_html=True,
    )


def _banner(kind: str, msg: str):
    css = {"ok": "banner-ok", "err": "banner-err", "inf": "banner-inf"}[kind]
    icon = {"ok": "✓", "err": "✕", "inf": "ℹ"}[kind]
    st.markdown(
        f'<div class="banner {css}"><strong>{icon}</strong> {msg}</div>',
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📖 How to Use")
    st.markdown("""
1. **Upload** a photo of a document.
2. Adjust sliders if needed.
3. Click **Process Document**.
4. View each pipeline step below.
""")
    st.markdown("---")
    st.markdown("### ⚙️ Parameters")
    canny_thresh = st.slider(
        "Edge Sensitivity (Canny)",
        min_value=20, max_value=200, value=75, step=5,
        help="Lower = more edges detected. Raise if too noisy.",
    )
    block_size = st.slider(
        "Threshold Block Size",
        min_value=11, max_value=51, value=21, step=2,
        help="Local neighbourhood for adaptive binarisation. Must be odd.",
    )
    st.markdown("---")
    st.markdown("### 💡 Best Results")
    st.markdown("""
- Flat document, **all 4 corners** visible
- **Contrasting background** (white doc on dark surface)
- Good, even lighting — avoid harsh shadows
- High-resolution photo for better OCR
""")
    st.markdown("---")
    st.markdown(
        "<p style='font-size:0.7rem;color:#484f58;text-align:center;'>"
        "DocScan AI &nbsp;•&nbsp; OpenCV + Streamlit</p>",
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Hero
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-wrap">
  <h1 class="hero-title">📄 DocScan AI</h1>
  <p class="hero-subtitle">Automated Document Scanner &amp; OCR Enhancement System</p>
  <div class="hero-badges">
    <span class="badge v">OpenCV</span>
    <span class="badge p">Streamlit</span>
    <span class="badge">NumPy</span>
    <span class="badge">Tesseract OCR</span>
    <span class="badge">Python 3.x</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Upload
# ─────────────────────────────────────────────────────────────────────────────
with st.container():
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    _step_header("Upload", "Select Document Image")
    uploaded_file = st.file_uploader(
        "Drag & drop or click to browse",
        type=["jpg", "jpeg", "png", "bmp", "tiff", "webp"],
        label_visibility="collapsed",
    )
    st.markdown("</div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────
if uploaded_file is not None:
    file_bytes = np.frombuffer(uploaded_file.read(), np.uint8)
    image_bgr  = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if image_bgr is None:
        _banner("err", "Could not decode the uploaded file. Please upload a valid image.")
        st.stop()

    # ── Step 1: Original ────────────────────────────────────────────────────
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    _step_header("Step 1", "Original Image")

    h, w = image_bgr.shape[:2]
    size_kb = uploaded_file.size / 1024

    col_img, col_info = st.columns([2, 1])
    with col_img:
        st.image(_thumb(image_bgr, 420), use_container_width=False)
        st.markdown('<p class="img-cap">Uploaded document photo</p>', unsafe_allow_html=True)
    with col_info:
        st.markdown(f"""
<div class="metric-strip" style="flex-direction:column;">
  <div class="metric-pill">Width <span>{w} px</span></div>
  <div class="metric-pill">Height <span>{h} px</span></div>
  <div class="metric-pill">Channels <span>{'RGB' if image_bgr.ndim==3 else 'Gray'}</span></div>
  <div class="metric-pill">Size <span>{size_kb:.1f} KB</span></div>
  <div class="metric-pill">Format <span>{uploaded_file.name.split('.')[-1].upper()}</span></div>
</div>
""", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    # Process button
    col_btn, _ = st.columns([1, 2])
    with col_btn:
        process_clicked = st.button("🔍  Process Document", key="process_btn")

    if process_clicked:
        with st.spinner("Running pipeline…"):

            # Preprocessing + edges
            preprocessed = preprocess_image(image_bgr)
            edges = cv2.Canny(preprocessed,
                              threshold1=canny_thresh,
                              threshold2=int(canny_thresh * 2.5))
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            edges  = cv2.dilate(edges, kernel, iterations=1)

            # Contour
            contour_pts = find_document_contour(edges)

        # Pipeline tracker
        has_doc = contour_pts is not None
        st.markdown(f"""
<div class="pipeline">
  <div class="p-step done"><div class="p-dot"></div><div class="p-label">Upload</div></div>
  <div class="p-line"></div>
  <div class="p-step done"><div class="p-dot"></div><div class="p-label">Preprocess</div></div>
  <div class="p-line"></div>
  <div class="p-step done"><div class="p-dot"></div><div class="p-label">Edges</div></div>
  <div class="p-line"></div>
  <div class="p-step {'done' if has_doc else 'active'}"><div class="p-dot"></div><div class="p-label">Contour</div></div>
  <div class="p-line"></div>
  <div class="p-step {'done' if has_doc else ''}"><div class="p-dot"></div><div class="p-label">Warp</div></div>
  <div class="p-line"></div>
  <div class="p-step {'done' if has_doc else ''}"><div class="p-dot"></div><div class="p-label">Enhance</div></div>
  <div class="p-line"></div>
  <div class="p-step {'done' if has_doc else ''}"><div class="p-dot"></div><div class="p-label">OCR</div></div>
</div>
""", unsafe_allow_html=True)

        # ── Step 2: Edge Detection ───────────────────────────────────────────
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        _step_header("Step 2", "Edge Detection — Canny Algorithm")
        col_e1, col_e2 = st.columns(2)
        with col_e1:
            st.image(_thumb(preprocessed, 360), use_container_width=False)
            st.markdown('<p class="img-cap">Grayscale + Gaussian Blur (5×5)</p>', unsafe_allow_html=True)
        with col_e2:
            st.image(_thumb(edges, 360), use_container_width=False)
            st.markdown(f'<p class="img-cap">Canny Edge Map  (low={canny_thresh}, high={int(canny_thresh*2.5)})</p>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # ── No doc found ─────────────────────────────────────────────────────
        if contour_pts is None:
            _banner("err", "No document boundary detected. Try lowering Edge Sensitivity or ensure all 4 corners are visible.")
            _banner("inf", "Showing full-image enhancement as fallback.")

            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            _step_header("Fallback", "Full-Image Scan Enhancement")
            scanned = enhance_scan(image_bgr)
            st.image(_thumb(scanned, 480), use_container_width=False)
            st.markdown('<p class="img-cap">Adaptive threshold applied to entire image</p>', unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            _step_header("OCR", "Extracted Text (Fallback)")
            text = extract_text(scanned)
            st.markdown(f'<div class="ocr-box">{text}</div>', unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        else:
            # ── Step 3: Contour ──────────────────────────────────────────────
            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            _step_header("Step 3", "Document Boundary Detection")
            overlay = _draw_contour_overlay(image_bgr, contour_pts)
            col_c1, col_c2 = st.columns([3, 1])
            with col_c1:
                st.image(_thumb(overlay, 480), use_container_width=False)
                st.markdown('<p class="img-cap">Detected quadrilateral with corner anchors</p>', unsafe_allow_html=True)
            with col_c2:
                pts_ordered = contour_pts.astype(int)
                st.markdown("**Corner coordinates**")
                labels = ["Top-left", "Top-right", "Bottom-right", "Bottom-left"]
                for lbl, pt in zip(labels, pts_ordered):
                    st.markdown(f"`{lbl}` → `({pt[0]}, {pt[1]})`")
            _banner("ok", "Document boundary successfully detected — 4-point quadrilateral found.")
            st.markdown("</div>", unsafe_allow_html=True)

            # ── Step 4: Perspective Transform ────────────────────────────────
            warped = apply_perspective_transform(image_bgr, contour_pts)

            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            _step_header("Step 4", "Perspective Transform — Bird's-Eye View")
            col_p1, col_p2 = st.columns(2)
            with col_p1:
                st.image(_thumb(image_bgr, 360), use_container_width=False)
                st.markdown('<p class="img-cap">Original (angled)</p>', unsafe_allow_html=True)
            with col_p2:
                st.image(_thumb(warped, 360), use_container_width=False)
                st.markdown(f'<p class="img-cap">Warped — {warped.shape[1]}×{warped.shape[0]} px</p>', unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

            # ── Step 5: Enhanced Scan ────────────────────────────────────────
            gray_w  = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
            bs      = block_size if block_size % 2 == 1 else block_size + 1
            scanned = cv2.adaptiveThreshold(
                gray_w, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, bs, 10)
            scanned = cv2.medianBlur(scanned, 3)

            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            _step_header("Step 5 — Final", "Enhanced Scan Output")
            col_s1, col_s2 = st.columns(2)
            with col_s1:
                st.image(_thumb(warped, 360), use_container_width=False)
                st.markdown('<p class="img-cap">Perspective-corrected (colour)</p>', unsafe_allow_html=True)
            with col_s2:
                st.image(_thumb(scanned, 360), use_container_width=False)
                st.markdown(f'<p class="img-cap">Final B&W scan — block size {bs}</p>', unsafe_allow_html=True)

            pil_scan = Image.fromarray(scanned)
            buf = io.BytesIO()
            pil_scan.save(buf, format="PNG")
            st.download_button(
                "⬇️  Download Scanned Image",
                data=buf.getvalue(),
                file_name="scanned_document.png",
                mime="image/png",
            )
            st.markdown("</div>", unsafe_allow_html=True)

            # ── Step 6: OCR ──────────────────────────────────────────────────
            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            _step_header("Step 6 — OCR", "Text Extraction via Tesseract")
            with st.spinner("Running Tesseract OCR…"):
                text = extract_text(scanned)
            st.markdown(f'<div class="ocr-box">{text}</div>', unsafe_allow_html=True)
            if text and not text.startswith("❌") and not text.startswith("⚠️"):
                _banner("ok", f"Extracted {len(text.split())} words from the document.")
                st.download_button(
                    "⬇️  Download Extracted Text",
                    data=text,
                    file_name="extracted_text.txt",
                    mime="text/plain",
                )
            st.markdown("</div>", unsafe_allow_html=True)

            st.balloons()

else:
    # ── Empty state ──────────────────────────────────────────────────────────
    st.markdown("""
<div class="section-card" style="text-align:center;padding:3rem 1rem;">
  <div style="font-size:3rem;margin-bottom:.5rem">📂</div>
  <p style="color:#e6edf3;font-weight:600;font-size:1rem;margin:0">Upload a document image to begin</p>
  <p style="color:#484f58;font-size:0.82rem;margin-top:4px">
    Supports JPG, PNG, BMP, TIFF, WebP
  </p>
  <div style="margin-top:1.2rem;display:flex;justify-content:center;gap:10px;flex-wrap:wrap;">
    <span class="badge">Edge Detection</span>
    <span class="badge">Contour Detection</span>
    <span class="badge">Perspective Warp</span>
    <span class="badge">Scan Enhancement</span>
    <span class="badge">OCR Extraction</span>
  </div>
</div>
""", unsafe_allow_html=True)
