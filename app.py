import io
import cv2
import numpy as np
import streamlit as st
from PIL import Image

st.set_page_config(page_title="Lunar Landing Zone Analyzer", layout="wide", page_icon="🌙")

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0a0a1a 0%, #1a1a3a 50%, #0a0a1a 100%);
}
h1, h2, h3, .stMarkdown {
    color: #e0e0ff !important;
}
.decision-card {
    background: linear-gradient(135deg, rgba(20,20,60,0.9), rgba(40,40,100,0.9));
    border-radius: 20px;
    padding: 30px;
    text-align: center;
    border: 2px solid rgba(100,100,255,0.3);
    box-shadow: 0 0 40px rgba(50,50,200,0.2);
    margin-bottom: 30px;
}
.decision-label {
    font-size: 14px;
    text-transform: uppercase;
    letter-spacing: 3px;
    color: #8888cc;
    margin-bottom: 5px;
}
.decision-value {
    font-size: 32px;
    font-weight: 800;
    letter-spacing: 2px;
}
.stage-box {
    background: rgba(20,20,50,0.7);
    border-radius: 12px;
    padding: 10px;
    border: 1px solid rgba(100,100,255,0.15);
    text-align: center;
    margin-bottom: 10px;
}
.stage-box p {
    color: #aaaadd !important;
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 6px;
}
.upload-section {
    background: rgba(20,20,60,0.6);
    border-radius: 16px;
    padding: 20px;
    border: 2px dashed rgba(100,100,255,0.3);
    margin-bottom: 30px;
}
div[data-testid="stMetric"] {
    background: rgba(20,20,50,0.7);
    border-radius: 14px;
    padding: 15px;
    border: 1px solid rgba(100,100,255,0.15);
}
div[data-testid="stMetric"] label {
    color: #8888cc !important;
}
div[data-testid="stMetric"] div {
    color: #e0e0ff !important;
}
.st-download-button {
    display: flex;
    justify-content: center;
}
footer {display: none;}
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 style='text-align:center; font-size:42px; letter-spacing:2px;'>🌙 Lunar Landing Zone Analyzer</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color:#8888cc; margin-bottom:30px;'>Upload a lunar surface image for AI-powered terrain risk analysis and landing zone classification</p>", unsafe_allow_html=True)


def preprocess_image(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    denoised = cv2.medianBlur(gray, 5)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    sharpening_kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ])
    sharpened = cv2.filter2D(enhanced, -1, sharpening_kernel)
    processed = cv2.normalize(sharpened, None, 0, 255, cv2.NORM_MINMAX)
    processed = processed.astype(np.uint8)
    return gray, denoised, enhanced, processed


def detect_edges(processed_img):
    blur = cv2.GaussianBlur(processed_img, (5, 5), 0)
    median_val = np.median(blur)
    lower = int(max(0, 0.8 * median_val))
    upper = int(min(255, 2.2 * median_val))
    edges = cv2.Canny(blur, lower, upper)
    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)
    edges = cv2.GaussianBlur(edges, (5, 5), 0)
    return edges


def compute_roughness_map(processed_img):
    blur = cv2.GaussianBlur(processed_img, (3, 3), 0)
    laplacian = cv2.Laplacian(blur, cv2.CV_64F)
    roughness = np.abs(laplacian)
    roughness_map = cv2.normalize(roughness, None, 0, 255, cv2.NORM_MINMAX)
    return roughness_map.astype(np.uint8)


def compute_shadow_map(gray_img):
    blur = cv2.GaussianBlur(gray_img, (7, 7), 0)
    threshold = np.percentile(blur, 20)
    shadow_map = (blur < threshold).astype(np.uint8) * 255
    kernel = np.ones((3, 3), np.uint8)
    shadow_map = cv2.morphologyEx(shadow_map, cv2.MORPH_OPEN, kernel)
    shadow_map = cv2.morphologyEx(shadow_map, cv2.MORPH_CLOSE, kernel)
    return shadow_map


def create_continuous_risk_map(edges, roughness_map, shadow_map, gray_img):
    edge_norm = edges.astype(np.float32) / 255.0
    rough_norm = cv2.normalize(roughness_map.astype(np.float32), None, 0, 1, cv2.NORM_MINMAX)
    shadow_norm = shadow_map.astype(np.float32) / 255.0
    dark_regions = (gray_img < 50).astype(np.float32)
    edge_smooth = cv2.GaussianBlur(edge_norm, (31, 31), 0)
    rough_smooth = cv2.GaussianBlur(rough_norm, (31, 31), 0)
    shadow_smooth = cv2.GaussianBlur(shadow_norm, (31, 31), 0)
    dark_smooth = cv2.GaussianBlur(dark_regions, (31, 31), 0)
    risk_map = (
        0.20 * edge_smooth +
        0.40 * rough_smooth +
        0.20 * shadow_smooth +
        0.20 * dark_smooth
    )
    risk_map[gray_img < 35] = 1.0
    risk_map = cv2.GaussianBlur(risk_map, (21, 21), 0)
    risk_map = cv2.normalize(risk_map, None, 0, 1, cv2.NORM_MINMAX)
    return risk_map


def classify_risk_map(risk_map, shadow_map):
    classified = np.zeros_like(risk_map, dtype=np.uint8)
    classified[risk_map < 0.45] = 0
    classified[(risk_map >= 0.45) & (risk_map < 0.70)] = 1
    classified[risk_map >= 0.70] = 2
    return classified


def visualize_landing_decision(original_bgr, classified_map):
    overlay = original_bgr.copy()
    overlay[classified_map == 0] = (0, 255, 0)
    overlay[classified_map == 1] = (0, 255, 255)
    overlay[classified_map == 2] = (0, 0, 255)
    decision_map = cv2.addWeighted(overlay, 0.35, original_bgr, 0.65, 0)
    return decision_map


def final_landing_decision(classified_map):
    total_pixels = classified_map.size
    safe_percent = np.count_nonzero(classified_map == 0) / total_pixels * 100
    moderate_percent = np.count_nonzero(classified_map == 1) / total_pixels * 100
    unsafe_percent = np.count_nonzero(classified_map == 2) / total_pixels * 100
    if unsafe_percent > 40:
        final_decision = "UNSAFE LANDING AREA"
    elif safe_percent > 50 and unsafe_percent < 25:
        final_decision = "POSSIBLE SAFE LANDING AREA"
    else:
        final_decision = "MODERATE / NEEDS FURTHER ANALYSIS"
    return {
        "safe_percent": safe_percent,
        "moderate_percent": moderate_percent,
        "unsafe_percent": unsafe_percent,
        "final_decision": final_decision
    }


def convert_cv_to_rgb(img):
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


st.markdown("<div class='upload-section'>", unsafe_allow_html=True)
uploaded_file = st.file_uploader("", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
                                 label_visibility="collapsed")
st.markdown("</div>", unsafe_allow_html=True)

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if img_bgr is None:
        st.error("Could not read image. Please upload a valid image file.")
        st.stop()

    with st.spinner("Analyzing landing zones..."):
        gray, denoised, enhanced, processed = preprocess_image(img_bgr)
        edges = detect_edges(processed)
        roughness_map = compute_roughness_map(processed)
        shadow_map = compute_shadow_map(gray)
        risk_map = create_continuous_risk_map(edges, roughness_map, shadow_map, gray)
        classified_map = classify_risk_map(risk_map, shadow_map)
        decision_map = visualize_landing_decision(img_bgr, classified_map)
        summary = final_landing_decision(classified_map)

    dec = summary["final_decision"]
    if "UNSAFE" in dec:
        dec_color = "#ff4466"
        border = "rgba(255,68,102,0.4)"
    elif "SAFE" in dec:
        dec_color = "#44ff88"
        border = "rgba(68,255,136,0.4)"
    else:
        dec_color = "#ffaa44"
        border = "rgba(255,170,68,0.4)"

    st.markdown(f"""
    <div class="decision-card" style="border-color:{border}; box-shadow: 0 0 50px {border};">
        <div class="decision-label">Landing Verdict</div>
        <div class="decision-value" style="color:{dec_color};">{dec}</div>
    </div>
    """, unsafe_allow_html=True)

    m1, m2, m3 = st.columns(3)
    m1.metric("🟢 Safe Area", f"{summary['safe_percent']:.1f}%")
    m2.metric("🟡 Moderate Area", f"{summary['moderate_percent']:.1f}%")
    m3.metric("🔴 Unsafe Area", f"{summary['unsafe_percent']:.1f}%")

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<div class='stage-box'><p style='font-size:14px;'>Original Image</p>", unsafe_allow_html=True)
        st.image(convert_cv_to_rgb(img_bgr), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with col2:
        st.markdown("<div class='stage-box'><p style='font-size:14px;'>Decision Map</p>", unsafe_allow_html=True)
        st.image(convert_cv_to_rgb(decision_map), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<h3 style='text-align:center; color:#aaaadd; margin:25px 0 15px; letter-spacing:2px;'>⚙ Pipeline Stages</h3>", unsafe_allow_html=True)

    t1, t2, t3, t4 = st.columns(4)
    with t1:
        st.markdown("<div class='stage-box'>", unsafe_allow_html=True)
        st.image(convert_cv_to_rgb(processed), use_container_width=True)
        st.markdown("<p>Preprocessed</p></div>", unsafe_allow_html=True)
    with t2:
        st.markdown("<div class='stage-box'>", unsafe_allow_html=True)
        st.image(convert_cv_to_rgb(edges), use_container_width=True)
        st.markdown("<p>Edges</p></div>", unsafe_allow_html=True)
    with t3:
        st.markdown("<div class='stage-box'>", unsafe_allow_html=True)
        st.image(convert_cv_to_rgb(roughness_map), use_container_width=True)
        st.markdown("<p>Roughness</p></div>", unsafe_allow_html=True)
    with t4:
        st.markdown("<div class='stage-box'>", unsafe_allow_html=True)
        st.image(convert_cv_to_rgb(shadow_map), use_container_width=True)
        st.markdown("<p>Shadow Map</p></div>", unsafe_allow_html=True)

    b1, b2, b3, b4 = st.columns(4)
    with b1:
        st.markdown("<div class='stage-box'>", unsafe_allow_html=True)
        st.image(convert_cv_to_rgb((risk_map * 255).astype(np.uint8)), use_container_width=True)
        st.markdown("<p>Risk Map</p></div>", unsafe_allow_html=True)
    with b2:
        st.markdown("<div class='stage-box'>", unsafe_allow_html=True)
        st.image(convert_cv_to_rgb(classified_map.astype(np.uint8) * 85), use_container_width=True)
        st.markdown("<p>Classified</p></div>", unsafe_allow_html=True)
    with b3:
        st.markdown("<div class='stage-box'>", unsafe_allow_html=True)
        st.image(convert_cv_to_rgb(decision_map), use_container_width=True)
        st.markdown("<p>Decision</p></div>", unsafe_allow_html=True)

    st.markdown("""
    <div style="text-align:center; margin:10px 0 20px;">
        <span style="display:inline-block; width:16px; height:16px; background:#44ff88; border-radius:3px; margin:0 5px;"></span> Safe
        <span style="display:inline-block; width:16px; height:16px; background:#ffaa44; border-radius:3px; margin:0 5px 0 20px;"></span> Moderate
        <span style="display:inline-block; width:16px; height:16px; background:#ff4466; border-radius:3px; margin:0 5px 0 20px;"></span> Unsafe
    </div>
    """, unsafe_allow_html=True)

    decision_map_rgb = convert_cv_to_rgb(decision_map)
    result_bytes = cv2.imencode(".png", cv2.cvtColor(decision_map_rgb, cv2.COLOR_RGB2BGR))[1].tobytes()
    st.markdown(f"""
    <style>
    div[data-testid="stDownloadButton"] button {{
        background: linear-gradient(135deg, {dec_color}22, {dec_color}44) !important;
        border: 2px solid {dec_color}88 !important;
        color: {dec_color} !important;
        font-weight: 700;
        letter-spacing: 1px;
        transition: all 0.3s;
    }}
    div[data-testid="stDownloadButton"] button:hover {{
        background: {dec_color} !important;
        color: #000 !important;
        box-shadow: 0 0 30px {dec_color}66;
    }}
    </style>
    """, unsafe_allow_html=True)
    st.download_button(
        label="⬇ Download Decision Map",
        data=result_bytes,
        file_name="landing_decision_map.png",
        mime="image/png",
        use_container_width=True
    )
else:
    st.markdown("<p style='text-align:center; color:#6666aa; padding:40px; font-size:18px;'>Upload a lunar surface image above to begin analysis</p>", unsafe_allow_html=True)
