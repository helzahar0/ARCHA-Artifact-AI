from __future__ import annotations

import base64
import hashlib
import io
import re
import json
import os
import random
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

from artifact_info import ARTIFACT_DB, get_artifact_info
from classification import config as C
from classification.predict import predict_topk
from siamese_network.retrieval import find_similar

# Live Deep Learning mode (ResNet18 Classification + Siamese Cosine Retrieval)
USE_MOCK_MODEL = False

st.set_page_config(
    page_title="ARCHA — Archaeological AI Studio",
    page_icon="🏺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

if "entered_studio" not in st.session_state:
    st.session_state.entered_studio = False

if st.query_params.get("enter") == "1":
    st.session_state.entered_studio = True
    st.query_params.clear()


# ==============================================================================
# Asset & Image Helpers
# ==============================================================================
PLACEHOLDER_SVG = (
    "data:image/svg+xml;utf8,"
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 240 180'>"
    "<rect width='240' height='180' fill='%23161009'/>"
    "<text x='120' y='86' fill='%23f7dc88' font-size='13' text-anchor='middle' font-family='sans-serif'>Connect D: Drive</text>"
    "<text x='120' y='106' fill='%23d6c7ad' font-size='11' text-anchor='middle' font-family='sans-serif'>to preview artifact</text>"
    "</svg>"
)


def _find_hero_image() -> Path | None:
    base = Path(__file__).resolve().parent
    for name in ("hero_mask.png", "hero_mask.jpg", "hero_mask.jpeg", "hero_mask.webp", "mask.png", "mask.jpg"):
        p = base / name
        if p.exists():
            return p
    return None


def _file_to_data_uri(img_path: Path) -> str:
    ext = img_path.suffix.lower().lstrip(".")
    mime = "jpeg" if ext in {"jpg", "jpeg"} else ext
    encoded = base64.b64encode(img_path.read_bytes()).decode("utf-8")
    return f"data:image/{mime};base64,{encoded}"


def _pil_to_data_uri(img: Image.Image, max_size: int = 420) -> str:
    im = img.convert("RGB").copy()
    im.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

GALLERY_THUMBS = Path(__file__).resolve().parent / "assets" / "gallery"


def _resolve_gallery_image(rel_path: str) -> str:
    """Full dataset image if available (local machine), otherwise the small
    thumbnail committed under assets/gallery/ (deployed server)."""
    full = C.IMAGES_ROOT / rel_path
    if full.exists():
        return str(full)
    return str(GALLERY_THUMBS / rel_path)
@st.cache_data(show_spinner=False)
def _path_to_data_uri(path_str: str, max_size: int = 340) -> str:
    p = Path(path_str)
    if not p.exists():
        return PLACEHOLDER_SVG
    try:
        with Image.open(p) as im:
            return _pil_to_data_uri(im, max_size=max_size)
    except Exception:
        return PLACEHOLDER_SVG


@st.cache_data(show_spinner=False)
def _load_test_df() -> pd.DataFrame:
    csv_path = C.CSV_DIR / "test.csv"
    if not csv_path.exists():
        return pd.DataFrame()
    return pd.read_csv(csv_path)


@st.cache_data(show_spinner=False)
def _load_model_stats() -> dict[str, Any]:
    stats: dict[str, Any] = {
        "num_classes": len(ARTIFACT_DB),
        "gallery_size": 0,
        "test_acc": None,
        "macro_f1": None,
        "test_count": 0,
        "classes": [],
        "cm": None,
    }
    classes_path = C.MODELS_DIR / "classes.json"
    cm_path = C.MODELS_DIR / "confusion_matrix.csv"
    gallery_path = C.MODELS_DIR / "gallery_meta.json"

    if classes_path.exists():
        classes = json.loads(classes_path.read_text(encoding="utf-8"))
        stats["classes"] = classes
        stats["num_classes"] = len(classes)

    if gallery_path.exists():
        stats["gallery_size"] = len(json.loads(gallery_path.read_text(encoding="utf-8")))

    if cm_path.exists() and stats["classes"]:
        cm = np.loadtxt(cm_path, delimiter=",", dtype=int)
        if cm.ndim == 2 and cm.sum() > 0:
            stats["cm"] = cm
            stats["test_count"] = int(cm.sum())
            stats["test_acc"] = float(np.trace(cm) / cm.sum() * 100.0)
            f1s = []
            for i in range(cm.shape[0]):
                tp = cm[i, i]
                fp = cm[:, i].sum() - tp
                fn = cm[i, :].sum() - tp
                denom = 2 * tp + fp + fn
                f1s.append((2 * tp / denom) if denom > 0 else 0.0)
            stats["macro_f1"] = float(np.mean(f1s))
    return stats


def _norm_label(x) -> str:
    """Compare class names ignoring case, spaces, underscores and '&'
    (folder 'Pottery_Dr18' must equal class 'Pottery Dr18')."""
    return re.sub(r"[\s_&]+", " ", str(x)).strip().casefold()


def _pretty_label(x) -> str:
    return re.sub(r"[\s_]+", " ", str(x)).strip()


def _simulate_broken_sherd(img: Image.Image, crop_ratio: float = 0.66) -> Image.Image:
    """Crops and masks a corner to simulate a fragmented artifact specimen."""
    im = img.convert("RGB")
    w, h = im.size
    cw, ch = int(w * crop_ratio), int(h * crop_ratio)
    left = int((w - cw) * 0.35)
    top = int((h - ch) * 0.25)
    cropped = im.crop((left, top, left + cw, top + ch)).copy()

    draw = ImageDraw.Draw(cropped)
    mw, mh = cropped.size
    poly = [(int(mw * 0.68), 0), (mw, 0), (mw, int(mh * 0.42)), (int(mw * 0.80), int(mh * 0.22))]
    draw.polygon(poly, fill=(14, 10, 7))
    return cropped


def _render_confusion_heatmap(cm: np.ndarray, classes: list[str]) -> str:
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    norm = cm / row_sums
    header_cells = "<th>True \\ Pred</th>" + "".join(f"<th>{c}</th>" for c in classes)
    rows_html = ""
    for i, cls_name in enumerate(classes):
        cells = f'<th style="text-align:left; padding-left:10px;">{cls_name}</th>'
        for j in range(len(classes)):
            val = int(cm[i, j])
            ratio = float(norm[i, j])
            if i == j:
                alpha = 0.20 + 0.70 * ratio
                bg = f"rgba(212, 175, 55, {alpha:.2f})"
                fg = "#090705" if ratio > 0.55 else "#f7dc88"
                border = "1px solid rgba(247, 220, 136, 0.55)"
            elif val > 0:
                alpha = 0.16 + 0.52 * min(ratio * 2.2, 1.0)
                bg = f"rgba(78, 168, 157, {alpha:.2f})"
                fg = "#f7f1e3"
                border = "1px solid rgba(78, 168, 157, 0.40)"
            else:
                bg = "rgba(255, 255, 255, 0.025)"
                fg = "#6e614e"
                border = "1px solid rgba(255, 255, 255, 0.04)"
            cells += f'<td style="background:{bg}; color:{fg}; border:{border};">{val}</td>'
        rows_html += f"<tr>{cells}</tr>"
    return f'<div class="cm-wrap"><table class="cm-table"><thead><tr>{header_cells}</tr></thead><tbody>{rows_html}</tbody></table></div>'


def _build_reassembly_dot(root_id: str, pred_label: str, matches: list[dict[str, Any]]) -> str:
    safe_root = root_id.replace('"', "'")
    safe_pred = pred_label.replace('"', "'")
    lines = [
        "digraph ARCHA {",
        '  graph [bgcolor="#090705", rankdir="LR", pad="0.3", nodesep="0.45", ranksep="1.05"];',
        '  node [shape="box", style="filled,rounded", fillcolor="#24180c", color="#f7dc88", fontcolor="#f7f1e3", fontname="Helvetica", penwidth="2"];',
        '  edge [color="#d4af37", fontcolor="#f7dc88", fontsize="11", fontname="Helvetica"];',
        f'  "QUERY" [label="{safe_root}\\nPredicted: {safe_pred}", fillcolor="#4a3316", color="#f7dc88", penwidth="2.6"];',
    ]
    for idx, m in enumerate(matches, 1):
        nid = f"M{idx}"
        mid = str(m["id"]).replace('"', "'")
        mcls = str(m["class_code"]).replace('"', "'")
        sim = int(round(m["similarity"]))
        ecolor = "#f7dc88" if sim >= 80 else "#4ea89d"
        pw = "2.4" if sim >= 80 else "1.6"
        lines.append(f'  "{nid}" [label="#{idx} {mcls}\\nRef: {mid}"];')
        lines.append(f'  "QUERY" -> "{nid}" [label=" {sim}% ", color="{ecolor}", penwidth="{pw}"];')
    lines.append("}")
    return "\n".join(lines)


# ==============================================================================
# Golden & Historic Bronze/Patina Theme + Secret Tomb Stone Gate
# ==============================================================================
st.markdown(
"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@600;700;800&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

:root {
    --bg-obsidian-bronze: #090705;
    --bg-ancient-umber: #161009;
    --card-bronze: rgba(31, 22, 13, 0.88);
    --gold-primary: #d4af37;
    --gold-bright: #f7dc88;
    --patina-teal: #4ea89d;
    --ivory-text: #f7f1e3;
    --parchment-sub: #d6c7ad;
    --border-gold: rgba(212, 175, 55, 0.30);
    --border-gold-strong: rgba(247, 220, 136, 0.72);
}

#MainMenu, footer, .stAppDeployButton, [data-testid="stDeployButton"] {
    display: none !important;
    visibility: hidden !important;
}

.stApp {
    background-color: var(--bg-obsidian-bronze);
    background-image:
        radial-gradient(ellipse 68% 42% at 15% 5%, rgba(212, 175, 55, 0.14), transparent 65%),
        radial-gradient(ellipse 55% 38% at 88% 12%, rgba(78, 168, 157, 0.08), transparent 60%),
        linear-gradient(180deg, var(--bg-obsidian-bronze) 0%, var(--bg-ancient-umber) 55%, var(--bg-obsidian-bronze) 100%);
    color: var(--ivory-text);
    font-family: 'Plus Jakarta Sans', sans-serif;
}

.tomb-chamber {
    position: relative;
    overflow: hidden;
    padding: 34px 28px 42px 28px;
    border-radius: 26px;
    border: 1px solid rgba(247, 220, 136, 0.38);
    background:
        radial-gradient(circle at 50% 24%, rgba(247, 220, 136, 0.16), transparent 52%),
        repeating-linear-gradient(
            0deg,
            rgba(255, 235, 190, 0.025) 0px,
            rgba(255, 235, 190, 0.025) 54px,
            rgba(0, 0, 0, 0.45) 54px,
            rgba(0, 0, 0, 0.45) 57px
        ),
        repeating-linear-gradient(
            90deg,
            rgba(212, 175, 55, 0.02) 0px,
            rgba(212, 175, 55, 0.02) 110px,
            rgba(0, 0, 0, 0.38) 110px,
            rgba(0, 0, 0, 0.38) 113px
        ),
        linear-gradient(180deg, #0d0906 0%, #1a120b 55%, #090705 100%);
    box-shadow:
        0 24px 64px rgba(0, 0, 0, 0.85),
        inset 0 1px 0 rgba(247, 220, 136, 0.20),
        inset 0 0 85px rgba(0, 0, 0, 0.78);
    text-align: center;
    animation: gateFadeIn 0.7s ease both;
}

.mask-portal-link {
    display: block;
    text-decoration: none !important;
    cursor: pointer;
}

.tomb-niche {
    position: relative;
    width: 326px;
    margin: 0 auto 14px auto;
    padding: 10px;
    border-radius: 162px 162px 28px 28px;
    background: radial-gradient(circle at 50% 35%, rgba(247, 220, 136, 0.22), rgba(5, 4, 2, 0.98) 78%);
    border: 1.5px solid rgba(247, 220, 136, 0.42);
    box-shadow: inset 0 0 38px rgba(0, 0, 0, 0.95), 0 0 36px rgba(212, 175, 55, 0.18);
}

.secret-stone-slab {
    position: relative;
    border-radius: 152px 152px 22px 22px;
    padding: 16px 12px 12px 12px;
    background: linear-gradient(145deg, rgba(64, 46, 28, 0.96) 0%, rgba(28, 20, 12, 0.98) 60%, rgba(16, 11, 7, 0.99) 100%);
    border: 1.5px solid rgba(247, 220, 136, 0.72);
    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.85), inset 0 1px 0 rgba(247, 220, 136, 0.32);
    transition: transform 0.65s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.65s ease;
}

.mask-portal-link:hover .secret-stone-slab {
    transform: translateX(18px) translateZ(18px) rotateY(-8deg) scale(1.02);
    box-shadow: -14px 14px 36px rgba(0, 0, 0, 0.92), 0 0 55px rgba(247, 220, 136, 0.55);
}

.stone-latch-hint {
    font-family: 'Cinzel', serif;
    font-size: 0.72rem;
    letter-spacing: 0.16em;
    color: var(--gold-bright);
    opacity: 0.86;
    margin-top: 8px;
}

@keyframes gateFadeIn {
    from { opacity: 0; transform: translateY(14px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes maskSpin3D {
    0% { transform: perspective(950px) rotateY(-28deg) scale(1.04); }
    50% { transform: perspective(950px) rotateY(28deg) scale(1.04); }
    100% { transform: perspective(950px) rotateY(-28deg) scale(1.04); }
}

.rotating-mask-img {
    width: 100%;
    height: 320px;
    object-fit: contain;
    transform-style: preserve-3d;
    animation: maskSpin3D 6.5s ease-in-out infinite;
    filter: drop-shadow(0 16px 26px rgba(0, 0, 0, 0.92))
            drop-shadow(0 0 22px rgba(247, 220, 136, 0.45));
}

.vitrine-pedestal {
    width: 148px;
    height: 10px;
    margin: 0 auto 18px auto;
    border-radius: 999px;
    background: linear-gradient(90deg, transparent, var(--gold-bright), transparent);
    box-shadow: 0 0 18px rgba(247, 220, 136, 0.75);
}

.hieroglyph-strip {
    font-size: 1.25rem;
    letter-spacing: 0.45rem;
    color: var(--gold-bright);
    opacity: 0.88;
    margin-bottom: 14px;
    text-shadow: 0 0 16px rgba(212, 175, 55, 0.5);
}

.archa-hero-title {
    font-family: 'Cinzel', serif !important;
    font-size: clamp(2.8rem, 5.8vw, 4.6rem);
    font-weight: 800;
    letter-spacing: 0.16em;
    color: var(--gold-bright);
    text-shadow: 0 0 28px rgba(247, 220, 136, 0.45), 0 6px 24px rgba(0, 0, 0, 0.85);
    margin: 4px 0 10px 0;
}

.cartouche-sub {
    display: inline-block;
    padding: 7px 22px;
    border-radius: 999px;
    border: 1px solid rgba(247, 220, 136, 0.42);
    background: rgba(16, 11, 7, 0.82);
    color: var(--ivory-text);
    font-family: 'Cinzel', serif;
    font-size: 0.92rem;
    letter-spacing: 0.08em;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b0805 0%, #171009 100%);
    border-right: 1px solid var(--border-gold);
    box-shadow: 10px 0 32px rgba(0, 0, 0, 0.5);
}

[data-testid="stSidebar"] * { color: var(--ivory-text); }

.archa-badge {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    padding: 6px 15px;
    border-radius: 999px;
    background: rgba(212, 175, 55, 0.12);
    border: 1px solid var(--border-gold);
    color: var(--gold-bright);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    letter-spacing: 0.07em;
    margin-bottom: 8px;
    box-shadow: 0 0 22px rgba(212, 175, 55, 0.18);
}

.archa-seal {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--gold-bright);
    box-shadow: 0 0 12px var(--gold-primary), 0 0 4px var(--gold-bright);
    animation: sealPulse 2.4s infinite ease-in-out;
}

@keyframes sealPulse {
    0%, 100% { transform: scale(1); opacity: 1; }
    50% { transform: scale(1.35); opacity: 0.6; }
}

@keyframes cardFade {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}

h1 {
    font-family: 'Cinzel', serif !important;
    color: var(--gold-bright) !important;
    letter-spacing: 0.03em;
    text-shadow: 0 0 26px rgba(212, 175, 55, 0.28);
}

h2, h3 {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    color: var(--ivory-text) !important;
}

.kpi-row {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 12px;
    margin: 12px 0 18px 0;
}

.kpi-card {
    background: var(--card-bronze);
    border: 1px solid var(--border-gold);
    border-radius: 14px;
    padding: 14px 16px;
    backdrop-filter: blur(10px);
    box-shadow: 0 8px 22px rgba(0, 0, 0, 0.4), inset 0 1px 0 rgba(247, 220, 136, 0.14);
    transition: transform 0.22s ease, border-color 0.22s ease;
    animation: cardFade 0.42s ease both;
}

.kpi-card:hover {
    transform: translateY(-3px);
    border-color: var(--border-gold-strong);
}

.kpi-title {
    font-size: 0.74rem;
    color: var(--parchment-sub);
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 4px;
}

.kpi-number {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.32rem;
    font-weight: 700;
    color: var(--gold-bright);
}

.relic-card {
    position: relative;
    overflow: hidden;
    background: var(--card-bronze);
    border: 1px solid var(--border-gold);
    border-top: 3px solid var(--gold-primary);
    border-radius: 16px;
    padding: 16px 18px;
    margin-bottom: 14px;
    backdrop-filter: blur(12px);
    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.48), inset 0 1px 0 rgba(247, 220, 136, 0.16);
    transition: transform 0.24s ease, border-color 0.24s ease;
    animation: cardFade 0.45s ease both;
}

.relic-card.top-match {
    border-top: 3px solid var(--gold-bright);
    box-shadow: 0 14px 34px rgba(0, 0, 0, 0.6), 0 0 24px rgba(212, 175, 55, 0.24);
}

.relic-card:hover {
    transform: translateY(-3px);
    border-color: var(--border-gold-strong);
}

.match-flex {
    display: flex;
    gap: 16px;
    align-items: center;
}

@media (max-width: 760px) {
    .match-flex { flex-direction: column; align-items: stretch; }
}

.match-thumb {
    width: 128px;
    height: 128px;
    flex-shrink: 0;
    border-radius: 12px;
    object-fit: cover;
    background: #0d0906;
    border: 1px solid rgba(247, 220, 136, 0.34);
}

.sim-bar-track {
    width: 100%;
    height: 8px;
    border-radius: 999px;
    background: rgba(247, 241, 227, 0.12);
    overflow: hidden;
    margin: 8px 0 10px 0;
}

.sim-bar-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, var(--patina-teal) 0%, var(--gold-primary) 55%, var(--gold-bright) 100%);
    box-shadow: 0 0 12px rgba(212, 175, 55, 0.5);
}

.heritage-pill {
    display: inline-block;
    background: rgba(212, 175, 55, 0.14);
    color: var(--gold-bright);
    border: 1px solid rgba(212, 175, 55, 0.36);
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    margin: 2px 4px 2px 0;
}

.patina-pill {
    display: inline-block;
    background: rgba(78, 168, 157, 0.16);
    color: #9be3d9;
    border: 1px solid rgba(78, 168, 157, 0.4);
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    margin: 2px 4px 2px 0;
}

.cm-wrap {
    overflow-x: auto;
    border: 1px solid var(--border-gold);
    border-radius: 14px;
    background: rgba(18, 13, 8, 0.9);
    padding: 14px;
    margin-top: 10px;
}

.cm-table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 4px;
    font-size: 0.82rem;
    text-align: center;
}

.cm-table th {
    font-family: 'Cinzel', serif;
    color: var(--gold-bright);
    padding: 8px 6px;
    font-size: 0.76rem;
}

.cm-table td {
    padding: 8px 6px;
    border-radius: 7px;
    font-weight: 600;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    border-bottom: 1px solid var(--border-gold);
    padding-bottom: 6px;
}

.stTabs [data-baseweb="tab"] {
    background: rgba(34, 24, 15, 0.6);
    color: var(--parchment-sub);
    border-radius: 10px 10px 0 0;
    border: 1px solid transparent;
    padding: 8px 16px;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    background: rgba(212, 175, 55, 0.16) !important;
    color: var(--gold-bright) !important;
    border-color: var(--border-gold) !important;
}

.stTabs [data-baseweb="tab-highlight"] {
    background: linear-gradient(90deg, var(--patina-teal), var(--gold-bright)) !important;
    height: 3px !important;
}

.stButton > button,
.stDownloadButton > button,
[data-testid="stSidebar"] .stButton > button {
    background: linear-gradient(135deg, #9c761c 0%, #d4af37 55%, #f7dc88 100%) !important;
    color: #140e07 !important;
    font-weight: 800 !important;
    border: 1px solid var(--gold-bright) !important;
    border-radius: 12px !important;
    padding: 0.58rem 1.3rem !important;
    box-shadow: 0 6px 22px rgba(212, 175, 55, 0.32) !important;
    transition: transform 0.2s ease, box-shadow 0.2s ease !important;
}

.stButton > button *,
.stDownloadButton > button *,
[data-testid="stSidebar"] .stButton > button * {
    color: #140e07 !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover,
[data-testid="stSidebar"] .stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 10px 28px rgba(247, 220, 136, 0.52) !important;
}

.stTextInput input, .stTextArea textarea, .stSelectbox div[data-baseweb="select"] > div {
    background-color: rgba(18, 13, 8, 0.85) !important;
    color: var(--ivory-text) !important;
    border: 1px solid var(--border-gold) !important;
    border-radius: 11px !important;
}
</style>
""",
    unsafe_allow_html=True,
)


# ==============================================================================
# Real Deep Learning Pipeline (ResNet18 + Siamese Retrieval)
# ==============================================================================
def run_archa_pipeline(
    image: Image.Image,
    filename: str,
    min_similarity: int,
    top_k: int,
    filter_by_pred: bool,
) -> dict[str, Any]:
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            tmp_path = tmp.name
        image.convert("RGB").save(tmp_path, format="JPEG", quality=95)

        top3 = predict_topk(tmp_path, k=3)
        pred_label, pred_prob = top3[0]
        info = get_artifact_info(pred_label)

        raw_matches = find_similar(
            tmp_path,
            top_k=max(top_k, 12),
            filter_label=pred_label if filter_by_pred else None,
        )

        matches: list[dict[str, Any]] = []
        for item in raw_matches:
            sim_pct = round(float(item["similarity_pct"]), 1)
            if sim_pct < min_similarity:
                continue
            m_info = get_artifact_info(item["label"])
            full_img_path = _resolve_gallery_image(item["image_path"])
            matches.append(
                {
                    "id": str(item["pot_id"]),
                    "class_code": item["label"],
                    "title": m_info["name_en"],
                    "category": item["label"],
                    "similarity": sim_pct,
                    "cosine": round(float(item["cosine_similarity"]), 6),
                    "num_views": int(item.get("num_views", 1)),
                    "era": m_info["era"],
                    "origin": m_info["origin"],
                    "reasons": m_info["features"][:3],
                    "image_uri": _path_to_data_uri(full_img_path, max_size=320),
                }
            )
            if len(matches) >= top_k:
                break

        return {
            "query_name": filename,
            "fragment_id": Path(filename).stem[:24],
            "predicted_code": pred_label,
            "predicted_category": info["name_en"],
            "confidence": round(float(pred_prob) * 100.0, 1),
            "top3": [(lbl, round(float(p) * 100.0, 1)) for lbl, p in top3],
            "era": info["era"],
            "origin": info["origin"],
            "material": info["material"],
            "usage": info["usage"],
            "description": info["description"],
            "visual_cues": info["features"],
            "profile_svg": info.get("profile_svg", ""),
            "matches": matches,
        }
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


# ==============================================================================
# 1) SECRET TOMB STONE OPENING GATE
# ==============================================================================
if not st.session_state.entered_studio:
    hero_path = _find_hero_image()
    mask_src = _file_to_data_uri(hero_path) if hero_path is not None else ""

    mask_visual = (
        f'<img class="rotating-mask-img" src="{mask_src}" alt="Pharaonic Mask"/>'
        if mask_src
        else '<div style="padding:110px 14px; color:#f7dc88; font-size:0.86rem;">Save mask as <code>hero_mask.png</code> next to <code>app.py</code></div>'
    )

    st.markdown(
        f"""
<div class="tomb-chamber">
<div class="hieroglyph-strip">𓂀 𓆐 𓁀 𓄿 𓂀</div>
<a class="mask-portal-link" href="?enter=1" target="_self" title="Click the mask to open the tomb">
<div class="tomb-niche">
<div class="secret-stone-slab">
{mask_visual}
<div class="stone-latch-hint">CLICK MASK TO OPEN TOMB</div>
</div>
</div>
</a>
<div class="vitrine-pedestal"></div>
<div class="archa-hero-title">ARCHA</div>
<div class="cartouche-sub">Archaeological Recognition, Classification & Heritage Analysis</div>
</div>
""",
        unsafe_allow_html=True,
    )
    st.stop()


# ==============================================================================
# 2) MAIN ARCHA STUDIO
# ==============================================================================
model_stats = _load_model_stats()
test_df = _load_test_df()
drive_online = C.IMAGES_ROOT.exists()

st.markdown(
    '<div class="archa-badge"><span class="archa-seal"></span>ARCHA • ARCHAEOLOGICAL RECOGNITION & HERITAGE ANALYSIS</div>',
    unsafe_allow_html=True,
)
st.title("ARCHA — Artifact & Fragment Intelligence")
st.caption("AI Artifact Identification, Historical Guide & Visual Similarity Finder")

with st.sidebar:
    if st.button("Back to Tomb Gate", use_container_width=True):
        st.session_state.entered_studio = False
        st.rerun()

    st.divider()
    st.header("Specimen Input & Search")

    uploaded_img = st.file_uploader(
        "Upload artifact / fragment image:",
        type=["png", "jpg", "jpeg", "webp", "bmp"],
    )

    # Deployed demo samples are read from the thumbnails committed to GitHub.
    # This does not depend on the original dataset drive or test.csv.
    gallery_test_dir = GALLERY_THUMBS / "test"
    gallery_test_images = sorted(
        p for p in gallery_test_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    ) if gallery_test_dir.exists() else []

    st.caption(f"Deployment demo samples available: {len(gallery_test_images)}")
    if st.button("🎲 Try a Random Artifact", use_container_width=True, disabled=not gallery_test_images):
        chosen_path = random.choice(gallery_test_images)
        st.session_state.random_gallery_path = str(chosen_path)
        st.session_state.use_random_sample = True
        st.session_state.pop("archa_sig", None)
    if uploaded_img is not None:
        st.session_state.use_random_sample = False

    if not gallery_test_images:
        st.info("No demo images found. Check that assets/gallery/test is committed to the repository.")

    sample_options: list[str] = ["Uploaded Image Only"]
    sample_row_map: dict[str, pd.Series] = {}
    chosen_sample_label = st.selectbox(
        "Or pick a sample artifact to test:",
        options=sample_options,
        index=0,
    )

    st.divider()
    simulate_broken = st.toggle(
        "Test as Damaged / Partial Piece",
        value=False,
        help="Crops and masks part of the image to test classification & matching on broken fragments.",
    )
    filter_by_pred = st.toggle(
        "Show Only Same Artifact Type",
        value=False,
        help="Search only within the predicted class, or freely across the full museum archive.",
    )
    min_sim = st.slider("Minimum Visual Match (%)", min_value=30, max_value=95, value=60, step=5)
    top_k = st.slider("Top Matching Artifacts", min_value=1, max_value=5, value=5)

    run_analysis = st.button("Analyze & Find Matches", type="primary", use_container_width=True)

    st.divider()
    status_color = "#4ade80" if drive_online else "#f87171"
    status_msg = "Online — D: Drive Connected" if drive_online else "Offline — Connect D: Drive"
    acc_txt = f"{model_stats['test_acc']:.1f}%" if model_stats["test_acc"] is not None else "Ready"
    st.markdown(
        f"""
<div style="background:rgba(31,22,13,0.72); border:1px solid rgba(212,175,55,0.3); border-radius:12px; padding:12px; font-size:0.78rem; line-height:1.65;">
<div style="color:#f7dc88; font-family:'Cinzel',serif; letter-spacing:0.08em; margin-bottom:4px;">ENGINE TELEMETRY</div>
<div style="color:{status_color}; font-weight:600;">● {status_msg}</div>
<div style="color:#d6c7ad; margin-top:4px;">
• Classes: <b style="color:#f7f1e3;">{model_stats['num_classes']}</b><br>
• Test Accuracy: <b style="color:#f7f1e3;">{acc_txt}</b><br>
• Gallery Archive: <b style="color:#f7f1e3;">{model_stats['gallery_size']} vessels</b>
</div>
</div>
""",
        unsafe_allow_html=True,
    )


# Resolve active image (Uploaded > Random Test > Selected Test Sample)
active_image: Image.Image | None = None
query_label = ""
ground_truth_label: str | None = None
ground_truth_pot: str | None = None
input_sig_seed = ""

if uploaded_img is not None:
    raw_bytes = uploaded_img.getvalue()
    active_image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    query_label = uploaded_img.name
    input_sig_seed = hashlib.md5(raw_bytes).hexdigest()
elif st.session_state.get("use_random_sample"):
    random_path = Path(st.session_state.get("random_gallery_path", ""))
    if random_path.is_file():
        active_image = Image.open(random_path).convert("RGB")
        # Expected layout: assets/gallery/test/<class>/<image-file>
        relative_parts = random_path.relative_to(GALLERY_THUMBS).parts
        ground_truth_label = relative_parts[1] if len(relative_parts) >= 3 else None
        ground_truth_pot = random_path.stem
        query_label = random_path.name
        input_sig_seed = str(random_path)
elif chosen_sample_label in sample_row_map:
    row = sample_row_map[chosen_sample_label]
    img_path = C.IMAGES_ROOT / row[C.PATH_COL]
    if img_path.exists():
        active_image = Image.open(img_path).convert("RGB")
        ground_truth_label = str(row["label"])
        ground_truth_pot = str(row["pot_id"]) if "pot_id" in row else "N/A"
        query_label = f"{ground_truth_label}_{ground_truth_pot}.jpg"
        input_sig_seed = str(img_path)

if active_image is None:
    if run_analysis:
        st.warning("Please upload an artifact image first, or press 'Try a Random Artifact'.")
    st.markdown(
        """
<div class="relic-card" style="text-align:center; padding:36px 24px;">
<div style="font-size:2rem; margin-bottom:8px;">🏺</div>
<div style="font-family:'Cinzel',serif; font-size:1.25rem; color:#f7dc88; letter-spacing:0.1em;">AWAITING ARTIFACT SPECIMEN</div>
<p style="color:#d6c7ad; margin-top:8px;">Open the sidebar on the left to upload an artifact photo or pick a sample artifact to explore.</p>
</div>
""",
        unsafe_allow_html=True,
    )
    st.stop()

query_image = _simulate_broken_sherd(active_image) if simulate_broken else active_image
current_sig = f"{input_sig_seed}|{simulate_broken}|{filter_by_pred}|{min_sim}|{top_k}"

if st.session_state.get("archa_sig") != current_sig or run_analysis:
    with st.spinner("Analyzing artifact & searching the museum archive..."):
        st.session_state.archa_output = run_archa_pipeline(
            image=query_image,
            filename=query_label,
            min_similarity=min_sim,
            top_k=top_k,
            filter_by_pred=filter_by_pred,
        )
        st.session_state.archa_sig = current_sig
    if run_analysis:
        st.toast("Analysis refreshed ✓")

analysis = st.session_state.archa_output
matches = analysis.get("matches", [])
for _m in matches:
    if "cosine" in _m:
        _cos = float(np.clip(_m["cosine"], -1.0, 1.0))
        _dist = float(np.sqrt(max(0.0, 2.0 - 2.0 * _cos)))
        _m["similarity"] = round(max(0.0, (1.0 - _dist / 1.2)) * 100.0, 1)
top_sim = max((float(m.get("similarity", 0)) for m in matches), default=0.0)

# Ground-truth verification bar when testing from Test Set
if ground_truth_label is not None:
    # Normalize labels before comparing them (ignore accidental spaces/case differences).
    actual_label = _norm_label(ground_truth_label)
    predicted_label = _norm_label(analysis["predicted_code"])
    is_hit = actual_label == predicted_label
    b_bg = "rgba(74, 222, 128, 0.12)" if is_hit else "rgba(248, 113, 113, 0.12)"
    b_border = "#4ade80" if is_hit else "#f87171"
    ground_truth_label = _pretty_label(ground_truth_label)
    b_text = "✓ CORRECT MATCH — AI identified this artifact accurately" if is_hit else f"✕ Actual Artifact: {ground_truth_label}"
    st.markdown(
        f"""
<div style="background:{b_bg}; border:1px solid {b_border}; border-radius:12px; padding:10px 16px; margin-bottom:14px; display:flex; justify-content:space-between; align-items:center; font-size:0.86rem;">
<strong>{b_text}</strong>
<span style="color:#f7f1e3;">Actual Artifact: <b>{ground_truth_label}</b> • Ref: <b>{ground_truth_pot}</b></span>
</div>
""",
        unsafe_allow_html=True,
    )

if float(analysis["confidence"]) < 50.0:
    st.warning(
        f"Low confidence ({analysis['confidence']}%). This image may not be one of the "
        f"{model_stats['num_classes']} artifact types the model knows, so treat the result with caution."
    )

# KPI Row
st.markdown(
    f"""
<div class="kpi-row">
<div class="kpi-card">
<div class="kpi-title">Identified Artifact</div>
<div class="kpi-number" style="font-size:1.15rem;">{analysis['predicted_code']}</div>
</div>
<div class="kpi-card">
<div class="kpi-title">AI Confidence</div>
<div class="kpi-number">{analysis['confidence']}%</div>
</div>
<div class="kpi-card">
<div class="kpi-title">Similar Pieces Found</div>
<div class="kpi-number">{len(matches)}</div>
</div>
<div class="kpi-card">
<div class="kpi-title">Best Visual Match</div>
<div class="kpi-number">{top_sim:.1f}%</div>
</div>
</div>
""",
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs(
    [
        "1. Classification & Similar Matches",
        "2. Visual Similarity Map",
        "3. Heritage Archive & Analytics",
    ]
)

with tab1:
    left_col, right_col = st.columns([1.05, 1.55], gap="large")

    with left_col:
        st.subheader("Query Specimen Analysis")
        caption_txt = f"Simulated Sherd: {query_label}" if simulate_broken else f"Input: {query_label}"
        st.image(query_image, caption=caption_txt, use_container_width=True)

        cues_html = "".join(f'<span class="heritage-pill">{c}</span>' for c in analysis.get("visual_cues", []))
        top3_html = "".join(
            f'<div style="display:flex; justify-content:space-between; font-size:0.8rem; margin-top:6px;">'
            f'<span><b>#{i} {lbl}</b></span><span style="color:#f7dc88; font-family:JetBrains Mono,monospace;">{p}%</span></div>'
            f'<div class="sim-bar-track" style="height:6px; margin:4px 0 6px 0;"><div class="sim-bar-fill" style="width:{max(p, 2)}%;"></div></div>'
            for i, (lbl, p) in enumerate(analysis.get("top3", []), 1)
        )

        st.markdown(
            f"""
<div class="relic-card">
<div style="font-size:0.76rem; color:#d6c7ad; text-transform:uppercase; letter-spacing:0.06em;">Artifact Dossier</div>
<div style="font-size:1.15rem; font-weight:700; color:#f7dc88; margin:4px 0 8px 0;">{analysis['predicted_category']}</div>
<div style="font-size:0.86rem; color:#f7f1e3; line-height:1.68;">
<strong>Estimated Era:</strong> {analysis['era']}<br>
<strong>Provenance / Origin:</strong> {analysis['origin']}<br>
<strong>Material / Medium:</strong> {analysis['material']}<br>
<strong>Ancient Function:</strong> {analysis['usage']}
</div>
<div style="margin-top:10px; font-size:0.83rem; color:#d6c7ad; line-height:1.55;">{analysis['description']}</div>
<div style="margin-top:12px;">{cues_html}</div>
<div style="margin-top:14px; padding-top:12px; border-top:1px solid rgba(212,175,55,0.22);">
<div style="font-size:0.74rem; color:#d6c7ad; text-transform:uppercase; letter-spacing:0.06em; margin-bottom:4px;">Top-3 Classifier Probabilities</div>
{top3_html}
</div>
</div>
""",
            unsafe_allow_html=True,
        )

    with right_col:
        col_h1, col_h2 = st.columns([3, 1.1])
        with col_h1:
            st.subheader("Closest Complete Archive Matches")
        with col_h2:
            export_payload = {
                "query_specimen": analysis["query_name"],
                "predicted_code": analysis["predicted_code"],
                "predicted_category": analysis["predicted_category"],
                "confidence_pct": analysis["confidence"],
                "top3_predictions": analysis["top3"],
                "era": analysis["era"],
                "origin": analysis["origin"],
                "material": analysis["material"],
                "matches": [{k: v for k, v in m.items() if k != "image_uri"} for m in matches],
            }
            st.download_button(
                label="Export JSON",
                data=json.dumps(export_payload, indent=2),
                file_name=f"{analysis['predicted_code'].lower()}_archa_report.json",
                mime="application/json",
                use_container_width=True,
            )

        if not matches:
            st.warning("No archive matches passed the current similarity threshold. Lower the threshold slider in the sidebar.")
        else:
            for idx, m in enumerate(matches):
                sim_val = max(0.0, min(100.0, float(m.get("similarity", 0))))
                top_cls = " top-match" if idx == 0 else ""
                reasons_html = "".join(f'<span class="patina-pill">{r}</span>' for r in m.get("reasons", []))

                st.markdown(
                    f"""
<div class="relic-card{top_cls}">
<div class="match-flex">
<img class="match-thumb" src="{m['image_uri']}" alt="{m['class_code']}"/>
<div style="flex:1; min-width:0;">
<div style="display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap;">
<div>
<span style="font-family:'JetBrains Mono',monospace; color:#f7dc88; font-weight:700;">#{idx + 1}</span>
<strong style="font-size:1.04rem; color:#f7f1e3; margin-left:6px;">{m['class_code']}</strong>
<span style="font-family:'JetBrains Mono',monospace; color:#d6c7ad; font-size:0.78rem; margin-left:8px;">Archive Ref: {m['id']}</span>
</div>
<span style="font-family:'JetBrains Mono',monospace; font-size:1rem; font-weight:700; color:#f7dc88;">{sim_val:.1f}% Match</span>
</div>
<div class="sim-bar-track"><div class="sim-bar-fill" style="width:{sim_val:.1f}%;"></div></div>
<div style="font-size:0.82rem; color:#d6c7ad; margin-bottom:7px;">
{m['title']} • <b style="color:#f7dc88;">{'Exact Visual Match' if sim_val >= 95 else 'Very Close Match' if sim_val >= 85 else 'Good Match' if sim_val >= 70 else 'Possible Match'}</b>
</div>
<div>{reasons_html}</div>
</div>
</div>
</div>
""",
                    unsafe_allow_html=True,
                )

with tab2:
    st.subheader("Visual Similarity Map")
    st.caption("Shows how closely your image resembles the top matching pieces in the museum archive.")
    if not matches:
        st.info("No matches available above the similarity threshold to graph.")
    else:
        dot_code = _build_reassembly_dot(analysis["fragment_id"], analysis["predicted_code"], matches)
        st.graphviz_chart(dot_code, use_container_width=True)

with tab3:
    st.subheader("Heritage Reference Catalog")
    catalog_items = list(ARTIFACT_DB.values())
    era_options = ["All Eras"] + sorted({item["era"] for item in catalog_items})
    chosen_era = st.selectbox("Filter catalog by period/era:", options=era_options)

    catalog_rows = [
        {
            "Class Code": item["code"],
            "Artifact Title": item["name_en"],
            "Historical Era": item["era"],
            "Origin": item["origin"],
            "Material": item["material"],
        }
        for item in catalog_items
        if chosen_era == "All Eras" or item["era"] == chosen_era
    ]
    st.dataframe(catalog_rows, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("AI Accuracy & Performance Breakdown")
    acc_str = f"{model_stats['test_acc']:.1f}%" if model_stats["test_acc"] is not None else "N/A"
    f1_str = f"{model_stats['macro_f1']:.2f}" if model_stats["macro_f1"] is not None else "N/A"
    st.markdown(
        f"""
<div class="kpi-row">
<div class="kpi-card"><div class="kpi-title">Overall AI Accuracy</div><div class="kpi-number">{acc_str}</div></div>
<div class="kpi-card"><div class="kpi-title">Balance Score (F1)</div><div class="kpi-number">{f1_str}</div></div>
<div class="kpi-card"><div class="kpi-title">Tested Photos</div><div class="kpi-number">{model_stats['test_count']}</div></div>
<div class="kpi-card"><div class="kpi-title">Archive Photos</div><div class="kpi-number">{model_stats['gallery_size']}</div></div>
</div>
""",
        unsafe_allow_html=True,
    )

    if model_stats["cm"] is not None and model_stats["classes"]:
        cm_raw = model_stats["cm"]
        cm_arr = cm_raw.to_numpy() if hasattr(cm_raw, "to_numpy") else np.asarray(cm_raw)
        cls_names = list(model_stats["classes"])
        if cm_arr.ndim == 2 and cm_arr.shape[1] == len(cls_names) + 1:
            cm_arr = cm_arr[:, 1:]
        cm_arr = cm_arr.astype(int)

        st.markdown("### Accuracy by Artifact (Easy View)")
        st.caption("How accurately the AI recognized each artifact across 40 unseen test photos.")

        cards_html, mixups = [], []
        for i, cname in enumerate(cls_names):
            row_sum = int(cm_arr[i].sum())
            correct = int(cm_arr[i, i])
            pct = (correct / row_sum * 100.0) if row_sum > 0 else 0.0
            bar_color = "#4ade80" if pct >= 90 else ("#f7dc88" if pct >= 80 else "#f87171")
            cards_html.append(
                f'<div style="background:rgba(255,255,255,0.03); border:1px solid rgba(247,220,136,0.16); border-radius:10px; padding:10px 12px;">'
                f'<div style="display:flex; justify-content:space-between; align-items:center; font-size:0.84rem; margin-bottom:6px;">'
                f'<strong style="color:#f7f1e3;">{cname}</strong>'
                f'<span style="color:{bar_color}; font-family:monospace; font-weight:700;">{pct:.0f}% ({correct}/{row_sum})</span>'
                f'</div>'
                f'<div style="height:6px; background:rgba(255,255,255,0.08); border-radius:99px; overflow:hidden;">'
                f'<div style="width:{pct:.1f}%; height:100%; background:{bar_color}; border-radius:99px;"></div>'
                f'</div></div>'
            )
            for j, pred_name in enumerate(cls_names):
                if i != j and int(cm_arr[i, j]) > 0:
                    mixups.append((int(cm_arr[i, j]), cname, pred_name))

        st.markdown(
            '<div style="display:grid; grid-template-columns:repeat(auto-fill, minmax(230px, 1fr)); gap:10px; margin-bottom:18px;">'
            + "".join(cards_html) + "</div>",
            unsafe_allow_html=True,
        )

        mixups.sort(reverse=True)
        if mixups:
            st.markdown("### Most Common Mix-Ups")
            st.caption("Visually similar artifacts that the AI occasionally confused with each other:")
            mix_rows = [
                f'<div style="padding:6px 10px; border-bottom:1px solid rgba(247,220,136,0.10); font-size:0.85rem; color:#e9dec8;">'
                f'Actual <b style="color:#f7f1e3;">{real_c}</b> → guessed as <b style="color:#f7dc88;">{pred_c}</b> '
                f'<span style="color:#f87171; font-weight:700;">({cnt} {"time" if cnt == 1 else "times"})</span></div>'
                for cnt, real_c, pred_c in mixups[:6]
            ]
            st.markdown(
                f'<div style="background:rgba(248,113,113,0.06); border:1px solid rgba(248,113,113,0.25); border-radius:12px; padding:6px 10px; margin-bottom:18px;">{"".join(mix_rows)}</div>',
                unsafe_allow_html=True,
            )

        with st.expander("Detailed 24x24 Confusion Matrix (Technical View)", expanded=False):
            st.markdown(
                '<div style="background:rgba(247,220,136,0.08); border:1px solid rgba(247,220,136,0.25); border-radius:10px; padding:10px 14px; margin-bottom:12px; font-size:0.83rem; color:#e9dec8;">'
                '<b>How to read this table:</b> Each <b>row</b> is the actual artifact, and each <b>column</b> is what the AI guessed. '
                '<span style="color:#4ade80; font-weight:700;">Green diagonal cells</span> = correct guesses • '
                '<span style="color:#f87171; font-weight:700;">Red cells</span> = mix-ups • '
                '<span style="color:#776c5b;">Dots (·)</span> = zero mistakes.</div>',
                unsafe_allow_html=True,
            )
            th_cells = "".join(
                f'<th style="position:sticky; top:0; z-index:3; background:#1c140c; color:#f7dc88; padding:8px 6px; font-size:0.72rem; border-bottom:1px solid rgba(247,220,136,0.25); min-width:74px; text-align:center;">{c}</th>'
                for c in cls_names
            )
            body_rows = []
            for i, rname in enumerate(cls_names):
                tds = [
                    f'<td style="position:sticky; left:0; z-index:2; background:#18110a; color:#f7dc88; font-weight:600; font-size:0.76rem; padding:7px 10px; white-space:nowrap; border-right:1px solid rgba(247,220,136,0.25); border-bottom:1px solid rgba(255,255,255,0.05);">{rname}</td>'
                ]
                for j in range(len(cls_names)):
                    v = int(cm_arr[i, j])
                    if i == j:
                        bg, fg, txt_v = ("rgba(74,222,128,0.22)" if v > 0 else "transparent"), "#4ade80", f"<b>{v}</b>"
                    elif v > 0:
                        bg, fg, txt_v = "rgba(248,113,113,0.24)", "#fca5a5", f"<b>{v}</b>"
                    else:
                        bg, fg, txt_v = "transparent", "#574e40", "·"
                    tds.append(f'<td style="background:{bg}; color:{fg}; text-align:center; padding:6px; font-size:0.78rem; border-bottom:1px solid rgba(255,255,255,0.04);">{txt_v}</td>')
                body_rows.append("<tr>" + "".join(tds) + "</tr>")

            st.markdown(
                '<div style="max-height:520px; overflow:auto; border:1px solid rgba(247,220,136,0.22); border-radius:12px; background:#120d08;">'
                '<table style="border-collapse:separate; border-spacing:0; width:100%; font-family:Inter,sans-serif;">'
                '<thead><tr>'
                '<th style="position:sticky; top:0; left:0; z-index:4; background:#23180d; color:#f7f1e3; padding:8px 10px; font-size:0.74rem; text-align:left; border-right:1px solid rgba(247,220,136,0.25); border-bottom:1px solid rgba(247,220,136,0.25); white-space:nowrap;">Actual ↓ / AI Guess →</th>'
                + th_cells + '</tr></thead><tbody>' + "".join(body_rows) + '</tbody></table></div>',
                unsafe_allow_html=True,
            )
    else:
        st.info("Evaluation metrics not found yet in models/confusion_matrix.csv.")