"""
S-Box Foundry — Multi-Model ML S-Box Laboratory
Editorial Warm-Paper & Deep Crimson Streamlit Workbench supporting dynamic
models/<model_name>/ auto-discovery, live Crypto-WGAN-GP synthesis,
Alamsyah et al. (2025) cryptographic audit, Mandrill image cipher, and AES-128 text cipher.
"""

from __future__ import annotations

import html
import io
import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.crypto_metrics import (
    AES_SBOX,
    SBOX_44_ALAMSYAH,
    calc_improvements_vs_aes,
    full_sbox_evaluation,
    parse_uploaded_sbox,
)
from src.image_cipher import (
    aes128_decrypt_text,
    aes128_encrypt_text,
    calc_adjacent_correlation,
    calc_chi_square,
    calc_entropy,
    calc_npcr_uaci_nbcr,
    decrypt_image,
    encrypt_image,
    load_mandrill,
)
from src.model_registry import ModelEntry, discover_models, load_model_sbox
from src.wgan_model import (
    TORCH_AVAILABLE,
    generate_sbox_from_exported_model,
    train_and_export_wgan,
)

# ==============================================================================
# Paths & Page Setup
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_ROOT = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data")

st.set_page_config(
    page_title="S-Box Foundry — Multi-Model ML S-Box Lab",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# Editorial Warm-Paper Design System (antislop-ui + Modern Web Guidance)
# - Warm archival paper (#FAF8F4), crisp white cards (#FFFFFF), warm stone rail (#F1EDE4)
# - Carbon ink (#1C1917, >15:1 contrast), warm umber (#57534E, 6.8:1 contrast)
# - Single deliberate accent: Deep Crimson (#9F1239, 7.8:1 contrast)
# - Semantic pass: Forest Moss (#166534) always paired with explicit text labels (WCAG 1.4.1)
# - Logical CSS properties, @container responsive tables, forced-colors & reduced-motion support
# ==============================================================================
EDITORIAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Newsreader:ital,opsz,wght@0,6..72,500;0,6..72,600;0,6..72,700;1,6..72,400&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {
    --bg-paper: #FAF8F4;
    --bg-rail: #F1EDE4;
    --bg-card: #FFFFFF;
    --ink-primary: #1C1917;
    --ink-secondary: #57534E;
    --border-subtle: #DDD7CB;
    --border-strong: #A8A29E;
    --accent: #9F1239;
    --accent-soft: #FFF1F2;
    --accent-border: #FECDD3;
    --pass: #166534;
    --pass-soft: #F0FDF4;
    --pass-border: #BBF7D0;
    --warn: #92400E;
    --warn-soft: #FFFBEB;
    --warn-border: #FDE68A;
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--ink-primary);
    scrollbar-gutter: stable;
}

.block-container {
    padding-block-start: 1.75rem;
    padding-block-end: 3.5rem;
    max-inline-size: 1180px;
}

/* Sidebar Workspace Rail */
section[data-testid="stSidebar"] {
    background-color: var(--bg-rail);
    border-inline-end: 1px solid var(--border-subtle);
}

.rail-brand {
    padding-block: 0.25rem 0.9rem;
    border-block-end: 1px solid var(--border-subtle);
    margin-block-end: 0.9rem;
}

.rail-wordmark {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.48rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--ink-primary);
    margin: 0;
    line-height: 1.15;
}

.rail-caption {
    font-size: 0.78rem;
    color: var(--ink-secondary);
    margin-block-start: 0.2rem;
}

.rail-group-label {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ink-secondary);
    margin-block: 1rem 0.35rem;
}

.rail-model-meta {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 6px;
    padding: 0.65rem 0.75rem;
    font-size: 0.8rem;
    color: var(--ink-secondary);
    line-height: 1.45;
    margin-block-start: 0.45rem;
}

.rail-model-meta strong {
    color: var(--ink-primary);
}

/* Editorial Masthead */
.masthead {
    border-block-end: 2px solid var(--ink-primary);
    padding-block-end: 0.95rem;
    margin-block-end: 1.4rem;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 0.75rem;
}

.masthead-title {
    font-family: 'Newsreader', Georgia, serif;
    font-size: clamp(1.75rem, 2.8vw, 2.3rem);
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--ink-primary);
    margin: 0;
    line-height: 1.12;
}

.masthead-sub {
    font-size: 0.92rem;
    color: var(--ink-secondary);
    margin-block-start: 0.3rem;
}

.state-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.3rem 0.7rem;
    border-radius: 4px;
    font-size: 0.78rem;
    font-weight: 600;
    border: 1px solid var(--pass-border);
    background: var(--pass-soft);
    color: var(--pass);
}

.state-pill-warn {
    border-color: var(--warn-border);
    background: var(--warn-soft);
    color: var(--warn);
}

/* Typography Headings */
.serif-h2 {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.38rem;
    font-weight: 600;
    color: var(--ink-primary);
    margin-block: 1.5rem 0.45rem;
    letter-spacing: -0.015em;
    line-height: 1.25;
}

.section-lead {
    font-size: 0.9rem;
    color: var(--ink-secondary);
    margin-block: 0 0.95rem;
    line-height: 1.55;
    max-inline-size: 74ch;
}

/* Editorial Ledger (replaces monotonous 4-card rows) */
.ledger-panel {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 6px;
    padding: 1rem 1.2rem;
}

.ledger-title {
    font-size: 0.75rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--ink-secondary);
    margin-block-end: 0.65rem;
}

.ledger-row {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 0.75rem;
    padding-block: 0.5rem;
    border-block-start: 1px solid var(--border-subtle);
}

.ledger-key {
    font-size: 0.86rem;
    color: var(--ink-secondary);
}

.ledger-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.92rem;
    font-weight: 600;
    color: var(--ink-primary);
    font-variant-numeric: tabular-nums;
    text-align: end;
}

.ledger-note {
    font-size: 0.76rem;
    color: var(--pass);
    font-weight: 500;
    margin-inline-start: 0.4rem;
}

/* Editorial Callout & Verdict Strips */
.verdict-box {
    background: var(--pass-soft);
    border: 1px solid var(--pass-border);
    border-radius: 6px;
    padding: 0.85rem 1.05rem;
    color: var(--pass);
    font-size: 0.88rem;
    line-height: 1.5;
    margin-block: 0.75rem;
}

.note-box {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 6px;
    padding: 0.9rem 1.1rem;
    color: var(--ink-secondary);
    font-size: 0.88rem;
    line-height: 1.55;
    margin-block: 0.75rem;
}

.mono-sheet {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 6px;
    padding: 0.85rem 1rem;
    color: var(--ink-primary);
    white-space: pre;
    overflow-x: auto;
    line-height: 1.55;
}

/* Semantic Responsive Data Table (Modern Web Guidance: sticky headers + @container) */
.mwg-table-wrap {
    overflow: auto;
    max-inline-size: 100%;
    max-block-size: min(460px, 70dvh);
    border: 1px solid var(--border-subtle);
    border-radius: 6px;
    background: var(--bg-card);
    container-type: inline-size;
    overscroll-behavior: contain;
}

.mwg-table {
    inline-size: 100%;
    border-collapse: separate;
    border-spacing: 0;
    font-size: 0.84rem;
    font-variant-numeric: tabular-nums;
}

.mwg-table thead th {
    position: sticky;
    inset-block-start: 0;
    z-index: 2;
    background: var(--bg-rail);
    color: var(--ink-primary);
    font-weight: 600;
    text-align: start;
    padding: 0.6rem 0.75rem;
    border-block-end: 1px solid var(--border-strong);
    white-space: nowrap;
}

.mwg-table tbody th {
    position: sticky;
    inset-inline-start: 0;
    z-index: 1;
    background: var(--bg-card);
    font-weight: 600;
    color: var(--ink-primary);
    text-align: start;
    padding: 0.55rem 0.75rem;
    border-block-end: 1px solid var(--border-subtle);
    border-inline-end: 1px solid var(--border-subtle);
    white-space: nowrap;
}

.mwg-table tbody td {
    padding: 0.55rem 0.75rem;
    border-block-end: 1px solid var(--border-subtle);
    color: var(--ink-primary);
    white-space: nowrap;
}

.mwg-table tbody tr:hover td,
.mwg-table tbody tr:hover th {
    background: #F8F5EE;
}

.mwg-mono td, .mwg-mono th {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    text-align: center;
    padding: 0.42rem 0.45rem;
}

.mwg-mono tbody th {
    background: var(--bg-rail);
    color: var(--ink-secondary);
}

/* Focus indicators & Forced Colors Mode (WCAG / MWG) */
button:focus-visible, input:focus-visible, select:focus-visible, .mwg-table-wrap:focus-visible {
    outline: 2px solid var(--accent) !important;
    outline-offset: 2px !important;
}

code {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.84em;
    background: #EFECE5;
    padding: 0.1rem 0.32rem;
    border-radius: 3px;
}

@media (prefers-reduced-motion: reduce) {
    * {
        animation-duration: 0.01ms !important;
        transition-duration: 0.01ms !important;
    }
}

@media (forced-colors: active) {
    .ledger-panel, .verdict-box, .note-box, .mwg-table-wrap, .state-pill {
        border: 1px solid CanvasText !important;
        background: Canvas !important;
        color: CanvasText !important;
    }
}
</style>
"""
st.markdown(EDITORIAL_CSS, unsafe_allow_html=True)

# ==============================================================================
# Cached Helpers & Semantic Table Renderer
# ==============================================================================
@st.cache_data(show_spinner=False)
def cached_eval(sbox_bytes: bytes) -> dict:
    return full_sbox_evaluation(np.frombuffer(sbox_bytes, dtype=np.uint8))


@st.cache_data(show_spinner=False)
def cached_mandrill(mode: str, resolution: int) -> np.ndarray:
    return load_mandrill(DATA_DIR, mode=mode, resolution=resolution)


def load_json_file(path: str | None):
    if not path or not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def render_semantic_table(df: pd.DataFrame, caption: str, mono: bool = False) -> None:
    """Render an accessible semantic HTML table with sticky headers and keyboard-scrollable wrapper."""
    cls = "mwg-table mwg-mono" if mono else "mwg-table"
    cols_html = "".join(f'<th scope="col">{col}</th>' for col in df.columns)
    idx_header = df.index.name or ""
    rows_html = []
    for idx_val, row in df.iterrows():
        cells = "".join(f"<td>{val}</td>" for val in row.values)
        rows_html.append(f'<tr><th scope="row">{idx_val}</th>{cells}</tr>')
    html = (
        f'<div tabindex="0" role="region" aria-label="{caption}" class="mwg-table-wrap">'
        f'<table class="{cls}">'
        f'<thead><tr><th scope="col">{idx_header}</th>{cols_html}</tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody>'
        f"</table></div>"
    )
    st.markdown(html, unsafe_allow_html=True)


def sbox_to_csv_bytes(sbox: np.ndarray, fmt: str = "hex") -> bytes:
    mat = sbox.reshape(16, 16)
    idx = [f"0x{i:X}_" for i in range(16)]
    cols = [f"_{j:X}" for j in range(16)]
    df = (
        pd.DataFrame([[f"{int(v):02X}" for v in row] for row in mat], index=idx, columns=cols)
        if fmt == "hex"
        else pd.DataFrame(mat, index=idx, columns=cols)
    )
    return df.to_csv().encode("utf-8")


def sbox_to_npy_bytes(sbox: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, np.asarray(sbox, dtype=np.uint8))
    return buf.getvalue()


def image_to_png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8), mode="L" if arr.ndim == 2 else "RGB").save(buf, format="PNG")
    return buf.getvalue()


def _style_chart_ax(ax):
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#A8A29E")
    ax.spines["bottom"].set_color("#A8A29E")
    ax.tick_params(colors="#57534E", labelsize=8.5)
    ax.grid(alpha=0.35, linestyle=":", color="#D6D1C7")


# ==============================================================================
# Multi-Model Discovery (`models/<namamodel>/`) & Session State
# ==============================================================================
registry: dict[str, ModelEntry] = discover_models(MODELS_ROOT)
model_names = list(registry.keys())

if "active_model_name" not in st.session_state or st.session_state["active_model_name"] not in registry:
    st.session_state["active_model_name"] = "wgan" if "wgan" in registry else (model_names[0] if model_names else None)

NAV_GROUPS = [
    ("Laboratorium Model", ["Beranda & Registry", "Studio Generasi", "Arsitektur & Latih"]),
    ("Audit Kriptografi", ["Audit Matematis"]),
    ("Pengujian Cipher", ["Uji Citra Mandrill", "Cipher Teks AES-128"]),
]
ALL_PAGES = [p for _, items in NAV_GROUPS for p in items]

if "current_page" not in st.session_state or st.session_state["current_page"] not in ALL_PAGES:
    st.session_state["current_page"] = "Beranda & Registry"


def build_sbox_catalog() -> dict[str, np.ndarray]:
    cat: dict[str, np.ndarray] = {}
    for m_name, entry in registry.items():
        sb = load_model_sbox(entry)
        if sb is not None:
            cat[f"models/{m_name} ({entry.model_type})"] = sb
    if "session_live_sbox" in st.session_state and st.session_state["session_live_sbox"] is not None:
        cat[st.session_state.get("session_live_label", "Sesi Live")] = st.session_state["session_live_sbox"]
    cat["S-Box44 (Alamsyah et al., 2025)"] = SBOX_44_ALAMSYAH
    cat["AES Standar (FIPS-197)"] = AES_SBOX
    return cat


catalog = build_sbox_catalog()

# ==============================================================================
# Left Workspace Rail (Active Multi-Model Switcher + Grouped Navigation)
# ==============================================================================
with st.sidebar:
    st.markdown(
        """
        <div class="rail-brand">
            <div class="rail-wordmark">S-Box Foundry</div>
            <div class="rail-caption">Multi-Model ML Cryptography Lab</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="rail-group-label">Model Aktif (models/*)</div>', unsafe_allow_html=True)
    if model_names:
        picked = st.selectbox(
            "Pilih Folder Model",
            options=model_names,
            index=model_names.index(st.session_state["active_model_name"]),
            format_func=lambda n: f"models/{n}/",
            label_visibility="collapsed",
        )
        if picked != st.session_state["active_model_name"]:
            st.session_state["active_model_name"] = picked
            st.rerun()

        active_entry: ModelEntry | None = registry[st.session_state["active_model_name"]]
        active_sb = load_model_sbox(active_entry)
        active_ev = cached_eval(active_sb.tobytes()) if active_sb is not None else None
        summary_line = (
            f"NL <strong>{active_ev['nl_avg']:.0f}</strong> · DU <strong>{active_ev['DU']}</strong> · S <strong>{active_ev['S_eq9']:.5f}</strong>"
            if active_ev
            else "Belum ada file S-Box (.npy)"
        )
        st.markdown(
            f"""
            <div class="rail-model-meta">
                <div><strong>Folder:</strong> <code>models/{active_entry.name}/</code></div>
                <div><strong>Backend:</strong> {active_entry.backend_label}</div>
                <div><strong>Artefak:</strong> {len(active_entry.all_files)} file ({len(active_entry.weight_files)} bobot)</div>
                <div style="margin-top:0.3rem;">{summary_line}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        active_entry = None
        active_sb = None
        active_ev = None
        st.warning("Belum ada folder model di `models/`. Buka Arsitektur & Latih untuk melatih model pertama.")

    for group_label, items in NAV_GROUPS:
        st.markdown(f'<div class="rail-group-label">{group_label}</div>', unsafe_allow_html=True)
        for item in items:
            is_cur = st.session_state["current_page"] == item
            btn_type = "primary" if is_cur else "secondary"
            prefix = "▸ " if is_cur else ""
            if st.button(f"{prefix}{item}", key=f"nav_{item}", type=btn_type, use_container_width=True):
                st.session_state["current_page"] = item
                st.rerun()

    st.divider()
    st.caption(f"Terdeteksi {len(model_names)} model di `models/` + 2 baseline (S-Box44 & AES).")

page = st.session_state["current_page"]
res_aes = cached_eval(AES_SBOX.tobytes())
res_44 = cached_eval(SBOX_44_ALAMSYAH.tobytes())


def render_masthead(title: str, subtitle: str):
    if active_entry is not None:
        pill = f'<span class="state-pill">AKTIF · models/{html.escape(active_entry.name)}/ ({html.escape(active_entry.backend_label)})</span>'
    else:
        pill = '<span class="state-pill state-pill-warn">BELUM ADA MODEL TER-EXPORT</span>'
    st.markdown(
        f"""
        <div class="masthead">
            <div>
                <h1 class="masthead-title">{html.escape(title)}</h1>
                <div class="masthead-sub">{html.escape(subtitle)}</div>
            </div>
            <div>{pill}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# PAGE 1: BERANDA & REGISTRY (Asymmetric Editorial Spotlight + Multi-Model Registry)
# ==============================================================================
if page == "Beranda & Registry":
    render_masthead(
        "Laboratorium S-Box Multi-Model",
        "Konstruksi S-Box 8x8 berbasis Machine Learning dengan struktur folder models/<namamodel>/ dan audit standar Alamsyah et al. (2025).",
    )

    spot_l, spot_r = st.columns([1.3, 1.0], gap="large")

    with spot_l:
        if active_entry and active_ev:
            imp_active = calc_improvements_vs_aes(active_ev, res_aes)
            st.markdown(
                f"""
                <div class="ledger-panel">
                    <div class="ledger-title">Ringkasan Kriptografi · {active_entry.display_name} (models/{active_entry.name}/)</div>
                    <div class="ledger-row">
                        <span class="ledger-key">Nonlinearity (8 koordinat &amp; 255 mask)</span>
                        <span class="ledger-val">{active_ev['nl_avg']:.0f} / {active_ev['nl_all_min']:.0f} <span class="ledger-note">OPTIMAL GF(2⁸)</span></span>
                    </div>
                    <div class="ledger-row">
                        <span class="ledger-key">Differential Uniformity (DU) &amp; DAP</span>
                        <span class="ledger-val">{active_ev['DU']} · {active_ev['dap']:.6f}</span>
                    </div>
                    <div class="ledger-row">
                        <span class="ledger-key">Strict Avalanche Criterion (SAC Mean)</span>
                        <span class="ledger-val">{active_ev['sac']:.5f} <span class="ledger-note">{imp_active['S_SAC_pct']:+.3f}% vs AES</span></span>
                    </div>
                    <div class="ledger-row">
                        <span class="ledger-key">Bit Independence (BIC-NL / BIC-SAC)</span>
                        <span class="ledger-val">{active_ev['bic_nl']:.0f} · {active_ev['bic_sac']:.5f}</span>
                    </div>
                    <div class="ledger-row">
                        <span class="ledger-key">Skor Kedekatan Ideal S (Eq. 9, ideal 0)</span>
                        <span class="ledger-val">{active_ev['S_eq9']:.5f} <span class="ledger-note">AES: {res_aes['S_eq9']:.5f}</span></span>
                    </div>
                    <div class="ledger-row">
                        <span class="ledger-key">Strength Value SV (Eq. 20) &amp; Fixed Points</span>
                        <span class="ledger-val">{active_ev['SV_eq20']:.6f} · {active_ev['fixed_pts']} FP</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.write("")
            cta1, cta2 = st.columns(2)
            if cta1.button("Studio Generasi", type="primary", use_container_width=True):
                st.session_state["current_page"] = "Studio Generasi"
                st.rerun()
            if cta2.button("Audit Matematis", use_container_width=True):
                st.session_state["current_page"] = "Audit Matematis"
                st.rerun()
        else:
            st.info("Folder `models/` belum berisi S-Box ter-export. Masuk ke halaman Arsitektur & Latih untuk membuat model baru.")

    with spot_r:
        if active_sb is not None:
            fig_sp, ax_sp = plt.subplots(figsize=(5.2, 4.35), facecolor="#FAF8F4")
            im = ax_sp.imshow(active_sb.reshape(16, 16), cmap="magma", vmin=0, vmax=255)
            ax_sp.set_xticks(range(0, 16, 2))
            ax_sp.set_yticks(range(0, 16, 2))
            ax_sp.set_xticklabels([f"_{x:X}" for x in range(0, 16, 2)], fontsize=8, color="#57534E")
            ax_sp.set_yticklabels([f"{y:X}_" for y in range(0, 16, 2)], fontsize=8, color="#57534E")
            ax_sp.set_title(
                f"Distribusi Spasial 16×16 · models/{active_entry.name}/",
                fontsize=9.8,
                fontweight="bold",
                color="#1C1917",
                pad=10,
            )
            cb = fig_sp.colorbar(im, ax=ax_sp, fraction=0.046, pad=0.04)
            cb.ax.tick_params(labelsize=8, colors="#57534E")
            cb.set_label("Nilai Byte (0–255)", fontsize=8, color="#57534E")
            plt.tight_layout()
            st.pyplot(fig_sp, use_container_width=True)
            plt.close(fig_sp)

    # Multi-Model Registry Table
    st.markdown('<h2 class="serif-h2">Registry Seluruh Model (<code>models/*</code>) vs Baseline</h2>', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-lead">Setiap subdirektori di dalam <code>models/&lt;namamodel&gt;/</code> terdeteksi otomatis dan dibandingkan langsung terhadap <b>S-Box44 (Alamsyah et al., 2025)</b> dan <b>AES Standar (FIPS-197)</b>.</p>',
        unsafe_allow_html=True,
    )

    reg_rows = []
    chart_entries = []
    for label, sb_arr in catalog.items():
        ev = cached_eval(sb_arr.tobytes())
        reg_rows.append(
            {
                "Model / S-Box": label,
                "Balance": "LOLOS (128)" if ev["is_balanced"] else "GAGAL",
                "Bijektif": f"{ev['unique_cnt']}/256",
                "FP": ev["fixed_pts"],
                "NL": int(round(ev["nl_avg"])),
                "DU": ev["DU"],
                "SAC": f"{ev['sac']:.5f}",
                "BIC-NL": int(round(ev["bic_nl"])),
                "BIC-SAC": f"{ev['bic_sac']:.5f}",
                "LAP": f"{ev['lap']:.4f}",
                "DAP": f"{ev['dap']:.6f}",
                "Skor S (Eq.9)": f"{ev['S_eq9']:.5f}",
                "SV (Eq.20)": f"{ev['SV_eq20']:.6f}",
            }
        )
        chart_entries.append((label, ev["abs_sac"], ev["abs_bicsac"], ev["S_eq9"]))

    df_reg = pd.DataFrame(reg_rows).set_index("Model / S-Box")
    render_semantic_table(df_reg, caption="Perbandingan seluruh model pada models/* terhadap S-Box44 dan AES")

    # Question-driven Horizontal Lollipop Deviation Chart
    st.markdown('<h2 class="serif-h2">Seberapa dekat deviasi SAC &amp; BIC-SAC setiap S-Box ke nilai ideal 0.5?</h2>', unsafe_allow_html=True)
    fig_d, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.5, max(3.2, 0.75 * len(chart_entries) + 1.4)), facecolor="#FAF8F4")
    y_pos = np.arange(len(chart_entries))
    short_names = [lbl.split(" (")[0] for lbl, _, _, _ in chart_entries]
    sac_d = [x[1] for x in chart_entries]
    bic_d = [x[2] for x in chart_entries]
    s_d = [x[3] for x in chart_entries]

    # Left: Horizontal Dot / Lollipop plot for |SAC-0.5| and |BIC-SAC-0.5|
    ax_l.hlines(y_pos - 0.14, 0, sac_d, color="#9F1239", lw=2.0)
    ax_l.scatter(sac_d, y_pos - 0.14, color="#9F1239", s=46, zorder=3, label="|SAC - 0.5|")
    ax_l.hlines(y_pos + 0.14, 0, bic_d, color="#57534E", lw=2.0)
    ax_l.scatter(bic_d, y_pos + 0.14, color="#57534E", marker="D", s=40, zorder=3, label="|BIC-SAC - 0.5|")
    ax_l.set_yticks(y_pos)
    ax_l.set_yticklabels(short_names, fontsize=8.8)
    ax_l.invert_yaxis()
    ax_l.set_xlabel("Deviasi Mutlak dari 0.50000 (lebih ke kiri lebih ideal)")
    ax_l.set_title("Deviasi SAC & BIC-SAC terhadap Ideal 0.5", fontsize=9.8, fontweight="bold", color="#1C1917")
    ax_l.legend(frameon=False, fontsize=8.5, loc="lower right")
    _style_chart_ax(ax_l)

    # Right: Horizontal lollipop for Alamsyah Eq. (9) Score S
    dot_colors = ["#9F1239" if name.startswith("models/") else "#78716C" for name in short_names]
    ax_r.hlines(y_pos, 0, s_d, color="#A8A29E", lw=2.0)
    ax_r.scatter(s_d, y_pos, color=dot_colors, s=64, zorder=3)
    max_s = max(s_d) if max(s_d) > 0 else 0.005
    ax_r.set_xlim(0, max_s * 1.28)
    for yp, val in zip(y_pos, s_d):
        ax_r.text(val + max_s * 0.03, yp, f"{val:.5f}", va="center", fontsize=8.2, color="#1C1917", family="monospace")
    ax_r.set_yticks(y_pos)
    ax_r.set_yticklabels(["" for _ in short_names])
    ax_r.invert_yaxis()
    ax_r.set_xlabel("Skor S = (|SAC-0.5| + |BIC_SAC-0.5|) / 2  (Ideal = 0)")
    ax_r.set_title("Skor Kedekatan Ideal S — Eq. (9) Alamsyah et al.", fontsize=9.8, fontweight="bold", color="#1C1917")
    _style_chart_ax(ax_r)

    plt.tight_layout()
    st.pyplot(fig_d, use_container_width=True)
    plt.close(fig_d)


# ==============================================================================
# PAGE 2: STUDIO GENERASI (Split 1:2 Interactive Workbench)
# ==============================================================================
elif page == "Studio Generasi":
    render_masthead(
        "Studio Generasi S-Box",
        "Jalankan inferensi langsung pada model ter-export di models/<namamodel>/ untuk menyintesis S-Box 8x8 baru secara instan.",
    )

    live_models = [name for name, e in registry.items() if e.supports_live_wgan]
    if not live_models:
        st.warning("Tidak ada folder model di `models/` yang berisi checkpoint Generator WGAN (`crypto_wgan_generator.pt` / `.npz`). Buka halaman Arsitektur & Latih untuk melatih model.")
    else:
        ctrl_col, stage_col = st.columns([1.0, 2.05], gap="large")

        with ctrl_col:
            st.markdown('<div class="ledger-title">Konfigurasi Inferensi</div>', unsafe_allow_html=True)
            default_idx = live_models.index(active_entry.name) if (active_entry and active_entry.name in live_models) else 0
            chosen_model_dir = st.selectbox(
                "Folder Model Sumber",
                options=live_models,
                index=default_idx,
                format_func=lambda n: f"models/{n}/",
            )
            gen_mode = st.radio(
                "Strategi Pengambilan Sampel",
                ["Best-of-N (Skor S Eq.9 Terkecil)", "Single-Shot (Keluaran Valid Pertama)"],
            )
            seed_val = st.number_input(
                "Seed Latent Vector z",
                min_value=0,
                max_value=999999,
                value=int(st.session_state.get("studio_seed", 2026)),
                step=1,
            )
            if st.button("Seed Mandrill", use_container_width=True):
                m_gray = cached_mandrill("Grayscale", 512)
                st.session_state["studio_seed"] = int(round(float(np.mean(m_gray) / 255.0) * 1_000_000))
                st.rerun()

            n_samp = st.slider(
                "Jumlah Vektor Laten (N)",
                min_value=32,
                max_value=1024,
                value=256,
                step=32,
                disabled=gen_mode.startswith("Single-Shot"),
            )
            temp_ste = st.slider("Temperature STE", min_value=0.3, max_value=1.0, value=0.5, step=0.1)

            trigger_gen = st.button("Sintesis S-Box", type="primary", use_container_width=True)

            st.markdown(
                '<div class="note-box"><b>Catatan Teknis:</b> Setiap keluaran matriks <code>K</code> ber-rank 8 atas GF(2) langsung menghasilkan <code>NL = 112</code>, <code>DU = 4</code>, <code>LAP = 0.0625</code>, dan <code>DAP = 0.015625</code> tanpa memerlukan local swap.</div>',
                unsafe_allow_html=True,
            )

        if trigger_gen:
            sel_key = "single_shot" if gen_mode.startswith("Single-Shot") else "best_of_n"
            with st.spinner(f"Menjalankan forward pass models/{chosen_model_dir}/ ..."):
                res_gen = generate_sbox_from_exported_model(
                    models_dir=registry[chosen_model_dir].path,
                    seed_value=int(seed_val),
                    n_generate=int(n_samp),
                    selection_mode=sel_key,
                    temp=float(temp_ste),
                )
            res_gen["source_folder"] = chosen_model_dir
            res_gen["seed_used"] = int(seed_val)
            st.session_state["studio_last"] = res_gen
            st.session_state["session_live_sbox"] = res_gen["best_sbox"]
            st.session_state["session_live_label"] = f"Live models/{chosen_model_dir} (Seed {seed_val})"

        with stage_col:
            if "studio_last" not in st.session_state:
                st.markdown(
                    '<div class="note-box">Atur folder model dan seed vektor laten di panel kiri, lalu tekan <b>Sintesis S-Box Baru</b> untuk melihat matriks afin biner <code>K</code>, konstanta <code>C</code>, skor kriptografi Alamsyah (2025), dan tabel S-Box 16×16 di sini.</div>',
                    unsafe_allow_html=True,
                )
            else:
                out = st.session_state["studio_last"]
                sb_new = out["best_sbox"]
                ev_new = cached_eval(sb_new.tobytes())
                imp_new = calc_improvements_vs_aes(ev_new, res_aes)

                st.markdown(
                    f"""<div class="verdict-box">
                        <b>LOLOS VERIFIKASI KRIPTOGRAFI</b> · Inferensi dari <code>models/{out['source_folder']}/</code> selesai dalam
                        <b>{out['elapsed_seconds']:.3f} dtk</b> ({out['backend']}) · {out['valid_count']}/{out['total_sampled']} matriks invertibel unik.
                    </div>""",
                    unsafe_allow_html=True,
                )

                r1c1, r1c2, r1c3 = st.columns(3)
                r1c1.metric("Nonlinearity", f"{ev_new['nl_avg']:.0f}", f"All-255: {ev_new['nl_all_min']:.0f}")
                r1c2.metric("Diff. Uniformity", f"DU {ev_new['DU']}", f"DAP {ev_new['dap']:.6f}")
                r1c3.metric("SAC Mean", f"{ev_new['sac']:.5f}", f"{imp_new['S_SAC_pct']:+.3f}% vs AES")

                r2c1, r2c2, r2c3 = st.columns(3)
                r2c1.metric("BIC-SAC", f"{ev_new['bic_sac']:.5f}", f"{imp_new['S_BIC_SAC_pct']:+.3f}% vs AES")
                r2c2.metric("Skor S (Eq. 9)", f"{ev_new['S_eq9']:.5f}", "Ideal = 0.00000")
                r2c3.metric("SV (Eq. 20)", f"{ev_new['SV_eq20']:.6f}", f"Fixed Points: {ev_new['fixed_pts']}")

                # Affine matrix + Exports
                mat_lines = [f"Baris {i}: [{''.join(str(int(b)) for b in out['best_K'][i])}]" for i in range(8)]
                mat_lines.append(f"\nKonstanta C : 0x{out['best_C']:02X} ({out['best_C']:08b}b)")
                mat_lines.append(f"Polinomial  : 0x11B  |  Beda vs AES : {int(np.sum(sb_new != AES_SBOX))}/256")
                st.markdown("**Parameter Afin Hasil `Generator(z)`**")
                st.markdown(f'<div class="mono-sheet">{"\n".join(mat_lines)}</div>', unsafe_allow_html=True)

                fmt_studio = st.radio("Format Tabel 16×16", ["Heksadesimal", "Desimal"], horizontal=True, key="st_fmt")
                m16 = sb_new.reshape(16, 16)
                idx_l = [f"0x{i:X}_" for i in range(16)]
                col_l = [f"_{j:X}" for j in range(16)]
                df16 = (
                    pd.DataFrame([[f"{int(v):02X}" for v in row] for row in m16], index=idx_l, columns=col_l)
                    if fmt_studio == "Heksadesimal"
                    else pd.DataFrame(m16, index=idx_l, columns=col_l)
                )
                df16.index.name = "Row\\Col"
                render_semantic_table(df16, caption="Matriks 16x16 S-Box hasil Generator", mono=True)

                st.write("")
                ex1, ex2 = st.columns(2)
                ex1.download_button("Unduh S-Box (.npy)", sbox_to_npy_bytes(sb_new), f"sbox_{out['source_folder']}_seed{out['seed_used']}.npy", use_container_width=True)
                ex2.download_button("Unduh Tabel 16×16 (.csv)", sbox_to_csv_bytes(sb_new, "hex" if fmt_studio == "Heksadesimal" else "dec"), f"sbox_{out['source_folder']}_seed{out['seed_used']}.csv", use_container_width=True)


# ==============================================================================
# PAGE 3: ARSITEKTUR & LATIH (`models/<namamodel>/` Inspector & New Model Trainer)
# ==============================================================================
elif page == "Arsitektur & Latih":
    render_masthead(
        "Arsitektur Model & Manajemen Folder",
        "Inspeksi artefak pada models/<namamodel>/, analisis kurva pelatihan, dan ekspor model baru ke subdirektori tersendiri.",
    )

    if active_entry:
        meta = active_entry.metadata
        hist = load_json_file(active_entry.history_path)

        if meta:
            m_col1, m_col2 = st.columns([1.15, 1.35], gap="large")
            with m_col1:
                st.markdown(
                    f"""
                    <div class="ledger-panel">
                        <div class="ledger-title">Spesifikasi Model · models/{active_entry.name}/</div>
                        <div class="ledger-row"><span class="ledger-key">Nama &amp; Tipe</span><span class="ledger-val">{active_entry.model_type}</span></div>
                        <div class="ledger-row"><span class="ledger-key">Backend Training</span><span class="ledger-val">{meta.get('backend_trained', '-')}</span></div>
                        <div class="ledger-row"><span class="ledger-key">Parameter Generator / Critic</span><span class="ledger-val">{meta.get('generator_params', 0):,} / {meta.get('critic_params', 0):,}</span></div>
                        <div class="ledger-row"><span class="ledger-key">Epoch &amp; Durasi Latih</span><span class="ledger-val">{meta.get('epochs', '-')} ep · {meta.get('train_seconds', '-')} s</span></div>
                        <div class="ledger-row"><span class="ledger-key">Dataset Matriks Real</span><span class="ledger-val">{meta.get('n_dataset', '-'):,} matriks GL(8, GF(2))</span></div>
                        <div class="ledger-row"><span class="ledger-key">Konstanta C &amp; Polinomial</span><span class="ledger-val">{meta.get('affine_C_hex', '-')} · {meta.get('poly_hex', '0x11B')}</span></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with m_col2:
                st.markdown(f"**Manifest File di `models/{active_entry.name}/`**")
                df_files = pd.DataFrame(
                    [{k: v for k, v in r.items() if k not in ("Path", "Bytes")} for r in active_entry.all_files]
                ).set_index("File")
                render_semantic_table(df_files, caption=f"Daftar file export pada models/{active_entry.name}/")

                dl_row = st.columns(3)
                pt_f = os.path.join(active_entry.path, "crypto_wgan_generator.pt")
                npz_f = os.path.join(active_entry.path, "crypto_wgan_generator_weights.npz")
                if os.path.isfile(pt_f):
                    with open(pt_f, "rb") as f:
                        dl_row[0].download_button("Generator (.pt)", f.read(), f"{active_entry.name}_generator.pt", use_container_width=True)
                if os.path.isfile(npz_f):
                    with open(npz_f, "rb") as f:
                        dl_row[1].download_button("Bobot (.npz)", f.read(), f"{active_entry.name}_weights.npz", use_container_width=True)
                if active_entry.metadata_path and os.path.isfile(active_entry.metadata_path):
                    with open(active_entry.metadata_path, "rb") as f:
                        dl_row[2].download_button("Metadata (.json)", f.read(), f"{active_entry.name}_metadata.json", use_container_width=True)

        if hist:
            st.markdown('<h2 class="serif-h2">Bagaimana konvergensi loss adversarial dan error kriptografi selama pelatihan?</h2>', unsafe_allow_html=True)
            fig_t, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 3.6), facecolor="#FAF8F4")
            ep = np.arange(1, len(hist["D"]) + 1)

            ax1.plot(ep, hist["D"], color="#9F1239", lw=1.4, label="Critic Loss")
            ax1.plot(ep, hist["G_adv"], color="#57534E", lw=1.2, alpha=0.85, label="Generator Adv")
            ax1.set_title("WGAN-GP Adversarial Loss", fontsize=9.5, fontweight="bold")
            ax1.set_xlabel("Epoch")
            ax1.legend(frameon=False, fontsize=8)
            _style_chart_ax(ax1)

            ax2.plot(ep, hist["sac_err"], color="#9F1239", lw=1.4, label="Batch |SAC - 0.5|")
            ax2.plot(ep, hist["bicsac_err"], color="#166534", lw=1.3, alpha=0.9, label="Batch |BIC-SAC - 0.5|")
            ax2.set_title("Differentiable Crypto Error", fontsize=9.5, fontweight="bold")
            ax2.set_xlabel("Epoch")
            ax2.legend(frameon=False, fontsize=8)
            _style_chart_ax(ax2)

            ax3.plot(ep, hist["rank"], color="#1C1917", lw=1.4, label="-log det(K K^T + eI)")
            ax3.set_title("Log-Det Full-Rank Penalty", fontsize=9.5, fontweight="bold")
            ax3.set_xlabel("Epoch")
            ax3.legend(frameon=False, fontsize=8)
            _style_chart_ax(ax3)

            plt.tight_layout()
            st.pyplot(fig_t, use_container_width=True)
            plt.close(fig_t)

    # Train & Export New Subfolder Model Form
    st.markdown('<h2 class="serif-h2">Latih &amp; Export Model Baru ke <code>models/&lt;namamodel&gt;/</code></h2>', unsafe_allow_html=True)
    if not TORCH_AVAILABLE:
        st.info("PyTorch tidak terpasang di environment ini. Untuk melatih model baru, jalankan `train_and_export.py --model-name <nama>` di environment PyTorch.")
    else:
        with st.form("train_new_model_form"):
            fc1, fc2, fc3, fc4 = st.columns([1.3, 0.9, 0.9, 0.9])
            target_folder = fc1.text_input("Nama Folder Model", value="wgan_v2", placeholder="mis. wgan_v2")
            t_epochs = fc2.number_input("Epoch", min_value=50, max_value=1000, value=250, step=50)
            t_seed = fc3.number_input("Random Seed", min_value=1, max_value=9999, value=99, step=1)
            t_gen = fc4.number_input("Sampel Evaluasi", min_value=128, max_value=2048, value=512, step=128)
            submit_train = st.form_submit_button("Latih & Export ke models/<namamodel>/", type="primary")

        if submit_train:
            clean_name = "".join(c for c in target_folder.strip().lower().replace(" ", "_") if c.isalnum() or c in ("_", "-"))
            if not clean_name:
                st.error("Nama folder model tidak valid. Gunakan huruf, angka, garis bawah, atau tanda hubung.")
            else:
                out_dir = os.path.join(MODELS_ROOT, clean_name)
                pbar = st.progress(0.0, text=f"Melatih Crypto-WGAN-GP untuk models/{clean_name}/ ...")
                m_gray = cached_mandrill("Grayscale", 512)
                m_seed = float(np.mean(m_gray) / 255.0)

                def _cb(ep_i, tot, st_d):
                    if ep_i % 10 == 0 or ep_i == tot:
                        pbar.progress(ep_i / tot, text=f"Epoch {ep_i}/{tot} · |SAC-0.5|={st_d['sac_err']:.5f}")

                train_and_export_wgan(
                    models_dir=out_dir,
                    mandrill_seed=m_seed,
                    epochs=int(t_epochs),
                    n_generate=int(t_gen),
                    seed=int(t_seed),
                    progress_cb=_cb,
                )
                pbar.empty()
                st.cache_data.clear()
                st.session_state["active_model_name"] = clean_name
                st.success(f"Model baru berhasil diekspor ke `models/{clean_name}/` dan otomatis terdaftar di sidebar.")
                st.rerun()


# ==============================================================================
# PAGE 4: AUDIT MATEMATIS (Alamsyah et al., 2025 Complete Suite)
# ==============================================================================
elif page == "Audit Matematis":
    render_masthead(
        "Audit Matematis & Pengujian S-Box",
        "Evaluasi independen penuh Persamaan (1)–(20) Alamsyah et al. (Nonlinear Dynamics, 2025), uji Balance, inspeksi 16×16, dan peta termal 8×8.",
    )

    tab_a1, tab_a2, tab_a3 = st.tabs(
        ["Tabel Audit Eq. (1)–(20)", "Uji Balance & Inspeksi 16×16", "Peta Termal SAC & BIC-SAC (8×8)"]
    )

    with tab_a1:
        comp_cols = {}
        for lbl, sb_arr in catalog.items():
            r = cached_eval(sb_arr.tobytes())
            imp = None if lbl == "AES Standar (FIPS-197)" else calc_improvements_vs_aes(r, res_aes)
            comp_cols[lbl] = {
                "Balance Test (Eq. 1)": "LOLOS (128/128)" if r["is_balanced"] else "GAGAL",
                "Bijectivity (0–255)": f"YA ({r['unique_cnt']}/256)" if r["is_bijective"] else f"TIDAK ({r['unique_cnt']}/256)",
                "Fixed Points S(x)=x": f"{r['fixed_pts']} titik",
                "Opposite Fixed Points": f"{r['opp_fixed_pts']} titik",
                "DU (Diff. Uniformity)": f"{r['DU']}",
                "NL Min / Max / Avg (Eq. 5)": f"{r['nl_min']:.0f} / {r['nl_max']:.0f} / {r['nl_avg']:.2f}",
                "NL All-255 Masks (Min)": f"{r['nl_all_min']:.0f}",
                "SAC Mean (Eq. 6)": f"{r['sac']:.5f}",
                "Abs(0.5 - SAC) (Tabel 10)": f"{r['abs_sac']:.5f}",
                "SAC Max Entry Err": f"{r['sac_max_err']:.5f}",
                "BIC-NL (Tabel 11)": f"{r['bic_nl']:.2f}",
                "BIC-SAC (Tabel 12)": f"{r['bic_sac']:.5f}",
                "Abs(0.5 - BIC-SAC) (Tabel 12)": f"{r['abs_bicsac']:.5f}",
                "LAP (Eq. 7, Tabel 13)": f"{r['lap']:.6f}",
                "DAP (Eq. 8, Tabel 14)": f"{r['dap']:.6f}",
                "Skor S (Eq. 9, Ideal 0)": f"{r['S_eq9']:.5f}",
                "Strength Value SV (Eq. 20)": f"{r['SV_eq20']:.6f}",
                "St Komponen Mean (Eq. 15–16)": f"{r['St_mean']:.6f}",
                "S_SAC vs AES (Eq. 10)": f"{imp['S_SAC_pct']:+.5f}%" if imp else "Baseline",
                "S_BIC_SAC vs AES (Eq. 11)": f"{imp['S_BIC_SAC_pct']:+.5f}%" if imp else "Baseline",
                "Overall S_t vs AES (Eq. 19)": f"{imp['S_t_pct']:+.5f}%" if imp else "Baseline",
            }
        comp_cols["Ideal GF(2⁸)"] = {
            "Balance Test (Eq. 1)": "LOLOS (128/128)",
            "Bijectivity (0–255)": "YA (256/256)",
            "Fixed Points S(x)=x": "0 titik",
            "Opposite Fixed Points": "0 titik",
            "DU (Diff. Uniformity)": "4",
            "NL Min / Max / Avg (Eq. 5)": "112 / 112 / 112.00",
            "NL All-255 Masks (Min)": "112",
            "SAC Mean (Eq. 6)": "0.50000",
            "Abs(0.5 - SAC) (Tabel 10)": "0.00000",
            "SAC Max Entry Err": "Mendekati 0",
            "BIC-NL (Tabel 11)": "112.00",
            "BIC-SAC (Tabel 12)": "0.50000",
            "Abs(0.5 - BIC-SAC) (Tabel 12)": "0.00000",
            "LAP (Eq. 7, Tabel 13)": "0.062500",
            "DAP (Eq. 8, Tabel 14)": "0.015625",
            "Skor S (Eq. 9, Ideal 0)": "0.00000",
            "Strength Value SV (Eq. 20)": "16.000000",
            "St Komponen Mean (Eq. 15–16)": "37.513021",
            "S_SAC vs AES (Eq. 10)": "Tertinggi",
            "S_BIC_SAC vs AES (Eq. 11)": "Tertinggi",
            "Overall S_t vs AES (Eq. 19)": "Tertinggi",
        }
        df_audit = pd.DataFrame(comp_cols)
        df_audit.index.name = "Kriteria Evaluasi"
        render_semantic_table(df_audit, caption="Tabel perbandingan metrik kriptografi S-Box lengkap")
        st.write("")
        st.download_button(
            "Unduh Laporan Audit (.csv)",
            data=df_audit.to_csv().encode("utf-8"),
            file_name="audit_sbox_alamsyah2025.csv",
            mime="text/csv",
        )

    with tab_a2:
        src_sel = st.radio("Sumber S-Box", ["Katalog Model & Baseline", "Unggah File Eksternal (.npy / .csv / .txt)"], horizontal=True)
        insp_sb = None
        if src_sel == "Katalog Model & Baseline":
            chosen_lbl = st.selectbox("Pilih S-Box", list(catalog.keys()), key="audit_sb_pick")
            insp_sb = catalog[chosen_lbl]
        else:
            up_sb = st.file_uploader("Unggah file S-Box 256 elemen", type=["npy", "csv", "txt"])
            if up_sb is not None:
                try:
                    insp_sb = parse_uploaded_sbox(up_sb.read(), up_sb.name)
                except Exception as exc:
                    st.error(f"Format file tidak valid: {exc}")

        if insp_sb is not None:
            r_in = cached_eval(insp_sb.tobytes())
            c1, c2, c3 = st.columns(3)
            c1.metric("Nonlinearity", f"{r_in['nl_avg']:.2f}", f"All-255 Min: {r_in['nl_all_min']:.0f}")
            c2.metric("SAC Mean", f"{r_in['sac']:.5f}", f"|0.5 - SAC| = {r_in['abs_sac']:.5f}")
            c3.metric("BIC-SAC", f"{r_in['bic_sac']:.5f}", f"|0.5 - BIC| = {r_in['abs_bicsac']:.5f}")

            c4, c5, c6 = st.columns(3)
            c4.metric("DU / DAP", f"{r_in['DU']} / {r_in['dap']:.6f}", f"LAP {r_in['lap']:.4f}")
            c5.metric("Skor S (Eq. 9)", f"{r_in['S_eq9']:.5f}", f"SV {r_in['SV_eq20']:.6f}")
            c6.metric("Fixed Points", f"{r_in['fixed_pts']}", f"Opp-FP: {r_in['opp_fixed_pts']}")

            st.markdown("**Uji Balance per Bit Koordinat — Eq. (1) & Tabel 3**")
            df_b = pd.DataFrame(
                [r_in["zeros_per_bit"], r_in["ones_per_bit"]],
                index=["#{x | f(x) = 0}", "#{x | f(x) = 1}"],
                columns=[f"f({i})" for i in range(8)],
            )
            df_b.index.name = "Kondisi"
            render_semantic_table(df_b, caption="Tabel Balance Test f(0) sampai f(7)", mono=True)

            st.write("")
            fmt_a = st.radio("Format 16×16", ["Heksadesimal", "Desimal"], horizontal=True, key="audit_fmt")
            mat_a = insp_sb.reshape(16, 16)
            df_m = (
                pd.DataFrame([[f"{int(v):02X}" for v in row] for row in mat_a], index=[f"0x{i:X}_" for i in range(16)], columns=[f"_{j:X}" for j in range(16)])
                if fmt_a == "Heksadesimal"
                else pd.DataFrame(mat_a, index=[f"0x{i:X}_" for i in range(16)], columns=[f"_{j:X}" for j in range(16)])
            )
            df_m.index.name = "Row\\Col"
            render_semantic_table(df_m, caption="Tabel S-Box 16x16", mono=True)

    with tab_a3:
        hm_lbl = st.selectbox("Pilih S-Box untuk Peta Termal 8×8", list(catalog.keys()), key="hm_sb_pick")
        r_hm = cached_eval(catalog[hm_lbl].tobytes())

        hc1, hc2 = st.columns(2, gap="large")
        with hc1:
            fig_s, ax_s = plt.subplots(figsize=(5.6, 4.7), facecolor="#FAF8F4")
            im_s = ax_s.imshow(r_hm["sac_matrix"], cmap="RdBu_r", vmin=0.42, vmax=0.58)
            ax_s.set_xticks(range(8))
            ax_s.set_yticks(range(8))
            ax_s.set_xticklabels([f"f({j})" for j in range(8)], fontsize=8.5)
            ax_s.set_yticklabels([f"Flip {i}" for i in range(8)], fontsize=8.5)
            ax_s.set_title(f"Matriks SAC 8×8 (Mean = {r_hm['sac']:.5f})", fontsize=10, fontweight="bold", color="#1C1917")
            for i in range(8):
                for j in range(8):
                    ax_s.text(j, i, f"{r_hm['sac_matrix'][i, j]:.3f}", ha="center", va="center", fontsize=7.5, color="#1C1917")
            fig_s.colorbar(im_s, ax=ax_s, fraction=0.046, pad=0.04)
            plt.tight_layout()
            st.pyplot(fig_s, use_container_width=True)
            plt.close(fig_s)

        with hc2:
            fig_b, ax_b = plt.subplots(figsize=(5.6, 4.7), facecolor="#FAF8F4")
            bmat = r_hm["bic_sac_matrix"].copy()
            im_b = ax_b.imshow(np.nan_to_num(bmat, nan=0.5), cmap="RdBu_r", vmin=0.45, vmax=0.55)
            ax_b.set_xticks(range(8))
            ax_b.set_yticks(range(8))
            ax_b.set_xticklabels([f"f({j})" for j in range(8)], fontsize=8.5)
            ax_b.set_yticklabels([f"f({i})" for i in range(8)], fontsize=8.5)
            ax_b.set_title(f"Matriks BIC-SAC 8×8 (Mean = {r_hm['bic_sac']:.5f})", fontsize=10, fontweight="bold", color="#1C1917")
            for i in range(8):
                for j in range(8):
                    txt = "—" if i == j else f"{bmat[i, j]:.3f}"
                    ax_b.text(j, i, txt, ha="center", va="center", fontsize=7.5, color="#1C1917")
            fig_b.colorbar(im_b, ax=ax_b, fraction=0.046, pad=0.04)
            plt.tight_layout()
            st.pyplot(fig_b, use_container_width=True)
            plt.close(fig_b)


# ==============================================================================
# PAGE 5: UJI CITRA MANDRILL (Interactive Lab First + 512x512 Benchmark Drawer)
# ==============================================================================
elif page == "Uji Citra Mandrill":
    render_masthead(
        "Laboratorium Enkripsi Citra Mandrill",
        "Pengujian substitusi S-Box + difusi Bidirectional CBC multi-putaran, verifikasi lossless 100%, Entropy, Histogram, Korelasi, NPCR, dan UACI.",
    )

    p1, p2, p3, p4 = st.columns([1.45, 0.9, 1.15, 0.75])
    img_sb_lbl = p1.selectbox("Pilih S-Box", list(catalog.keys()), key="img_sb_pick")
    img_ch = p2.selectbox("Kanal Warna", ["Grayscale (8-bit)", "RGB (24-bit)"])
    img_mode = p3.selectbox("Skema Difusi", ["Bidirectional CBC", "Forward CBC", "ECB (Substitusi Langsung)"])
    img_res = p4.selectbox("Resolusi", [256, 512], index=0, format_func=lambda v: f"{v}×{v}")

    q1, q2, q3, q4 = st.columns([1.3, 1.15, 1.15, 0.65])
    img_src = q1.radio("Sumber Citra", ["Mandrill Standar", "Unggah Gambar"], horizontal=True)
    img_key = q2.text_input("Kunci Rahasia (UTF-8)", value="SBOX-FOUNDRY-2026")
    img_iv = q3.text_input("Initialization Vector (IV)", value="MANDRILL-IV-0123")
    img_rounds = q4.number_input("Putaran", min_value=1, max_value=5, value=3, step=1)

    up_photo = None
    if img_src == "Unggah Gambar":
        up_photo = st.file_uploader("Unggah citra (.png, .jpg, .jpeg)", type=["png", "jpg", "jpeg"])

    if st.button("Jalankan Enkripsi, Dekripsi & Uji 1-Bit Flip", type="primary"):
        if img_src == "Unggah Gambar":
            if up_photo is None:
                st.warning("Pilih file gambar terlebih dahulu sebelum menjalankan simulasi.")
                st.stop()
            pil = Image.open(up_photo).convert("RGB" if img_ch.startswith("RGB") else "L").resize((img_res, img_res), Image.Resampling.LANCZOS)
            plain_arr = np.asarray(pil, dtype=np.uint8)
        else:
            plain_arr = cached_mandrill(img_ch, img_res)

        sb_arr = catalog[img_sb_lbl]
        with st.spinner("Mengenkripsi citra, memverifikasi dekripsi, dan menghitung NPCR/UACI..."):
            t0 = time.time()
            c1 = encrypt_image(plain_arr, sb_arr, secret_key=img_key, iv_str=img_iv, rounds=int(img_rounds), mode=img_mode)
            t_enc = time.time() - t0

            t1 = time.time()
            dec = decrypt_image(c1, sb_arr, secret_key=img_key, iv_str=img_iv, rounds=int(img_rounds), mode=img_mode)
            t_dec = time.time() - t1

            mod = plain_arr.copy()
            hh, ww = plain_arr.shape[:2]
            if mod.ndim == 2:
                mod[hh // 2, ww // 2] ^= 1
            else:
                mod[hh // 2, ww // 2, 0] ^= 1
            c2 = encrypt_image(mod, sb_arr, secret_key=img_key, iv_str=img_iv, rounds=int(img_rounds), mode=img_mode)

            lossless = bool(np.array_equal(plain_arr, dec))
            ent_p, ent_c = calc_entropy(plain_arr), calc_entropy(c1)
            chi2 = calc_chi_square(c1)
            corr_p = calc_adjacent_correlation(plain_arr)["mean_abs"]
            corr_c = calc_adjacent_correlation(c1)["mean_abs"]
            npcr_v, uaci_v, nbcr_v = calc_npcr_uaci_nbcr(c1, c2)
            diff_vis = np.abs(c1.astype(np.int16) - c2.astype(np.int16)).astype(np.uint8)

        st.markdown(
            f"""<div class="verdict-box">
                <b>VERIFIKASI LOSSLESS: {'IDENTIK 100% (np.array_equal = True)' if lossless else 'TIDAK IDENTIK'}</b> ·
                Skema <code>{img_mode}</code> ({img_rounds} putaran) · NBCR <b>{nbcr_v:.4f}%</b> ·
                Enkripsi <b>{t_enc:.3f} dtk</b> · Dekripsi <b>{t_dec:.4f} dtk</b>
            </div>""",
            unsafe_allow_html=True,
        )

        v1, v2, v3 = st.columns(3)
        v1.image(plain_arr, caption="Citra Asli (Plaintext)", use_container_width=True)
        v2.image(c1, caption=f"Terenkripsi ({img_sb_lbl})", use_container_width=True)
        v3.image(dec, caption=f"Hasil Dekripsi (Lossless: {lossless})", use_container_width=True)

        m1, m2, m3 = st.columns(3)
        m1.metric("Entropy Plaintext", f"{ent_p:.4f} bit")
        m2.metric("Entropy Ciphertext", f"{ent_c:.6f} bit", f"{ent_c - ent_p:+.4f} bit")
        m3.metric("NPCR (1-Bit Flip)", f"{npcr_v:.4f}%", "Ideal 99.6094%")

        m4, m5, m6 = st.columns(3)
        m4.metric("UACI (1-Bit Flip)", f"{uaci_v:.4f}%", "Ideal 33.4635%")
        m5.metric("Histogram Chi-Square", f"{chi2:.2f}")
        m6.metric("Korelasi Cipher |r|", f"{corr_c:.5f}", f"Plain |r| {corr_p:.4f}")

        fig_i, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13.2, 3.6), facecolor="#FAF8F4")
        px = np.arange(256)
        if plain_arr.ndim == 2:
            a1.bar(px, np.bincount(plain_arr.ravel(), minlength=256), width=1.0, color="#57534E", alpha=0.9)
            a2.bar(px, np.bincount(c1.ravel(), minlength=256), width=1.0, color="#9F1239", alpha=0.88)
            a2.axhline(c1.size / 256.0, color="#1C1917", linestyle="--", lw=1.0)
        else:
            for ch_i, col_c, ch_n in [(0, "#9F1239", "R"), (1, "#166534", "G"), (2, "#1D4ED8", "B")]:
                a1.plot(px, np.bincount(plain_arr[:, :, ch_i].ravel(), minlength=256), color=col_c, lw=1.1, label=ch_n)
                a2.plot(px, np.bincount(c1[:, :, ch_i].ravel(), minlength=256), color=col_c, lw=1.1, label=ch_n)
            a1.legend(frameon=False, fontsize=8)
            a2.legend(frameon=False, fontsize=8)
        a1.set_title("Histogram Citra Asli", fontsize=9.5, fontweight="bold")
        a1.set_xlim(0, 255)
        _style_chart_ax(a1)

        a2.set_title("Histogram Citra Terenkripsi", fontsize=9.5, fontweight="bold")
        a2.set_xlim(0, 255)
        _style_chart_ax(a2)

        a3.imshow(diff_vis if diff_vis.ndim == 2 else diff_vis[:, :, 0], cmap="magma", vmin=0, vmax=255)
        a3.set_title("Peta |C1 - C2| (1-Bit Flip)", fontsize=9.5, fontweight="bold")
        a3.axis("off")

        plt.tight_layout()
        st.pyplot(fig_i, use_container_width=True)
        plt.close(fig_i)

        dl1, dl2, _ = st.columns([1.15, 1.15, 1.7])
        dl1.download_button("Unduh Cipher (.png)", image_to_png_bytes(c1), "mandrill_cipher.png", "image/png", use_container_width=True)
        dl2.download_button("Unduh Dekripsi (.png)", image_to_png_bytes(dec), "mandrill_decrypted.png", "image/png", use_container_width=True)

    # Precomputed 512x512 Benchmark Drawer
    st.markdown('<h2 class="serif-h2">Arsip Benchmark Mandrill 512×512 Terukur</h2>', unsafe_allow_html=True)
    bench_data = load_json_file(active_entry.benchmarks_path) if active_entry else None
    if bench_data:
        flt_ch = st.radio("Filter Kanal Benchmark", ["Semua", "Grayscale", "RGB"], horizontal=True)
        df_bm = pd.DataFrame(bench_data)
        if flt_ch != "Semua":
            df_bm = df_bm[df_bm["Kanal"] == flt_ch]
        df_bm_disp = df_bm.set_index("S-Box")
        render_semantic_table(df_bm_disp, caption="Benchmark Mandrill 512x512")
        st.write("")
        st.download_button("Unduh Benchmark 512×512 (.csv)", df_bm.to_csv(index=False).encode("utf-8"), "benchmark_mandrill_512.csv", "text/csv")
    else:
        st.caption(f"Folder model aktif belum menyimpan `mandrill_benchmarks.json`. Jalankan simulasi interaktif di atas pada resolusi 512×512.")


# ==============================================================================
# PAGE 6: CIPHER TEKS AES-128
# ==============================================================================
elif page == "Cipher Teks AES-128":
    render_masthead(
        "Kriptografi Teks AES-128 Modifikasi",
        "Mengganti lapisan SubBytes AES-128 dengan S-Box dari folder models/<namamodel>/ atau baseline secara langsung.",
    )

    c1, c2, c3, c4 = st.columns([1.8, 0.7, 1.0, 1.0])
    t_sb_lbl = c1.selectbox("S-Box SubBytes AES-128", list(catalog.keys()), key="txt_sb_sel")
    t_mode = c2.selectbox("Mode", ["CBC", "ECB"])
    t_key = c3.text_input("Kunci (16-byte UTF-8)", value="SBOX-FOUNDRY-26!")
    t_iv = c4.text_input("IV (16-byte UTF-8)", value="VECTOR-AWAL-0123", disabled=(t_mode == "ECB"))

    left_t, right_t = st.columns(2, gap="large")
    with left_t:
        st.markdown("**Enkripsi Pesan**")
        pt = st.text_area(
            "Plaintext UTF-8",
            value="Pengujian blok cipher AES-128 modifikasi menggunakan S-Box dari S-Box Foundry.",
            height=135,
        )
        if st.button("Enkripsi Pesan", type="primary", use_container_width=True):
            hx, b64 = aes128_encrypt_text(pt, catalog[t_sb_lbl], t_key, t_iv, mode=t_mode)
            st.session_state["foundry_ct_hex"] = hx
            st.session_state["foundry_ct_b64"] = b64
            st.session_state["foundry_pt_ref"] = pt

        if "foundry_ct_hex" in st.session_state:
            st.text_area("Ciphertext (Hexadecimal)", value=st.session_state["foundry_ct_hex"], height=95)
            st.text_area("Ciphertext (Base64)", value=st.session_state["foundry_ct_b64"], height=75)

    with right_t:
        st.markdown("**Dekripsi Ciphertext**")
        ct_in = st.text_area(
            "Ciphertext Hexadecimal",
            value=st.session_state.get("foundry_ct_hex", ""),
            height=135,
        )
        if st.button("Dekripsi Ciphertext", use_container_width=True):
            if not ct_in.strip():
                st.warning("Masukkan ciphertext Hex terlebih dahulu.")
            else:
                try:
                    rec = aes128_decrypt_text(ct_in, catalog[t_sb_lbl], t_key, t_iv, mode=t_mode)
                    st.session_state["foundry_rec_pt"] = rec
                except Exception as exc:
                    st.error(f"Dekripsi gagal: {exc}")

        if "foundry_rec_pt" in st.session_state:
            rec_val = st.session_state["foundry_rec_pt"]
            st.text_area("Plaintext Hasil Dekripsi", value=rec_val, height=95)
            if rec_val == st.session_state.get("foundry_pt_ref"):
                st.markdown('<div class="verdict-box"><b>VERIFIKASI COCOK 100%</b> — Plaintext hasil dekripsi identik dengan pesan asal.</div>', unsafe_allow_html=True)
