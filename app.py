"""
app.py - Aplikasi Antarmuka Visual Hasil Eksperimen Digital Image Watermarking (PCD-C-4).

Menyediakan dashboard visual interaktif berbasis Streamlit:
1. Original Images (Host & Watermark)
2. Embedding Results (Hasil penyisipan pada 6 saluran: R, G, B, Y, Cb, Cr)
3. Attacked Images (Hasil serangan: Gaussian, Salt & Pepper, JPEG, Median)
4. Extraction Results (Hasil ekstraksi watermark aktual)
5. Visual Comparison (Alur 5 tahap: Host -> Watermark -> Watermarked -> Attacked -> Extracted)
6. Statistical Tables & Metrics

Menjalankan:
    streamlit run app.py
    python -m streamlit run app.py
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

import config

st.set_page_config(
    page_title="PCD-C-4 Visual Results",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS untuk tampilan modern, bersih, dan rapi
st.markdown(
    """
    <style>
    .metric-card {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 14px;
        text-align: center;
        margin-bottom: 10px;
    }
    .metric-val {
        font-size: 1.4rem;
        font-weight: 700;
        color: #38bdf8;
    }
    .metric-lbl {
        font-size: 0.8rem;
        color: #94a3b8;
        text-transform: uppercase;
    }
    .img-box {
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 8px;
        background: #0f172a;
        text-align: center;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_manifest() -> Optional[Dict[str, Any]]:
    manifest_path = config.OUTPUT_VISUAL_DIR / "visual_manifest.json"
    if not manifest_path.exists():
        return None
    with open(manifest_path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_results_df() -> Optional[pd.DataFrame]:
    csv_path = config.OUTPUT_METRICS_DIR / "experiment_results.csv"
    if not csv_path.exists():
        return None
    return pd.read_csv(csv_path)


def resolve_image_path(rel_path: Optional[str]) -> Optional[Path]:
    if not rel_path:
        return None
    p = config.OUTPUT_VISUAL_DIR / rel_path
    return p if p.exists() else None


def main():
    st.title("🛡️ Visual Results - Digital Image Watermarking")
    st.caption(
        "Analisis Performa Watermarking Citra Digital Berbasis Hybrid DWT-DCT pada Ruang Warna RGB dan YCbCr (PCD-C-4)"
    )

    manifest = load_manifest()
    results_df = load_results_df()

    if manifest is None or results_df is None:
        st.warning(
            "⚠️ Data eksperimen visual belum ditemukan. Silakan jalankan eksperimen terlebih dahulu melalui terminal:\n\n"
            "```bash\npython main.py\n```"
        )
        if st.button("🚀 Jalankan Eksperimen Sekarang (96 Pilot Run)"):
            with st.spinner("Menjalankan pipeline eksperimen..."):
                from modules.experiment_runner import run_all_experiments
                from modules.report_generator import generate_all_reports

                rows = run_all_experiments(
                    n_repeats=1,
                    checkpoint_path=config.OUTPUT_METRICS_DIR / "checkpoint.jsonl",
                    visual_dir=config.OUTPUT_VISUAL_DIR,
                )
                generate_all_reports(rows)
                st.success("Eksperimen selesai! Silakan refresh halaman.")
                st.rerun()
        return

    experiments: List[Dict[str, Any]] = manifest.get("experiments", [])

    # ------------------------------------------------------------- SIDEBAR FILTER
    st.sidebar.header("🔍 Filter Eksperimen")

    # Filter Color Space
    color_spaces = ["Semua"] + sorted(list({e["color_space"] for e in experiments}))
    sel_cs = st.sidebar.selectbox("Color Space", color_spaces)

    # Filter Channel
    avail_channels = [
        e["channel"]
        for e in experiments
        if sel_cs == "Semua" or e["color_space"] == sel_cs
    ]
    channels = ["Semua"] + sorted(list(set(avail_channels)))
    sel_channel = st.sidebar.selectbox("Channel", channels)

    # Filter Attack Type
    avail_attacks = [
        e["attack_type"]
        for e in experiments
        if (sel_cs == "Semua" or e["color_space"] == sel_cs)
        and (sel_channel == "Semua" or e["channel"] == sel_channel)
    ]
    attack_types = ["Semua"] + sorted(list(set(avail_attacks)))
    sel_attack = st.sidebar.selectbox("Jenis Serangan", attack_types)

    # Filter Attack Parameter
    avail_params = [
        str(e["attack_parameter"])
        for e in experiments
        if (sel_cs == "Semua" or e["color_space"] == sel_cs)
        and (sel_channel == "Semua" or e["channel"] == sel_channel)
        and (sel_attack == "Semua" or e["attack_type"] == sel_attack)
        and e["attack_parameter"] is not None
    ]
    param_options = ["Semua"] + sorted(list(set(avail_params)))
    sel_param = st.sidebar.selectbox("Parameter Serangan", param_options)

    # Filtered dataset
    filtered = [
        e
        for e in experiments
        if (sel_cs == "Semua" or e["color_space"] == sel_cs)
        and (sel_channel == "Semua" or e["channel"] == sel_channel)
        and (sel_attack == "Semua" or e["attack_type"] == sel_attack)
        and (sel_param == "Semua" or str(e.get("attack_parameter")) == sel_param)
    ]

    st.sidebar.markdown(f"**Menampilkan:** {len(filtered)} dari {len(experiments)} skenario")

    # Pilih Experiment ID spesifik
    exp_ids = [e["experiment_id"] for e in filtered]
    sel_exp_id = st.sidebar.selectbox(
        "Pilih Experiment ID Spesifik",
        exp_ids if exp_ids else [e["experiment_id"] for e in experiments],
    )

    selected_exp = next(
        (e for e in experiments if e["experiment_id"] == sel_exp_id),
        filtered[0] if filtered else experiments[0],
    )

    # ------------------------------------------------------------- TABS
    tabs = st.tabs(
        [
            "🔬 Visual Comparison",
            "🖼️ Original Images",
            "✨ Embedding Results",
            "💥 Attacked Images",
            "🔍 Extraction Results",
            "📊 Data Statistik",
        ]
    )

    # TAB 1: VISUAL COMPARISON
    with tabs[0]:
        st.subheader("Alur Perbandingan Visual: Sebelum dan Sesudah Serangan")
        st.markdown(
            f"**Experiment ID:** `{selected_exp['experiment_id']}`  \n"
            f"**Saluran:** `{selected_exp['color_space']} - {selected_exp['channel']}` | "
            f"**Serangan:** `{selected_exp['attack_type']}` | "
            f"**Parameter:** `{selected_exp.get('attack_parameter', 'N/A')}` | "
            f"**QIM Delta:** `{selected_exp.get('qim_delta', 30.0)}`"
        )

        col1, col2, col3, col4, col5 = st.columns(5)

        imgs = selected_exp.get("images", {})
        p_host = resolve_image_path(imgs.get("original_host"))
        p_wm = resolve_image_path(imgs.get("original_watermark"))
        p_emb = resolve_image_path(imgs.get("watermarked_image"))
        p_att = resolve_image_path(imgs.get("attacked_image"))
        p_ext = resolve_image_path(imgs.get("extracted_watermark"))

        with col1:
            st.markdown("**1. Original Host**")
            if p_host:
                st.image(str(p_host), use_container_width=True)
            else:
                st.info("Belum tersedia")

        with col2:
            st.markdown("**2. Original Watermark**")
            if p_wm:
                st.image(str(p_wm), use_container_width=True)
            else:
                st.info("Belum tersedia")

        with col3:
            st.markdown("**3. Watermarked Image**")
            if p_emb:
                st.image(str(p_emb), use_container_width=True)
            else:
                st.info("Belum tersedia")

        with col4:
            st.markdown("**4. Attacked Image**")
            if p_att:
                st.image(str(p_att), use_container_width=True)
            else:
                st.info("Belum tersedia")

        with col5:
            st.markdown("**5. Extracted Watermark**")
            if p_ext:
                st.image(str(p_ext), use_container_width=True)
            else:
                st.info("Belum tersedia")

        st.markdown("---")
        st.subheader("Nilai Statistik Eksperimen Terpilih")
        m = selected_exp.get("metrics", {})

        mcol1, mcol2, mcol3, mcol4, mcol5, mcol6 = st.columns(6)
        mcol1.metric("PSNR Channel", f"{m.get('PSNR_channel', 0):.2f} dB" if m.get("PSNR_channel") else "N/A")
        mcol2.metric("SSIM Channel", f"{m.get('SSIM_channel', 0):.4f}" if m.get("SSIM_channel") else "N/A")
        mcol3.metric("NCC", f"{m.get('NCC', 0):.4f}" if m.get("NCC") is not None else "N/A")
        mcol4.metric("BER", f"{m.get('BER', 0):.4f}" if m.get("BER") is not None else "N/A")
        mcol5.metric("PSNR Serangan", f"{m.get('PSNR_attack', 0):.2f} dB" if m.get("PSNR_attack") else "N/A")
        mcol6.metric("SSIM Serangan", f"{m.get('SSIM_attack', 0):.4f}" if m.get("SSIM_attack") else "N/A")

    # TAB 2: ORIGINAL IMAGES
    with tabs[1]:
        st.subheader("Citra Host dan Watermark Asli")
        origs = manifest.get("originals", {})
        ocol1, ocol2 = st.columns(2)

        p_host_orig = resolve_image_path(origs.get("host_image"))
        p_wm_orig = resolve_image_path(origs.get("watermark_original"))

        with ocol1:
            st.markdown("### Citra Host Asli (Carrier)")
            if p_host_orig:
                st.image(str(p_host_orig), caption="Host Image (512x512 RGB)", use_container_width=True)
            else:
                st.info("Citra host belum disimpan.")

        with ocol2:
            st.markdown("### Citra Watermark Asli (Tanda Air)")
            if p_wm_orig:
                st.image(str(p_wm_orig), caption="Watermark Binary (32x32, Scaled 256x256)", use_container_width=True)
            else:
                st.info("Citra watermark belum disimpan.")

    # TAB 3: EMBEDDING RESULTS
    with tabs[2]:
        st.subheader("Hasil Citra Setelah Penyisipan Watermark (Embedding)")
        st.caption("Menampilkan citra utuh yang telah disisipi watermark untuk setiap saluran pembawa.")
        embeddings = manifest.get("embeddings", {})

        cols = st.columns(3)
        channels_order = ["RGB_R", "RGB_G", "RGB_B", "YCbCr_Y", "YCbCr_Cb", "YCbCr_Cr"]

        for i, key in enumerate(channels_order):
            c = cols[i % 3]
            info = embeddings.get(key, {})
            p_img = resolve_image_path(info.get("watermarked_rgb"))
            with c:
                st.markdown(f"**Saluran {key.replace('_', ' - ')}**")
                if p_img:
                    st.image(str(p_img), caption=f"Watermarked ({key})", use_container_width=True)
                else:
                    st.info(f"Gambar untuk saluran {key} belum tersedia.")

    # TAB 4: ATTACKED IMAGES
    with tabs[3]:
        st.subheader("Citra Setelah Serangan (Attacked Images)")
        st.caption("Menampilkan citra hasil embedding yang telah mengalami distorsi.")

        attack_cols = st.columns(3)
        sample_list = filtered[:24]

        for i, exp in enumerate(sample_list):
            ac = attack_cols[i % 3]
            p_att = resolve_image_path(exp["images"].get("attacked_image"))
            with ac:
                st.markdown(f"**{exp['attack_type']}** ({exp['channel']})")
                if p_att:
                    st.image(
                        str(p_att),
                        caption=f"Param: {exp.get('attack_parameter', 'None')} | {exp['color_space']}",
                        use_container_width=True,
                    )
                else:
                    st.info("Belum tersedia")

    # TAB 5: EXTRACTION RESULTS
    with tabs[4]:
        st.subheader("Hasil Ekstraksi Watermark Aktual")
        st.caption("Menampilkan watermark biner yang berhasil diekstraksi dari citra yang diserang.")

        ext_cols = st.columns(4)
        sample_ext = filtered[:24]

        for i, exp in enumerate(sample_ext):
            ec = ext_cols[i % 4]
            p_ext = resolve_image_path(exp["images"].get("extracted_watermark"))
            with ec:
                st.markdown(f"**{exp['channel']} | {exp['attack_type']}**")
                if p_ext:
                    st.image(
                        str(p_ext),
                        caption=f"NCC: {exp['metrics'].get('NCC', 0):.3f} | BER: {exp['metrics'].get('BER', 0):.3f}",
                        use_container_width=True,
                    )
                else:
                    st.info("Belum diekstrak")

    # TAB 6: DATA STATISTIK
    with tabs[5]:
        st.subheader("Tabel Data Hasil Eksperimen (CSV)")
        st.dataframe(results_df, use_container_width=True)


if __name__ == "__main__":
    main()
