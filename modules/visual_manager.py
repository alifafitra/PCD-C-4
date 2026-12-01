"""
visual_manager.py - Pengelola dan Penyimpan Visual Hasil Eksperimen Watermarking.

Modul ini bertanggung jawab untuk:
1. Menyimpan gambar aktual dari setiap tahapan eksperimen:
   - Original Images: Citra host asli dan watermark asli.
   - Embedding Results: Citra ter-watermark untuk setiap channel (R, G, B, Y, Cb, Cr).
   - Attacked Images: Citra setelah diberikan serangan (Gaussian, S&P, JPEG, Median).
   - Extraction Results: Watermark hasil ekstraksi blind aktual (diperbesar secara tajam).
2. Menyusun katalog visual (manifest JSON) yang memetakan setiap `experiment_id`
   ke file-file gambar dan metrik evaluasi (PSNR, SSIM, NCC, BER).
3. Menghasilkan antarmuka web interaktif standalone (index.html) dengan filter dinamis
   (Color Space, Channel, Attack Type, Parameter, Experiment ID), modal zoom, dan card grid.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import cv2
import numpy as np
from PIL import Image

import config
from modules.color_conversion import (
    merge_rgb,
    merge_ycbcr,
    rgb_to_ycbcr,
    split_rgb,
    split_ycbcr,
    ycbcr_to_rgb_uint8,
)

logger = logging.getLogger(__name__)


def scale_binary_watermark(
    watermark_binary: np.ndarray, target_size: int = 256
) -> np.ndarray:
    """
    Mengubah watermark biner {0, 1} menjadi gambar grayscale {0, 255} uint8
    dan memperbesarnya menggunakan interpolasi nearest-neighbor agar piksel
    terlihat tajam dan jelas tanpa blur.
    """
    arr = (np.asarray(watermark_binary, dtype=np.uint8) * 255)
    if arr.shape[0] != target_size or arr.shape[1] != target_size:
        return cv2.resize(arr, (target_size, target_size), interpolation=cv2.INTER_NEAREST)
    return arr


def assemble_attacked_rgb(
    host_rgb: np.ndarray,
    attacked_channel_u8: np.ndarray,
    color_space: str,
    channel: str,
) -> np.ndarray:
    """
    Merakit citra RGB utuh dengan mengganti channel pembawa dengan channel
    yang telah terkena serangan.
    """
    if color_space == "RGB":
        parts = list(split_rgb(host_rgb))
        idx = config.RGB_CHANNELS.index(channel)
        parts[idx] = attacked_channel_u8
        return merge_rgb(*parts)
    # YCbCr
    parts = list(split_ycbcr(rgb_to_ycbcr(host_rgb)))
    idx = config.YCBCR_CHANNELS.index(channel)
    parts[idx] = attacked_channel_u8.astype(np.float64)
    return ycbcr_to_rgb_uint8(merge_ycbcr(*parts))


class VisualManager:
    """
    Manajer penyimpanan aset visual dan pembuat antarmuka visualisasi hasil eksperimen.
    """

    def __init__(self, root_dir: Union[str, Path] = config.OUTPUT_VISUAL_DIR):
        self.root_dir = Path(root_dir)
        self.orig_dir = self.root_dir / "original"
        self.embed_dir = self.root_dir / "embedding"
        self.attack_dir = self.root_dir / "attacked"
        self.extract_dir = self.root_dir / "extracted"

        for d in (self.orig_dir, self.embed_dir, self.attack_dir, self.extract_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.manifest_path = self.root_dir / "visual_manifest.json"
        self.html_path = self.root_dir / "index.html"

        self.originals: Dict[str, str] = {}
        self.embeddings: Dict[str, Dict[str, Any]] = {}
        self.experiments: Dict[str, Dict[str, Any]] = {}

    def save_original_images(
        self,
        host_rgb: np.ndarray,
        watermark_binary: np.ndarray,
        host_name: str = "host",
        watermark_name: str = "watermark",
        watermark_raw_rgb: Optional[np.ndarray] = None,
        watermark_padded: Optional[np.ndarray] = None,
    ) -> Dict[str, str]:
        """Menyimpan citra host asli dan tiga tahap visualisasi watermark (asli, padded, biner 32x32)."""
        host_stem = Path(host_name).stem
        wm_stem = Path(watermark_name).stem

        host_path = self.orig_dir / f"host_{host_stem}.png"
        wm_path = self.orig_dir / f"watermark_{wm_stem}.png"
        wm_scaled_path = self.orig_dir / f"watermark_{wm_stem}_scaled.png"

        # Simpan host RGB
        Image.fromarray(host_rgb.astype(np.uint8)).save(host_path)

        # Simpan watermark biner asli (32x32 dan versi scaled 256x256)
        wm_u8 = (watermark_binary * 255).astype(np.uint8)
        Image.fromarray(wm_u8).save(wm_path)

        wm_scaled = scale_binary_watermark(watermark_binary, target_size=256)
        Image.fromarray(wm_scaled).save(wm_scaled_path)

        res = {
            "host_image": f"original/{host_path.name}",
            "watermark_original": f"original/{wm_scaled_path.name}",
            "watermark_raw": f"original/{wm_path.name}",
        }

        # Tahap 1: Logo asli (RGB/RGBA) sebelum padding & binarisasi
        if watermark_raw_rgb is not None:
            raw_logo_path = self.orig_dir / f"logo_{wm_stem}_raw.png"
            Image.fromarray(np.asarray(watermark_raw_rgb, dtype=np.uint8)).save(raw_logo_path)
            res["watermark_logo_raw"] = f"original/{raw_logo_path.name}"

        # Tahap 2: Logo setelah penanganan alpha + aspect-ratio white padding
        if watermark_padded is not None:
            padded_logo_path = self.orig_dir / f"logo_{wm_stem}_padded.png"
            Image.fromarray(np.asarray(watermark_padded, dtype=np.uint8)).save(padded_logo_path)
            res["watermark_logo_padded"] = f"original/{padded_logo_path.name}"

        self.originals.update(res)
        return res

    def save_embedding_result(
        self,
        watermarked_rgb: np.ndarray,
        color_space: str,
        channel: str,
        channel_u8: Optional[np.ndarray] = None,
    ) -> Dict[str, str]:
        """Menyimpan citra hasil penyisipan watermark (embedding)."""
        key = f"{color_space}_{channel}"
        rgb_path = self.embed_dir / f"watermarked_{key}.png"
        Image.fromarray(watermarked_rgb.astype(np.uint8)).save(rgb_path)

        info = {
            "color_space": color_space,
            "channel": channel,
            "watermarked_rgb": f"embedding/{rgb_path.name}",
        }

        if channel_u8 is not None:
            ch_path = self.embed_dir / f"channel_{key}.png"
            Image.fromarray(channel_u8.astype(np.uint8)).save(ch_path)
            info["watermarked_channel"] = f"embedding/{ch_path.name}"

        self.embeddings[key] = info
        return info

    def save_experiment_visual(
        self,
        experiment_id: str,
        attacked_image: np.ndarray,
        extracted_watermark: Optional[np.ndarray] = None,
        save_attacked: bool = True,
    ) -> Dict[str, str]:
        """Menyimpan citra setelah serangan (opsional) dan watermark hasil ekstraksi."""
        res: Dict[str, str] = {}
        if save_attacked:
            att_path = self.attack_dir / f"{experiment_id}.png"
            Image.fromarray(attacked_image.astype(np.uint8)).save(att_path)
            res["attacked_image"] = f"attacked/{att_path.name}"

        if extracted_watermark is not None:
            ext_path = self.extract_dir / f"{experiment_id}.png"
            scaled_wm = scale_binary_watermark(extracted_watermark, target_size=256)
            Image.fromarray(scaled_wm).save(ext_path)
            res["extracted_watermark"] = f"extracted/{ext_path.name}"

        return res

    def build_manifest(self, rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Menyusun manifest JSON yang mengintegrasikan data statistik dan file visual.
        """
        exp_list = []
        for r in rows:
            exp_id = r.get("experiment_id")
            if not exp_id:
                continue

            cs = r.get("color_space")
            ch = r.get("channel")
            embed_key = f"{cs}_{ch}"
            embed_info = self.embeddings.get(embed_key, {})

            att_rel = f"attacked/{exp_id}.png"
            ext_rel = f"extracted/{exp_id}.png"

            # Periksa apakah file benar-benar ada
            att_exists = (self.root_dir / att_rel).exists()
            ext_exists = (self.root_dir / ext_rel).exists()

            item = {
                "experiment_id": exp_id,
                "host_image": r.get("host_image"),
                "watermark_image": r.get("watermark_image"),
                "color_space": cs,
                "channel": ch,
                "condition": r.get("condition"),
                "attack_type": r.get("attack_type") or "No Attack",
                "attack_parameter": r.get("attack_parameter"),
                "repeat": r.get("repeat"),
                "seed": r.get("seed"),
                "qim_delta": r.get("qim_delta"),
                "status": r.get("status"),
                "metrics": {
                    "PSNR_channel": r.get("PSNR_channel"),
                    "SSIM_channel": r.get("SSIM_channel"),
                    "PSNR_rgb": r.get("PSNR_rgb"),
                    "SSIM_rgb": r.get("SSIM_rgb"),
                    "NCC": r.get("NCC"),
                    "BER": r.get("BER"),
                    "PSNR_attack": r.get("PSNR_attack"),
                    "SSIM_attack": r.get("SSIM_attack"),
                },
                "images": {
                    "original_host": self.originals.get("host_image"),
                    "original_watermark": self.originals.get("watermark_original"),
                    "watermarked_image": embed_info.get("watermarked_rgb"),
                    "attacked_image": (
                        embed_info.get("watermarked_rgb")
                        if r.get("condition") == "No Attack"
                        else (att_rel if att_exists else None)
                    ),
                    "extracted_watermark": ext_rel if ext_exists else None,
                },
            }
            exp_list.append(item)

        manifest = {
            "title": "Visual Results - Watermarking Hybrid DWT-DCT (RGB vs YCbCr)",
            "originals": self.originals,
            "embeddings": self.embeddings,
            "total_experiments": len(exp_list),
            "experiments": exp_list,
        }

        with open(self.manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        return manifest

    def generate_html_viewer(self, manifest: Optional[Dict[str, Any]] = None) -> Path:
        """
        Menghasilkan berkas index.html mandiri (standalone interactive dashboard)
        dengan filter interaktif, modal zoom gambar, dan kartu hasil visual.
        """
        if manifest is None:
            if not self.manifest_path.exists():
                raise FileNotFoundError(f"Manifest tidak ditemukan di {self.manifest_path}")
            with open(self.manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)

        manifest_json_str = json.dumps(manifest)

        html_content = f"""<!DOCTYPE html>
<html lang="id">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Visual Results - Watermarking Hybrid DWT-DCT</title>
    <style>
        :root {{
            --bg-primary: #0f172a;
            --bg-secondary: #1e293b;
            --bg-card: #334155;
            --text-primary: #f8fafc;
            --text-secondary: #94a3b8;
            --accent-blue: #38bdf8;
            --accent-emerald: #34d399;
            --accent-amber: #fbbf24;
            --accent-rose: #f43f5e;
            --border: #475569;
        }}
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            background: var(--bg-primary);
            color: var(--text-primary);
            padding: 24px;
            line-height: 1.5;
        }}
        .container {{ max-width: 1400px; margin: 0 auto; }}
        header {{
            background: var(--bg-secondary);
            padding: 24px;
            border-radius: 12px;
            margin-bottom: 24px;
            border: 1px solid var(--border);
        }}
        header h1 {{ font-size: 1.8rem; margin-bottom: 8px; color: var(--accent-blue); }}
        header p {{ color: var(--text-secondary); font-size: 0.95rem; }}
        .nav-tabs {{
            display: flex;
            gap: 8px;
            margin-bottom: 24px;
            border-bottom: 2px solid var(--border);
            padding-bottom: 8px;
            flex-wrap: wrap;
        }}
        .tab-btn {{
            background: var(--bg-secondary);
            color: var(--text-secondary);
            border: 1px solid var(--border);
            padding: 10px 20px;
            border-radius: 8px;
            font-size: 0.95rem;
            cursor: pointer;
            font-weight: 600;
            transition: all 0.2s;
        }}
        .tab-btn:hover {{ background: var(--bg-card); color: var(--text-primary); }}
        .tab-btn.active {{
            background: var(--accent-blue);
            color: #0f172a;
            border-color: var(--accent-blue);
        }}
        .filter-panel {{
            background: var(--bg-secondary);
            padding: 18px;
            border-radius: 10px;
            margin-bottom: 24px;
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 16px;
            border: 1px solid var(--border);
        }}
        .filter-group label {{
            display: block;
            font-size: 0.8rem;
            font-weight: 600;
            color: var(--text-secondary);
            margin-bottom: 6px;
            text-transform: uppercase;
        }}
        .filter-group select, .filter-group input {{
            width: 100%;
            background: var(--bg-card);
            border: 1px solid var(--border);
            color: var(--text-primary);
            padding: 8px 12px;
            border-radius: 6px;
            font-size: 0.9rem;
        }}
        .tab-content {{ display: none; }}
        .tab-content.active {{ display: block; }}
        .grid {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
            gap: 20px;
        }}
        .card {{
            background: var(--bg-secondary);
            border: 1px solid var(--border);
            border-radius: 10px;
            overflow: hidden;
            transition: transform 0.2s, box-shadow 0.2s;
        }}
        .card:hover {{
            transform: translateY(-4px);
            box-shadow: 0 10px 20px rgba(0,0,0,0.3);
        }}
        .card img {{
            width: 100%;
            height: 240px;
            object-fit: contain;
            background: #000;
            display: block;
            cursor: pointer;
            border-bottom: 1px solid var(--border);
        }}
        .card-body {{ padding: 14px; }}
        .card-title {{ font-size: 1rem; font-weight: 700; margin-bottom: 6px; color: var(--accent-blue); }}
        .card-meta {{ font-size: 0.82rem; color: var(--text-secondary); margin-bottom: 10px; }}
        .badge-list {{ display: flex; flex-wrap: wrap; gap: 6px; }}
        .badge {{
            font-size: 0.75rem;
            padding: 3px 8px;
            border-radius: 4px;
            font-weight: 600;
            background: var(--bg-card);
            border: 1px solid var(--border);
        }}
        .badge.success {{ background: rgba(52, 211, 153, 0.15); color: var(--accent-emerald); border-color: var(--accent-emerald); }}
        .badge.info {{ background: rgba(56, 189, 248, 0.15); color: var(--accent-blue); border-color: var(--accent-blue); }}
        .badge.warning {{ background: rgba(251, 191, 36, 0.15); color: var(--accent-amber); border-color: var(--accent-amber); }}
        .comparison-container {{
            background: var(--bg-secondary);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 24px;
            margin-bottom: 24px;
        }}
        .figure-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px; }}
        .figure-card {{ background: var(--bg-card); border: 1px solid var(--border); border-radius: 8px; padding: 12px; }}
        .figure-card h4 {{ margin-bottom: 8px; }}
        .figure-card img {{ display: block; width: 100%; height: 240px; object-fit: contain; background: #fff; cursor: zoom-in; }}
        .table-wrap {{ overflow-x: auto; }}
        .results-table {{ width: 100%; border-collapse: collapse; font-size: 0.8rem; white-space: nowrap; }}
        .results-table th, .results-table td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
        .pipeline-flow {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 16px;
            margin-bottom: 20px;
        }}
        .pipeline-step {{
            background: var(--bg-card);
            border-radius: 8px;
            padding: 12px;
            text-align: center;
            border: 1px solid var(--border);
        }}
        .pipeline-step h4 {{ font-size: 0.85rem; color: var(--accent-blue); margin-bottom: 8px; text-transform: uppercase; }}
        .pipeline-step img {{
            width: 100%;
            height: 180px;
            object-fit: contain;
            background: #000;
            border-radius: 6px;
            cursor: pointer;
        }}
        .modal {{
            display: none;
            position: fixed;
            z-index: 1000;
            left: 0; top: 0; width: 100%; height: 100%;
            background: rgba(0,0,0,0.85);
            align-items: center; justify-content: center;
        }}
        .modal.active {{ display: flex; }}
        .modal img {{
            max-width: 90%;
            max-height: 85%;
            border-radius: 8px;
            box-shadow: 0 0 30px rgba(0,0,0,0.8);
            border: 2px solid var(--accent-blue);
        }}
        .modal-close {{
            position: absolute;
            top: 20px; right: 30px;
            font-size: 2rem;
            color: #fff;
            cursor: pointer;
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>Visual Results - Digital Image Watermarking</h1>
            <p>Analisis Performa Watermarking Citra Digital Berbasis Hybrid DWT-DCT pada Ruang Warna RGB dan YCbCr (PCD-C-4)</p>
        </header>

        <div class="nav-tabs">
            <button class="tab-btn active" onclick="switchTab('comparison')">Visual Comparison</button>
            <button class="tab-btn" onclick="switchTab('original')">Original Images</button>
            <button class="tab-btn" onclick="switchTab('embedding')">Embedding Results</button>
            <button class="tab-btn" onclick="switchTab('attacked')">Attacked Images</button>
            <button class="tab-btn" onclick="switchTab('extraction')">Extraction Results</button>
        </div>

        <div class="filter-panel" id="filterSection">
            <div class="filter-group">
                <label>Color Space</label>
                <select id="filterCS" onchange="applyFilters()">
                    <option value="">Semua (All)</option>
                    <option value="RGB">RGB</option>
                    <option value="YCbCr">YCbCr</option>
                </select>
            </div>
            <div class="filter-group">
                <label>Channel</label>
                <select id="filterChannel" onchange="applyFilters()">
                    <option value="">Semua (All)</option>
                    <option value="R">R</option>
                    <option value="G">G</option>
                    <option value="B">B</option>
                    <option value="Y">Y</option>
                    <option value="Cb">Cb</option>
                    <option value="Cr">Cr</option>
                </select>
            </div>
            <div class="filter-group">
                <label>Jenis Serangan</label>
                <select id="filterAttack" onchange="onAttackChange()">
                    <option value="">Semua (All)</option>
                    <option value="No Attack">No Attack</option>
                    <option value="Gaussian Noise">Gaussian Noise</option>
                    <option value="Salt and Pepper">Salt and Pepper</option>
                    <option value="JPEG Compression">JPEG Compression</option>
                    <option value="Median Filtering">Median Filtering</option>
                </select>
            </div>
            <div class="filter-group">
                <label>Parameter Serangan</label>
                <select id="filterParam" onchange="applyFilters()">
                    <option value="">Semua (All)</option>
                </select>
            </div>
            <div class="filter-group">
                <label>Pilih Eksperimen (ID)</label>
                <select id="filterExpId" onchange="onSelectExpId()">
                    <option value="">-- Pilih Experiment ID --</option>
                </select>
            </div>
            <button type="button" onclick="resetFilters()">Reset filter</button>
        </div>

        <!-- TAB 1: VISUAL COMPARISON -->
        <div id="tab-comparison" class="tab-content active">
            <div class="comparison-container" id="comparisonView">
                <h3 id="compTitle" style="margin-bottom: 16px; color: var(--accent-blue);">Pipeline Visual: Sebelum dan Sesudah Serangan</h3>
                <div class="pipeline-flow">
                    <div class="pipeline-step">
                        <h4>1. Original Host</h4>
                        <img id="compHost" src="" alt="Host Asli" onclick="openModal(this.src)">
                    </div>
                    <div class="pipeline-step">
                        <h4>2. Original Watermark</h4>
                        <img id="compWmOrig" src="" alt="Watermark Asli" onclick="openModal(this.src)">
                    </div>
                    <div class="pipeline-step">
                        <h4>3. Watermarked Image</h4>
                        <img id="compWatermarked" src="" alt="Watermarked" onclick="openModal(this.src)">
                    </div>
                    <div class="pipeline-step">
                        <h4>4. Attacked Image</h4>
                        <img id="compAttacked" src="" alt="Attacked" onclick="openModal(this.src)">
                    </div>
                    <div class="pipeline-step">
                        <h4>5. Extracted Watermark</h4>
                        <img id="compExtracted" src="" alt="Extracted" onclick="openModal(this.src)">
                    </div>
                </div>
                <div id="compMetrics" class="badge-list" style="margin-top: 14px;"></div>
            </div>
            <div class="comparison-container">
                <h3>Grafik ringkasan run</h3>
                <p>Grafik merangkum seluruh run dan tidak mengikuti filter skenario.</p>
                <div class="figure-grid">
                    <div class="figure-card"><h4>PSNR — No Attack</h4><img src="../figures/psnr_comparison.png" alt="Grafik PSNR No Attack" onclick="openModal(this.src)"></div>
                    <div class="figure-card"><h4>SSIM — No Attack</h4><img src="../figures/ssim_comparison.png" alt="Grafik SSIM No Attack" onclick="openModal(this.src)"></div>
                    <div class="figure-card"><h4>NCC — With Attack</h4><img src="../figures/ncc_attack_comparison.png" alt="Grafik NCC With Attack" onclick="openModal(this.src)"></div>
                    <div class="figure-card"><h4>BER — With Attack</h4><img src="../figures/ber_attack_comparison.png" alt="Grafik BER With Attack" onclick="openModal(this.src)"></div>
                </div>
            </div>
            <div class="comparison-container">
                <h3>Metrik per skenario</h3>
                <p id="resultsCount" aria-live="polite"></p>
                <div class="table-wrap"><table class="results-table"><thead><tr><th>Experiment ID</th><th>Ruang warna</th><th>Kanal</th><th>Serangan</th><th>Parameter</th><th>PSNR</th><th>SSIM</th><th>NCC</th><th>BER</th></tr></thead><tbody id="resultsTableBody"></tbody></table></div>
            </div>
        </div>

        <!-- TAB 2: ORIGINAL IMAGES -->
        <div id="tab-original" class="tab-content">
            <div class="grid" id="originalGrid"></div>
        </div>

        <!-- TAB 3: EMBEDDING RESULTS -->
        <div id="tab-embedding" class="tab-content">
            <div class="grid" id="embeddingGrid"></div>
        </div>

        <!-- TAB 4: ATTACKED IMAGES -->
        <div id="tab-attacked" class="tab-content">
            <div class="grid" id="attackedGrid"></div>
        </div>

        <!-- TAB 5: EXTRACTION RESULTS -->
        <div id="tab-extraction" class="tab-content">
            <div class="grid" id="extractionGrid"></div>
        </div>
    </div>

    <div class="modal" id="imageModal" onclick="closeModal()">
        <span class="modal-close">&times;</span>
        <img id="modalImg" src="">
    </div>

    <script>
        const DATA = {manifest_json_str};

        function switchTab(name, button = null) {{
            document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
            const activeButton = button || document.querySelector(`.tab-btn[onclick^="switchTab('${{name}}'"]`);
            if (activeButton) activeButton.classList.add('active');
            const activeContent = document.getElementById('tab-' + name);
            if (activeContent) activeContent.classList.add('active');
            const filterSection = document.getElementById('filterSection');
            if (filterSection) {{
                filterSection.style.display = ['comparison', 'attacked', 'extraction'].includes(name) ? 'grid' : 'none';
            }}
        }}

        function openModal(src) {{
            if (!src) return;
            document.getElementById('modalImg').src = src;
            document.getElementById('imageModal').classList.add('active');
        }}

        function closeModal() {{
            document.getElementById('imageModal').classList.remove('active');
        }}

        function init() {{
            populateExpDropdown();
            populateParamDropdown();
            renderOriginals();
            renderEmbeddings();
            renderAttacked();
            renderExtractions();
            renderResultsTable(DATA.experiments);
            if (DATA.experiments.length > 0) {{
                showComparison(DATA.experiments[0]);
            }}
        }}

        function populateExpDropdown() {{
            const select = document.getElementById('filterExpId');
            select.innerHTML = '<option value="">-- Pilih Experiment ID --</option>';
            DATA.experiments.forEach(exp => {{
                const opt = document.createElement('option');
                opt.value = exp.experiment_id;
                opt.textContent = `${{exp.channel}} | ${{exp.attack_type}} (${{exp.attack_parameter ?? 'N/A'}}) [${{exp.experiment_id}}]`;
                select.appendChild(opt);
            }});
        }}

        function populateParamDropdown() {{
            const select = document.getElementById('filterParam');
            const att = document.getElementById('filterAttack').value;
            select.innerHTML = '<option value="">Semua (All)</option>';
            const params = new Set();
            DATA.experiments.forEach(exp => {{
                if (exp.attack_parameter !== null && exp.attack_parameter !== undefined) {{
                    if (!att || exp.attack_type === att) {{
                        params.add(String(exp.attack_parameter));
                    }}
                }}
            }});
            Array.from(params).sort((a,b) => parseFloat(a) - parseFloat(b)).forEach(p => {{
                const opt = document.createElement('option');
                opt.value = p;
                opt.textContent = p;
                select.appendChild(opt);
            }});
        }}

        function onAttackChange() {{
            populateParamDropdown();
            applyFilters();
        }}

        function renderOriginals() {{
            const grid = document.getElementById('originalGrid');
            const rawLogo = DATA.originals.watermark_logo_raw ? `
                <div class="card">
                    <img src="${{DATA.originals.watermark_logo_raw}}" alt="Logo Asli" onclick="openModal(this.src)">
                    <div class="card-body">
                        <div class="card-title">1. Logo Asli (Raw)</div>
                        <div class="card-meta">Citra Logo Asli sebelum preprocessing</div>
                        <div class="badge-list"><span class="badge info">Logo Asli</span></div>
                    </div>
                </div>` : '';
            const paddedLogo = DATA.originals.watermark_logo_padded ? `
                <div class="card">
                    <img src="${{DATA.originals.watermark_logo_padded}}" alt="Logo Padded" onclick="openModal(this.src)">
                    <div class="card-body">
                        <div class="card-title">2. Logo Alpha + Aspect Padding</div>
                        <div class="card-meta">Komposit latar putih + padding bujur sangkar</div>
                        <div class="badge-list"><span class="badge info">Aspect Preserved</span></div>
                    </div>
                </div>` : '';
            grid.innerHTML = `
                <div class="card">
                    <img src="${{DATA.originals.host_image}}" alt="Host" onclick="openModal(this.src)">
                    <div class="card-body">
                        <div class="card-title">Original Host Image</div>
                        <div class="card-meta">Citra Pembawa (512x512 RGB)</div>
                        <div class="badge-list"><span class="badge info">Host 4.2.03.png</span></div>
                    </div>
                </div>
                ${{rawLogo}}
                ${{paddedLogo}}
                <div class="card">
                    <img src="${{DATA.originals.watermark_original}}" alt="Watermark" onclick="openModal(this.src)">
                    <div class="card-body">
                        <div class="card-title">3. Watermark Biner (32x32)</div>
                        <div class="card-meta">Citra Tanda Air Biner {{0, 1}} siap embed</div>
                        <div class="badge-list"><span class="badge info">32x32 Otsu</span></div>
                    </div>
                </div>
            `;
        }}

        function renderEmbeddings() {{
            const grid = document.getElementById('embeddingGrid');
            grid.innerHTML = '';
            for (const key in DATA.embeddings) {{
                const item = DATA.embeddings[key];
                const card = document.createElement('div');
                card.className = 'card';
                card.innerHTML = `
                    <img src="${{item.watermarked_rgb}}" alt="${{key}}" onclick="openModal(this.src)">
                    <div class="card-body">
                        <div class="card-title">Watermarked Citra (${{item.color_space}} - Channel ${{item.channel}})</div>
                        <div class="card-meta">Hasil embedding QIM (Delta = ${{DATA.experiments[0]?.qim_delta ?? 'N/A'}})</div>
                        <div class="badge-list">
                            <span class="badge info">${{item.color_space}}</span>
                            <span class="badge success">Channel ${{item.channel}}</span>
                        </div>
                    </div>
                `;
                grid.appendChild(card);
            }}
        }}

        function getFilteredExperiments() {{
            const cs = document.getElementById('filterCS').value;
            const ch = document.getElementById('filterChannel').value;
            const att = document.getElementById('filterAttack').value;
            const param = document.getElementById('filterParam').value;
            const expId = document.getElementById('filterExpId').value;
            return DATA.experiments.filter(e => {{
                if (cs && e.color_space !== cs) return false;
                if (ch && e.channel !== ch) return false;
                if (att && e.attack_type !== att) return false;
                if (param && String(e.attack_parameter) !== param) return false;
                if (expId && e.experiment_id !== expId) return false;
                return true;
            }});
        }}

        function renderAttacked() {{
            const grid = document.getElementById('attackedGrid');
            const filtered = getFilteredExperiments();
            grid.innerHTML = '';
            filtered.forEach(exp => {{
                if (!exp.images.attacked_image) return;
                const card = document.createElement('div');
                card.className = 'card';
                card.innerHTML = `
                    <img src="${{exp.images.attacked_image}}" alt="${{exp.experiment_id}}" onclick="openModal(this.src)">
                    <div class="card-body">
                        <div class="card-title">${{exp.attack_type}}</div>
                        <div class="card-meta">Param: ${{exp.attack_parameter ?? 'N/A'}} | Channel: ${{exp.channel}} (${{exp.color_space}})</div>
                        <div class="badge-list">
                            <span class="badge info">PSNR: ${{exp.metrics.PSNR_attack !== null ? exp.metrics.PSNR_attack.toFixed(2) + ' dB' : 'N/A'}}</span>
                            <span class="badge warning">SSIM: ${{exp.metrics.SSIM_attack !== null ? exp.metrics.SSIM_attack.toFixed(4) : 'N/A'}}</span>
                        </div>
                    </div>
                `;
                grid.appendChild(card);
            }});
        }}

        function renderExtractions() {{
            const grid = document.getElementById('extractionGrid');
            const filtered = getFilteredExperiments();
            grid.innerHTML = '';
            filtered.forEach(exp => {{
                if (!exp.images.extracted_watermark) return;
                const card = document.createElement('div');
                card.className = 'card';
                card.innerHTML = `
                    <img src="${{exp.images.extracted_watermark}}" alt="${{exp.experiment_id}}" onclick="openModal(this.src)">
                    <div class="card-body">
                        <div class="card-title">Ekstraksi: ${{exp.channel}} - ${{exp.attack_type}}</div>
                        <div class="card-meta">Param: ${{exp.attack_parameter ?? 'N/A'}}</div>
                        <div class="badge-list">
                            <span class="badge ${{exp.metrics.NCC > 0.8 ? 'success' : 'warning'}}">NCC: ${{exp.metrics.NCC !== null ? exp.metrics.NCC.toFixed(4) : 'NaN'}}</span>
                            <span class="badge ${{exp.metrics.BER < 0.1 ? 'success' : 'warning'}}">BER: ${{exp.metrics.BER !== null ? exp.metrics.BER.toFixed(4) : 'NaN'}}</span>
                        </div>
                    </div>
                `;
                grid.appendChild(card);
            }});
        }}

        function showComparison(exp) {{
            if (!exp) return;
            document.getElementById('compTitle').textContent = `Perbandingan Visual: ${{exp.experiment_id}} (${{exp.color_space}} - ${{exp.channel}} | ${{exp.attack_type}} ${{exp.attack_parameter ?? ''}})`;
            document.getElementById('compHost').src = exp.images.original_host || '';
            document.getElementById('compWmOrig').src = exp.images.original_watermark || '';
            document.getElementById('compWatermarked').src = exp.images.watermarked_image || '';
            document.getElementById('compAttacked').src = exp.images.attacked_image || '';
            document.getElementById('compExtracted').src = exp.images.extracted_watermark || '';

            const m = exp.metrics;
            document.getElementById('compMetrics').innerHTML = `
                <span class="badge info">Color Space: ${{exp.color_space}}</span>
                <span class="badge info">Channel: ${{exp.channel}}</span>
                <span class="badge warning">Attack: ${{exp.attack_type}} (${{exp.attack_parameter ?? 'None'}})</span>
                <span class="badge success">PSNR: ${{m.PSNR_channel ? m.PSNR_channel.toFixed(2) + ' dB' : (m.PSNR_attack ? m.PSNR_attack.toFixed(2) + ' dB' : 'N/A')}}</span>
                <span class="badge success">SSIM: ${{m.SSIM_channel ? m.SSIM_channel.toFixed(4) : (m.SSIM_attack ? m.SSIM_attack.toFixed(4) : 'N/A')}}</span>
                <span class="badge ${{m.NCC > 0.8 ? 'success' : 'warning'}}">NCC: ${{m.NCC !== null ? m.NCC.toFixed(4) : 'NaN'}}</span>
                <span class="badge ${{m.BER < 0.1 ? 'success' : 'warning'}}">BER: ${{m.BER !== null ? m.BER.toFixed(4) : 'NaN'}}</span>
            `;
        }}

        function renderResultsTable(experiments) {{
            const body = document.getElementById('resultsTableBody');
            const count = document.getElementById('resultsCount');
            count.textContent = `Menampilkan ${{experiments.length}} dari ${{DATA.experiments.length}} skenario sesuai filter.`;
            if (!experiments.length) {{
                body.innerHTML = '<tr><td colspan="9">Tidak ada skenario yang cocok dengan filter aktif.</td></tr>';
                return;
            }}
            const fmt = (value, digits) => value === null || value === undefined || !Number.isFinite(Number(value)) ? 'N/A' : Number(value).toFixed(digits);
            body.innerHTML = experiments.map(exp => {{
                const psnr = exp.metrics.PSNR_channel ?? exp.metrics.PSNR_attack;
                const ssim = exp.metrics.SSIM_channel ?? exp.metrics.SSIM_attack;
                return `<tr><td>${{exp.experiment_id}}</td><td>${{exp.color_space}}</td><td>${{exp.channel}}</td><td>${{exp.attack_type}}</td><td>${{exp.attack_parameter ?? 'N/A'}}</td><td>${{fmt(psnr, 2)}}</td><td>${{fmt(ssim, 4)}}</td><td>${{fmt(exp.metrics.NCC, 4)}}</td><td>${{fmt(exp.metrics.BER, 4)}}</td></tr>`;
            }}).join('');
        }}

        function onSelectExpId() {{
            const id = document.getElementById('filterExpId').value;
            applyFilters();
            if (id) {{
                switchTab('comparison');
            }}
        }}

        function resetFilters() {{
            ['filterCS', 'filterChannel', 'filterAttack', 'filterParam', 'filterExpId'].forEach(id => {{
                document.getElementById(id).value = '';
            }});
            populateParamDropdown();
            applyFilters();
        }}

        function applyFilters() {{
            renderAttacked();
            renderExtractions();
            const filtered = getFilteredExperiments();
            renderResultsTable(filtered);
            if (filtered.length > 0) {{
                showComparison(filtered[0]);
            }} else {{
                document.getElementById('compTitle').textContent = 'Tidak ada eksperimen yang cocok dengan filter aktif.';
                document.getElementById('compMetrics').innerHTML = '<span class="badge warning">Ubah atau reset filter untuk melihat data.</span>';
                ['compHost', 'compWmOrig', 'compWatermarked', 'compAttacked', 'compExtracted'].forEach(id => document.getElementById(id).removeAttribute('src'));
            }}
        }}

        window.onload = init;
    </script>
</body>
</html>
"""
        with open(self.html_path, "w", encoding="utf-8") as f:
            f.write(html_content)

        logger.info("HTML Visual Dashboard disimpan ke: %s", self.html_path)
        return self.html_path
