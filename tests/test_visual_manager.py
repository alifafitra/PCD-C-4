"""
test_visual_manager.py - Unit tests untuk modules/visual_manager.py.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from modules.visual_manager import (
    VisualManager,
    assemble_attacked_rgb,
    scale_binary_watermark,
)


@pytest.fixture
def dummy_host():
    """Citra host sintetis 64x64 RGB uint8."""
    return np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)


@pytest.fixture
def dummy_wm():
    """Citra watermark biner sintetis 32x32 {0, 1} uint8."""
    return np.random.choice([0, 1], size=(32, 32)).astype(np.uint8)


def test_scale_binary_watermark(dummy_wm):
    scaled = scale_binary_watermark(dummy_wm, target_size=128)
    assert scaled.shape == (128, 128)
    assert scaled.dtype == np.uint8
    assert set(np.unique(scaled)).issubset({0, 255})


def test_assemble_attacked_rgb(dummy_host):
    ch_attacked = np.zeros((64, 64), dtype=np.uint8)
    rgb_out = assemble_attacked_rgb(dummy_host, ch_attacked, "RGB", "R")
    assert rgb_out.shape == (64, 64, 3)
    assert rgb_out.dtype == np.uint8
    assert np.all(rgb_out[:, :, 0] == 0)

    # YCbCr
    y_out = assemble_attacked_rgb(dummy_host, ch_attacked, "YCbCr", "Y")
    assert y_out.shape == (64, 64, 3)
    assert y_out.dtype == np.uint8


def test_visual_manager_lifecycle(tmp_path, dummy_host, dummy_wm):
    vm = VisualManager(root_dir=tmp_path / "visuals")

    # 1. Simpan original
    orig_res = vm.save_original_images(dummy_host, dummy_wm, "test_host", "test_wm")
    assert (vm.root_dir / orig_res["host_image"]).exists()
    assert (vm.root_dir / orig_res["watermark_original"]).exists()

    # 2. Simpan embedding
    embed_res = vm.save_embedding_result(dummy_host, "RGB", "R", dummy_host[:, :, 0])
    assert (vm.root_dir / embed_res["watermarked_rgb"]).exists()

    # 3. Simpan experiment
    exp_id = "test_exp_001"
    exp_res = vm.save_experiment_visual(exp_id, dummy_host, dummy_wm)
    assert (vm.root_dir / exp_res["attacked_image"]).exists()
    assert (vm.root_dir / exp_res["extracted_watermark"]).exists()

    # No Attack memakai hasil embedding sebagai citra attacked dan tidak menyimpan duplikat.
    no_attack_id = "test_exp_no_attack"
    no_attack_res = vm.save_experiment_visual(
        no_attack_id, dummy_host, dummy_wm, save_attacked=False
    )
    assert "attacked_image" not in no_attack_res
    assert not (vm.attack_dir / f"{no_attack_id}.png").exists()

    # 4. Build manifest
    dummy_row = {
        "experiment_id": exp_id,
        "host_image": "test_host.png",
        "watermark_image": "test_wm.png",
        "color_space": "RGB",
        "channel": "R",
        "condition": "With Attack",
        "attack_type": "Gaussian Noise",
        "attack_parameter": 0.001,
        "repeat": 0,
        "seed": 42,
        "qim_delta": 30.0,
        "status": "success",
        "PSNR_channel": 45.2,
        "SSIM_channel": 0.995,
        "NCC": 0.98,
        "BER": 0.01,
    }
    no_attack_row = {**dummy_row, "experiment_id": no_attack_id,
                     "condition": "No Attack", "attack_type": "No Attack"}
    manifest = vm.build_manifest([dummy_row, no_attack_row])
    assert vm.manifest_path.exists()
    assert len(manifest["experiments"]) == 2
    assert manifest["experiments"][1]["images"]["attacked_image"] == embed_res["watermarked_rgb"]

    # 5. Generate HTML
    html_file = vm.generate_html_viewer(manifest)
    assert html_file.exists()
    assert "Visual Results" in html_file.read_text(encoding="utf-8")
