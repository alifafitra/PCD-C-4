"""Pengujian CLI dan alur grid penuh Delta Selection."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

def test_cli_full_grid_default_menggunakan_konfigurasi_final(monkeypatch, capsys):
    import modules.delta_selection as ds

    captured = {}

    def fake_full(**kwargs):
        captured.update(kwargs)
        return {
            "config": {"host_image": kwargs["host_name"], "watermark_image": kwargs["watermark_name"],
                       "candidate_deltas": list(kwargs["deltas"]), "base_seed": kwargs["base_seed"],
                       "n_repeats": kwargs["n_repeats"]},
            "validation": {"n_success": 162, "expected_count": 162,
                           "main_delta60_comparison": {"available": False, "compared_rows": 0, "mismatches": []}},
            "evaluation": {"assessed": [], "best_imperceptibility": 40.0, "best_robustness": 80.0,
                           "best_feasible_robustness": 60.0, "balanced_candidate": 60.0},
        }

    monkeypatch.setattr(ds, "run_delta_selection_full_grid", fake_full)
    rc = ds.main([])
    assert rc == 0
    assert captured["deltas"] == [40.0, 60.0, 80.0]
    assert captured["base_seed"] == ds.DEFAULT_BASE_SEED
    assert captured["n_repeats"] == ds.DEFAULT_N_REPEATS
    output = capsys.readouterr().out
    assert "Seed: 42" in output and "Repeats: 1" in output


def test_cli_meneruskan_deltas_seed_dan_repeats(monkeypatch):
    import modules.delta_selection as ds

    captured = {}

    def fake_full(**kwargs):
        captured.update(kwargs)
        return {
            "config": {"host_image": kwargs["host_name"], "watermark_image": kwargs["watermark_name"],
                       "candidate_deltas": list(kwargs["deltas"]), "base_seed": kwargs["base_seed"],
                       "n_repeats": kwargs["n_repeats"]},
            "validation": {"n_success": 12, "expected_count": 12,
                           "main_delta60_comparison": {"available": False, "compared_rows": 0, "mismatches": []}},
            "evaluation": {"assessed": [], "best_imperceptibility": 40.0, "best_robustness": 80.0,
                           "best_feasible_robustness": 60.0, "balanced_candidate": 60.0},
        }

    monkeypatch.setattr(ds, "run_delta_selection_full_grid", fake_full)
    assert ds.main(["--deltas", "30", "50", "--seed", "7", "--repeats", "2"]) == 0
    assert captured["deltas"] == [30.0, 50.0]
    assert captured["base_seed"] == 7
    assert captured["n_repeats"] == 2


def test_cli_menolak_argumen_legacy():
    import modules.delta_selection as ds

    with pytest.raises(SystemExit) as exc:
        ds.main(["--legacy"])
    assert exc.value.code == 2


def test_konfigurasi_default_menghasilkan_162_kombinasi():
    import modules.delta_selection as ds

    assert list(ds.CANDIDATE_DELTAS) == [40.0, 60.0, 80.0]
    assert ds.DEFAULT_BASE_SEED == 42
    assert ds.DEFAULT_N_REPEATS == 1
    assert len(ds.CANDIDATE_DELTAS) * (sum(len(spec.values) for spec in ds.DEFAULT_ATTACK_GRID) + 1) * len(ds.DEFAULT_HOSTS) * len(ds.DEFAULT_WATERMARKS) * len(__import__("config").ALL_CHANNELS) == 162
    assert len(ds.CANDIDATE_DELTAS) * ds.expected_row_count(n_repeats=2) == 234


def test_validasi_delta60_mengabaikan_ulangan_tambahan_yang_tidak_ada_di_hasil_utama(tmp_path, monkeypatch):
    import modules.delta_selection as ds

    monkeypatch.setattr(ds.config, "OUTPUT_METRICS_DIR", tmp_path)
    (tmp_path / "experiment_results.csv").write_text(
        "experiment_id,PSNR_channel,SSIM_channel,PSNR_attack,SSIM_attack,NCC,BER\n"
        "base_no_attack,50,0.99,,,1,0\n",
        encoding="utf-8",
    )
    rows = [
        {"experiment_id": "base_no_attack", "delta": 60.0, "condition": "No Attack",
         "repeat": "", "PSNR": 50.0, "SSIM": 0.99, "PSNR_embed": 50.0,
         "SSIM_embed": 0.99, "NCC": 1.0, "BER": 0.0, "status": "success"},
        {"experiment_id": "extra_repeat_r01", "delta": 60.0, "condition": "With Attack",
         "repeat": 1, "PSNR": 30.0, "SSIM": 0.8, "PSNR_embed": 50.0,
         "SSIM_embed": 0.99, "NCC": 0.7, "BER": 0.2, "status": "success"},
    ]

    result = ds.validate_results(rows, expected_count=2, deltas=[60.0])
    comparison = result["main_delta60_comparison"]
    assert comparison["compared_rows"] == 1
    assert comparison["mismatches"] == []
