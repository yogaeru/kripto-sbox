"""
Train Differentiable Crypto-WGAN-GP and export model weights + S-Box artifacts into ./models/.
Also precomputes verified 512x512 Mandrill encryption benchmarks for the Streamlit dashboard.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from src.crypto_metrics import AES_SBOX, SBOX_44_ALAMSYAH
from src.image_cipher import (
    calc_adjacent_correlation,
    calc_chi_square,
    calc_entropy,
    calc_npcr_uaci_nbcr,
    decrypt_image,
    encrypt_image,
    load_mandrill,
)
from src.wgan_model import train_and_export_wgan


def compute_mandrill_benchmarks(data_dir: str, models_dir: str, sbox_wgan: np.ndarray) -> list[dict]:
    """Compute real 512x512 Mandrill encryption benchmarks (Grayscale & RGB) for all 3 S-Boxes."""
    sboxes = [
        ("Crypto-WGAN-GP (Usulan)", sbox_wgan),
        ("S-Box44 (Alamsyah 2025)", SBOX_44_ALAMSYAH),
        ("AES Standar (FIPS-197)", AES_SBOX),
    ]
    rows = []
    for channel_mode in ["Grayscale", "RGB"]:
        img = load_mandrill(data_dir, mode=channel_mode, resolution=512)
        plain_ent = calc_entropy(img)
        plain_corr = calc_adjacent_correlation(img)["mean_abs"]

        # Modify 1 LSB at center pixel for NPCR/UACI/NBCR
        mod_img = img.copy()
        h, w = img.shape[:2]
        if img.ndim == 2:
            mod_img[h // 2, w // 2] ^= 1
        else:
            mod_img[h // 2, w // 2, 0] ^= 1

        for name, sb in sboxes:
            t0 = time.time()
            c1 = encrypt_image(img, sb, secret_key="CRYPTO-WGAN-BENCH-2026", iv_str="MANDRILL-IV-5120", rounds=3)
            t_enc = time.time() - t0

            t1 = time.time()
            dec = decrypt_image(c1, sb, secret_key="CRYPTO-WGAN-BENCH-2026", iv_str="MANDRILL-IV-5120", rounds=3)
            t_dec = time.time() - t1
            lossless = bool(np.array_equal(img, dec))
            assert lossless, f"Dekripsi gagal pada {name} ({channel_mode})"

            c2 = encrypt_image(mod_img, sb, secret_key="CRYPTO-WGAN-BENCH-2026", iv_str="MANDRILL-IV-5120", rounds=3)
            npcr, uaci, nbcr = calc_npcr_uaci_nbcr(c1, c2)
            cipher_ent = calc_entropy(c1)
            chi2 = calc_chi_square(c1)
            cipher_corr = calc_adjacent_correlation(c1)["mean_abs"]

            rows.append(
                {
                    "S-Box": name,
                    "Kanal": channel_mode,
                    "Resolusi": "512x512",
                    "Lossless": lossless,
                    "Entropy Plain": round(plain_ent, 6),
                    "Entropy Cipher": round(cipher_ent, 6),
                    "Chi-Square": round(chi2, 2),
                    "Corr Plain |r|": round(plain_corr, 4),
                    "Corr Cipher |r|": round(cipher_corr, 5),
                    "NPCR (%)": round(npcr, 4),
                    "UACI (%)": round(uaci, 4),
                    "NBCR (%)": round(nbcr, 4),
                    "Enc (s)": round(t_enc, 3),
                    "Dec (s)": round(t_dec, 4),
                }
            )

    bench_path = os.path.join(models_dir, "mandrill_benchmarks.json")
    with open(bench_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Train and export Crypto-WGAN-GP S-Box model into models/<model-name>/.")
    parser.add_argument("--model-name", type=str, default="wgan", help="Subdirectory name inside models/ (e.g., wgan, wgan_v2).")
    parser.add_argument("--epochs", type=int, default=400, help="Number of WGAN-GP training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size.")
    parser.add_argument("--n-generate", type=int, default=1024, help="Candidate batch size for best S-Box export.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    safe_name = "".join(ch for ch in args.model_name.strip().lower().replace(" ", "_") if ch.isalnum() or ch in ("_", "-")) or "wgan"
    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, "models", safe_name)
    data_dir = os.path.join(base_dir, "data")

    print("[1/3] Memuat citra standar Mandrill (512x512)...")
    mandrill_gray = load_mandrill(data_dir, mode="Grayscale", resolution=512)
    mandrill_seed = float(np.mean(mandrill_gray) / 255.0)
    print(f"      Mandrill loaded: shape={mandrill_gray.shape}, mean={mandrill_gray.mean():.4f}, seed={mandrill_seed:.8f}")

    print(f"[2/3] Melatih Differentiable Crypto-WGAN-GP ({args.epochs} epochs) & export ke {models_dir} ...")

    def _log_progress(ep: int, total: int, stats: dict):
        if ep == 1 or ep % 50 == 0 or ep == total:
            print(
                f"      Epoch {ep:3d}/{total} | D_loss={stats['D']:+.4f} | "
                f"|SAC-0.5|={stats['sac_err']:.5f} | |BIC_SAC-0.5|={stats['bicsac_err']:.5f}"
            )

    metadata = train_and_export_wgan(
        models_dir=models_dir,
        mandrill_seed=mandrill_seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        n_generate=args.n_generate,
        seed=args.seed,
        progress_cb=_log_progress,
    )

    m = metadata["metrics_summary"]
    print("\n=== Hasil Model Crypto-WGAN-GP Ter-export ===")
    print(f"  Waktu Training   : {metadata['train_seconds']} detik ({metadata['backend_trained']})")
    print(f"  Valid Generated  : {metadata['valid_generated_count']}/{metadata['total_sampled']} matriks full-rank unik")
    print(f"  NL / DU / BIC-NL : {m['nl_avg']:.0f} / {m['DU']} / {m['bic_nl']:.0f}")
    print(f"  SAC / BIC-SAC    : {m['sac']:.5f} / {m['bic_sac']:.5f}")
    print(f"  LAP / DAP        : {m['lap']:.6f} / {m['dap']:.6f}")
    print(f"  Skor S (Eq. 9)   : {m['S_eq9']:.5f} | SV (Eq. 20): {m['SV_eq20']:.6f}")
    print(f"  Fixed Points     : {m['fixed_pts']} titik | Konstanta C: {metadata['affine_C_hex']}")

    print("\n[3/3] Menghitung benchmark enkripsi citra Mandrill 512x512 (Grayscale & RGB)...")
    sbox_best = np.load(os.path.join(models_dir, "sbox_wgan_best.npy"))
    rows = compute_mandrill_benchmarks(data_dir, models_dir, sbox_best)
    print(f"      Tersimpan {len(rows)} baris benchmark ke models/mandrill_benchmarks.json")

    print("\nDaftar file pada folder models/:")
    for fname in sorted(os.listdir(models_dir)):
        fpath = os.path.join(models_dir, fname)
        print(f"  - {fname} ({os.path.getsize(fpath):,} bytes)")


if __name__ == "__main__":
    main()
