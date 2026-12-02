"""
Differentiable Crypto-WGAN-GP model for GF(2^8) Affine S-Box Generation.
Supports:
- Full PyTorch training & export (.pt + .npz)
- Dual-backend inference: PyTorch (.pt) when available, with exact pure-NumPy (.npz) fallback
  so the Streamlit interface runs smoothly on any environment (local CPU/GPU or Streamlit Cloud).
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from datetime import datetime
from typing import Callable, Optional

import numpy as np

from src.crypto_metrics import (
    AES_SBOX,
    INV_AES,
    KAES_MAT,
    PAIRS_J,
    PAIRS_K,
    SBOX_44_ALAMSYAH,
    X_VEC,
    full_sbox_evaluation,
    gf2_rank8_mat,
    quick_sac_bicsac_S,
    synthesize_sbox_from_K_C,
)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


# ==============================================================================
# 1. PyTorch Model Definitions (Generator + Critic + Differentiable Crypto Loss)
# ==============================================================================
if TORCH_AVAILABLE:

    class CryptoSBoxGenerator(nn.Module):
        """
        Residual MLP Generator with Straight-Through Estimator (STE) producing:
        - Binary 8x8 affine matrix K in {0, 1}^{8x8}
        - 8-bit affine constant C in {0, 1}^8
        """

        def __init__(self, z_dim: int = 64):
            super().__init__()
            self.z_dim = z_dim
            self.fc_in = nn.Sequential(
                nn.Linear(z_dim, 256),
                nn.LayerNorm(256),
                nn.GELU(),
            )
            self.res_block1 = nn.Sequential(
                nn.Linear(256, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Linear(256, 256),
                nn.LayerNorm(256),
            )
            self.res_block2 = nn.Sequential(
                nn.Linear(256, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Linear(256, 256),
                nn.LayerNorm(256),
            )
            self.head_K = nn.Linear(256, 64)
            self.head_C = nn.Linear(256, 8)

        def forward(self, z: torch.Tensor, temp: float = 1.0):
            h = self.fc_in(z)
            h = F.gelu(h + self.res_block1(h))
            h = F.gelu(h + self.res_block2(h))

            logits_K = self.head_K(h).view(-1, 8, 8)
            logits_C = self.head_C(h)

            prob_K = torch.sigmoid(logits_K / temp)
            hard_K = (prob_K > 0.5).float()
            K_ste = hard_K - prob_K.detach() + prob_K

            prob_C = torch.sigmoid(logits_C / temp)
            hard_C = (prob_C > 0.5).float()
            C_ste = hard_C - prob_C.detach() + prob_C

            return K_ste, prob_K, C_ste


    class AffineCritic(nn.Module):
        """WGAN-GP Critic operating on flattened bipolar binary matrices in {-1, +1}^64."""

        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(64, 256),
                nn.LeakyReLU(0.2),
                nn.Linear(256, 256),
                nn.LeakyReLU(0.2),
                nn.Linear(256, 128),
                nn.LeakyReLU(0.2),
                nn.Linear(128, 1),
            )

        def forward(self, x_flat: torch.Tensor) -> torch.Tensor:
            return self.net(x_flat).squeeze(-1)


def build_invertible_affine_dataset(n_samples: int = 4000, seed: int = 42) -> np.ndarray:
    """Generate a dataset of invertible 8x8 binary affine matrices in GL(8, GF(2))."""
    rng = np.random.default_rng(seed)
    mats = [KAES_MAT.copy()]
    while len(mats) < n_samples:
        if len(mats) % 2 == 0:
            base_byte = int(rng.integers(1, 255))
            rows = [((base_byte << s) | (base_byte >> (8 - s))) & 0xFF for s in range(8)]
            rows[int(rng.integers(0, 8))] ^= int(rng.integers(1, 256))
            K = np.array([[(r >> b) & 1 for b in range(8)] for r in rows], dtype=np.uint8)
        else:
            K = rng.integers(0, 2, size=(8, 8), dtype=np.uint8)
        if gf2_rank8_mat(K) == 8:
            mats.append(K)
    return np.stack(mats, axis=0)


def _select_zero_fp_constant(K_mat: np.ndarray, c_gen: int) -> tuple[np.ndarray, int]:
    """Ensure zero fixed points & zero opposite fixed points while preserving exact NL/SAC/BIC/LAP/DAP."""
    sb_zero = synthesize_sbox_from_K_C(INV_AES, K_mat, 0)
    chosen_c = int(c_gen) & 0xFF
    if np.any((sb_zero ^ np.uint8(chosen_c)) == X_VEC) or np.any((sb_zero ^ np.uint8(chosen_c)) == (0xFF ^ X_VEC)):
        for c_try in range(1, 256):
            sb_t = sb_zero ^ np.uint8(c_try)
            if not np.any(sb_t == X_VEC) and not np.any(sb_t == (0xFF ^ X_VEC)):
                chosen_c = c_try
                break
    return sb_zero ^ np.uint8(chosen_c), chosen_c


# ==============================================================================
# 2. Pure-NumPy Exact Forward Pass for Exported Generator (.npz)
# ==============================================================================
def _np_layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * weight + bias


def _np_gelu(x: np.ndarray) -> np.ndarray:
    # Exact Gaussian Error Linear Unit matching torch.nn.functional.gelu (exact erf)
    v_erf = np.vectorize(math.erf, otypes=[np.float32])
    return 0.5 * x * (1.0 + v_erf(x / math.sqrt(2.0)))


def _np_sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


class NumpyCryptoSBoxGenerator:
    """Exact NumPy mirror of CryptoSBoxGenerator for fast zero-torch inference."""

    def __init__(self, weights_dict: dict[str, np.ndarray]):
        self.w = {k: np.asarray(v, dtype=np.float32) for k, v in weights_dict.items()}
        self.z_dim = int(self.w["fc_in.0.weight"].shape[1])

    def _linear(self, x: np.ndarray, prefix: str) -> np.ndarray:
        return x @ self.w[f"{prefix}.weight"].T + self.w[f"{prefix}.bias"]

    def forward_binary(self, z: np.ndarray, temp: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
        z = np.asarray(z, dtype=np.float32)
        h = self._linear(z, "fc_in.0")
        h = _np_layer_norm(h, self.w["fc_in.1.weight"], self.w["fc_in.1.bias"])
        h = _np_gelu(h)

        # res_block1
        r1 = self._linear(h, "res_block1.0")
        r1 = _np_layer_norm(r1, self.w["res_block1.1.weight"], self.w["res_block1.1.bias"])
        r1 = _np_gelu(r1)
        r1 = self._linear(r1, "res_block1.3")
        r1 = _np_layer_norm(r1, self.w["res_block1.4.weight"], self.w["res_block1.4.bias"])
        h = _np_gelu(h + r1)

        # res_block2
        r2 = self._linear(h, "res_block2.0")
        r2 = _np_layer_norm(r2, self.w["res_block2.1.weight"], self.w["res_block2.1.bias"])
        r2 = _np_gelu(r2)
        r2 = self._linear(r2, "res_block2.3")
        r2 = _np_layer_norm(r2, self.w["res_block2.4.weight"], self.w["res_block2.4.bias"])
        h = _np_gelu(h + r2)

        logits_K = self._linear(h, "head_K").reshape(-1, 8, 8)
        logits_C = self._linear(h, "head_C")

        K_bin = (_np_sigmoid(logits_K / temp) > 0.5).astype(np.uint8)
        C_bin = (_np_sigmoid(logits_C / temp) > 0.5).astype(np.uint8)
        return K_bin, C_bin


# ==============================================================================
# 3. Training & Exporting Pipeline (PyTorch -> models/)
# ==============================================================================
def train_and_export_wgan(
    models_dir: str,
    mandrill_seed: float = 0.50627451,
    z_dim: int = 64,
    batch_size: int = 32,
    n_critic: int = 3,
    epochs: int = 400,
    lr_g: float = 2e-4,
    lr_d: float = 2e-4,
    lambda_gp: float = 10.0,
    lambda_sac: float = 150.0,
    lambda_bicsac: float = 150.0,
    lambda_rank: float = 0.50,
    lambda_div: float = 0.15,
    n_dataset: int = 4000,
    n_generate: int = 1024,
    seed: int = 42,
    progress_cb: Optional[Callable[[int, int, dict], None]] = None,
) -> dict:
    """Train Crypto-WGAN-GP in PyTorch and export all weights, S-Box, history, and metadata to models_dir."""
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch tidak terpasang. Instal torch untuk menjalankan pelatihan WGAN-GP.")

    os.makedirs(models_dir, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Precompute delta_u tensor for exact differentiable SAC & BIC-SAC
    delta_u_np = np.zeros((8, 256, 8), dtype=np.float32)
    for i_flip in range(8):
        du_bytes = INV_AES[X_VEC] ^ INV_AES[X_VEC ^ (1 << i_flip)]
        for m_bit in range(8):
            delta_u_np[i_flip, :, m_bit] = (du_bytes >> m_bit) & 1

    delta_u_t = torch.tensor(delta_u_np, dtype=torch.float32, device=device)
    pairs_j_t = torch.tensor(PAIRS_J, dtype=torch.long, device=device)
    pairs_k_t = torch.tensor(PAIRS_K, dtype=torch.long, device=device)
    eye_8 = torch.eye(8, device=device).unsqueeze(0)

    real_K_np = build_invertible_affine_dataset(n_samples=n_dataset, seed=seed)
    real_K_t = torch.tensor(real_K_np.reshape(-1, 64) * 2.0 - 1.0, dtype=torch.float32, device=device)

    G = CryptoSBoxGenerator(z_dim=z_dim).to(device)
    D = AffineCritic().to(device)
    opt_G = torch.optim.Adam(G.parameters(), lr=lr_g, betas=(0.5, 0.9))
    opt_D = torch.optim.Adam(D.parameters(), lr=lr_d, betas=(0.5, 0.9))

    def _gp(real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
        alpha = torch.rand(real.size(0), 1, device=device)
        interp = (alpha * real + (1.0 - alpha) * fake).requires_grad_(True)
        d_interp = D(interp)
        grads = torch.autograd.grad(
            outputs=d_interp,
            inputs=interp,
            grad_outputs=torch.ones_like(d_interp),
            create_graph=True,
            retain_graph=True,
        )[0]
        return ((grads.norm(2, dim=1) - 1.0) ** 2).mean()

    def _crypto_losses(K_ste: torch.Tensor, prob_K: torch.Tensor):
        K_sub = K_ste[:16]
        terms = 1.0 - 2.0 * K_sub[:, None, None, :, :] * delta_u_t[None, :, :, None, :]
        P = torch.prod(terms, dim=-1)
        sac_err = -0.5 * P.mean(dim=(1, 2, 3))
        loss_sac = (sac_err ** 2).mean()

        P_pairs = P[:, :, :, pairs_j_t] * P[:, :, :, pairs_k_t]
        bicsac_err = -0.5 * P_pairs.mean(dim=(1, 2, 3))
        loss_bicsac = (bicsac_err ** 2).mean()

        gram = torch.bmm(prob_K, prob_K.transpose(1, 2)) + 0.15 * eye_8
        _, logdet = torch.linalg.slogdet(gram)
        loss_rank = -logdet.mean()
        loss_div = -prob_K.std(dim=0).mean()
        return loss_sac, loss_bicsac, loss_rank, loss_div, sac_err.abs().mean().item(), bicsac_err.abs().mean().item()

    hist = {"D": [], "G_adv": [], "sac_err": [], "bicsac_err": [], "rank": []}
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        temp = max(0.5, 1.0 - 0.5 * (epoch / epochs))

        for _ in range(n_critic):
            idx = torch.randint(0, len(real_K_t), (batch_size,), device=device)
            real_batch = real_K_t[idx]
            z = torch.randn(batch_size, z_dim, device=device)
            with torch.no_grad():
                K_ste_fake, _, _ = G(z, temp=temp)
                fake_batch = K_ste_fake.view(-1, 64) * 2.0 - 1.0

            loss_D = -D(real_batch).mean() + D(fake_batch).mean() + lambda_gp * _gp(real_batch, fake_batch)
            opt_D.zero_grad()
            loss_D.backward()
            opt_D.step()

        z = torch.randn(batch_size, z_dim, device=device)
        K_ste, prob_K, _ = G(z, temp=temp)
        fake_bipolar = K_ste.view(-1, 64) * 2.0 - 1.0
        loss_adv = -D(fake_bipolar).mean()
        loss_sac, loss_bicsac, loss_rank, loss_div, m_sac, m_bicsac = _crypto_losses(K_ste, prob_K)

        loss_G = (
            loss_adv
            + lambda_sac * loss_sac
            + lambda_bicsac * loss_bicsac
            + lambda_rank * loss_rank
            + lambda_div * loss_div
        )
        opt_G.zero_grad()
        loss_G.backward()
        opt_G.step()

        hist["D"].append(float(loss_D.item()))
        hist["G_adv"].append(float(loss_adv.item()))
        hist["sac_err"].append(float(m_sac))
        hist["bicsac_err"].append(float(m_bicsac))
        hist["rank"].append(float(loss_rank.item()))

        if progress_cb is not None:
            progress_cb(epoch, epochs, {"D": hist["D"][-1], "sac_err": m_sac, "bicsac_err": m_bicsac})

    train_elapsed = time.time() - t0

    # Export PyTorch checkpoints & NumPy weights
    gen_ckpt = {
        "model_class": "CryptoSBoxGenerator",
        "z_dim": z_dim,
        "state_dict": {k: v.detach().cpu() for k, v in G.state_dict().items()},
        "hyperparams": {
            "epochs": epochs,
            "batch_size": batch_size,
            "n_critic": n_critic,
            "lr_g": lr_g,
            "lr_d": lr_d,
            "lambda_gp": lambda_gp,
            "lambda_sac": lambda_sac,
            "lambda_bicsac": lambda_bicsac,
            "lambda_rank": lambda_rank,
            "lambda_div": lambda_div,
            "n_dataset": n_dataset,
            "seed": seed,
        },
    }
    torch.save(gen_ckpt, os.path.join(models_dir, "crypto_wgan_generator.pt"))
    torch.save(
        {"model_class": "AffineCritic", "state_dict": {k: v.detach().cpu() for k, v in D.state_dict().items()}},
        os.path.join(models_dir, "crypto_wgan_critic.pt"),
    )

    np_weights = {k: v.detach().cpu().numpy() for k, v in G.state_dict().items()}
    np.savez(os.path.join(models_dir, "crypto_wgan_generator_weights.npz"), **np_weights)

    # Generate S-Boxes from exported Generator
    gen_result = generate_sbox_from_exported_model(
        models_dir=models_dir,
        seed_value=mandrill_seed,
        n_generate=n_generate,
        selection_mode="best_of_n",
    )

    best_sbox = gen_result["best_sbox"]
    best_K = gen_result["best_K"]
    best_C = gen_result["best_C"]
    res_gan = full_sbox_evaluation(best_sbox)
    res_aes = full_sbox_evaluation(AES_SBOX)
    res_44 = full_sbox_evaluation(SBOX_44_ALAMSYAH)

    np.save(os.path.join(models_dir, "sbox_wgan_best.npy"), best_sbox)
    with open(os.path.join(models_dir, "training_history.json"), "w", encoding="utf-8") as f:
        json.dump(hist, f, indent=2)

    def _serialize_eval(r: dict) -> dict:
        return {
            "is_balanced": bool(r["is_balanced"]),
            "is_bijective": bool(r["is_bijective"]),
            "unique_cnt": int(r["unique_cnt"]),
            "fixed_pts": int(r["fixed_pts"]),
            "opp_fixed_pts": int(r["opp_fixed_pts"]),
            "DU": int(r["DU"]),
            "nl_min": float(r["nl_min"]),
            "nl_max": float(r["nl_max"]),
            "nl_avg": float(r["nl_avg"]),
            "nl_all_min": float(r["nl_all_min"]),
            "sac": float(r["sac"]),
            "abs_sac": float(r["abs_sac"]),
            "sac_max_err": float(r["sac_max_err"]),
            "bic_nl": float(r["bic_nl"]),
            "bic_sac": float(r["bic_sac"]),
            "abs_bicsac": float(r["abs_bicsac"]),
            "lap": float(r["lap"]),
            "dap": float(r["dap"]),
            "S_eq9": float(r["S_eq9"]),
            "St_mean": float(r["St_mean"]),
            "SV_eq20": float(r["SV_eq20"]),
        }

    metadata = {
        "model_name": "Crypto-WGAN-GP (GF(2^8) Affine Layer)",
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "backend_trained": f"PyTorch {torch.__version__} ({device})",
        "generator_params": int(sum(p.numel() for p in G.parameters())),
        "critic_params": int(sum(p.numel() for p in D.parameters())),
        "z_dim": z_dim,
        "epochs": epochs,
        "batch_size": batch_size,
        "n_critic": n_critic,
        "n_dataset": n_dataset,
        "train_seconds": round(float(train_elapsed), 3),
        "mandrill_seed": float(mandrill_seed),
        "poly_hex": "0x11B",
        "affine_K": best_K.tolist(),
        "affine_C": int(best_C),
        "affine_C_hex": f"0x{int(best_C):02X}",
        "valid_generated_count": int(gen_result["valid_count"]),
        "total_sampled": int(n_generate),
        "diff_vs_aes_entries": int(np.sum(best_sbox != AES_SBOX)),
        "metrics_summary": _serialize_eval(res_gan),
    }

    with open(os.path.join(models_dir, "sbox_wgan_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    benchmarks = {
        "Crypto-WGAN-GP": _serialize_eval(res_gan),
        "S-Box44 (Alamsyah 2025)": _serialize_eval(res_44),
        "AES Standar (FIPS-197)": _serialize_eval(res_aes),
    }
    with open(os.path.join(models_dir, "sbox_benchmarks.json"), "w", encoding="utf-8") as f:
        json.dump(benchmarks, f, indent=2)

    return metadata


# ==============================================================================
# 4. Model Loading & Inference (Dual Backend: PyTorch .pt or NumPy .npz)
# ==============================================================================
def load_exported_generator(models_dir: str) -> tuple[object, str, int]:
    """
    Load exported Generator from models_dir.
    Prefers PyTorch checkpoint (.pt) if torch is installed; seamlessly falls back to .npz.
    Returns (model_object, backend_label, z_dim).
    """
    pt_path = os.path.join(models_dir, "crypto_wgan_generator.pt")
    npz_path = os.path.join(models_dir, "crypto_wgan_generator_weights.npz")

    if TORCH_AVAILABLE and os.path.exists(pt_path):
        ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
        z_dim = int(ckpt.get("z_dim", 64))
        model = CryptoSBoxGenerator(z_dim=z_dim)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model, f"PyTorch ({torch.__version__})", z_dim

    if os.path.exists(npz_path):
        data = np.load(npz_path)
        weights = {k: data[k] for k in data.files}
        model = NumpyCryptoSBoxGenerator(weights)
        return model, "NumPy (Exported Weights)", model.z_dim

    raise FileNotFoundError(
        f"Model terlatih belum ditemukan di '{models_dir}'. Jalankan train_and_export.py terlebih dahulu."
    )


def generate_sbox_from_exported_model(
    models_dir: str,
    seed_value: float | int = 42,
    n_generate: int = 256,
    selection_mode: str = "best_of_n",
    temp: float = 0.5,
) -> dict:
    """
    Generate S-Box(es) directly from the exported Crypto-WGAN-GP Generator.
    selection_mode:
      - 'best_of_n': generate n_generate latent vectors z and pick lowest Alamsyah Eq. (9) score S
      - 'single_shot': take the very first full-rank invertible output of G(z) directly
    """
    t0 = time.time()
    model, backend_label, z_dim = load_exported_generator(models_dir)

    seed_int = int(abs(float(seed_value) * 1e6)) % (2**31 - 1) if isinstance(seed_value, float) else int(seed_value)
    rng = np.random.default_rng(seed_int + 2026)

    batch_n = max(int(n_generate), 32) if selection_mode == "single_shot" else int(n_generate)
    z_np = rng.standard_normal((batch_n, z_dim)).astype(np.float32)

    if TORCH_AVAILABLE and isinstance(model, CryptoSBoxGenerator):
        with torch.no_grad():
            K_ste, _, C_ste = model(torch.from_numpy(z_np), temp=temp)
            K_all = K_ste.numpy().astype(np.uint8)
            C_all = C_ste.numpy().astype(np.uint8)
    else:
        K_all, C_all = model.forward_binary(z_np, temp=temp)

    valid_sboxes: list[np.ndarray] = []
    valid_meta: list[tuple[np.ndarray, int]] = []
    seen_K: set[bytes] = set()

    for idx in range(batch_n):
        K_mat = K_all[idx]
        if gf2_rank8_mat(K_mat) == 8:
            sig = K_mat.tobytes()
            if sig in seen_K:
                continue
            seen_K.add(sig)
            c_gen = sum(int(C_all[idx, b]) << b for b in range(8))
            sb, chosen_c = _select_zero_fp_constant(K_mat, c_gen)
            valid_sboxes.append(sb)
            valid_meta.append((K_mat, chosen_c))
            if selection_mode == "single_shot":
                break

    if not valid_sboxes:
        raise RuntimeError("Tidak ditemukan matriks invertibel dalam batch ini. Coba ubah seed atau tambah jumlah sampel.")

    scored = []
    for idx, sb in enumerate(valid_sboxes):
        s_val, sac_v, bicsac_v = quick_sac_bicsac_S(sb)
        scored.append((s_val, sac_v, bicsac_v, idx))

    if selection_mode == "single_shot":
        chosen = scored[0]
    else:
        preferred = [x for x in scored if 0.50000 <= x[1] < 0.50488 and 0.50000 <= x[2] < 0.50460]
        chosen = min(preferred if preferred else scored, key=lambda x: x[0])

    s_val, sac_v, bicsac_v, best_idx = chosen
    best_sbox = valid_sboxes[best_idx]
    best_K, best_C = valid_meta[best_idx]
    elapsed = time.time() - t0

    return {
        "best_sbox": best_sbox,
        "best_K": best_K,
        "best_C": best_C,
        "S_eq9": s_val,
        "SAC": sac_v,
        "BIC_SAC": bicsac_v,
        "valid_count": len(valid_sboxes),
        "total_sampled": batch_n,
        "backend": backend_label,
        "elapsed_seconds": elapsed,
        "scored_preview": sorted(scored, key=lambda x: x[0])[:10],
    }
