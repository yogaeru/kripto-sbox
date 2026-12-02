"""
Galois Field GF(2^8) arithmetic, S-Box benchmarks (AES FIPS-197 & S-Box44 Alamsyah et al. 2025),
and complete cryptographic evaluation metrics (Eq. 1 - Eq. 20 of Alamsyah et al., 2025).
"""

from __future__ import annotations

import numpy as np

PARITY_LUT = np.array([bin(i).count("1") & 1 for i in range(256)], dtype=np.uint8)
X_VEC = np.arange(256, dtype=np.uint8)
PAIRS_J, PAIRS_K = np.triu_indices(8, k=1)


def gf256_mul(a: int, b: int, poly: int = 0x11B) -> int:
    """Multiply two bytes in GF(2^8) modulo an irreducible polynomial."""
    res = 0
    for _ in range(8):
        if b & 1:
            res ^= a
        hi = a & 0x80
        a = (a << 1) & 0xFF
        if hi:
            a ^= poly & 0xFF
        b >>= 1
    return res


def build_gf256_inv_table(poly: int = 0x11B) -> np.ndarray:
    """Build multiplicative inverse lookup table in GF(2^8), mapping 0 -> 0."""
    inv = np.zeros(256, dtype=np.uint8)
    for a in range(1, 256):
        for b in range(1, 256):
            if gf256_mul(a, b, poly) == 1:
                inv[a] = b
                break
    return inv


def gf2_rank8_mat(K_mat: np.ndarray) -> int:
    """Compute GF(2) rank of an 8x8 binary matrix."""
    rows = [sum(int(K_mat[r, c]) << c for c in range(8)) for r in range(8)]
    rank = 0
    for col in range(8):
        mask = 1 << col
        pivot = -1
        for r in range(rank, 8):
            if rows[r] & mask:
                pivot = r
                break
        if pivot == -1:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        for r in range(8):
            if r != rank and (rows[r] & mask):
                rows[r] ^= rows[rank]
        rank += 1
    return rank


def synthesize_sbox_from_K_C(inv_tbl: np.ndarray, K_mat: np.ndarray, C_byte: int = 0x63) -> np.ndarray:
    """
    Deterministic GF(2^8) affine synthesis layer (Eq. 2, Alamsyah et al. 2025):
      B(X) = (K . X^(-1) + C) mod 2
    """
    inv_x = inv_tbl[X_VEC]
    out = np.zeros(256, dtype=np.uint8)
    for row_j in range(8):
        row_mask = sum(int(K_mat[row_j, col_m]) << col_m for col_m in range(8))
        out |= PARITY_LUT[row_mask & inv_x] << row_j
    return out ^ np.uint8(C_byte)


INV_AES = build_gf256_inv_table(0x11B)

KAES_MAT = np.array(
    [
        [int(c) for c in row]
        for row in [
            "10001111",
            "11000111",
            "11100011",
            "11110001",
            "11111000",
            "01111100",
            "00111110",
            "00011111",
        ]
    ],
    dtype=np.uint8,
)

K44_MAT = np.array(
    [
        [int(c) for c in row]
        for row in [
            "01010111",
            "10101011",
            "11010101",
            "11101010",
            "01110101",
            "10111010",
            "01011101",
            "10101110",
        ]
    ],
    dtype=np.uint8,
)

AES_SBOX = synthesize_sbox_from_K_C(INV_AES, KAES_MAT, 0x63)
SBOX_44_ALAMSYAH = synthesize_sbox_from_K_C(INV_AES, K44_MAT, 0x63)


def fwht_256(polarity_matrix: np.ndarray) -> np.ndarray:
    """Vectorized Fast Walsh-Hadamard Transform along the last axis (length 256)."""
    res = polarity_matrix.astype(np.int32).copy()
    h = 1
    while h < 256:
        view = res.reshape(*res.shape[:-1], -1, 2 * h)
        x = view[..., :h].copy()
        y = view[..., h:].copy()
        view[..., :h] = x + y
        view[..., h:] = x - y
        h *= 2
    return res


def quick_sac_bicsac_S(sbox: np.ndarray) -> tuple[float, float, float]:
    """Fast computation of Alamsyah Eq. (9) score S, SAC, and BIC-SAC."""
    sbox = np.asarray(sbox, dtype=np.uint8)
    diffs = np.empty((8, 256), dtype=np.uint8)
    for i in range(8):
        diffs[i] = sbox ^ sbox[X_VEC ^ (1 << i)]
    db = (diffs[:, None, :] >> np.arange(8)[None, :, None]) & 1
    sac_v = float(db.mean())
    bicsac_v = float((db[:, PAIRS_J, :] ^ db[:, PAIRS_K, :]).mean())
    s_eq9 = (abs(sac_v - 0.5) + abs(bicsac_v - 0.5)) / 2.0
    return s_eq9, sac_v, bicsac_v


def full_sbox_evaluation(sbox: np.ndarray) -> dict:
    """
    Compute complete cryptographic strength metrics for an 8x8 S-Box:
    - Balance Test (Eq. 1), Bijectivity, Fixed Points & Opposite Fixed Points
    - Nonlinearity (8 coordinate functions & all 255 linear masks) via FWHT
    - Differential Uniformity (DU) & DAP (Eq. 8)
    - Linear Approximation Probability (LAP, Eq. 7)
    - SAC & 8x8 SAC Matrix (Eq. 6, Table 10 & 17)
    - BIC-NL, BIC-SAC & 8x8 BIC-SAC Matrix (Table 11, 12 & 18)
    - Proximity Score S (Eq. 9), Component Mean St (Eq. 15-16), Strength Value SV (Eq. 20)
    """
    sbox = np.asarray(sbox, dtype=np.uint8).ravel()
    if sbox.size != 256:
        raise ValueError(f"S-Box harus berisi tepat 256 elemen, ditemukan {sbox.size}.")

    bits = ((sbox[None, :] >> np.arange(8)[:, None]) & 1).astype(np.int32)

    zeros_per_bit = np.sum(bits == 0, axis=1)
    ones_per_bit = np.sum(bits == 1, axis=1)
    is_balanced = bool(np.all(zeros_per_bit == 128) and np.all(ones_per_bit == 128))

    unique_cnt = int(len(np.unique(sbox)))
    is_bijective = bool((unique_cnt == 256) and (int(sbox.min()) == 0) and (int(sbox.max()) == 255))
    fixed_pts = int(np.sum(sbox == X_VEC))
    opp_fixed_pts = int(np.sum(sbox == (0xFF ^ X_VEC)))

    # Nonlinearity over 8 coordinate functions
    walsh_coord = fwht_256(1 - 2 * bits)
    nl_coord = 128.0 - 0.5 * np.max(np.abs(walsh_coord), axis=1)

    # Nonlinearity over all 255 non-zero linear output masks + LAP
    masks = np.arange(1, 256, dtype=np.uint8)
    masked_parity = np.zeros((255, 256), dtype=np.int32)
    for b in range(8):
        masked_parity ^= ((masks >> b) & 1)[:, None] * bits[b][None, :]
    walsh_all = fwht_256(1 - 2 * masked_parity)
    nl_all_min = float(128.0 - 0.5 * np.max(np.abs(walsh_all)))
    lap_max = float(np.max(np.abs(walsh_all[:, 1:]))) / 512.0

    # DU & DAP
    du_val = max(int(np.bincount(sbox ^ sbox[X_VEC ^ dx], minlength=256).max()) for dx in range(1, 256))
    dap_max = du_val / 256.0

    # SAC & 8x8 SAC dependency matrix
    sac_matrix = np.zeros((8, 8), dtype=np.float64)
    diffs = []
    for i in range(8):
        d = sbox ^ sbox[X_VEC ^ (1 << i)]
        diffs.append(d)
        for j in range(8):
            sac_matrix[i, j] = np.mean((d >> j) & 1)
    sac_avg = float(np.mean(sac_matrix))
    sac_max_err = float(np.max(np.abs(sac_matrix - 0.5)))

    # BIC-NL & BIC-SAC & 8x8 BIC-SAC matrix
    bic_nl_list, bic_sac_list = [], []
    bic_sac_matrix = np.full((8, 8), np.nan, dtype=np.float64)
    for j in range(8):
        for k in range(8):
            if j == k:
                continue
            xor_fk = bits[j] ^ bits[k]
            nl_jk = 128.0 - 0.5 * float(np.max(np.abs(fwht_256(1 - 2 * xor_fk))))
            sac_jk = float(np.mean([np.mean(((diffs[i] >> j) & 1) ^ ((diffs[i] >> k) & 1)) for i in range(8)]))
            bic_sac_matrix[j, k] = sac_jk
            if j < k:
                bic_nl_list.append(nl_jk)
                bic_sac_list.append(sac_jk)

    bic_nl_avg = float(np.mean(bic_nl_list))
    bic_sac_avg = float(np.mean(bic_sac_list))

    # Alamsyah et al. (2025) composite strength metrics
    s_eq9 = (abs(sac_avg - 0.5) + abs(bic_sac_avg - 0.5)) / 2.0
    st_mean = (float(nl_coord.mean()) + sac_avg + bic_nl_avg + bic_sac_avg + lap_max + dap_max) / 6.0
    sv_eq20 = (120.0 - float(nl_coord.mean())) + abs(0.5 - sac_avg) + (120.0 - bic_nl_avg) + abs(0.5 - bic_sac_avg)

    return {
        "is_balanced": is_balanced,
        "zeros_per_bit": zeros_per_bit,
        "ones_per_bit": ones_per_bit,
        "is_bijective": is_bijective,
        "unique_cnt": unique_cnt,
        "fixed_pts": fixed_pts,
        "opp_fixed_pts": opp_fixed_pts,
        "DU": du_val,
        "nl_min": float(nl_coord.min()),
        "nl_max": float(nl_coord.max()),
        "nl_avg": float(nl_coord.mean()),
        "nl_all_min": nl_all_min,
        "sac": sac_avg,
        "abs_sac": abs(0.5 - sac_avg),
        "sac_max_err": sac_max_err,
        "sac_matrix": sac_matrix,
        "bic_nl": bic_nl_avg,
        "bic_sac": bic_sac_avg,
        "abs_bicsac": abs(0.5 - bic_sac_avg),
        "bic_sac_matrix": bic_sac_matrix,
        "lap": lap_max,
        "dap": dap_max,
        "S_eq9": s_eq9,
        "St_mean": st_mean,
        "SV_eq20": sv_eq20,
    }


def calc_improvements_vs_aes(res_cand: dict, res_aes: dict) -> dict:
    """Percentage improvements S_SAC (Eq. 10), S_BIC_SAC (Eq. 11), and S_t (Eq. 12/19)."""
    return {
        "S_SAC_pct": ((res_aes["sac"] - res_cand["sac"]) / res_cand["sac"]) * 100.0,
        "S_BIC_SAC_pct": ((res_aes["bic_sac"] - res_cand["bic_sac"]) / res_cand["bic_sac"]) * 100.0,
        "S_t_pct": ((res_aes["St_mean"] - res_cand["St_mean"]) / res_cand["St_mean"]) * 100.0,
    }


def parse_uploaded_sbox(raw_bytes: bytes, filename: str) -> np.ndarray:
    """Parse an uploaded .npy, .csv, or .txt S-Box file into a 256-element uint8 array."""
    import io
    import re

    lower = filename.lower()
    if lower.endswith(".npy"):
        arr = np.load(io.BytesIO(raw_bytes))
        arr = np.asarray(arr).ravel()
    else:
        text = raw_bytes.decode("utf-8", errors="ignore").strip()
        tokens = re.findall(r"0x[0-9a-fA-F]+|[0-9a-fA-F]+", text)
        # Detect hex if any token contains a-f/A-F or starts with 0x
        is_hex = any(tok.lower().startswith("0x") or any(c in "abcdefABCDEF" for c in tok) for tok in tokens)
        # Filter out header labels like "0x0_" if present from exported CSV
        cleaned = []
        for tok in tokens:
            if tok.lower().startswith("0x"):
                cleaned.append(int(tok, 16))
            elif is_hex:
                cleaned.append(int(tok, 16))
            else:
                cleaned.append(int(tok, 10))
        arr = np.array(cleaned, dtype=np.int64)
        # If CSV had row/col headers, keep last 256 valid 0..255 entries when exact size > 256
        if arr.size > 256:
            # Try parsing via csv rows skipping header/index
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            vals = []
            for ln in lines:
                parts = [p.strip() for p in re.split(r"[,;\s\t]+", ln) if p.strip()]
                if len(parts) == 17:
                    parts = parts[1:]  # skip row index
                if len(parts) == 16:
                    try:
                        row_vals = [int(p, 16) if (is_hex or p.lower().startswith("0x")) else int(p, 10) for p in parts]
                        vals.extend(row_vals)
                    except ValueError:
                        continue
            if len(vals) == 256:
                arr = np.array(vals, dtype=np.int64)

    if arr.size != 256:
        raise ValueError(f"File harus berisi tepat 256 nilai integer 0-255 (ditemukan {arr.size} nilai).")
    if arr.min() < 0 or arr.max() > 255:
        raise ValueError(f"Nilai S-Box harus berada di rentang 0..255 (ditemukan [{arr.min()}, {arr.max()}]).")
    return arr.astype(np.uint8)
