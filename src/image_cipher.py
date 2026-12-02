"""
Image Encryption (3-Round Bidirectional CBC with S-Box) & Modified AES-128 Text Cipher,
plus Mandrill dataset loader and image security metrics (Entropy, Chi-Square, Correlation |r|, NPCR, UACI, NBCR).
"""

from __future__ import annotations

import base64
import hashlib
import os
import urllib.request

import numpy as np
from PIL import Image


# ==============================================================================
# 1. Mandrill Dataset Loader (Grayscale & RGB, with auto-download + offline fallback)
# ==============================================================================
def ensure_mandrill_image(data_dir: str, size: tuple[int, int] = (512, 512)) -> tuple[str, str]:
    """Ensure both RGB and Grayscale Mandrill images exist inside data_dir."""
    os.makedirs(data_dir, exist_ok=True)
    gray_path = os.path.join(data_dir, "mandrill_gray.png")
    rgb_path = os.path.join(data_dir, "mandrill_rgb.png")

    if os.path.exists(gray_path) and os.path.exists(rgb_path):
        return rgb_path, gray_path

    urls = [
        "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/baboon.jpg",
        "https://sipi.usc.edu/database/preview/misc/4.2.03.png",
    ]
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                raw = resp.read()
            tmp = os.path.join(data_dir, "mandrill.tmp")
            with open(tmp, "wb") as f:
                f.write(raw)
            img_rgb = Image.open(tmp).convert("RGB").resize(size, Image.Resampling.LANCZOS)
            img_rgb.save(rgb_path)
            img_rgb.convert("L").save(gray_path)
            os.remove(tmp)
            return rgb_path, gray_path
        except Exception:
            continue

    # Offline fallback: high-texture Mandrill-like multi-frequency test image
    h, w = size
    y, x = np.ogrid[:h, :w]
    rng = np.random.default_rng(2026)
    cx, cy = w / 2.0, h / 2.0
    radial = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)

    fur = 42.0 * np.sin(0.18 * x + 0.12 * y) + 32.0 * np.cos(0.31 * x - 0.27 * y) + 22.0 * np.sin(0.05 * radial)
    nose = 62.0 * np.exp(-((x - cx) ** 2) / (2 * (0.09 * w) ** 2)) * np.exp(-((y - cy) ** 2) / (2 * (0.28 * h) ** 2))
    eye_l = -58.0 * np.exp(-((x - 0.38 * w) ** 2 + (y - 0.33 * h) ** 2) / (2 * (0.04 * w) ** 2))
    eye_r = -58.0 * np.exp(-((x - 0.62 * w) ** 2 + (y - 0.33 * h) ** 2) / (2 * (0.04 * w) ** 2))
    cheeks = 48.0 * (
        np.exp(-((x - 0.30 * w) ** 2 + (y - 0.56 * h) ** 2) / (2 * (0.11 * w) ** 2))
        + np.exp(-((x - 0.70 * w) ** 2 + (y - 0.56 * h) ** 2) / (2 * (0.11 * w) ** 2))
    )
    grain = rng.normal(0, 12, size=(h, w))

    r_ch = np.clip(132.0 + fur + 1.15 * nose + eye_l + eye_r - 0.3 * cheeks + grain, 0, 255).astype(np.uint8)
    g_ch = np.clip(124.0 + 0.9 * fur - 0.2 * nose + eye_l + eye_r + 0.4 * cheeks + grain, 0, 255).astype(np.uint8)
    b_ch = np.clip(118.0 + 0.8 * fur - 0.4 * nose + eye_l + eye_r + 1.1 * cheeks + grain, 0, 255).astype(np.uint8)
    rgb = np.stack([r_ch, g_ch, b_ch], axis=-1)

    img_rgb = Image.fromarray(rgb, mode="RGB")
    img_rgb.save(rgb_path)
    img_rgb.convert("L").save(gray_path)
    return rgb_path, gray_path


def load_mandrill(data_dir: str, mode: str = "Grayscale", resolution: int = 512) -> np.ndarray:
    """Load Mandrill image as uint8 array in 'Grayscale' (H, W) or 'RGB' (H, W, 3)."""
    rgb_path, gray_path = ensure_mandrill_image(data_dir)
    if mode.startswith("RGB"):
        img = Image.open(rgb_path).convert("RGB")
    else:
        img = Image.open(gray_path).convert("L")
    if img.size != (resolution, resolution):
        img = img.resize((resolution, resolution), Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.uint8)


# ==============================================================================
# 2. Image Cipher: Multi-Round Bidirectional CBC-like XOR + S-Box Substitution
# ==============================================================================
def _derive_round_keys(secret_key: str, iv_str: str, n_bytes: int, rounds: int) -> tuple:
    digest = hashlib.sha256(f"{secret_key}::{iv_str}".encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    fwd_keys = [rng.integers(0, 256, size=n_bytes, dtype=np.uint8).tobytes() for _ in range(rounds)]
    bwd_keys = [rng.integers(0, 256, size=n_bytes, dtype=np.uint8).tobytes() for _ in range(rounds)]
    fwd_ivs = [int(rng.integers(1, 256)) for _ in range(rounds)]
    bwd_ivs = [int(rng.integers(1, 256)) for _ in range(rounds)]
    return fwd_keys, bwd_keys, fwd_ivs, bwd_ivs


def encrypt_image(
    image: np.ndarray,
    sbox: np.ndarray,
    secret_key: str = "CRYPTO-WGAN-2026",
    iv_str: str = "INIT-VECTOR-0123",
    rounds: int = 3,
    mode: str = "Bidirectional CBC",
) -> np.ndarray:
    """
    Encrypt 8-bit Grayscale (H, W) or RGB (H, W, 3) image using the given S-Box.
    Modes:
      - 'Bidirectional CBC': Forward + Backward CBC XOR chaining + S-Box (full avalanche)
      - 'Forward CBC': Single-direction CBC XOR chaining + S-Box
      - 'ECB (Substitusi Langsung)': Pixel-wise S-Box substitution (for educational contrast)
    """
    shape = image.shape
    n = image.size
    lut = np.asarray(sbox, dtype=np.uint8).tolist()
    buf = bytearray(image.astype(np.uint8).tobytes())

    if mode.startswith("ECB"):
        for i in range(n):
            buf[i] = lut[buf[i]]
        return np.frombuffer(buf, dtype=np.uint8).copy().reshape(shape)

    fwd_keys, bwd_keys, fwd_ivs, bwd_ivs = _derive_round_keys(secret_key, iv_str, n, rounds)
    for r in range(rounds):
        kf, prev = fwd_keys[r], fwd_ivs[r]
        for i in range(n):
            prev = lut[buf[i] ^ prev ^ kf[i]]
            buf[i] = prev
        if mode.startswith("Bidirectional"):
            kb, nxt = bwd_keys[r], bwd_ivs[r]
            for i in range(n - 1, -1, -1):
                nxt = lut[buf[i] ^ nxt ^ kb[i]]
                buf[i] = nxt

    return np.frombuffer(buf, dtype=np.uint8).copy().reshape(shape)


def decrypt_image(
    cipher: np.ndarray,
    sbox: np.ndarray,
    secret_key: str = "CRYPTO-WGAN-2026",
    iv_str: str = "INIT-VECTOR-0123",
    rounds: int = 3,
    mode: str = "Bidirectional CBC",
) -> np.ndarray:
    """Exact vectorized decryption matching encrypt_image."""
    shape = cipher.shape
    n = cipher.size
    inv_sbox = np.argsort(np.asarray(sbox, dtype=np.uint8)).astype(np.uint8)
    state = cipher.astype(np.uint8).ravel().copy()

    if mode.startswith("ECB"):
        return inv_sbox[state].reshape(shape)

    fwd_keys, bwd_keys, fwd_ivs, bwd_ivs = _derive_round_keys(secret_key, iv_str, n, rounds)
    for r in range(rounds - 1, -1, -1):
        if mode.startswith("Bidirectional"):
            kb = np.frombuffer(bwd_keys[r], dtype=np.uint8)
            nxt = np.empty_like(state)
            nxt[:-1], nxt[-1] = state[1:], bwd_ivs[r]
            state = inv_sbox[state] ^ nxt ^ kb

        kf = np.frombuffer(fwd_keys[r], dtype=np.uint8)
        prev = np.empty_like(state)
        prev[0], prev[1:] = fwd_ivs[r], state[:-1]
        state = inv_sbox[state] ^ prev ^ kf

    return state.reshape(shape)


# ==============================================================================
# 3. Image Cryptographic Security Metrics
# ==============================================================================
def calc_entropy(image: np.ndarray) -> float:
    counts = np.bincount(image.ravel(), minlength=256)
    probs = counts[counts > 0] / image.size
    return float(-np.sum(probs * np.log2(probs)))


def calc_chi_square(image: np.ndarray) -> float:
    counts = np.bincount(image.ravel(), minlength=256).astype(np.float64)
    expected = image.size / 256.0
    return float(np.sum(((counts - expected) ** 2) / expected))


def calc_adjacent_correlation(image: np.ndarray, n_pairs: int = 4000, seed: int = 42) -> dict:
    """Compute Horizontal, Vertical, Diagonal, and Mean |r| adjacent pixel correlations."""
    arr = image if image.ndim == 2 else image[:, :, 0]
    h, w = arr.shape
    rng = np.random.default_rng(seed)

    def _corr(x: np.ndarray, y: np.ndarray) -> float:
        x = x.astype(np.float64)
        y = y.astype(np.float64)
        sx, sy = x.std(), y.std()
        if sx < 1e-12 or sy < 1e-12:
            return 0.0
        return float(np.mean((x - x.mean()) * (y - y.mean())) / (sx * sy))

    ys = rng.integers(0, h - 1, size=n_pairs)
    xs = rng.integers(0, w - 1, size=n_pairs)
    r_h = _corr(arr[ys, xs], arr[ys, xs + 1])
    r_v = _corr(arr[ys, xs], arr[ys + 1, xs])
    r_d = _corr(arr[ys, xs], arr[ys + 1, xs + 1])
    mean_abs = float((abs(r_h) + abs(r_v) + abs(r_d)) / 3.0)
    return {"horizontal": r_h, "vertical": r_v, "diagonal": r_d, "mean_abs": mean_abs}


def calc_npcr_uaci_nbcr(cipher1: np.ndarray, cipher2: np.ndarray) -> tuple[float, float, float]:
    """Compute NPCR (%), UACI (%), and NBCR (Number of Bit Change Rate, %)."""
    c1 = cipher1.astype(np.float64)
    c2 = cipher2.astype(np.float64)
    npcr = float(np.mean(c1 != c2) * 100.0)
    uaci = float(np.mean(np.abs(c1 - c2) / 255.0) * 100.0)
    xor_bytes = np.bitwise_xor(cipher1.astype(np.uint8), cipher2.astype(np.uint8))
    bit_flips = np.unpackbits(xor_bytes.ravel()).mean()
    nbcr = float(bit_flips * 100.0)
    return npcr, uaci, nbcr


# ==============================================================================
# 4. Modified AES-128 Block Cipher (Using Custom S-Box) for Text Encryption
# ==============================================================================
_RCON = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36]


def _xtime(a: int) -> int:
    return ((a << 1) ^ 0x1B) & 0xFF if (a & 0x80) else (a << 1) & 0xFF


def _gmul(a: int, b: int) -> int:
    p = 0
    for _ in range(8):
        if b & 1:
            p ^= a
        a = _xtime(a)
        b >>= 1
    return p


def _aes_expand_key(key16: bytes, sbox: list[int]) -> list[list[int]]:
    w = [list(key16[i : i + 4]) for i in range(4)]
    for i in range(4, 44):
        temp = w[i - 1][:]
        if i % 4 == 0:
            temp = [sbox[temp[1]] ^ _RCON[i // 4 - 1], sbox[temp[2]], sbox[temp[3]], sbox[temp[0]]]
        w.append([w[i - 4][j] ^ temp[j] for j in range(4)])
    round_keys = []
    for r in range(11):
        rk = []
        for c in range(4):
            rk.extend(w[4 * r + c])
        round_keys.append(rk)
    return round_keys


def _aes_encrypt_block(block: bytes, round_keys: list[list[int]], sbox: list[int]) -> bytes:
    s = [block[i] ^ round_keys[0][i] for i in range(16)]
    for r in range(1, 11):
        # SubBytes
        s = [sbox[b] for b in s]
        # ShiftRows (column-major state)
        s = [
            s[0], s[5], s[10], s[15],
            s[4], s[9], s[14], s[3],
            s[8], s[13], s[2], s[7],
            s[12], s[1], s[6], s[11],
        ]
        # MixColumns (rounds 1..9)
        if r < 10:
            ns = [0] * 16
            for c in range(4):
                a0, a1, a2, a3 = s[4 * c : 4 * c + 4]
                ns[4 * c + 0] = _xtime(a0) ^ _xtime(a1) ^ a1 ^ a2 ^ a3
                ns[4 * c + 1] = a0 ^ _xtime(a1) ^ _xtime(a2) ^ a2 ^ a3
                ns[4 * c + 2] = a0 ^ a1 ^ _xtime(a2) ^ _xtime(a3) ^ a3
                ns[4 * c + 3] = _xtime(a0) ^ a0 ^ a1 ^ a2 ^ _xtime(a3)
            s = ns
        # AddRoundKey
        rk = round_keys[r]
        s = [s[i] ^ rk[i] for i in range(16)]
    return bytes(s)


def _aes_decrypt_block(block: bytes, round_keys: list[list[int]], inv_sbox: list[int]) -> bytes:
    s = [block[i] ^ round_keys[10][i] for i in range(16)]
    for r in range(9, -1, -1):
        # InvShiftRows
        s = [
            s[0], s[13], s[10], s[7],
            s[4], s[1], s[14], s[11],
            s[8], s[5], s[2], s[15],
            s[12], s[9], s[6], s[3],
        ]
        # InvSubBytes
        s = [inv_sbox[b] for b in s]
        # AddRoundKey
        rk = round_keys[r]
        s = [s[i] ^ rk[i] for i in range(16)]
        # InvMixColumns (rounds 9..1)
        if r > 0:
            ns = [0] * 16
            for c in range(4):
                a0, a1, a2, a3 = s[4 * c : 4 * c + 4]
                ns[4 * c + 0] = _gmul(a0, 14) ^ _gmul(a1, 11) ^ _gmul(a2, 13) ^ _gmul(a3, 9)
                ns[4 * c + 1] = _gmul(a0, 9) ^ _gmul(a1, 14) ^ _gmul(a2, 11) ^ _gmul(a3, 13)
                ns[4 * c + 2] = _gmul(a0, 13) ^ _gmul(a1, 9) ^ _gmul(a2, 14) ^ _gmul(a3, 11)
                ns[4 * c + 3] = _gmul(a0, 11) ^ _gmul(a1, 13) ^ _gmul(a2, 9) ^ _gmul(a3, 14)
            s = ns
    return bytes(s)


def _normalize_16bytes(text: str) -> bytes:
    raw = text.encode("utf-8")
    if len(raw) == 16:
        return raw
    return hashlib.sha256(raw).digest()[:16]


def aes128_encrypt_text(plaintext: str, sbox: np.ndarray, key_str: str, iv_str: str, mode: str = "CBC") -> tuple[str, str]:
    """Encrypt UTF-8 text with Modified AES-128 (PKCS#7 padding). Returns (hex_str, b64_str)."""
    sbox_list = np.asarray(sbox, dtype=np.uint8).tolist()
    key16 = _normalize_16bytes(key_str)
    iv16 = _normalize_16bytes(iv_str)
    rks = _aes_expand_key(key16, sbox_list)

    data = plaintext.encode("utf-8")
    pad_len = 16 - (len(data) % 16)
    padded = data + bytes([pad_len] * pad_len)

    out = bytearray()
    prev = iv16
    for i in range(0, len(padded), 16):
        blk = padded[i : i + 16]
        if mode == "CBC":
            blk = bytes(a ^ b for a, b in zip(blk, prev))
        enc = _aes_encrypt_block(blk, rks, sbox_list)
        out.extend(enc)
        prev = enc

    raw_ct = bytes(out)
    return raw_ct.hex(), base64.b64encode(raw_ct).decode("ascii")


def aes128_decrypt_text(cipher_hex: str, sbox: np.ndarray, key_str: str, iv_str: str, mode: str = "CBC") -> str:
    """Decrypt Hex ciphertext produced by aes128_encrypt_text."""
    sbox_arr = np.asarray(sbox, dtype=np.uint8)
    sbox_list = sbox_arr.tolist()
    inv_sbox_list = np.argsort(sbox_arr).astype(np.uint8).tolist()
    key16 = _normalize_16bytes(key_str)
    iv16 = _normalize_16bytes(iv_str)
    rks = _aes_expand_key(key16, sbox_list)

    raw_ct = bytes.fromhex(cipher_hex.strip())
    if len(raw_ct) == 0 or len(raw_ct) % 16 != 0:
        raise ValueError("Panjang ciphertext Hex harus kelipatan 16 byte (32 karakter hex).")

    out = bytearray()
    prev = iv16
    for i in range(0, len(raw_ct), 16):
        blk = raw_ct[i : i + 16]
        dec = _aes_decrypt_block(blk, rks, inv_sbox_list)
        if mode == "CBC":
            dec = bytes(a ^ b for a, b in zip(dec, prev))
        out.extend(dec)
        prev = blk

    pad_len = out[-1]
    if pad_len < 1 or pad_len > 16 or any(b != pad_len for b in out[-pad_len:]):
        raise ValueError("Padding PKCS#7 tidak valid — periksa kunci, IV, mode, atau S-Box yang digunakan.")
    return bytes(out[:-pad_len]).decode("utf-8")
