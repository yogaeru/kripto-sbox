# S-Box Foundry — Multi-Model ML S-Box Workbench

Aplikasi antarmuka **Streamlit** dan pipeline pelatihan/ekspor **Differentiable Crypto-WGAN-GP** untuk konstruksi **S-Box 8×8** berbasis lapisan afin $GF(2^8)$ dengan *Exact Differentiable SAC & BIC-SAC Loss*. Aplikasi mendukung struktur folder multi-model (`models/<namamodel>/`), evaluasi kriptografi lengkap sesuai **Alamsyah et al. (*Nonlinear Dynamics*, 2025)**, serta pengujian enkripsi citra Mandrill dan teks AES-128 modifikasi.

---

## Struktur Proyek

```text
kripto-sbox/
├── .streamlit/config.toml        # Konfigurasi tema Warm Archival Paper & Deep Crimson
├── data/                         # Dataset citra Mandrill (RGB & Grayscale 512x512)
├── models/
│   └── wgan/                     # Model ter-export: Differentiable Crypto-WGAN-GP
│       ├── crypto_wgan_generator.pt
│       ├── crypto_wgan_critic.pt
│       ├── crypto_wgan_generator_weights.npz
│       ├── sbox_wgan_best.npy
│       ├── sbox_wgan_metadata.json
│       ├── training_history.json
│       ├── sbox_benchmarks.json
│       └── mandrill_benchmarks.json
├── notebooks/
│   └── sbox_wgan_gf256_kriptografi.ipynb
├── src/
│   ├── model_registry.py         # Auto-discovery seluruh folder models/<namamodel>/
│   ├── crypto_metrics.py         # GF(2^8), FWHT, Balance, NL, DU, SAC, BIC, LAP, DAP, S, SV
│   ├── wgan_model.py             # PyTorch Crypto-WGAN-GP + Dual-Backend Inference (PyTorch/NumPy)
│   └── image_cipher.py           # Enkripsi citra Bidirectional CBC & AES-128 modifikasi teks
├── train_and_export.py           # CLI pelatihan & export model ke models/<namamodel>/
├── app.py                        # Aplikasi Streamlit multi-halaman
└── requirements.txt
```

---

## Prasyarat

- **Python 3.10 atau lebih baru** (disarankan 3.10–3.12; juga telah diuji pada 3.14)
- `pip` dan modul `venv` bawaan Python

---

## Panduan Instalasi & Menjalankan Aplikasi

Masuk terlebih dahulu ke direktori repositori proyek:

```bash
cd kripto-sbox
```

### 1. Buat & Aktifkan Virtual Environment

**Linux / macOS (Bash / Zsh):**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

> Jika PowerShell memblokir eksekusi skrip aktivasi, jalankan sekali:
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

**Windows (Command Prompt / CMD):**

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

### 2. Pasang Dependensi

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Catatan PyTorch CPU (opsional agar ukuran unduhan lebih ringan di Windows/Linux tanpa GPU NVIDIA):**
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cpu
> ```
> Jika dijalankan tanpa PyTorch (misalnya pada lingkungan deployment ringan), inferensi `Crypto-WGAN-GP` otomatis menggunakan bobot NumPy ter-export (`crypto_wgan_generator_weights.npz`) dengan hasil biner 100% identik.

### 3. Jalankan Antarmuka Streamlit

```bash
streamlit run app.py
```

Setelah server aktif, buka alamat yang muncul di terminal (secara default `http://localhost:8501`).

---

## Melatih Ulang & Menambahkan Model Baru (`models/<namamodel>/`)

### Melatih & Export Model WGAN via CLI

Untuk melatih ulang model default atau membuat varian model baru di folder terpisah:

```bash
python train_and_export.py --model-name wgan --epochs 400
```

Contoh menyimpan varian baru ke `models/wgan_v2/`:

```bash
python train_and_export.py --model-name wgan_v2 --epochs 600 --seed 123
```

### Menambahkan Model ML Lain (RF, XGBoost, MLP, dsb.)

1. Buat subfolder baru di dalam `models/`, misalnya `models/rf/` atau `models/xgboost/`.
2. Simpan file S-Box 256 elemen (`sbox_best.npy` atau file `.npy` berukuran 256) beserta artefak opsional (`metadata.json`, `training_history.json`, `mandrill_benchmarks.json`, dan file bobot `.pt`/`.npz`/`.pkl`/`.joblib`).
3. Jalankan ulang atau muat ulang halaman Streamlit — `src/model_registry.py` akan mendeteksi folder model baru secara otomatis di sidebar pemilih model, tabel *Multi-Model Registry*, halaman *Audit Matematis*, *Uji Citra Mandrill*, dan *Cipher Teks AES-128*.
