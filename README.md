# S-Box Foundry — Multi-Model ML S-Box Workbench

Aplikasi antarmuka **Streamlit** dan pipeline **Differentiable Crypto-WGAN-GP** untuk konstruksi **S-Box 8×8** berbasis lapisan afin $GF(2^8)$ dengan *Exact Differentiable SAC & BIC-SAC Loss*. Aplikasi mendukung struktur folder multi-model (`models/<namamodel>/`), evaluasi kriptografi lengkap sesuai **Alamsyah et al. (*Nonlinear Dynamics*, 2025)**, serta pengujian enkripsi citra Mandrill dan teks AES-128 modifikasi.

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
├── train_and_export.py           # (Opsional) CLI pelatihan & export model tanpa notebook
├── app.py                        # Aplikasi Streamlit multi-halaman
└── requirements.txt
```

---

## Prasyarat

- **Python 3.10 atau lebih baru** (disarankan 3.10–3.12; telah diuji hingga 3.14)
- `pip` dan modul `venv` bawaan Python

---

## 1. Menyiapkan Model dari Notebook (Tanpa Perlu Training di Aplikasi)

Aplikasi Streamlit **tidak memerlukan proses training ulang** apabila artefak hasil *export* sudah tersedia di `models/<namamodel>/` (repositori ini sudah menyertakan hasil export awal pada `models/wgan/`).

Jika Anda ingin menggunakan hasil pelatihan dari notebook sendiri (`notebooks/sbox_wgan_gf256_kriptografi.ipynb`):

### Opsi A — Menjalankan Notebook di Google Colab

1. Unggah dan buka file `notebooks/sbox_wgan_gf256_kriptografi.ipynb` di **Google Colab**.
2. Jalankan seluruh cell secara berurutan hingga **Cell 9 (*Export Model & Artefak*)**.
   - Pada Cell 9, Anda dapat mengubah variabel `MODEL_NAME = "wgan"` menjadi nama folder lain bila ingin menyimpan beberapa versi model (misalnya `"wgan_gpu"`).
3. Kompres folder hasil export di Colab dengan menambahkan satu cell:
   ```python
   !zip -r model_export.zip models/
   ```
   lalu unduh `model_export.zip` melalui panel **Files** di sebelah kiri Colab.
4. Ekstrak hasil unduhan dan letakkan seluruh file hasil export ke dalam folder proyek lokal:
   ```text
   kripto-sbox/models/<namamodel>/
   ```
   Contoh untuk model WGAN (`models/wgan/`), pastikan file-file berikut berada di dalamnya:
   - `crypto_wgan_generator.pt` *(bobot PyTorch Generator)*
   - `crypto_wgan_generator_weights.npz` *(bobot NumPy untuk inferensi tanpa PyTorch)*
   - `crypto_wgan_critic.pt` *(opsional, bobot Critic)*
   - `sbox_wgan_best.npy` *(S-Box terbaik 256 elemen)*
   - `sbox_wgan_metadata.json` *(metadata & ringkasan metrik)*
   - `training_history.json` *(opsional, untuk grafik kurva loss di halaman Arsitektur & Latih)*

### Opsi B — Menjalankan Notebook Secara Lokal (Jupyter / VS Code)

1. Buka `notebooks/sbox_wgan_gf256_kriptografi.ipynb` dari direktori `notebooks/`.
2. Jalankan seluruh cell hingga **Cell 9**. Sel ekspor otomatis mendeteksi lokasi `notebooks/` dan langsung menyimpan seluruh file ke `../models/<MODEL_NAME>/`.

Setelah file berada di `models/<namamodel>/`, Anda dapat **langsung menjalankan Streamlit tanpa training lagi**.

---

## 2. Panduan Instalasi & Menjalankan Aplikasi Streamlit

Masuk ke direktori repositori proyek:

```bash
cd kripto-sbox
```

### A. Buat & Aktifkan Virtual Environment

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

> Jika PowerShell memblokir skrip aktivasi, jalankan sekali:
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

**Windows (Command Prompt / CMD):**

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

### B. Pasang Dependensi

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Catatan PyTorch CPU (opsional untuk perangkat tanpa GPU NVIDIA):**
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cpu
> ```
> Jika hanya ingin menjalankan inferensi dari model hasil export notebook tanpa memasang PyTorch, aplikasi otomatis menggunakan bobot NumPy (`crypto_wgan_generator_weights.npz`) dengan hasil biner 100% identik.

### C. Jalankan Antarmuka Streamlit

```bash
streamlit run app.py
```

Setelah server aktif, buka alamat yang tampil di terminal (default: `http://localhost:8501`).

---

## 3. Menambahkan Beberapa Model di `models/<namamodel>/`

`src/model_registry.py` memindai seluruh subdirektori di dalam `models/` secara otomatis:

1. Buat subfolder baru untuk setiap model, misalnya `models/wgan/`, `models/rf/`, `models/xgboost/`, atau `models/mlp/`.
2. Masukkan hasil export notebook masing-masing model ke dalam foldernya (minimal 1 file S-Box `.npy` berukuran 256 elemen; tambahkan file bobot `.pt`/`.npz`/`.pkl`/`.joblib`, `metadata.json`, dan `training_history.json` bila tersedia).
3. Muat ulang halaman Streamlit — model baru otomatis muncul pada pemilih **Model Aktif** di sidebar, tabel *Multi-Model Registry*, halaman *Audit Matematis*, *Uji Citra Mandrill*, dan *Cipher Teks AES-128*.

---

## 4. (Opsional) Alternatif Training via CLI Tanpa Notebook

Apabila ingin melatih dan mengekspor model WGAN langsung dari terminal tanpa membuka notebook:

```bash
python train_and_export.py --model-name wgan --epochs 400
```

Untuk membuat varian folder model baru:

```bash
python train_and_export.py --model-name wgan_v2 --epochs 600 --seed 123
```
