# S-Box Foundry — Multi-Model ML S-Box Workbench

Aplikasi antarmuka **Streamlit** untuk konstruksi dan audit **S-Box 8×8** berbasis **Differentiable Crypto-WGAN-GP** pada lapisan afin $GF(2^8)$ dengan *Exact Differentiable SAC & BIC-SAC Loss*. Aplikasi mendukung struktur folder multi-model (`models/<namamodel>/`), evaluasi kriptografi lengkap sesuai **Alamsyah et al. (*Nonlinear Dynamics*, 2025)**, serta pengujian enkripsi citra Mandrill dan teks AES-128 modifikasi.

---

## Struktur Proyek

```text
kripto-sbox/
├── .streamlit/config.toml        # Konfigurasi tema Warm Archival Paper & Deep Crimson
├── data/                         # Dataset citra Mandrill (RGB & Grayscale 512x512)
├── models/
│   └── wgan/                     # Model ter-export dari notebook (siap pakai)
│       ├── crypto_wgan_generator_weights.npz   # Bobot NumPy ringan (tanpa PyTorch!)
│       ├── crypto_wgan_generator.pt            # Checkpoint PyTorch (opsional)
│       ├── crypto_wgan_critic.pt               # Checkpoint Critic (opsional)
│       ├── sbox_wgan_best.npy                  # S-Box terbaik (256 elemen)
│       ├── sbox_wgan_metadata.json             # Metadata & ringkasan metrik
│       ├── training_history.json               # Riwayat kurva loss pelatihan
│       ├── sbox_benchmarks.json                # Benchmark kualitas S-Box
│       └── mandrill_benchmarks.json            # Benchmark enkripsi Mandrill 512x512
├── notebooks/
│   └── sbox_wgan_gf256_kriptografi.ipynb       # Notebook training & export (jalankan di Colab)
├── src/
│   ├── model_registry.py         # Auto-discovery seluruh folder models/<namamodel>/
│   ├── crypto_metrics.py         # GF(2^8), FWHT, Balance, NL, DU, SAC, BIC, LAP, DAP, S, SV
│   ├── wgan_model.py             # Crypto-WGAN-GP + Inferensi Ringan NumPy (.npz) / PyTorch (.pt)
│   └── image_cipher.py           # Enkripsi citra Bidirectional CBC & AES-128 modifikasi teks
├── train_and_export.py           # (Opsional) Skrip training CLI jika PyTorch terpasang lokal
├── app.py                        # Aplikasi Streamlit multi-halaman
└── requirements.txt              # Dependensi ringan (tanpa PyTorch)
```

---

## Prasyarat (Lokal — Ringan Tanpa PyTorch)

- **Python 3.10 atau lebih baru** (disarankan 3.10–3.12; telah diuji hingga 3.14)
- `pip` dan modul `venv` bawaan Python
- **Tidak perlu menginstal PyTorch secara lokal** — seluruh proses training model disarankan dijalankan di **Google Colab**, lalu aplikasi lokal menjalankan inferensi menggunakan bobot NumPy (`.npz`) dengan hasil biner 100% identik.

---

## 1. Menjalankan Notebook & Export Model di Google Colab (Disarankan)

Repositori ini sudah menyertakan model hasil *export* awal di `models/wgan/` sehingga aplikasi bisa langsung dijalankan. Jika Anda ingin melatih ulang atau menghasilkan model baru dari notebook tanpa membebani perangkat lokal:

1. Buka **Google Colab** dan unggah file `notebooks/sbox_wgan_gf256_kriptografi.ipynb`.
2. (Opsional) Aktifkan akselerasi GPU melalui menu **Runtime → Change runtime type → T4 GPU** agar training selesai dalam hitungan detik.
3. Jalankan seluruh cell secara berurutan hingga **Cell 9 (*Export Model & Artefak*)**.
   - Pada Cell 9, Anda dapat mengganti `MODEL_NAME = "wgan"` bila ingin menyimpan varian model lain (misalnya `"wgan_v2"`).
4. Kompres folder hasil export di Colab pada cell baru:
   ```python
   !zip -r model_export.zip models/
   ```
   lalu unduh `model_export.zip` dari panel **Files** di sebelah kiri Colab.
5. Ekstrak hasil unduhan dan salin seluruh file hasil export ke direktori lokal proyek:
   ```text
   kripto-sbox/models/<namamodel>/
   ```
   File utama yang dipakai aplikasi Streamlit (tanpa PyTorch):
   - `crypto_wgan_generator_weights.npz` *(wajib untuk inferensi live di Studio Generasi tanpa PyTorch)*
   - `sbox_wgan_best.npy` *(S-Box terbaik 256 elemen)*
   - `sbox_wgan_metadata.json` *(metadata & ringkasan metrik)*
   - `training_history.json` *(opsional, untuk menampilkan kurva loss di halaman Arsitektur & Latih)*
   - `crypto_wgan_generator.pt` & `crypto_wgan_critic.pt` *(opsional, arsip checkpoint PyTorch)*

Setelah file berada di `models/<namamodel>/`, Anda **tidak perlu menjalankan training di komputer lokal** — langsung lanjut ke langkah 2.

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

### B. Pasang Dependensi Ringan

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

*(Instalasi ini cepat dan ringan karena tidak mengunduh PyTorch.)*

### C. Jalankan Antarmuka Streamlit

```bash
streamlit run app.py
```

Setelah server aktif, buka alamat yang tampil di terminal (default: `http://localhost:8501`).

---

## 3. Menambahkan Beberapa Model di `models/<namamodel>/`

`src/model_registry.py` memindai seluruh subdirektori di dalam `models/` secara otomatis:

1. Buat subfolder baru untuk setiap model yang Anda uji dari Colab, misalnya `models/wgan/`, `models/rf/`, `models/xgboost/`, atau `models/mlp/`.
2. Masukkan hasil export notebook masing-masing model ke dalam foldernya (minimal 1 file S-Box `.npy` berukuran 256 elemen; tambahkan `.npz`/`.pt`/`.pkl`/`.joblib`, `metadata.json`, dan `training_history.json` bila tersedia).
3. Muat ulang halaman Streamlit — model baru otomatis tampil pada pemilih **Model Aktif** di sidebar, tabel *Multi-Model Registry*, halaman *Audit Matematis*, *Uji Citra Mandrill*, dan *Cipher Teks AES-128*.
