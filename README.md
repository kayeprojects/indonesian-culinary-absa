# Aspect-Based Sentiment Analysis (ABSA) pada Ulasan Kuliner Berbahasa Indonesia

Proyek *supervised multi-class classification* untuk Aspect-Based Sentiment Analysis (ABSA) pada ulasan Google Maps tempat kuliner (Malang Raya / Jawa Timur) menggunakan 5 aspek tetap (`food_taste`, `ambience`, `price`, `service`, `cleanliness`) dan 4 kelas sentimen (`positive`, `neutral`, `negative`, `others`).

---

## Struktur Direktori

```text
notebooks/
  ABSA Culinary Reviews based On Google Maps Review (Machine Learning Project).ipynb   # Notebook utama siap Google Colab GPU T4/TPU (E01–E32)
scripts/
  build_colab_academic_notebook.py             # Generator notebook Colab (E01–E32)
  build_place_locations.py                     # Pembangun cache koordinat offline OSM (raw CSV + KML)
  export_web_data.py                           # Ekspor bundel JSON statis untuk web-dashboard
  verify_nb.py                                 # Pemeriksa sintaks notebook
web-dashboard/
  src/                                         # React 19 + Vite + TypeScript + Tailwind v4 + Leaflet + Recharts
  public/data/                                 # Bundel JSON statis siap CDN (places, reviews_by_place, test_predictions, benchmarks)
  api/server.py                                # Bridge FastAPI opsional untuk inferensi live lokal
  vercel.json                                  # Konfigurasi SPA rewrite Vercel
  public/_redirects                            # Konfigurasi SPA rewrite Cloudflare Pages
data/
  raw/                                         # Dataset mentah scraping & KML koordinat (diabaikan git / Opsi A)
  exports/
    culinary_reviews_datasets.csv              # Dataset final (12.017 baris awal -> 11.251 setelah dedup)
    place_locations.csv                        # Cache koordinat offline (506/506 place_id valid)
    split_partition_ids.csv                    # Partisi StratifiedGroupKFold 20-fold (zero leakage)
ML-Project-ABSA-LoRA/
  dashboard/
    inference.py                               # Multi-architecture inference engine (DT, BiLSTM, Full FT, LoRA, E31, E32)
    dashboard_config.json
    requirements.txt
  deployment_models/                           # Model siap deploy + model_registry.json (disimpan di Google Drive / lokal)
  lora_results/final/                          # Adapter PEFT LoRA E26–E30 & E32 (disimpan di Google Drive / lokal)
  optimization_results/                        # Hasil optimasi E31 (BERT_Trial_01–03)
  cache/                                       # Cache Back-Translation NLLB-200 (BT_JP & BT_RU)
  reports/                                     # Spreadsheet hasil (experiment_results.xlsx, experiment_results_30.xlsx, experiment_results_latest.xlsx)
  visualizations/                              # Grafik perbandingan eksperimen
archive/                                       # Arsip non-destruktif skrip, model, notebook, laporan, dan UI lama
Laporan Machine Learning ke 6.docx             # Laporan akademik (sudah diperbarui pasca-E32 dengan highlight kuning)
```

---

## Ringkasan Eksperimen (`E01–E32`)

- **Split Data (Zero Leakage):** `StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)` berdasarkan `review_id`:
  - Train: `7.838` baris (`3.493` ulasan unik)
  - Validation: `1.686` baris (`757` ulasan unik)
  - Test: `1.727` baris (`740` ulasan unik)
- **Format Input Konsisten:** `[ASPECT: <aspek>] <teks_bersih>` (kata negasi dipertahankan).
- **Augmentasi Train-Only (kelas `negative` & `others`):** EDA Semantic Replacement, EDA Random Insertion, Back-Translation JP & RU (`facebook/nllb-200-distilled-600M`).

| Eksperimen | Model | Konfigurasi Kunci | Test Accuracy | Test Macro-F1 | Weighted-F1 |
|---|---|---|---:|---:|---:|
| `E07` | Decision Tree (BoW) | EDA Random Insertion | `68,04%` | `61,65%` | `68,56%` |
| `E16` | BiLSTM (2-layer) | Original (`Cfg-C`) | `68,15%` | `59,74%` | `68,27%` |
| `E21` | IndoBERTweet Full FT | Original (`max_len=128`, 4 ep) | `77,59%` | `71,84%` | `77,82%` |
| `E26` | IndoBERTweet + LoRA | Original (`r=8, α=16, q/v, max_len=128`, 8 ep, `0,27%` params) | `77,71%` | `71,24%` | `77,66%` |
| **`E31`** | **IndoBERTweet Optimized (Full FT)** | **Original (`BERT_Trial_03`, `max_len=256`, 8 ep)** | **`80,49%`** | **`75,45%`** | **`80,41%`** |
| **`E32`** | **IndoBERTweet + LoRA FP32 Optimized** | **Original (`E32_Trial_B`, `r=16, α=32, q/k/v, max_len=256`, `0,80%` params, adapter `3,40 MiB`, Val Acc `80,31%`)** | **`79,62%`** | **`74,23%`** | **`79,72%`** |

---

## Menjalankan Web Dashboard (React/Vite + Peta OSM)

### Mode Lokal (dengan Inferensi Live FastAPI)

```bash
# Terminal 1 — Bridge FastAPI opsional untuk inferensi teks bebas (port 8000)
pip install -r ML-Project-ABSA-LoRA/dashboard/requirements.txt
cd web-dashboard/api
python -m uvicorn server:app --host 127.0.0.1 --port 8000

# Terminal 2 — Frontend React/Vite (port 5173)
cd web-dashboard
pnpm install
pnpm run dev -- --port 5173 --host
```

### Deploy Statis (Vercel / Cloudflare Pages)

Seluruh fitur utama (Peta 506 lokasi dengan clustering OSM, 11.251 anotasi ulasan, 1.727 prediksi test set & Confusion Matrix Error Analysis, Benchmark `E01–E32`, dan Korpus) berjalan **100% statis** dari bundel JSON di `web-dashboard/public/data/`.

Gunakan konfigurasi berikut saat import repo ke **Vercel** atau **Cloudflare Pages**:
- **Root Directory:** `web-dashboard`
- **Build Command:** `npm run build` (atau `pnpm run build`)
- **Output Directory:** `dist`
- *(Opsional)* Set environment variable `VITE_API_BASE_URL` bila memiliki endpoint FastAPI publik untuk inferensi live.

Untuk memperbarui bundel data statis setelah perubahan dataset/model:
```bash
python scripts/build_place_locations.py
python scripts/export_web_data.py
```

---

## Menjalankan / Reproduksi `E32` (Standard LoRA FP32) di Google Colab

1. Buka [ABSA Culinary Reviews based On Google Maps Review (Machine Learning Project).ipynb](https://github.com/kayeprojects/indonesian-culinary-absa/blob/main/notebooks/ABSA%20Culinary%20Reviews%20based%20On%20Google%20Maps%20Review%20(Machine%20Learning%20Project).ipynb) di Google Colab.
2. Pilih **Runtime → Change runtime type → T4 GPU**.
3. Pastikan folder `MyDrive/ML-Project-ABSA-LoRA` berisi dataset, `split_partition_ids.csv`, dan checkpoint sebelumnya (`E01–E31`).
4. Jalankan **Run all** — sel `6.6` menjalankan protokol **`standard-lora-fp32-linear-v2`** (3 trial: `E32_Trial_A`, `E32_Trial_B`, `E32_Trial_C`, `use_rslora=False`, `α/r=2,0`, presisi FP32, linear warmup, *collapse guard*), memilih trial terbaik berdasarkan validation Macro-F1 (`E32_Trial_B`, Val Acc `80,31%`, Test Acc `79,62%`, Macro-F1 `74,23%`), menyimpan adapter ke `lora_results/final/E32/`, dan mendaftarkannya ke `model_registry.json`.
