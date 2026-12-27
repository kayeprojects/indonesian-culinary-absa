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
  verify_nb.py                                 # Pemeriksa sintaks notebook
data/
  raw/                                         # Dataset mentah scraping & KML koordinat
  exports/
    culinary_reviews_datasets.csv              # Dataset final (12.017 baris awal -> 11.251 setelah dedup)
    place_locations.csv                        # Cache koordinat offline (506/506 place_id valid)
    split_partition_ids.csv                    # Partisi StratifiedGroupKFold 20-fold (zero leakage)
ML-Project-ABSA-LoRA/
  dashboard/                                   # Streamlit Dashboard interaktif + OSM Map Picker
    app.py                                     # Dashboard utama (Ringkasan, Dataset, Augmentasi, Evaluasi, Peta Ulasan, Prediksi)
    app_v2.py                                  # Varian navigasi sidebar
    inference.py                               # Multi-architecture inference engine (DT, BiLSTM, Full FT, LoRA, E31, E32)
  deployment_models/                           # Model siap deploy + model_registry.json + model_verification.csv
  lora_results/final/                          # Adapter PEFT LoRA E26–E30 (dan E32 setelah run Colab)
  optimization_results/                        # Hasil optimasi E31 (BERT_Trial_01–03)
  cache/                                       # Cache Back-Translation NLLB-200 (BT_JP & BT_RU)
  reports/                                     # Spreadsheet hasil (experiment_results.xlsx, experiment_results_30.xlsx)
  visualizations/                              # Grafik perbandingan eksperimen
reports/
  figures/                                     # Salinan visualisasi hasil terbaru
  tables/                                      # Salinan tabel benchmark terbaru
archive/                                       # Arsip non-destruktif skrip, model, notebook, laporan, dan UI lama
Laporan Machine Learning ke 6.docx             # Laporan akademik aktif (menunggu pembaruan akhir pasca-E32)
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
| `E32` | IndoBERTweet + RS-LoRA Optimized | `max_len=256`, `r=16/32`, `use_rslora=True`, `q/k/v/dense`, `label_smoothing`, 10–12 ep *(siap dirun di Colab GPU T4)* | *Pending Colab* | *Pending Colab* | *Pending Colab* |

---

## Menjalankan Dashboard Streamlit (Termasuk Peta Ulasan OSM)

```bash
pip install -r ML-Project-ABSA-LoRA/dashboard/requirements.txt
cd ML-Project-ABSA-LoRA/dashboard
streamlit run app.py
```

Peta lokasi menggunakan tile gratis **OpenStreetMap** melalui `plotly.express.scatter_map` dan cache koordinat offline [place_locations.csv](file:///d:/Programming/ML-Project/data/exports/place_locations.csv) (`506/506` lokasi valid tanpa rate-limit Nominatim).

Untuk memperbarui cache koordinat offline:
```bash
python scripts/build_place_locations.py
```

---

## Menjalankan `E32` (Optimasi RS-LoRA) di Google Colab

1. Upload [ABSA Culinary Reviews based On Google Maps Review (Machine Learning Project).ipynb](file:///d:/Programming/ML-Project/notebooks/ABSA%20Culinary%20Reviews%20based%20On%20Google%20Maps%20Review%20%28Machine%20Learning%20Project%29.ipynb) ke Google Colab (atau buka langsung dari GitHub setelah di-push).
2. Pilih **Runtime → Change runtime type → T4 GPU** (atau TPU).
3. Pastikan folder `MyDrive/ML-Project-ABSA-LoRA` berisi dataset, `split_partition_ids.csv`, dan checkpoint sebelumnya (untuk melewati retrain `E01–E31`).
4. Jalankan **Run all** — sel `6.6` akan melatih 3 trial `E32` (`E32_Trial_A`, `E32_Trial_B`, `E32_Trial_C` dengan RS-LoRA, `max_length=256`, `q/k/v/dense`, `label_smoothing`, cosine scheduler), membandingkan peningkatan terhadap `E26` dan `E31`, menyimpan adapter terbaik ke `lora_results/final/E32/`, dan mendaftarkannya otomatis ke `model_registry.json`.
