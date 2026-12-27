# Analisis Sentimen Berbasis Aspek (ABSA) pada Ulasan Pelanggan Tempat Kuliner

Dokumentasi implementasi end-to-end Machine Learning untuk Aspect-Based Sentiment Analysis (ABSA) pada ulasan Google Maps tempat kuliner (fokus Jawa Timur / Malang Raya).

---

## Struktur Direktori

```text
scripts/                                        # Pipeline dan utilitas Python
data/                                          # Dataset mentah, anotasi, hasil olah, dan ekspor
docs/                                          # Panduan anotasi
models/                                        # Model pipeline baseline
notebooks/                                     # Notebook analisis dan eksekusi
reports/
  figures/                                     # Visualisasi hasil
  tables/                                      # Tabel dan spreadsheet metrik
logs/                                          # Log pengumpulan data
ML-Project-ABSA-LoRA/                          # Eksperimen dan model hasil LoRA
```

Jalankan skrip pipeline dari root direktori agar path relatif data tetap konsisten.

---

## 1. Struktur Proyek dan Alur Eksekusi

Pipeline dirancang modular dan fully reproducible dengan tahapan terpisah:

```text
01_audit_dataset.py           -> Menghasilkan dataset_audit.txt dan dataset_audit.csv
02_prepare_working_dataset.py -> Menghasilkan culinary_reviews_working.csv (deduplikasi & eksklusi null)
03_annotate_absa.py           -> Menghasilkan culinary_reviews_absa_annotated.csv & summary
04_validate_annotations.py    -> Quality Control & menghasilkan absa_annotation_statistics.csv
05_train_baseline.py          -> Pelatihan TF-IDF + Baseline Classifier (Grouped Split by place_id)
06_evaluate_models.py         -> Evaluasi pada Test Set independen & menghasilkan report
```

---

## 2. Dependensi

- Python 3.10+ (atau Python 3.14)
- pandas
- numpy
- scikit-learn

Instalasi dependensi:
```bash
pip install pandas numpy scikit-learn
```

---

## 3. Cara Menjalankan Pipeline

Jalankan seluruh skrip secara berurutan:

```bash
# Tahap 1: Audit Dataset Mentah
python scripts/01_audit_dataset.py

# Tahap 2: Pembersihan dan Dataset Kerja
python scripts/02_prepare_working_dataset.py

# Tahap 3: Anotasi Aspek & Sentimen
python scripts/03_annotate_absa.py

# Tahap 4: Validasi Kualitas Anotasi
python scripts/04_validate_annotations.py

# Tahap 5: Pelatihan Baseline Klasik
python scripts/05_train_baseline.py

# Tahap 6: Evaluasi Akhir pada Held-out Test Set
python scripts/06_evaluate_models.py
```

---

## 4. Deliverables Output

| File | Keterangan |
|---|---|
| `dataset_audit.txt` | Laporan komprehensif audit dataset mentah |
| `dataset_audit.csv` | Ringkasan metrik audit machine-readable |
| `culinary_reviews_working.csv` | Dataset kerja bersih (teks mentah + clean_review_text) |
| `culinary_reviews_absa_annotated.csv` | Dataset pasangan review-aspek (format panjang untuk ABSA) |
| `culinary_reviews_aspect_summary.csv` | Rekapitulasi aspek per ulasan (format lebar) |
| `absa_annotation_statistics.csv` | Distribusi statistik aspek dan polaritas |
| `model_comparison.csv` | Perbandingan metrik model evaluasi pada Test Set |
| `evaluation_report.txt` | Laporan evaluasi detail (Classification report & Confusion matrix) |

---

## 5. Metodologi Singkat

1. **Definisi Aspek (5 Kategori Tetap):**
   - `food_taste`: Kualitas, rasa, bumbu, porsi makanan/minuman.
   - `service`: Sikap staf, keramahan, kecepatan penyajian, antrean.
   - `price`: Keterjangkauan harga, nominal, perbandingan harga terhadap porsi.
   - `ambience`: Kenyamanan, suasana, tempat duduk, kebisingan, estetik.
   - `cleanliness`: Kebersihan ruangan, meja, peralatan makan, toilet/wastafel.

2. **Formulasi Model:**
   - **Task A (Aspect Identification):** Multi-label classification (One-vs-Rest LinearSVC + TF-IDF n-gram 1-2).
   - **Task B (Aspect-level Sentiment):** 3-class classification (`positive`, `neutral`, `negative`) dengan representasi input berbobot aspek `[ASPECT: <nama_aspek>] <review_text>` menggunakan Logistic Regression (balanced class weight).
   - **Splitting Strategy:** Grouped Split berdasarkan `place_id` (zero business leakage) ke Train (71%), Val (14%), dan Test (14%).
