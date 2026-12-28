# Aspect-Based Sentiment Analysis Ulasan Kuliner Indonesia

[![Repository](https://img.shields.io/badge/GitHub-Repository-181717?logo=github)](https://github.com/kayeprojects/indonesian-culinary-absa)
[![Open notebook in Colab](https://img.shields.io/badge/Open%20in-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/kayeprojects/indonesian-culinary-absa/blob/main/notebooks/ABSA%20Culinary%20Reviews%20based%20On%20Google%20Maps%20Review%20(Machine%20Learning%20Project).ipynb)
[![Issues](https://img.shields.io/github/issues/kayeprojects/indonesian-culinary-absa)](https://github.com/kayeprojects/indonesian-culinary-absa/issues)

Proyek *Aspect-Based Sentiment Analysis* (ABSA) untuk menganalisis ulasan Google Maps tentang tempat kuliner di Malang Raya, Jawa Timur. Model mengklasifikasikan sentimen untuk lima aspek — rasa makanan, suasana, harga, pelayanan, dan kebersihan — ke dalam empat kelas: `positive`, `neutral`, `negative`, dan `others`.

Repositori ini mencakup eksperimen model E01–E32, notebook yang dapat dijalankan di Google Colab, serta dashboard interaktif untuk menjelajahi lokasi, anotasi, prediksi, dan hasil benchmark.

**Tautan proyek:** [Repositori](https://github.com/kayeprojects/indonesian-culinary-absa) · [Notebook eksperimen](https://github.com/kayeprojects/indonesian-culinary-absa/blob/main/notebooks/ABSA%20Culinary%20Reviews%20based%20On%20Google%20Maps%20Review%20(Machine%20Learning%20Project).ipynb) · [Kode dashboard](https://github.com/kayeprojects/indonesian-culinary-absa/tree/main/web-dashboard) · [Laporkan masalah](https://github.com/kayeprojects/indonesian-culinary-absa/issues)

## Daftar Isi

- [Sorotan](#sorotan)
- [Struktur Direktori](#struktur-direktori)
- [Ringkasan Eksperimen](#ringkasan-eksperimen-e01e32)
- [Menjalankan Web Dashboard](#menjalankan-web-dashboard-reactvite--peta-osm)
- [Menjalankan atau Mereproduksi E32 di Google Colab](#menjalankan-atau-mereproduksi-e32-di-google-colab)

## Sorotan

- **Cakupan ABSA:** lima aspek kuliner dan empat label sentimen untuk ulasan berbahasa Indonesia.
- **Evaluasi bebas kebocoran data:** pembagian berbasis `review_id` dengan `StratifiedGroupKFold` 20-fold.
- **Perbandingan eksperimen:** Decision Tree, BiLSTM, IndoBERTweet *full fine-tuning*, dan LoRA.
- **Hasil terbaik yang dilaporkan:** eksperimen E31 mencapai akurasi test `80,49%` dan Macro-F1 `75,45%`.
- **Dashboard eksplorasi:** peta 506 lokasi, 11.251 anotasi ulasan, prediksi test set, analisis kesalahan, dan benchmark model.
- **Dapat dicoba di Colab:** buka notebook melalui tombol di atas untuk melihat dan menjalankan eksperimen.

---

## Struktur Direktori

```text
notebooks/
  ABSA Culinary Reviews based On Google Maps Review (Machine Learning Project).ipynb   # Notebook utama siap Google Colab GPU T4/TPU (E01–E32)
scripts/
  collect_reviews.py                           # Pengumpulan ulasan
  collect_reviews_v3.py                        # Pengumpulan ulasan (versi terbaru)
web-dashboard/
  src/                                         # React 19 + Vite + TypeScript + Tailwind v4 + Leaflet + Recharts
  public/data/                                 # Bundel JSON statis siap CDN (places, reviews_by_place, test_predictions, benchmarks)
  api/server.py                                # Bridge FastAPI opsional untuk inferensi live lokal
  vercel.json                                  # Konfigurasi SPA rewrite Vercel
  public/_redirects                            # Konfigurasi SPA rewrite Cloudflare Pages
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

### Memperbarui Data Dashboard

Jalankan skrip berikut setelah ada perubahan dataset atau model:

```bash
python scripts/build_place_locations.py
python scripts/export_web_data.py
```

---

## Menjalankan atau Mereproduksi E32 di Google Colab

1. Buka [ABSA Culinary Reviews based On Google Maps Review (Machine Learning Project).ipynb](https://github.com/kayeprojects/indonesian-culinary-absa/blob/main/notebooks/ABSA%20Culinary%20Reviews%20based%20On%20Google%20Maps%20Review%20(Machine%20Learning%20Project).ipynb) di Google Colab.
2. Pilih **Runtime → Change runtime type → T4 GPU**.
3. Pastikan folder `MyDrive/ML-Project-ABSA-LoRA` berisi dataset, `split_partition_ids.csv`, dan checkpoint sebelumnya (`E01–E31`).
4. Jalankan **Run all** — sel `6.6` menjalankan protokol **`standard-lora-fp32-linear-v2`** (3 trial: `E32_Trial_A`, `E32_Trial_B`, `E32_Trial_C`, `use_rslora=False`, `α/r=2,0`, presisi FP32, linear warmup, *collapse guard*), memilih trial terbaik berdasarkan validation Macro-F1 (`E32_Trial_B`, Val Acc `80,31%`, Test Acc `79,62%`, Macro-F1 `74,23%`), menyimpan adapter ke `lora_results/final/E32/`, dan mendaftarkannya ke `model_registry.json`.
