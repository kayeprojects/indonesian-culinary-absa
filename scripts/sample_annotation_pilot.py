"""Create a reproducible 100-review stratified manual annotation pilot."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
SEED = 20261011
SAMPLE_SIZE = 100
QUANTILE_BINS = 4
PILOT_COLUMNS = [
    "review_id", "place_id", "place_name", "review_text", "rating",
    "sentiment_label", "annotation_notes",
]
MODEL_PATH = ROOT / "data" / "processed" / "culinary_reviews_modeling.csv"
TEMPLATE_PATH = ROOT / "data" / "annotation" / "sentiment_annotation_template.csv"
EXPECTED_MODEL_HASH = "c5539d8383487e3a240750004807e43aeac205235779109476d2afde13224501"
EXPECTED_TEMPLATE_HASH = "d235ca19f3f4ff9f16dc28bc379ac1cd85994c2771c66398d82a3ed702fb2e32"


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def allocate_quotas(counts: pd.Series, n: int) -> pd.Series:
    """Give every populated stratum one row, then allocate proportionally."""
    if len(counts) > n:
        raise ValueError(f"{len(counts)} populated strata exceed sample size {n}.")
    quota = pd.Series(1, index=counts.index, dtype="int64")
    targets = counts.astype(float) * (n / counts.sum())
    while int(quota.sum()) < n:
        eligible = quota[quota < counts]
        if eligible.empty:
            raise ValueError("Sample size exceeds total population.")
        gaps = targets.loc[eligible.index] - eligible
        chosen = gaps.sort_values(ascending=False, kind="stable").index[0]
        quota.loc[chosen] += 1
    return quota


def md_counts(series: pd.Series, key_title: str, value_title: str) -> str:
    counts = series.value_counts(dropna=False).sort_index()
    return f"| {key_title} | {value_title} |\n|---|---:|\n" + "\n".join(
        f"| {key} | {int(value):,} |" for key, value in counts.items()
    )


def main() -> None:
    model_hash_before = file_hash(MODEL_PATH)
    template_hash_before = file_hash(TEMPLATE_PATH)
    if model_hash_before != EXPECTED_MODEL_HASH or template_hash_before != EXPECTED_TEMPLATE_HASH:
        raise SystemExit("Hash dataset/template v2 berubah dari hasil QA; sampling dihentikan.")

    model = pd.read_csv(MODEL_PATH)
    template = pd.read_csv(TEMPLATE_PATH)
    for col in ("review_id", "place_id", "review_text"):
        if not model[col].reset_index(drop=True).equals(template[col].reset_index(drop=True)):
            raise SystemExit(f"Kolom {col} pada template tidak cocok dengan dataset v2.")
    if len(model) < SAMPLE_SIZE:
        raise SystemExit("Populasi lebih kecil dari ukuran sampel pilot.")

    # Rank-based quartiles make four populated length bins even with tied lengths.
    ranks = model["review_text"].astype("string").str.len().rank(method="first")
    model["length_quartile"] = pd.qcut(ranks, q=QUANTILE_BINS, labels=["Q1 pendek", "Q2", "Q3", "Q4 panjang"])
    strata_columns = ["rating", "category", "length_quartile"]
    stratum_sizes = model.groupby(strata_columns, observed=True, dropna=False).size()
    quotas = allocate_quotas(stratum_sizes, SAMPLE_SIZE)

    rng = __import__("numpy").random.default_rng(SEED)
    random_keys = pd.Series(rng.random(len(model)), index=model.index)
    model["_sample_random"] = random_keys
    selected_indices: list[int] = []
    for stratum, quota in quotas.items():
        mask = pd.Series(True, index=model.index)
        values = stratum if isinstance(stratum, tuple) else (stratum,)
        for col, value in zip(strata_columns, values):
            mask &= model[col].eq(value)
        members = model.loc[mask].sort_values("_sample_random", kind="stable")
        selected_indices.extend(members.head(int(quota)).index.tolist())

    pilot = model.loc[selected_indices].sample(frac=1, random_state=SEED)[
        ["review_id", "place_id", "place_name", "review_text", "rating"]
    ].copy()
    pilot["sentiment_label"] = ""
    pilot["annotation_notes"] = ""
    pilot = pilot[PILOT_COLUMNS]
    if len(pilot) != SAMPLE_SIZE or pilot.review_id.duplicated().any():
        raise SystemExit("Sampel tidak memenuhi ukuran/keunikan yang diminta.")

    pilot_path = ROOT / "data" / "annotation" / "sentiment_annotation_pilot.csv"
    instructions_path = ROOT / "docs" / "annotation_pilot_instructions.md"
    report_path = ROOT / "reports" / "annotation_pilot_report.md"
    pilot.to_csv(pilot_path, index=False, encoding="utf-8-sig")

    instructions = """# Instruksi anotasi pilot sentimen

## Label dan prinsip

Anotasi dilakukan manual dari teks ulasan saja. Gunakan `Positif`, `Netral`, atau `Negatif` sesuai definisi di `annotation_guidelines.md`. Rating adalah metadata, bukan petunjuk label; sebaiknya anotator menyembunyikan kolom rating saat membaca dan memberi label, lalu menggunakannya hanya untuk analisis setelah label dikunci.

## Cara mengisi CSV

1. Baca teks lengkap pada setiap baris tanpa mengubah `review_text`.
2. Isi `sentiment_label` dengan tepat satu label kelas jika polaritas dapat ditentukan dari isi teks.
3. Isi `annotation_notes` untuk alasan yang membantu audit: polaritas dominan pada ulasan campuran, slang/bahasa yang memengaruhi tafsir, sarkasme, emoji ambigu, atau alasan Netral.
4. Jika teks benar-benar tidak dapat ditafsirkan, **jangan memaksakan label**. Biarkan `sentiment_label` kosong dan mulai `annotation_notes` dengan `PERLU_TINJAU:` (misalnya `PERLU_TINJAU: ungkapan Jawa tidak dipahami; perlu peninjau kompeten`). Ini status peninjauan, bukan kelas keempat dan bukan Netral.
5. Jika teks terbaca tetapi tidak menunjukkan polaritas yang cukup jelas, gunakan `Netral`; bedakan dari teks yang tidak dipahami.
6. Jangan mengubah ID, metadata, atau teks. Simpan salinan beranotasi terpisah agar CSV pilot kosong awal tetap tersedia.

## Penanganan kasus ambigu

- Bahasa Indonesia informal/slang dan Jawa/Malang dinilai berdasarkan makna yang dipahami dalam konteks; jangan menormalkan atau menerjemahkan otomatis.
- Untuk campuran positif-negatif, pilih polaritas dominan jika jelas; jika berimbang, Netral dengan alasan singkat.
- Emoji dan sarkasme dinilai bersama konteks. Jika polaritas tetap tidak jelas tetapi teks dipahami, Netral; jika isi tidak dapat ditafsirkan, `PERLU_TINJAU` dan label kosong.
- Teks pendek yang jelas memuji/mengeluh boleh Positif/Negatif; teks pendek faktual/ambigu Netral.

## Pencatatan dan adjudikasi

`annotation_notes` sebaiknya singkat, berbasis teks, dan tidak memuat dugaan identitas pengguna. Untuk kasus `PERLU_TINJAU`, catat jenis bantuan yang dibutuhkan. Setelah peninjau kompeten menyelesaikan kasus, isi salah satu dari tiga label dan catat keputusan/alasan adjudikasi.

Jika tersedia dua anotator, anotasi seluruh pilot secara independen sebelum berdiskusi. Jangan saling melihat label saat tahap independen. Setelah itu hitung persentase kesepakatan dan Cohen's kappa untuk tiga label pada baris yang keduanya berhasil labeli; laporkan pula jumlah kasus `PERLU_TINJAU` dan matriks kebingungan. Tinjau perbedaan, perjelas pedoman bila pola perbedaan berulang, lalu adjudikasi label akhir. Jika hanya ada satu anotator, anotasi ulang subset setelah jeda waktu dan ukur konsistensi intra-anotator; ini bukan pengganti kesepakatan antar-anotator.
"""
    instructions_path.write_text(instructions, encoding="utf-8")

    pilot_full = model.loc[selected_indices].copy()
    selected_with_bins = pilot_full.assign(length_quartile=pilot_full["length_quartile"].astype(str))
    before_model_hash = file_hash(MODEL_PATH)
    before_template_hash = file_hash(TEMPLATE_PATH)
    report = f"""# Laporan pilot anotasi sentimen

## Metode sampling

- Populasi: **{len(model):,}** baris dalam `culinary_reviews_modeling.csv`.
- Ukuran sampel: **{len(pilot):,}** ulasan unik.
- Seed reproducible: **{SEED}**; reproduksi dengan `python sample_annotation_pilot.py`.
- Desain: stratified random sampling berdasarkan kombinasi **rating × kategori bisnis × kuartil panjang teks**. Kuartil ditentukan dari ranking panjang karakter dengan pemecahan ties stabil agar empat strata panjang terisi. Setiap strata terisi memperoleh minimal satu sampel; sisa alokasi dibagikan proporsional terhadap ukuran strata. Pemilihan dalam strata dan urutan akhir diacak secara deterministik dengan seed tersebut.
- Rating hanya variabel strata agar pilot mencakup rentang metadata; **rating tidak dipakai untuk menentukan label**.
- Sampel dibuat dengan kolom ID, teks, metadata pilihan, dan dua kolom anotasi kosong.

## Cakupan sampel

### Rating

{md_counts(pilot.rating, 'Rating', 'Jumlah sampel')}

### Kategori

{md_counts(pilot_full['category'], 'Kategori', 'Jumlah sampel')}

### Kuartil panjang teks

{md_counts(selected_with_bins['length_quartile'], 'Kuartil', 'Jumlah sampel')}

### Panjang teks sampel

- Minimum **{pilot.review_text.str.len().min():,}**, median **{pilot.review_text.str.len().median():,.1f}**, maksimum **{pilot.review_text.str.len().max():,}** karakter.

## Keterbatasan

- Sampel 100 baris ditujukan untuk menguji alur anotasi dan memperbaiki pedoman, bukan untuk mengestimasi kinerja model atau distribusi label seluruh populasi.
- Alokasi strata mempertimbangkan rating untuk cakupan saja; proporsi rating dataset sangat tidak seimbang sehingga sampel berstrata tidak persis merepresentasikan distribusi populasi.
- Kategori `Makanan`/`Coffee` dan kuartil panjang mencakup variasi teramati, tetapi bahasa, slang, dialek, sarkasme, emoji, dan topik tidak dijadikan strata eksplisit. Sampel acak dapat tidak menangkap seluruh ragam kasus langka.
- Label belum diisi. **Tidak ada distribusi label sentimen yang dilaporkan atau disimpulkan sebelum anotasi manual.**

## Evaluasi konsistensi setelah pilot

1. Idealnya dua anotator memberi label independen pada seluruh 100 ulasan menggunakan pedoman yang sama dan tanpa melihat rating.
2. Hitung persentase kesepakatan dan Cohen's kappa untuk Positif/Netral/Negatif pada baris yang keduanya berhasil labeli; sertakan matriks kebingungan dan jumlah/proporsi kasus `PERLU_TINJAU`.
3. Periksa ketidaksepakatan berdasarkan contoh, bahasa/campuran, ulasan pendek, emoji, sarkasme, serta polaritas campuran. Jangan memakai rating sebagai adjudikator.
4. Perjelas pedoman untuk pola perbedaan sistematis, adjudikasi kasus, dan catat perubahan versinya sebelum anotasi skala penuh. Jika hanya satu anotator, anotasi ulang subset setelah jeda dan laporkan konsistensi intra-anotator sebagai evaluasi terbatas.

## Integritas sumber

- SHA-256 v2 sebelum/sesudah: `{model_hash_before}` / `{before_model_hash}` (cocok: **{model_hash_before == before_model_hash}**).
- SHA-256 template v2 sebelum/sesudah: `{template_hash_before}` / `{before_template_hash}` (cocok: **{template_hash_before == before_template_hash}**).
- Kecocokan seluruh kolom `review_id`, `place_id`, dan `review_text` dataset/template sebelum sampling: **True**.
- Template lengkap dan dataset utama tidak ditulis ulang. Tidak ada baris yang dihapus, label otomatis, scraping, atau training.
"""
    report_path.write_text(report, encoding="utf-8")
    if file_hash(MODEL_PATH) != model_hash_before or file_hash(TEMPLATE_PATH) != template_hash_before:
        raise SystemExit("Dataset/template utama berubah saat sampling.")
    print(f"Sample: {len(pilot)}; seed: {SEED}")
    print("Sample rating distribution:")
    print(pilot.rating.value_counts().sort_index().to_string())
    print("Sample category distribution:")
    print(pilot_full.category.value_counts().to_string())
    print(f"Text lengths: min={pilot.review_text.str.len().min()}, median={pilot.review_text.str.len().median()}, max={pilot.review_text.str.len().max()}")
    print("Created: sentiment_annotation_pilot.csv, annotation_pilot_instructions.md, annotation_pilot_report.md")


if __name__ == "__main__":
    main()
