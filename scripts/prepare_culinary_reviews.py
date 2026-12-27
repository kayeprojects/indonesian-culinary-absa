#!/usr/bin/env python3
"""Audit and prepare the existing restaurant-review CSV without modifying it."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


SOURCE_COLUMNS = [
    "review_id", "place_id", "place_name", "category", "rating",
    "review_text", "review_date", "source", "review_language",
]
TEMPLATE_COLUMNS = [
    "review_id", "place_id", "place_name", "review_text", "rating",
    "sentiment_label", "annotation_notes",
]


def fmt_counts(series: pd.Series) -> str:
    counts = series.value_counts(dropna=False, sort=False)
    return "\n".join(
        f"| {('(missing)' if pd.isna(key) else key)} | {int(value):,} |"
        for key, value in counts.items()
    ) or "| *(tidak ada)* | 0 |"


def markdown_table(series: pd.Series, heading: str) -> str:
    return f"### {heading}\n\n| Nilai | Jumlah |\n|---|---:|\n{fmt_counts(series)}\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument("--input", type=Path, default=root / "data" / "raw" / "culinary_reviews_raw_v3.csv")
    args = parser.parse_args()
    source = args.input.resolve()
    out_dir = source.parent.parent / "processed"
    annotation_dir = source.parent.parent / "annotation"
    reports_dir = root / "reports"
    raw = pd.read_csv(source)
    missing_columns = [c for c in SOURCE_COLUMNS if c not in raw.columns]
    if missing_columns:
        raise SystemExit(f"Kolom sumber yang diharapkan tidak tersedia: {missing_columns}")

    # Intentionally distinguish true row duplicates from repeated review text.
    exact_duplicate_mask = raw.duplicated(keep="first")
    repeated_id_mask = raw.duplicated("review_id", keep=False)
    duplicate_id_groups = raw.loc[repeated_id_mask].groupby("review_id", dropna=False)
    conflicting_id_groups = sum(
        len(group.drop_duplicates()) > 1 for _, group in duplicate_id_groups
    )
    whitespace_or_empty_mask = raw["review_text"].isna() | raw["review_text"].astype("string").str.strip().eq("").fillna(True)
    text_nonempty = ~whitespace_or_empty_mask

    text_counts = raw.loc[text_nonempty, "review_text"].value_counts()
    repeated_text_values = text_counts[text_counts > 1]
    rows_with_repeated_text = int(raw["review_text"].isin(repeated_text_values.index).sum())
    repeated_text_groups = int(len(repeated_text_values))

    # Remove exact duplicate rows first, then rows without processable text.
    # No review is removed merely because its text matches another review.
    working = raw.loc[~exact_duplicate_mask].copy()
    no_text_after_exact = working["review_text"].isna() | working["review_text"].astype("string").str.strip().eq("").fillna(True)
    working = working.loc[~no_text_after_exact, SOURCE_COLUMNS].copy()

    # Guard against accidentally overwriting the source, including when a custom input is used.
    modeling_path = out_dir / "culinary_reviews_modeling_pre_resolution.csv"
    template_path = annotation_dir / "sentiment_annotation_template_pre_resolution.csv"
    report_path = reports_dir / "data_audit_report.md"
    guidelines_path = root / "docs" / "annotation_guidelines.md"
    for output_path in (modeling_path, template_path, report_path, guidelines_path):
        if output_path.resolve() == source:
            raise SystemExit("Output tidak boleh menimpa file input mentah.")

    working.to_csv(modeling_path, index=False, encoding="utf-8-sig")
    template = working[["review_id", "place_id", "place_name", "review_text", "rating"]].copy()
    template["sentiment_label"] = ""
    template["annotation_notes"] = ""
    template[TEMPLATE_COLUMNS].to_csv(template_path, index=False, encoding="utf-8-sig")

    lengths = raw.loc[text_nonempty, "review_text"].astype("string").str.len()
    post_lengths = working["review_text"].astype("string").str.len()
    missing_table = "| Kolom | Missing |\n|---|---:|\n" + "\n".join(
        f"| `{column}` | {int(count):,} |" for column, count in raw.isna().sum().items()
    )
    report = f"""# Laporan audit dataset ulasan restoran

## Sumber dan metode

- Sumber: `{source.name}` (dibaca saja; tidak diubah atau ditimpa).
- Baris dipertahankan jika `review_text` tidak missing dan tidak kosong/whitespace setelah `strip`.
- Duplikat baris identik hanya menyisakan kemunculan pertama. Kesamaan teks tanpa kesamaan seluruh kolom tidak dijadikan alasan penghapusan.
- `rating` diperlakukan sebagai metadata/pembanding, bukan label sentimen.
- Statistik dihasilkan oleh `prepare_culinary_reviews.py`; jalankan `python prepare_culinary_reviews.py` untuk mereproduksi keluaran.

## Struktur dan tipe data sebelum pembersihan

- Bentuk: **{len(raw):,} baris × {len(raw.columns)} kolom**.
- Kolom: {', '.join(f'`{c}`' for c in raw.columns)}.
- Tipe data pandas saat dibaca: {', '.join(f'`{c}`={dtype}' for c, dtype in raw.dtypes.items())}.
- Missing per kolom:\n\n{missing_table}\n"""

    report += f"""
## Temuan duplikasi dan teks

- Baris identik berlebih: **{int(exact_duplicate_mask.sum()):,}**.
- Baris dengan `review_id` yang berulang: **{int(repeated_id_mask.sum()):,}**, mencakup **{raw.loc[repeated_id_mask, 'review_id'].nunique():,} ID unik**; grup ID dengan isi baris berbeda: **{conflicting_id_groups:,}**.
- Teks missing atau kosong/whitespace: **{int(whitespace_or_empty_mask.sum()):,}** (missing: {int(raw['review_text'].isna().sum()):,}; kosong/whitespace nonmissing: {int((raw['review_text'].notna() & raw['review_text'].astype('string').str.strip().eq('').fillna(False)).sum()):,}).
- Teks yang muncul lebih dari sekali: **{repeated_text_groups:,} teks berbeda**, melibatkan **{rows_with_repeated_text:,} baris**. Baris-baris ini tidak otomatis dihapus karena dapat berbeda metadata atau konteks.
- Keputusan: hapus hanya baris identik utuh dan baris tanpa teks yang dapat diproses. Tidak dilakukan deduplikasi fuzzy atau normalisasi teks.

## Distribusi sebelum pembersihan

""" + markdown_table(raw["rating"], "Distribusi rating") + "\n" + markdown_table(raw["review_language"], "Distribusi bahasa (termasuk missing)")
    report += f"""
- Bisnis unik berdasarkan `place_id`: **{raw['place_id'].nunique(dropna=True):,}**.
- Panjang teks nonkosong (karakter; sebelum pembersihan): n={len(lengths):,}, minimum={lengths.min():,.0f}, median={lengths.median():,.1f}, rata-rata={lengths.mean():,.2f}, maksimum={lengths.max():,.0f}.

## Hasil pembersihan

- Baris awal: **{len(raw):,}**.
- Baris identik yang dikeluarkan: **{int(exact_duplicate_mask.sum()):,}**.
- Baris tanpa teks yang dikeluarkan setelah deduplikasi: **{int(no_text_after_exact.sum()):,}**.
- Total baris dikeluarkan: **{len(raw) - len(working):,}**.
- Baris pada `culinary_reviews_modeling_pre_resolution.csv`: **{len(working):,}**.
- Bisnis unik pada data modeling: **{working['place_id'].nunique(dropna=True):,}**.
- Panjang teks sesudah pembersihan: n={len(post_lengths):,}, minimum={post_lengths.min():,.0f}, median={post_lengths.median():,.1f}, rata-rata={post_lengths.mean():,.2f}, maksimum={post_lengths.max():,.0f}.

### Distribusi rating sesudah pembersihan

| Rating | Sebelum | Sesudah |
|---:|---:|---:|
"""
    before_ratings = raw["rating"].value_counts(dropna=False).sort_index()
    after_ratings = working["rating"].value_counts(dropna=False).sort_index()
    all_ratings = before_ratings.index.union(after_ratings.index).sort_values()
    report += "\n".join(
        f"| {rating} | {int(before_ratings.get(rating, 0)):,} | {int(after_ratings.get(rating, 0)):,} |"
        for rating in all_ratings
    ) + "\n"
    report += """
## Keterbatasan

- Label sentimen manual belum tersedia; tidak ada model yang dilatih dan tidak ada label yang diturunkan dari rating.
- `review_language` dapat berisi `unknown` atau missing, sehingga bahasa ulasan tidak selalu teridentifikasi.
- Teks berulang dapat merupakan ulasan berbeda, teks templat, atau hasil duplikasi yang tidak identik; pemeriksaan manual diperlukan sebelum keputusan lebih lanjut.
- Data dikumpulkan dari sumber yang tersedia dan dapat memiliki bias cakupan, waktu, bisnis, bahasa, serta kecenderungan pengguna yang menulis ulasan.
- Distribusi rating tidak seimbang; rating hanya untuk analisis pembanding.
- Audit ini tidak memvalidasi kebenaran isi ulasan, identitas penulis, ataupun ketepatan metadata sumber.
"""
    report_path.write_text(report, encoding="utf-8")

    guidelines = """# Panduan anotasi sentimen manual

## Label

- **Positif** — isi ulasan menunjukkan pengalaman atau penilaian positif.
- **Netral** — isi ulasan faktual/informatif, atau polaritasnya tidak cukup jelas.
- **Negatif** — isi ulasan menunjukkan pengalaman atau penilaian negatif.

Tentukan label dari makna teks ulasan. **Jangan menentukan label hanya dari rating bintang.** Rating boleh dipakai kemudian sebagai metadata pembanding, bukan sebagai pengganti pembacaan teks.

## Aturan untuk kasus khusus

- **Ulasan campuran:** timbang keseluruhan pesan dan kesimpulan/penilaian utama. Pilih Positif atau Negatif bila arah dominan jelas; bila seimbang atau tidak jelas, pilih Netral. Catat alasan singkat di `annotation_notes`.
- **Sarkasme:** tafsirkan maksud yang tersirat bila konteks cukup kuat. Jika tidak dapat dipastikan, pilih Netral dan catat ketidakpastian; jangan mengandalkan tanda baca saja.
- **Sangat pendek:** labeli hanya jika polaritasnya jelas (misalnya pujian atau keluhan yang eksplisit). Kata ambigu, nama tempat saja, atau teks tanpa penilaian diberi Netral.
- **Emoji:** perlakukan emoji sebagai bagian dari teks. Gunakan makna yang jelas dalam konteks; jika emoji ambigu atau bertentangan dengan teks dan maksudnya tidak dapat dipastikan, pilih Netral dan beri catatan.
- **Bahasa Jawa/Malang:** nilai makna dalam bahasa aslinya jika dipahami. Jangan menerjemahkan otomatis; jika perlu bantuan penutur yang kompeten, tandai untuk adjudikasi dan jangan menebak.
- **Slang:** tafsirkan slang hanya jika maknanya dipahami dengan yakin dalam konteks. Jangan menormalisasi atau mengganti slang secara massal.
- **Teks tidak relevan:** teks yang bukan penilaian/pengalaman tentang restoran (misalnya promosi, spam, atau konten tak terkait) diberi Netral dan dicatat sebagai tidak relevan.
- **Tidak dapat dipahami:** jika bahasa atau isi tidak dapat dipahami oleh anotator, jangan menebak. Isi catatan “perlu peninjauan bahasa/adjudikasi” dan minta peninjauan; untuk alur kerja tiga kelas, gunakan Netral sementara dan tandai jelas agar dapat ditinjau ulang.

## Konsistensi anotasi

1. Baca seluruh teks sebelum memberi label.
2. Pertimbangkan isi teks saja untuk sentimen; jangan melihat rating sebagai petunjuk penentu.
3. Isi `sentiment_label` dengan tepat salah satu nilai: `Positif`, `Netral`, atau `Negatif`.
4. Gunakan `annotation_notes` untuk ambiguitas, campuran, sarkasme, bahasa yang tidak dipahami, dan keputusan khusus.
5. Jika anotator berbeda pendapat, jangan mengubah teks sumber; tandai untuk adjudikasi dan dokumentasikan keputusan akhirnya.
"""
    guidelines_path.write_text(guidelines, encoding="utf-8")

    print(f"Input: {source}")
    print(f"Rows: {len(raw)} -> {len(working)} (removed {len(raw) - len(working)}; exact duplicates {int(exact_duplicate_mask.sum())}; no-text after dedupe {int(no_text_after_exact.sum())})")
    print(f"Unique businesses: {raw['place_id'].nunique(dropna=True)} -> {working['place_id'].nunique(dropna=True)}")
    print(f"Duplicate review_id rows: {int(repeated_id_mask.sum())}; conflicting groups: {conflicting_id_groups}")
    print(f"Repeated-text groups / rows: {repeated_text_groups} / {rows_with_repeated_text}")
    print("Rating distribution before:")
    print(raw["rating"].value_counts(dropna=False).sort_index().to_string())
    print("Rating distribution after:")
    print(working["rating"].value_counts(dropna=False).sort_index().to_string())
    print("Created:")
    for path in (modeling_path, template_path, guidelines_path, report_path):
        print(f"- {path.name}")


if __name__ == "__main__":
    main()
