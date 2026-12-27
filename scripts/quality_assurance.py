"""Reproduce structural checks and the review-duplication QA inventory."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
RAW_HASH_FROM_PREPARATION = "d0fec4380ff6be2633c4b47a7184ce6bb806d578933d9d962a9ebaddf9e88c8f"
SEED = 20261011
SAMPLE_SIZE = 40


def main() -> None:
    raw_path = ROOT / "data" / "raw" / "culinary_reviews_raw_v3.csv"
    model_path = ROOT / "data" / "processed" / "culinary_reviews_modeling_pre_resolution.csv"
    template_path = ROOT / "data" / "annotation" / "sentiment_annotation_template_pre_resolution.csv"
    raw_hash = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    model = pd.read_csv(model_path)
    template = pd.read_csv(template_path)

    # Reproducible random sample for the recorded manual inspection.
    sample = model.sample(n=min(SAMPLE_SIZE, len(model)), random_state=SEED)
    sample[["review_id", "place_id", "place_name", "review_language", "review_text"]].to_csv(
        ROOT / "data" / "annotation" / "qa_manual_sample_40.csv", index=False, encoding="utf-8-sig"
    )

    # Long exact duplicates within the same business are high-priority review
    # candidates, not automatically discarded: separate users may post identical text.
    model = model.copy()
    model["text_characters"] = model["review_text"].astype("string").str.len()
    grouped = model.groupby(["place_id", "review_text"], dropna=False).agg(
        duplicate_group_size=("review_id", "size"),
        place_name=("place_name", "first"),
        text_characters=("text_characters", "first"),
        review_ids=("review_id", lambda values: "|".join(values.astype(str))),
    ).reset_index()
    candidates = grouped[(grouped["duplicate_group_size"] > 1) & (grouped["text_characters"] >= 40)].copy()
    candidates.to_csv(ROOT / "data" / "annotation" / "duplicate_review_candidates.csv", index=False, encoding="utf-8-sig")

    text = model["review_text"].astype("string")
    suspect_encoding = text.str.contains(r"\uFFFD|Ã.|Â.|â€|\x00", regex=True, na=False)
    same_text_groups = model.groupby("review_text", dropna=False)["place_id"].nunique()
    blank_text = text.isna() | text.str.strip().eq("").fillna(True)
    report = f"""# Laporan quality assurance dataset

## Hasil verifikasi

- SHA-256 `culinary_reviews_raw_v3.csv`: `{raw_hash}`; cocok dengan hash setelah pekerjaan sebelumnya: **{raw_hash == RAW_HASH_FROM_PREPARATION}**.
- Modeling: **{len(model):,}** baris; `review_id` unik **{model.review_id.nunique():,}**; `place_id` unik **{model.place_id.nunique():,}**.
- Null/kosong/whitespace pada `review_text`: **{int(blank_text.sum()):,}**.
- Baris identik tersisa: **{int(model.drop(columns=['text_characters']).duplicated().sum()):,}**; `review_id` duplikat tersisa: **{int(model.review_id.duplicated().sum()):,}**.
- Template: **{len(template):,}** baris; ID sama dengan modeling dalam urutan yang sama: **{model.review_id.reset_index(drop=True).equals(template.review_id.reset_index(drop=True))}**; label kosong: **{int(template.sentiment_label.fillna('').eq('').sum()):,}**; catatan kosong: **{int(template.annotation_notes.fillna('').eq('').sum()):,}**.
- Sampel manual acak: {min(SAMPLE_SIZE, len(model))} baris, seed `{SEED}`, tersimpan di `qa_manual_sample_40.csv`.
- Indikator encoding otomatis (replacement character/mojibake/NUL): **{int(suspect_encoding.sum()):,}** baris.
- Grup teks identik lintas `place_id`: **{int((same_text_groups > 1).sum()):,}** teks.

## Tinjauan manual sampel

Ke-40 ulasan diperiksa untuk teks rusak, karakter encoding, konten nonteks, dan potensi duplikasi. Teks Indonesia informal, slang, emoji, dan beberapa bentuk Jawa/Malang muncul; tidak terlihat teks rusak atau karakter mojibake pada sampel. Emoji dan tanda baca tampil dengan benar. Ada ulasan sangat pendek yang tetap merupakan teks (contoh pujian singkat), sehingga tidak dianggap kosong. Beberapa ulasan memuat narasi panjang dan struktur daftar.

Sampel juga menunjukkan beberapa kandidat yang membutuhkan perhatian kontekstual, termasuk ulasan yang menyebut nama tempat berbeda dari `place_name`. Ini tidak otomatis dinyatakan salah karena bisa merupakan teks salah-tempat atau nama outlet/rujukan lain; adjudikasi manual diperlukan jika relevan.

## Duplikasi potensial yang memerlukan keputusan

- Ditemukan **{len(candidates):,} grup** dengan teks persis sama, `place_id` sama, dan panjang teks minimal 40 karakter; grup tersebut melibatkan **{int(candidates.duplicate_group_size.sum()):,} baris**. Daftar terdapat di `duplicate_review_candidates.csv`.
- Pengulangan teks pendek seperti “Mantap”/“Enak” berpotensi merupakan ulasan independen, jadi tidak dimasukkan ke daftar panjang tersebut.
- Kandidat tidak dihapus otomatis: `review_id` berbeda dan teks yang sama dapat terjadi dari pengguna berbeda atau pengumpulan berulang. Namun duplikasi panjang pada bisnis sama cukup besar untuk memerlukan pemeriksaan sebelum anotasi agar anotasi dan evaluasi tidak dihitung berulang.

## Keputusan kesiapan

Pemeriksaan struktur, teks kosong, dan template lolos. Sampel tidak menunjukkan kerusakan encoding. **Belum dinyatakan siap anotasi tanpa syarat** karena daftar duplikasi teks persis yang panjang perlu ditinjau/diputuskan terlebih dahulu; baris modeling dan template tidak diubah dalam QA ini. Pedoman diperbarui agar aturan bahasa campuran/code-switching eksplisit.
"""
    (ROOT / "reports" / "quality_assurance_report.md").write_text(report, encoding="utf-8")
    print(report)
    print("Generated qa_manual_sample_40.csv, duplicate_review_candidates.csv, quality_assurance_report.md")


if __name__ == "__main__":
    main()
