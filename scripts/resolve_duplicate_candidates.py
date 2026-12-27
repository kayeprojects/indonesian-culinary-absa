"""Update the canonical dataset by consolidating approved long-text duplicates."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
MIN_TEXT_CHARACTERS = 40
EXPECTED_RAW_SHA256 = "d0fec4380ff6be2633c4b47a7184ce6bb806d578933d9d962a9ebaddf9e88c8f"
MODEL_COLUMNS = [
    "review_id", "place_id", "place_name", "category", "rating",
    "review_text", "review_date", "source", "review_language",
]
TEMPLATE_COLUMNS = [
    "review_id", "place_id", "place_name", "review_text", "rating",
    "sentiment_label", "annotation_notes",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    raw_path = ROOT / "data" / "raw" / "culinary_reviews_raw_v3.csv"
    model_path = ROOT / "data" / "processed" / "culinary_reviews_modeling_pre_resolution.csv"
    decisions_path = ROOT / "data" / "annotation" / "duplicate_review_decisions.csv"
    raw_hash_before = sha256(raw_path)
    model_hash_before = sha256(model_path)
    if raw_hash_before != EXPECTED_RAW_SHA256:
        raise SystemExit("Hash dataset mentah tidak cocok dengan hash QA sebelumnya; berhenti tanpa mengubah data.")

    model = pd.read_csv(model_path)
    decisions = pd.read_csv(decisions_path)
    if MODEL_COLUMNS != list(model.columns):
        raise SystemExit("Struktur kolom modeling berubah; aturan metadata tidak dapat diverifikasi dengan aman.")
    if "category" not in decisions or "review_ids" not in decisions:
        raise SystemExit("Kolom kategori/review_ids tidak tersedia pada keputusan duplikasi.")

    eligible = decisions.loc[
        decisions["category"].eq("SAME_BUSINESS_TEXT_METADATA_IDENTICAL")
        & decisions["place_count"].eq(1)
        & decisions["text_characters"].ge(MIN_TEXT_CHARACTERS)
        & decisions["metadata_differing_columns"].fillna("").eq("")
    ].copy()
    eligible_ids = {
        review_id
        for joined in eligible["review_ids"].dropna()
        for review_id in str(joined).split("|")
    }
    eligible_rows = model[model["review_id"].isin(eligible_ids)].copy()
    if len(eligible_rows) != len(eligible_ids):
        raise SystemExit("Sebagian review_id kandidat tidak ditemukan di dataset modeling; berhenti tanpa menghapus data.")
    if eligible_rows["review_text"].astype("string").str.len().lt(MIN_TEXT_CHARACTERS).any():
        raise SystemExit("Kandidat teks pendek masuk daftar konsolidasi; berhenti.")

    # A conservative key is every available source column except review_id.
    # Keeping the first row preserves stable ordering and all source metadata.
    duplicate_key = [column for column in MODEL_COLUMNS if column != "review_id"]
    eligible_extra_mask = eligible_rows.duplicated(subset=duplicate_key, keep="first")
    eligible_duplicate_ids = set(eligible_rows.loc[eligible_extra_mask, "review_id"])
    # Ensure every selected extra row is represented by the approved candidate class.
    if not eligible_duplicate_ids.issubset(eligible_ids):
        raise SystemExit("Pemeriksaan subset kandidat gagal; berhenti.")

    v2 = model.loc[~model["review_id"].isin(eligible_duplicate_ids), MODEL_COLUMNS].copy()
    # Repeated metadata keys outside the eligible category are intentionally
    # retained (e.g. short/generic texts and groups classified cross-business).
    residual_duplicate_mask = v2.duplicated(subset=duplicate_key, keep=False)
    residual_duplicate_rows = int(residual_duplicate_mask.sum())
    residual_duplicate_groups = int(
        v2.loc[residual_duplicate_mask].groupby(duplicate_key, dropna=False).ngroups
    )

    v2_path = ROOT / "data" / "processed" / "culinary_reviews_modeling.csv"
    template_path = ROOT / "data" / "annotation" / "sentiment_annotation_template.csv"
    report_path = ROOT / "reports" / "duplicate_resolution_report.md"
    v2.to_csv(v2_path, index=False, encoding="utf-8-sig")
    template = v2[["review_id", "place_id", "place_name", "review_text", "rating"]].copy()
    template["sentiment_label"] = ""
    template["annotation_notes"] = ""
    template[TEMPLATE_COLUMNS].to_csv(template_path, index=False, encoding="utf-8-sig")

    grouped_eligible = eligible_rows.groupby(duplicate_key, dropna=False, sort=False)
    metadata_identity_verified = all(len(group) > 1 for _, group in grouped_eligible)
    if not metadata_identity_verified:
        raise SystemExit("Tidak semua grup terpilih memiliki duplikasi metadata yang dapat diverifikasi.")

    raw_hash_after = sha256(raw_path)
    model_hash_after = sha256(model_path)
    if raw_hash_after != raw_hash_before or model_hash_after != model_hash_before:
        raise SystemExit("Sumber berubah saat proses; periksa integritas file.")
    duplicate_groups = len(eligible)
    consolidated_rows = len(eligible_rows) - len(eligible_duplicate_ids)
    removed_rows = len(eligible_duplicate_ids)
    no_text = int(v2.review_text.isna().sum() + v2.review_text.fillna("").astype(str).str.strip().eq("").sum())
    report = f"""# Laporan resolusi kandidat duplikasi

## Ringkasan

- Sumber pemodelan sementara: `culinary_reviews_modeling_pre_resolution.csv`; jumlah awal **{len(model):,} baris**.
- Dataset kanonis: `culinary_reviews_modeling.csv`; jumlah akhir **{len(v2):,} baris**.
- Grup kandidat konservatif yang diproses: **{duplicate_groups:,} grup**.
- Baris kandidat dalam grup tersebut: **{len(eligible_rows):,} baris**; salinan tambahan yang dikonsolidasikan: **{removed_rows:,} baris**.
- Baris yang dipertahankan dari grup kandidat: **{consolidated_rows:,}** (satu per kombinasi metadata identik dan teks sama).
- Teks kosong/null/whitespace pada v2: **{no_text:,}**.

## Aturan seleksi dan pemilihan representasi

Baris hanya masuk konsolidasi jika `duplicate_review_decisions.csv` menandainya `SAME_BUSINESS_TEXT_METADATA_IDENTICAL`, `place_count` bernilai 1, panjang teks sekurangnya {MIN_TEXT_CHARACTERS} karakter, dan tidak ada kolom metadata berbeda. Kunci pembanding adalah seluruh kolom sumber pada modeling **kecuali `review_id`**: `place_id`, `place_name`, `category`, `rating`, `review_text`, `review_date`, `source`, dan `review_language`.

Untuk setiap kombinasi kunci yang sama, baris pertama menurut urutan `culinary_reviews_modeling_pre_resolution.csv` dipertahankan; salinan berikutnya dikeluarkan dari dataset kanonis. Tidak ada nilai metadata yang dipilih atau digabung dari baris lain.

Tidak dikonsolidasikan: grup dengan metadata berbeda, teks yang berulang lintas bisnis, serta teks pendek/generik (<{MIN_TEXT_CHARACTERS} karakter), sekalipun teksnya sama. Grup tersebut tetap perlu peninjauan manual. Nilai rating hanya digunakan untuk membandingkan metadata, tidak untuk membuat label sentimen.

## Bukti dan keterbatasan

Kesamaan pada teks dan seluruh metadata yang tersedia selain `review_id`, dalam satu `place_id`, merupakan bukti kuat adanya rekaman yang terduplikasi karena dua baris tidak dapat dibedakan berdasarkan kolom yang tersedia. Namun dataset tidak memuat identitas pengulas atau timestamp terperinci yang dapat membuktikan bahwa sumbernya satu kejadian/ulasan. Pengulas berbeda dapat secara teori mengirim teks identik dengan metadata sama. Karena itu tindakan ini adalah konsolidasi konservatif yang dapat direproduksi, bukan kepastian identitas.

Aturan memakai kesamaan persis (tanpa normalisasi huruf, whitespace, tanda baca, atau ejaan); near-duplicate tidak dikonsolidasikan. `review_id` yang dipertahankan adalah milik kemunculan pertama menurut urutan dataset modeling, bukan klaim bahwa ID tersebut lebih valid daripada ID lain.

## Validasi integritas

- SHA-256 raw sebelum/sesudah: `{raw_hash_before}` / `{raw_hash_after}` (cocok: **{raw_hash_before == raw_hash_after}**).
- SHA-256 `culinary_reviews_modeling_pre_resolution.csv` sebelum/sesudah: `{model_hash_before}` / `{model_hash_after}` (cocok: **{model_hash_before == model_hash_after}**).
- Versi v2 mempertahankan **{v2.review_id.nunique():,} `review_id` unik dari {len(v2):,} baris**; duplikasi `review_id`: **{int(v2.review_id.duplicated().sum()):,}**.
- Kombinasi metadata lengkap (semua kolom kecuali `review_id`) yang masih berulang: **{residual_duplicate_groups:,} grup / {residual_duplicate_rows:,} baris**; dipertahankan karena berada di luar kelas kandidat yang disetujui, seperti teks pendek/generik atau grup teks yang juga muncul lintas bisnis.
- Template v2 dibuat satu baris per ID v2; kedua kolom anotasi (`sentiment_label`, `annotation_notes`) kosong.
- Tidak ada label otomatis dan tidak ada model yang dilatih.
"""
    report_path.write_text(report, encoding="utf-8")
    model_path.unlink()
    (ROOT / "data" / "annotation" / "sentiment_annotation_template_pre_resolution.csv").unlink()

    print(f"Rows: {len(model):,} -> {len(v2):,}; removed additional copies: {removed_rows:,}")
    print(f"Eligible groups: {duplicate_groups:,}; candidate rows: {len(eligible_rows):,}; kept in those groups: {consolidated_rows:,}")
    print(f"v2 unique review_id: {v2.review_id.nunique():,}; unique place_id: {v2.place_id.nunique():,}; blank text: {no_text:,}")
    print(f"Updated canonical dataset/template: {v2_path.name}, {template_path.name}")
    print(f"Removed temporary pre-resolution files; report: {report_path.name}")


if __name__ == "__main__":
    main()
