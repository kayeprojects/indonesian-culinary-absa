"""Analyze exact repeated review texts without removing any modeling rows."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
METADATA_COLUMNS = [
    "place_id", "place_name", "category", "rating", "review_date", "source", "review_language"
]
SHORT_TEXT_LIMIT = 40


def display_value(value: object) -> str:
    return "(missing)" if pd.isna(value) else str(value)


def main() -> None:
    model = pd.read_csv(ROOT / "data" / "processed" / "culinary_reviews_modeling_pre_resolution.csv")
    prior_candidates = pd.read_csv(ROOT / "data" / "annotation" / "duplicate_review_candidates.csv")
    groups: list[dict[str, object]] = []

    # Exact text groups across all businesses make same-business and
    # cross-business repetition directly comparable. Whitespace/punctuation
    # normalization is deliberately not applied.
    for text, frame in model.groupby("review_text", sort=False, dropna=False):
        if len(frame) < 2:
            continue
        places = frame["place_id"].drop_duplicates().tolist()
        changed = [
            column for column in METADATA_COLUMNS
            if frame[column].nunique(dropna=False) > 1
        ]
        chars = len(str(text))
        short = chars < SHORT_TEXT_LIMIT
        cross_business = len(places) > 1
        if short:
            category = "SHORT_OR_GENERIC_TEXT"
            action = "REVIEW"
            reason = (
                f"Teks berulang hanya {chars} karakter; ungkapan pendek/generik dapat sah dari pengguna berbeda. "
                "Pertahankan semua baris sampai ada bukti tambahan."
            )
        elif cross_business:
            category = "IDENTICAL_TEXT_ACROSS_BUSINESSES"
            action = "REVIEW"
            reason = (
                "Teks identik tercatat pada lebih dari satu place_id; dapat berupa teks salinan, template, "
                "atau ulasan yang merujuk lokasi lain. Teks saja tidak membuktikan duplikasi."
            )
        elif changed:
            category = "SAME_BUSINESS_TEXT_METADATA_DIFFERS"
            action = "REVIEW"
            reason = (
                "Teks identik pada bisnis yang sama tetapi metadata berbeda ("
                + ", ".join(changed)
                + "); perbedaan tersebut dapat menunjukkan peristiwa berbeda atau ketidakkonsistenan data."
            )
        else:
            category = "SAME_BUSINESS_TEXT_METADATA_IDENTICAL"
            action = "POTENTIAL_DUPLICATE"
            reason = (
                "Teks dan semua metadata yang tersedia identik selain review_id. Ini kandidat kuat duplikasi "
                "rekaman, tetapi tanpa timestamp/identitas pelanggan yang memadai belum cukup untuk menghapus."
            )

        comparison = "; ".join(
            f"{column}={('|'.join(display_value(v) for v in frame[column].drop_duplicates().tolist()))}"
            for column in METADATA_COLUMNS
        )
        ids = frame["review_id"].astype(str).tolist()
        groups.append({
            "place_id": "|".join(display_value(v) for v in places),
            "review_text": text,
            "duplicate_group_size": len(frame),
            "review_ids": "|".join(ids),
            "metadata_comparison": comparison,
            "recommended_action": action,
            "decision_reason": reason,
            "manual_decision": "",
            "category": category,
            "text_characters": chars,
            "place_count": len(places),
            "metadata_differing_columns": "|".join(changed),
        })

    result = pd.DataFrame(groups)
    output_columns = [
        "place_id", "review_text", "duplicate_group_size", "review_ids",
        "metadata_comparison", "recommended_action", "decision_reason",
        "manual_decision", "category", "text_characters", "place_count",
        "metadata_differing_columns",
    ]
    result[output_columns].to_csv(ROOT / "data" / "annotation" / "duplicate_review_decisions.csv", index=False, encoding="utf-8-sig")

    # Cross-check every earlier long same-place candidate is represented as a
    # same-business exact-text group; metadata is compared against modeling rows.
    candidate_keys = set(zip(prior_candidates["place_id"], prior_candidates["review_text"]))
    indexed = result.set_index(["place_id", "review_text"], drop=False)
    # A candidate pair can belong to a larger global text group when that
    # same text is present at another business. Match by the source review IDs.
    result_ids = [set(value.split("|")) for value in result["review_ids"]]
    matched_candidate_rows = sum(
        any(set(str(ids).split("|")) <= grouped_ids for grouped_ids in result_ids)
        for ids in prior_candidates["review_ids"]
    )

    summary = result.groupby("category").agg(
        groups=("review_text", "size"), rows=("duplicate_group_size", "sum")
    )
    category_labels = {
        "SAME_BUSINESS_TEXT_METADATA_IDENTICAL": "Teks identik, bisnis sama, metadata tersedia identik",
        "SAME_BUSINESS_TEXT_METADATA_DIFFERS": "Teks identik, bisnis sama, metadata berbeda",
        "IDENTICAL_TEXT_ACROSS_BUSINESSES": "Teks identik lintas bisnis (minimal satu bisnis berbeda)",
        "SHORT_OR_GENERIC_TEXT": "Teks pendek/generik (<40 karakter)",
    }
    summary_lines = "\n".join(
        f"| {category_labels[category]} | {int(row['groups']):,} | {int(row['rows']):,} |"
        for category, row in summary.iterrows()
    )
    examples = []
    for category in summary.index:
        row = result[result.category.eq(category)].sort_values(
            ["duplicate_group_size", "text_characters"], ascending=[False, False]
        ).iloc[0]
        snippet = " ".join(str(row.review_text).split())[:180].replace("|", "\\|")
        examples.append(
            f"- **{category_labels[category]}:** `{row.place_id}`; {int(row.duplicate_group_size)} baris; contoh teks: “{snippet}”"
        )
    manual_section = f"""## Analisis lanjutan `duplicate_review_candidates.csv`

Analisis menggunakan `culinary_reviews_modeling.csv` dan mencocokkan grup berdasarkan teks persis, bukan kemiripan fuzzy. Kandidat sebelumnya berisi pasangan teks sama di bisnis sama (panjang minimal 40); pengelompokan global menyatukan teks yang sama bila juga muncul pada bisnis lain. Dari **{len(prior_candidates):,}** grup kandidat sebelumnya, **{matched_candidate_rows:,}** pasangan terwakili oleh grup global.

| Kategori | Grup teks | Baris yang tercakup |
|---|---:|---:|
{summary_lines}
| **Total (kategori saling eksklusif)** | **{int(summary.groups.sum()):,}** | **{int(summary.rows.sum()):,}** |

Kategori pendek/generik didefinisikan secara operasional sebagai teks <40 karakter, bukan keputusan semantik otomatis bahwa komentarnya generik. Kategori lintas bisnis mencakup teks persis yang muncul pada lebih dari satu `place_id`; jika juga berulang dalam bisnis tertentu, grup global dihitung satu kali pada kategori lintas bisnis.

### Cara membandingkan metadata

Perbandingan menggunakan `place_id`, `place_name`, `category`, `rating`, `review_date`, `source`, dan `review_language`. `review_id` dicantumkan untuk menautkan baris, tetapi perbedaannya sendiri tidak membuktikan dua kejadian ulasan. Di antara grup teks panjang dalam bisnis yang sama terdapat **{int(summary.loc['SAME_BUSINESS_TEXT_METADATA_IDENTICAL', 'groups']):,} grup** dengan metadata tersedia identik selain ID dan **{int(summary.loc['SAME_BUSINESS_TEXT_METADATA_DIFFERS', 'groups']):,} grup** dengan metadata berbeda. Perbedaan metadata teramati paling sering pada tanggal (**{int(result.metadata_differing_columns.str.contains('review_date').sum()):,} grup**; angka ini juga dapat mencakup grup dengan kolom metadata lain berbeda).

`metadata_comparison` pada `duplicate_review_decisions.csv` menunjukkan nilai yang tersedia di setiap grup; `metadata_differing_columns` merangkum kolom yang berubah. File keputusan mencakup **{len(result):,}** grup teks berulang, termasuk teks pendek dan lintas bisnis yang sebelumnya tidak tercakup dalam kandidat panjang.

### Contoh representatif (tanpa identitas pengulas)

{chr(10).join(examples)}

### Tindakan yang direkomendasikan

- `POTENTIAL_DUPLICATE`: metadata tersedia identik dan bisnis sama, selain `review_id`; minta peninjauan, bukan penghapusan otomatis.
- `REVIEW`: metadata berbeda, teks muncul lintas bisnis, atau teks pendek/generik yang dapat menjadi komentar sah dari pengguna berbeda.
- Kolom `manual_decision` sengaja kosong agar keputusan dibuat oleh pemilik proyek.

Metadata **tidak cukup untuk memastikan** pengulas, waktu kejadian, atau apakah dua rekaman berasal dari kejadian ulasan yang sama. Dataset tidak menyediakan identitas pelanggan atau timestamp terperinci pada laporan ini; `review_date` bisa berupa label waktu kasar. Rating yang berbeda hanya menunjukkan perbedaan metadata, bukan sentimen dan bukan bukti tunggal untuk menghapus atau mempertahankan rekaman.

### Batas metode

Deteksi ini mencocokkan teks persis; tidak menyatukan perbedaan kapitalisasi, whitespace, tanda baca, emoji, ejaan, atau variasi kecil lain. Karena itu dapat melewatkan duplikasi near-duplicate. Sebaliknya, teks pendek umum dan teks identik yang disalin pada bisnis berbeda dapat merupakan ulasan sah atau ulasan yang membahas lokasi lain. Kandidat yang dihasilkan tidak mengubah/menghapus baris sumber.

Keputusan anotasi tetap **ditahan** sampai tabel keputusan ditinjau dan `manual_decision` diisi untuk kandidat yang memerlukan keputusan. Tidak ada label sentimen yang dihasilkan.
"""
    report_path = ROOT / "reports" / "quality_assurance_report.md"
    existing_report = report_path.read_text(encoding="utf-8")
    marker = "## Analisis lanjutan `duplicate_review_candidates.csv`"
    if marker in existing_report:
        existing_report = existing_report.split(marker, 1)[0].rstrip() + "\n\n"
    report_path.write_text(existing_report + manual_section, encoding="utf-8")

    print(f"Modeling rows: {len(model):,}")
    print(f"Prior candidate groups: {len(prior_candidates):,}; matched: {matched_candidate_rows:,}")
    print(f"Repeated exact-text groups in full modeling set: {len(result):,}")
    print("Group summary:")
    print(result.groupby("category").agg(groups=("review_text", "size"), rows=("duplicate_group_size", "sum")).to_string())
    print("Action summary:")
    print(result.groupby("recommended_action").agg(groups=("review_text", "size"), rows=("duplicate_group_size", "sum")).to_string())
    print("Metadata difference columns (group counts):")
    print(result.loc[result.metadata_differing_columns.ne("")].metadata_differing_columns.value_counts().head(20).to_string())


if __name__ == "__main__":
    main()
