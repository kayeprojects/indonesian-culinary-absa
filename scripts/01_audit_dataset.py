"""01_audit_dataset.py
Audit raw dataset and generate dataset_audit.txt and dataset_audit.csv.
// ponytail: minimalist, reproducible audit using pandas & standard lib
"""
import os
import pandas as pd
import numpy as np

RAW_PATH = os.path.join("data", "raw", "culinary_reviews_raw_v3.csv")
OUT_TXT = "dataset_audit.txt"
OUT_CSV = "dataset_audit.csv"

def audit():
    df = pd.read_csv(RAW_PATH, encoding="utf-8")
    
    total_rows, total_cols = df.shape
    cols = df.columns.tolist()
    dtypes = {col: str(df[col].dtype) for col in cols}
    missing_vals = df.isnull().sum().to_dict()
    
    # Missing / empty text
    null_text = int(df["review_text"].isnull().sum())
    has_text = df["review_text"].notnull()
    empty_whitespace = int(df[has_text]["review_text"].apply(lambda x: len(str(x).strip()) == 0).sum())
    empty_text_total = null_text + empty_whitespace
    
    # Uniqueness & duplicates
    unique_review_ids = int(df["review_id"].nunique())
    dup_review_ids = int(df.duplicated(subset=["review_id"]).sum())
    exact_dup_rows = int(df.duplicated().sum())
    
    # Unique businesses
    unique_places = int(df["place_id"].nunique())
    unique_place_names = int(df["place_name"].nunique())
    
    # Potential duplicates within same business
    dup_within_biz = int(df[has_text].duplicated(subset=["place_id", "review_text"]).sum())
    dup_text_global = int(df[has_text].duplicated(subset=["review_text"]).sum())
    
    # Rating distribution
    rating_dist = df["rating"].value_counts(dropna=False).sort_index().to_dict()
    
    # Language distribution
    lang_dist = df["review_language"].value_counts(dropna=False).to_dict()
    
    # Text length statistics
    text_lens = df[has_text]["review_text"].astype(str).str.len()
    word_lens = df[has_text]["review_text"].astype(str).apply(lambda s: len(s.split()))
    
    char_stats = {
        "mean": float(text_lens.mean()),
        "std": float(text_lens.std()),
        "min": int(text_lens.min()),
        "median": float(text_lens.median()),
        "max": int(text_lens.max())
    }
    word_stats = {
        "mean": float(word_lens.mean()),
        "std": float(word_lens.std()),
        "min": int(word_lens.min()),
        "median": float(word_lens.median()),
        "max": int(word_lens.max())
    }
    
    # Write dataset_audit.txt
    lines = [
        "==================================================================",
        "RAW DATASET AUDIT REPORT: CULINARY REVIEWS (ABSA PROJECT)",
        "==================================================================",
        f"Source file: {RAW_PATH}",
        f"Total rows: {total_rows}",
        f"Total columns: {total_cols}",
        f"Columns: {', '.join(cols)}",
        "\nData Types:",
    ]
    for c, dt in dtypes.items():
        lines.append(f"  - {c}: {dt}")
    
    lines.append("\nMissing Values per Column:")
    for c, m in missing_vals.items():
        lines.append(f"  - {c}: {m} ({(m/total_rows)*100:.2f}%)")
        
    lines.extend([
        f"\nRecords with null review_text: {null_text}",
        f"Records with whitespace-only review_text: {empty_whitespace}",
        f"Total empty/missing review text records: {empty_text_total}",
        f"\nUnique review_ids: {unique_review_ids}",
        f"Duplicate review_ids: {dup_review_ids}",
        f"Exact duplicate full rows: {exact_dup_rows}",
        f"Potential duplicate reviews within same business: {dup_within_biz}",
        f"Potential duplicate review texts globally: {dup_text_global}",
        f"\nUnique businesses (place_id): {unique_places}",
        f"Unique business names (place_name): {unique_place_names}",
        "\nRating Distribution:"
    ])
    for r, cnt in rating_dist.items():
        lines.append(f"  - Rating {r}: {cnt} ({(cnt/total_rows)*100:.2f}%)")
        
    lines.append("\nLanguage Distribution:")
    for l, cnt in lang_dist.items():
        lines.append(f"  - {l}: {cnt} ({(cnt/total_rows)*100:.2f}%)")
        
    lines.extend([
        "\nReview Text Length Statistics (Characters):",
        f"  - Mean: {char_stats['mean']:.2f}",
        f"  - Std: {char_stats['std']:.2f}",
        f"  - Min: {char_stats['min']}",
        f"  - Median: {char_stats['median']:.2f}",
        f"  - Max: {char_stats['max']}",
        "\nReview Text Length Statistics (Words):",
        f"  - Mean: {word_stats['mean']:.2f}",
        f"  - Std: {word_stats['std']:.2f}",
        f"  - Min: {word_stats['min']}",
        f"  - Median: {word_stats['median']:.2f}",
        f"  - Max: {word_stats['max']}",
        "=================================================================="
    ])
    
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
        
    # Write dataset_audit.csv
    summary_rows = [
        {"metric": "total_rows", "value": total_rows},
        {"metric": "total_columns", "value": total_cols},
        {"metric": "missing_review_text_null", "value": null_text},
        {"metric": "missing_review_text_whitespace", "value": empty_whitespace},
        {"metric": "unique_review_ids", "value": unique_review_ids},
        {"metric": "duplicate_review_ids", "value": dup_review_ids},
        {"metric": "exact_duplicate_rows", "value": exact_dup_rows},
        {"metric": "duplicate_reviews_same_biz", "value": dup_within_biz},
        {"metric": "duplicate_reviews_global", "value": dup_text_global},
        {"metric": "unique_place_ids", "value": unique_places},
        {"metric": "unique_place_names", "value": unique_place_names},
        {"metric": "char_length_mean", "value": char_stats['mean']},
        {"metric": "char_length_median", "value": char_stats['median']},
        {"metric": "char_length_max", "value": char_stats['max']},
        {"metric": "word_length_mean", "value": word_stats['mean']},
        {"metric": "word_length_median", "value": word_stats['median']},
        {"metric": "word_length_max", "value": word_stats['max']},
    ]
    for r, cnt in rating_dist.items():
        summary_rows.append({"metric": f"rating_count_{r}", "value": cnt})
    for l, cnt in lang_dist.items():
        summary_rows.append({"metric": f"lang_count_{l}", "value": cnt})
        
    pd.DataFrame(summary_rows).to_csv(OUT_CSV, index=False, encoding="utf-8")
    print(f"[Phase 1 Complete] Wrote {OUT_TXT} and {OUT_CSV}")

if __name__ == "__main__":
    audit()
