"""02_prepare_working_dataset.py
Prepare working dataset for analysis and ABSA modeling.
// ponytail: minimalist cleaning without destructive text munging.
"""
import os
import re
import pandas as pd

RAW_PATH = os.path.join("data", "raw", "culinary_reviews_raw_v3.csv")
OUT_WORKING = "culinary_reviews_working.csv"

def normalize_text(text: str) -> str:
    """Normalize whitespace and lowercase while preserving punctuation, emojis, and slang."""
    if not isinstance(text, str):
        return ""
    # Normalize excessive whitespaces / newlines
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def prepare_working_dataset():
    df = pd.read_csv(RAW_PATH, encoding="utf-8")
    initial_count = len(df)
    
    # 1. Exclude records with missing or empty review text
    df_with_text = df[df["review_text"].notnull()].copy()
    null_excluded = initial_count - len(df_with_text)
    
    # Check for empty whitespace strings
    df_with_text["clean_review_text"] = df_with_text["review_text"].apply(normalize_text)
    df_valid = df_with_text[df_with_text["clean_review_text"].str.len() > 0].copy()
    empty_excluded = len(df_with_text) - len(df_valid)
    
    # 2. Duplicate handling:
    # A) Remove exact duplicate review_ids (crawler overlap artifacts)
    dup_ids = df_valid.duplicated(subset=["review_id"], keep="first").sum()
    df_dedup = df_valid.drop_duplicates(subset=["review_id"], keep="first").copy()
    
    # B) Discard crawler duplicate reviews that share the identical (place_id, review_text)
    # Keeping 'first' retains legitimate unique reviews while removing repeated crawler passes.
    # Note: Short generic texts ('Enak', 'Mantap') at the exact same venue are consolidated to avoid over-weighting.
    dup_place_text = df_dedup.duplicated(subset=["place_id", "clean_review_text"], keep="first").sum()
    df_clean = df_dedup.drop_duplicates(subset=["place_id", "clean_review_text"], keep="first").copy()
    
    final_count = len(df_clean)
    
    # Save working dataset
    df_clean.to_csv(OUT_WORKING, index=False, encoding="utf-8")
    
    print("==================================================================")
    print("PHASE 2 WORKING DATASET PREPARATION SUMMARY")
    print("==================================================================")
    print(f"Initial raw records: {initial_count}")
    print(f"Excluded null review_text: {null_excluded}")
    print(f"Excluded whitespace-only review_text: {empty_excluded}")
    print(f"Deduplicated by review_id: {dup_ids}")
    print(f"Deduplicated by (place_id, clean_review_text): {dup_place_text}")
    print(f"Final working dataset records: {final_count}")
    print(f"Saved: {OUT_WORKING}")
    print("==================================================================")

if __name__ == "__main__":
    prepare_working_dataset()
