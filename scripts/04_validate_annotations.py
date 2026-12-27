"""04_validate_annotations.py
Quality control and statistics computation for ABSA annotations.
Validates adherence to allowed classes and outputs absa_annotation_statistics.csv.
// ponytail: strict validation, zero tolerance for corrupted classes.
"""
import os
import pandas as pd

ANNOTATED_PATH = "culinary_reviews_absa_annotated.csv"
SUMMARY_PATH = "culinary_reviews_aspect_summary.csv"
OUT_STATS_CSV = "absa_annotation_statistics.csv"

ALLOWED_ASPECTS = {"food_taste", "service", "price", "ambience", "cleanliness"}
ALLOWED_SENTIMENTS = {"positive", "neutral", "negative"}

def validate():
    df = pd.read_csv(ANNOTATED_PATH, encoding="utf-8")
    df_sum = pd.read_csv(SUMMARY_PATH, encoding="utf-8")
    
    # Validation checks
    invalid_aspects = set(df["aspect"].unique()) - ALLOWED_ASPECTS
    invalid_sentiments = set(df["sentiment"].unique()) - ALLOWED_SENTIMENTS
    
    assert len(invalid_aspects) == 0, f"Found invalid aspects: {invalid_aspects}"
    assert len(invalid_sentiments) == 0, f"Found invalid sentiments: {invalid_sentiments}"
    
    total_pairs = len(df)
    unique_reviews = df["review_id"].nunique()
    total_working_reviews = len(df_sum)
    reviews_multi_aspects = int((df_sum["num_aspects"] > 1).sum())
    reviews_no_aspects = int((df_sum["num_aspects"] == 0).sum())
    ambiguous_annotations = int(df["needs_review"].sum())
    
    # Crosstab aspect x sentiment
    ct = pd.crosstab(df["aspect"], df["sentiment"], margins=True)
    
    # Build statistics table
    stats_records = []
    stats_records.append({"category": "global", "metric": "total_annotated_pairs", "value": total_pairs})
    stats_records.append({"category": "global", "metric": "unique_reviews_with_aspects", "value": unique_reviews})
    stats_records.append({"category": "global", "metric": "total_reviews_working_pool", "value": total_working_reviews})
    stats_records.append({"category": "global", "metric": "reviews_with_multiple_aspects", "value": reviews_multi_aspects})
    stats_records.append({"category": "global", "metric": "reviews_with_zero_aspects", "value": reviews_no_aspects})
    stats_records.append({"category": "global", "metric": "ambiguous_annotations_flagged", "value": ambiguous_annotations})
    stats_records.append({"category": "global", "metric": "ambiguous_proportion_pct", "value": round((ambiguous_annotations/total_pairs)*100, 2)})
    
    for aspect in sorted(ALLOWED_ASPECTS):
        sub = df[df["aspect"] == aspect]
        stats_records.append({"category": "aspect_distribution", "metric": f"aspect_total_{aspect}", "value": len(sub)})
        for sent in ["positive", "neutral", "negative"]:
            cnt = (sub["sentiment"] == sent).sum()
            stats_records.append({"category": "aspect_sentiment_matrix", "metric": f"{aspect}_{sent}", "value": int(cnt)})

    pd.DataFrame(stats_records).to_csv(OUT_STATS_CSV, index=False, encoding="utf-8")
    
    print("==================================================================")
    print("PHASE 4 QUALITY CONTROL VALIDATION REPORT")
    print("==================================================================")
    print(f"Total review-aspect pairs: {total_pairs}")
    print(f"Unique reviews annotated: {unique_reviews}")
    print(f"Multi-aspect reviews: {reviews_multi_aspects} ({(reviews_multi_aspects/total_working_reviews)*100:.2f}%)")
    print(f"Zero-aspect reviews: {reviews_no_aspects} ({(reviews_no_aspects/total_working_reviews)*100:.2f}%)")
    print(f"Annotations flagged for review: {ambiguous_annotations} ({(ambiguous_annotations/total_pairs)*100:.2f}%)")
    print("\nAspect x Sentiment Breakdown:")
    print(ct)
    print(f"\nSaved statistics to: {OUT_STATS_CSV}")
    print("==================================================================")

if __name__ == "__main__":
    validate()
