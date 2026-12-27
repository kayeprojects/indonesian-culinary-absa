"""06_evaluate_models.py
Final evaluation on held-out TEST set (completely unseen businesses).
Generates:
  - model_comparison.csv
  - evaluation_report.txt
// ponytail: comprehensive metrics (Macro-F1, Weighted-F1, Precision, Recall, Accuracy, Confusion Matrix, Per-Aspect)
"""
import os
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score
)

SUMMARY_PATH = "culinary_reviews_aspect_summary.csv"
ANNOTATED_PATH = "culinary_reviews_absa_annotated.csv"
MODELS_DIR = "models"
OUT_COMPARISON_CSV = "model_comparison.csv"
OUT_REPORT_TXT = "evaluation_report.txt"

ASPECTS = ["food_taste", "service", "price", "ambience", "cleanliness"]

def evaluate():
    # Load splits and models
    with open(os.path.join(MODELS_DIR, "split_info.pkl"), "rb") as f:
        split_info = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "best_task_a.pkl"), "rb") as f:
        task_a_data = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "best_task_b.pkl"), "rb") as f:
        task_b_data = pickle.load(f)
        
    test_ids = set(split_info["test_ids"])
    val_ids = set(split_info["val_ids"])
    train_ids = set(split_info["train_ids"])
    
    df_sum = pd.read_csv(SUMMARY_PATH, encoding="utf-8")
    df_ann = pd.read_csv(ANNOTATED_PATH, encoding="utf-8")
    
    df_sum_test = df_sum[df_sum["review_id"].isin(test_ids)].copy()
    df_ann_test = df_ann[df_ann["review_id"].isin(test_ids)].copy()
    
    # -------------------------------------------------------------
    # 1. EVALUATE TASK A ON TEST SET
    # -------------------------------------------------------------
    clf_a = task_a_data["model"]
    vec_a = task_a_data["vectorizer"]
    name_a = task_a_data["name"]
    
    X_test_a = vec_a.transform(df_sum_test["clean_review_text"].astype(str))
    Y_test_a = np.zeros((len(df_sum_test), len(ASPECTS)), dtype=int)
    for i, asp in enumerate(ASPECTS):
        Y_test_a[:, i] = df_sum_test[asp].notnull().astype(int)
        
    pred_test_a = clf_a.predict(X_test_a)
    
    task_a_macro_f1 = f1_score(Y_test_a, pred_test_a, average="macro", zero_division=0)
    task_a_micro_f1 = f1_score(Y_test_a, pred_test_a, average="micro", zero_division=0)
    task_a_weighted_f1 = f1_score(Y_test_a, pred_test_a, average="weighted", zero_division=0)
    
    per_aspect_a = {}
    for i, asp in enumerate(ASPECTS):
        p = precision_score(Y_test_a[:, i], pred_test_a[:, i], zero_division=0)
        r = recall_score(Y_test_a[:, i], pred_test_a[:, i], zero_division=0)
        f = f1_score(Y_test_a[:, i], pred_test_a[:, i], zero_division=0)
        per_aspect_a[asp] = {"precision": p, "recall": r, "f1": f, "support": int(Y_test_a[:, i].sum())}
        
    # -------------------------------------------------------------
    # 2. EVALUATE TASK B ON TEST SET
    # -------------------------------------------------------------
    clf_b = task_b_data["model"]
    vec_b = task_b_data["vectorizer"]
    name_b = task_b_data["name"]
    
    def format_input(row):
        return f"[ASPECT: {row['aspect']}] {row['review_text']}"
        
    X_test_b = vec_b.transform(df_ann_test.apply(format_input, axis=1))
    Y_test_b = df_ann_test["sentiment"].values
    pred_test_b = clf_b.predict(X_test_b)
    
    labels_b = ["positive", "neutral", "negative"]
    task_b_acc = accuracy_score(Y_test_b, pred_test_b)
    task_b_macro_f1 = f1_score(Y_test_b, pred_test_b, average="macro", zero_division=0)
    task_b_weighted_f1 = f1_score(Y_test_b, pred_test_b, average="weighted", zero_division=0)
    task_b_macro_p = precision_score(Y_test_b, pred_test_b, average="macro", zero_division=0)
    task_b_macro_r = recall_score(Y_test_b, pred_test_b, average="macro", zero_division=0)
    
    cm_b = confusion_matrix(Y_test_b, pred_test_b, labels=labels_b)
    cr_b = classification_report(Y_test_b, pred_test_b, labels=labels_b, output_dict=True, zero_division=0)
    
    # Per-aspect sentiment performance on Test Set
    per_aspect_sentiment = {}
    for asp in ASPECTS:
        mask = (df_ann_test["aspect"] == asp).values
        if mask.sum() > 0:
            y_sub = Y_test_b[mask]
            p_sub = pred_test_b[mask]
            acc_sub = accuracy_score(y_sub, p_sub)
            f1_sub = f1_score(y_sub, p_sub, average="macro", zero_division=0)
            per_aspect_sentiment[asp] = {"count": int(mask.sum()), "accuracy": acc_sub, "macro_f1": f1_sub}
            
    # -------------------------------------------------------------
    # 3. WRITE model_comparison.csv
    # -------------------------------------------------------------
    comparison_rows = [
        # Task A
        {"task": "Task A: Aspect Identification", "model": name_a, "dataset": "Test", "metric": "Macro-F1", "score": round(task_a_macro_f1, 4)},
        {"task": "Task A: Aspect Identification", "model": name_a, "dataset": "Test", "metric": "Micro-F1", "score": round(task_a_micro_f1, 4)},
        {"task": "Task A: Aspect Identification", "model": name_a, "dataset": "Test", "metric": "Weighted-F1", "score": round(task_a_weighted_f1, 4)},
        # Task B
        {"task": "Task B: Sentiment Classification", "model": name_b, "dataset": "Test", "metric": "Accuracy", "score": round(task_b_acc, 4)},
        {"task": "Task B: Sentiment Classification", "model": name_b, "dataset": "Test", "metric": "Macro-F1", "score": round(task_b_macro_f1, 4)},
        {"task": "Task B: Sentiment Classification", "model": name_b, "dataset": "Test", "metric": "Weighted-F1", "score": round(task_b_weighted_f1, 4)},
        {"task": "Task B: Sentiment Classification", "model": name_b, "dataset": "Test", "metric": "Macro-Precision", "score": round(task_b_macro_p, 4)},
        {"task": "Task B: Sentiment Classification", "model": name_b, "dataset": "Test", "metric": "Macro-Recall", "score": round(task_b_macro_r, 4)},
    ]
    pd.DataFrame(comparison_rows).to_csv(OUT_COMPARISON_CSV, index=False, encoding="utf-8")
    
    # -------------------------------------------------------------
    # 4. WRITE evaluation_report.txt
    # -------------------------------------------------------------
    report_lines = [
        "==================================================================",
        "FINAL EVALUATION REPORT: ASPECT-BASED SENTIMENT ANALYSIS (TEST SET)",
        "==================================================================",
        f"Business-Isolated Test Set: {len(df_sum_test)} reviews ({df_sum_test['place_id'].nunique()} businesses)",
        f"Total Test Aspect-Review Pairs: {len(df_ann_test)} pairs",
        "\n------------------------------------------------------------------",
        "TASK A: MULTI-LABEL ASPECT IDENTIFICATION",
        "------------------------------------------------------------------",
        f"Selected Baseline Model: {name_a}",
        f"Overall Macro-F1:    {task_a_macro_f1:.4f}",
        f"Overall Micro-F1:    {task_a_micro_f1:.4f}",
        f"Overall Weighted-F1: {task_a_weighted_f1:.4f}",
        "\nPer-Aspect Performance (Task A):"
    ]
    for asp, m in per_aspect_a.items():
        report_lines.append(f"  - {asp:<12}: Precision={m['precision']:.4f}, Recall={m['recall']:.4f}, F1={m['f1']:.4f} (Support={m['support']})")
        
    report_lines.extend([
        "\n------------------------------------------------------------------",
        "TASK B: ASPECT-LEVEL SENTIMENT CLASSIFICATION",
        "------------------------------------------------------------------",
        f"Selected Baseline Model: {name_b}",
        f"Overall Accuracy:    {task_b_acc:.4f}",
        f"Overall Macro-F1:    {task_b_macro_f1:.4f}",
        f"Overall Weighted-F1: {task_b_weighted_f1:.4f}",
        f"Overall Macro-P:     {task_b_macro_p:.4f}",
        f"Overall Macro-R:     {task_b_macro_r:.4f}",
        "\nPer-Class Classification Report (Task B):"
    ])
    for lab in labels_b:
        d = cr_b[lab]
        report_lines.append(f"  - {lab:<10}: Precision={d['precision']:.4f}, Recall={d['recall']:.4f}, F1={d['f1-score']:.4f} (Support={d['support']})")
        
    report_lines.extend([
        "\nConfusion Matrix (Rows=True, Cols=Predicted: [positive, neutral, negative]):",
        f"  {labels_b}",
        f"  positive: {cm_b[0].tolist()}",
        f"  neutral:  {cm_b[1].tolist()}",
        f"  negative: {cm_b[2].tolist()}",
        "\nPer-Aspect Sentiment Classification Performance (Task B):"
    ])
    for asp, m in per_aspect_sentiment.items():
        report_lines.append(f"  - {asp:<12}: Accuracy={m['accuracy']:.4f}, Macro-F1={m['macro_f1']:.4f} (Support={m['count']})")
        
    report_lines.extend([
        "==================================================================",
        "END OF EVALUATION REPORT",
        "=================================================================="
    ])
    
    with open(OUT_REPORT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
        
    print(f"[Phase 7 Complete] Wrote {OUT_COMPARISON_CSV} and {OUT_REPORT_TXT}")
    print("\n" + "\n".join(report_lines))

if __name__ == "__main__":
    evaluate()
