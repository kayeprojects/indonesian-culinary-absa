"""05_train_baseline.py
Train and compare classical ML baselines for:
  Task A: Multi-label Aspect Identification (food_taste, service, price, ambience, cleanliness)
  Task B: Aspect-level Sentiment Classification (positive, neutral, negative)
Models compared: Logistic Regression, Linear SVC, Multinomial Naive Bayes.
Grouped splitting by place_id ensures zero business data leakage.
// ponytail: clean, standard scikit-learn pipelines with zero unnecessary bloat.
"""
import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score, classification_report

ASPECTS = ["food_taste", "service", "price", "ambience", "cleanliness"]
SUMMARY_PATH = "culinary_reviews_aspect_summary.csv"
ANNOTATED_PATH = "culinary_reviews_absa_annotated.csv"
OUT_MODELS_DIR = "models"

def run_training():
    os.makedirs(OUT_MODELS_DIR, exist_ok=True)
    
    # -------------------------------------------------------------
    # 1. Dataset Split by place_id (Grouped Split: Train 70%, Val 15%, Test 15%)
    # -------------------------------------------------------------
    df_sum = pd.read_csv(SUMMARY_PATH, encoding="utf-8")
    
    # Group split using GroupKFold (k=7 gives ~71% train, ~14% val, ~14% test across places)
    gkf = GroupKFold(n_splits=7)
    groups = df_sum["place_id"].values
    splits = list(gkf.split(df_sum, groups=groups))
    
    train_idx = np.concatenate([splits[0][1], splits[1][1], splits[2][1], splits[3][1], splits[4][1]])
    val_idx = splits[5][1]
    test_idx = splits[6][1]
    
    df_sum_train = df_sum.iloc[train_idx].copy()
    df_sum_val = df_sum.iloc[val_idx].copy()
    df_sum_test = df_sum.iloc[test_idx].copy()
    
    train_review_ids = set(df_sum_train["review_id"])
    val_review_ids = set(df_sum_val["review_id"])
    test_review_ids = set(df_sum_test["review_id"])
    
    # Save split identifiers for full reproducibility
    split_info = {
        "train_ids": list(train_review_ids),
        "val_ids": list(val_review_ids),
        "test_ids": list(test_review_ids)
    }
    with open(os.path.join(OUT_MODELS_DIR, "split_info.pkl"), "wb") as f:
        pickle.dump(split_info, f)
        
    print(f"Grouped split by place_id:")
    print(f"  Train: {len(df_sum_train)} reviews ({df_sum_train['place_id'].nunique()} businesses)")
    print(f"  Val:   {len(df_sum_val)} reviews ({df_sum_val['place_id'].nunique()} businesses)")
    print(f"  Test:  {len(df_sum_test)} reviews ({df_sum_test['place_id'].nunique()} businesses)")
    
    # -------------------------------------------------------------
    # 2. TASK A: Multi-label Aspect Identification
    # -------------------------------------------------------------
    print("\n--- Training Task A: Aspect Identification (Multi-Label) ---")
    X_train_a = df_sum_train["clean_review_text"].astype(str)
    X_val_a = df_sum_val["clean_review_text"].astype(str)
    X_test_a = df_sum_test["clean_review_text"].astype(str)
    
    Y_train_a = np.zeros((len(df_sum_train), len(ASPECTS)), dtype=int)
    Y_val_a = np.zeros((len(df_sum_val), len(ASPECTS)), dtype=int)
    Y_test_a = np.zeros((len(df_sum_test), len(ASPECTS)), dtype=int)
    
    for i, asp in enumerate(ASPECTS):
        Y_train_a[:, i] = df_sum_train[asp].notnull().astype(int)
        Y_val_a[:, i] = df_sum_val[asp].notnull().astype(int)
        Y_test_a[:, i] = df_sum_test[asp].notnull().astype(int)
        
    tfidf_a = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_a_vec = tfidf_a.fit_transform(X_train_a)
    X_val_a_vec = tfidf_a.transform(X_val_a)
    X_test_a_vec = tfidf_a.transform(X_test_a)
    
    classifiers_a = {
        "LogisticRegression": OneVsRestClassifier(LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        "LinearSVC": OneVsRestClassifier(LinearSVC(class_weight="balanced", random_state=42)),
        "MultinomialNB": OneVsRestClassifier(MultinomialNB())
    }
    
    results_a = {}
    for name, clf in classifiers_a.items():
        clf.fit(X_train_a_vec, Y_train_a)
        val_pred = clf.predict(X_val_a_vec)
        macro_f1 = f1_score(Y_val_a, val_pred, average="macro", zero_division=0)
        micro_f1 = f1_score(Y_val_a, val_pred, average="micro", zero_division=0)
        results_a[name] = {"clf": clf, "val_macro_f1": macro_f1, "val_micro_f1": micro_f1}
        print(f"  [Task A Val] {name}: Macro-F1 = {macro_f1:.4f}, Micro-F1 = {micro_f1:.4f}")
        
    # Best Task A classifier
    best_a_name = max(results_a, key=lambda k: results_a[k]["val_macro_f1"])
    best_clf_a = results_a[best_a_name]["clf"]
    
    with open(os.path.join(OUT_MODELS_DIR, "best_task_a.pkl"), "wb") as f:
        pickle.dump({"model": best_clf_a, "vectorizer": tfidf_a, "name": best_a_name, "aspects": ASPECTS}, f)
        
    # -------------------------------------------------------------
    # 3. TASK B: Aspect-level Sentiment Classification
    # -------------------------------------------------------------
    print("\n--- Training Task B: Aspect-Level Sentiment Classification ---")
    df_ann = pd.read_csv(ANNOTATED_PATH, encoding="utf-8")
    
    # Assign splits based on review_id to maintain business isolation
    df_ann_train = df_ann[df_ann["review_id"].isin(train_review_ids)].copy()
    df_ann_val = df_ann[df_ann["review_id"].isin(val_review_ids)].copy()
    df_ann_test = df_ann[df_ann["review_id"].isin(test_review_ids)].copy()
    
    # Input formulation: Review Text prepended with [ASPECT: <aspect>]
    def format_input(row):
        return f"[ASPECT: {row['aspect']}] {row['review_text']}"
        
    X_train_b = df_ann_train.apply(format_input, axis=1)
    Y_train_b = df_ann_train["sentiment"]
    X_val_b = df_ann_val.apply(format_input, axis=1)
    Y_val_b = df_ann_val["sentiment"]
    X_test_b = df_ann_test.apply(format_input, axis=1)
    Y_test_b = df_ann_test["sentiment"]
    
    tfidf_b = TfidfVectorizer(max_features=6000, ngram_range=(1, 2))
    X_train_b_vec = tfidf_b.fit_transform(X_train_b)
    X_val_b_vec = tfidf_b.transform(X_val_b)
    X_test_b_vec = tfidf_b.transform(X_test_b)
    
    classifiers_b = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "LinearSVC": LinearSVC(class_weight="balanced", random_state=42),
        "MultinomialNB": MultinomialNB()
    }
    
    results_b = {}
    for name, clf in classifiers_b.items():
        clf.fit(X_train_b_vec, Y_train_b)
        val_pred = clf.predict(X_val_b_vec)
        macro_f1 = f1_score(Y_val_b, val_pred, average="macro", zero_division=0)
        acc = accuracy_score(Y_val_b, val_pred)
        results_b[name] = {"clf": clf, "val_macro_f1": macro_f1, "val_acc": acc}
        print(f"  [Task B Val] {name}: Macro-F1 = {macro_f1:.4f}, Accuracy = {acc:.4f}")
        
    best_b_name = max(results_b, key=lambda k: results_b[k]["val_macro_f1"])
    best_clf_b = results_b[best_b_name]["clf"]
    
    with open(os.path.join(OUT_MODELS_DIR, "best_task_b.pkl"), "wb") as f:
        pickle.dump({"model": best_clf_b, "vectorizer": tfidf_b, "name": best_b_name}, f)
        
    print(f"\n[Phase 5 Complete] Saved best models to {OUT_MODELS_DIR}/")

if __name__ == "__main__":
    run_training()
