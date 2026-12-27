import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.metrics import classification_report, accuracy_score, f1_score
import numpy as np

df = pd.read_csv('culinary_reviews_absa_annotated.csv').copy()
df = df[df['review_text'].str.strip().str.len() > 0].copy()
df['input_text'] = '[' + df['aspect'] + '] ' + df['review_text'].str.lower().str.strip()

SENTIMENTS = ['positive', 'neutral', 'negative']
label_map = {'positive': 0, 'neutral': 1, 'negative': 2}
df['label'] = df['sentiment'].map(label_map)

# Grouped split
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_val_idx, test_idx = next(gss.split(df, df['label'], groups=df['place_id']))
df_trainval = df.iloc[train_val_idx].copy()
df_test = df.iloc[test_idx].copy()

gss2 = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, val_idx = next(gss2.split(df_trainval, df_trainval['label'], groups=df_trainval['place_id']))
df_train = df_trainval.iloc[train_idx].copy()
df_val = df_trainval.iloc[val_idx].copy()

print(f'Train: {len(df_train)}, Val: {len(df_val)}, Test: {len(df_test)}')

X_train = df_train['input_text'].values
y_train = df_train['label'].values
X_val = df_val['input_text'].values
y_val = df_val['label'].values
X_test = df_test['input_text'].values
y_test = df_test['label'].values

# DummyClassifier baseline
dummy_mf = DummyClassifier(strategy='most_frequent', random_state=42)
dummy_mf.fit(X_train, y_train)
y_dummy_mf = dummy_mf.predict(X_test)

dummy_strat = DummyClassifier(strategy='stratified', random_state=42)
dummy_strat.fit(X_train, y_train)
y_dummy_strat = dummy_strat.predict(X_test)

print()
print("=== DUMMY BASELINE (most_frequent) ===")
print(f"Accuracy: {accuracy_score(y_test, y_dummy_mf):.4f}")
print(f"Macro-F1: {f1_score(y_test, y_dummy_mf, average='macro', zero_division=0):.4f}")
print(f"Weighted-F1: {f1_score(y_test, y_dummy_mf, average='weighted', zero_division=0):.4f}")
print(classification_report(y_test, y_dummy_mf, target_names=SENTIMENTS, zero_division=0))

print("=== DUMMY BASELINE (stratified) ===")
print(f"Accuracy: {accuracy_score(y_test, y_dummy_strat):.4f}")
print(f"Macro-F1: {f1_score(y_test, y_dummy_strat, average='macro', zero_division=0):.4f}")
print(f"Weighted-F1: {f1_score(y_test, y_dummy_strat, average='weighted', zero_division=0):.4f}")
print(classification_report(y_test, y_dummy_strat, target_names=SENTIMENTS, zero_division=0))

# Best NB on validation
vec_best = TfidfVectorizer(ngram_range=(1,2), max_features=8000, sublinear_tf=True, min_df=2)
vec_best.fit(X_train)
X_train_vec = vec_best.transform(X_train)
X_val_vec = vec_best.transform(X_val)

best_val_f1 = 0
best_model = None
best_name = ""

for alpha in [0.2, 0.5, 1.0]:
    for ModelClass, mname in [(MultinomialNB, "MultinomialNB"), (ComplementNB, "ComplementNB")]:
        clf = ModelClass(alpha=alpha)
        clf.fit(X_train_vec, y_train)
        y_p = clf.predict(X_val_vec)
        vf1 = f1_score(y_val, y_p, average='macro', zero_division=0)
        print(f"{mname} alpha={alpha}: Val Macro-F1={vf1:.4f}")
        if vf1 > best_val_f1:
            best_val_f1 = vf1
            best_model = (ModelClass, alpha)
            best_name = f"{mname}(alpha={alpha})"

print(f"\nBest: {best_name}, Val Macro-F1={best_val_f1:.4f}")

# Retrain best on train+val, eval on test
X_trainval = np.concatenate([X_train, X_val])
y_trainval = np.concatenate([y_train, y_val])
vec_final = TfidfVectorizer(ngram_range=(1,2), max_features=8000, sublinear_tf=True, min_df=2)
vec_final.fit(X_trainval)
X_trainval_vec = vec_final.transform(X_trainval)
X_test_vec = vec_final.transform(X_test)

ModelClass, alpha = best_model
clf_final = ModelClass(alpha=alpha)
clf_final.fit(X_trainval_vec, y_trainval)
y_pred_test = clf_final.predict(X_test_vec)

print()
print("=== FINAL MODEL ON TEST SET ===")
print(f"Accuracy: {accuracy_score(y_test, y_pred_test):.4f}")
print(f"Macro-F1: {f1_score(y_test, y_pred_test, average='macro', zero_division=0):.4f}")
print(f"Weighted-F1: {f1_score(y_test, y_pred_test, average='weighted', zero_division=0):.4f}")
print(classification_report(y_test, y_pred_test, target_names=SENTIMENTS, zero_division=0))
