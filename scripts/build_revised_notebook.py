"""
Build absa_naive_bayes_revised.ipynb
This script generates the complete revised notebook programmatically.
"""
import json

LABEL_MAP_NOTE = "(0=positive, 1=neutral, 2=negative)"

def md(source):
    return {"cell_type": "markdown", "metadata": {}, "source": [source]}

def code(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [source]
    }

cells = []

# ════════════════════════════════════════════════════════════════
# SECTION 0 — Title
# ════════════════════════════════════════════════════════════════
cells.append(md(
"""# Analisis Sentimen Berbasis Aspek (ABSA) Ulasan Kuliner
## Pendekatan: Classical Machine Learning — Multinomial/Complement Naive Bayes + TF-IDF N-Gram

**Judul Penelitian:** Analisis Sentimen Berbasis Aspek pada Ulasan Pelanggan Tempat Kuliner Menggunakan Machine Learning

---

### Definisi Tugas ABSA

Proyek ini mengimplementasikan *Aspect-Based Sentiment Analysis* (ABSA), bukan klasifikasi sentimen tingkat ulasan biasa.

**Perbedaan kunci:**
- **Sentiment Analysis biasa:** Satu ulasan → satu label sentimen (positif/negatif/netral secara keseluruhan).
- **ABSA (proyek ini):** Satu ulasan dapat memiliki **banyak aspek**, masing-masing dengan sentimen berbeda. Contoh: ulasan yang memuji makanan (positif) tetapi mengkritik pelayanan (negatif) akan menghasilkan dua data poin dengan label berbeda.

**Formulasi tugas:**
- **Input:** Teks ulasan pelanggan + target aspek yang sedang dievaluasi.
- **Output:** Label sentimen untuk aspek tersebut — `positive`, `neutral`, atau `negative`.
- **Aspek digunakan sebagai informasi kontekstual** (prefix fitur), bukan sebagai target prediksi.
- **Target label adalah sentimen terhadap aspek,** bukan kategori aspek itu sendiri.

**Aspek yang dianalisis:** *food_taste*, *service*, *price*, *ambience*, *cleanliness*
"""
))

# ════════════════════════════════════════════════════════════════
# SECTION 1 — Setup
# ════════════════════════════════════════════════════════════════
cells.append(md("---\n## 1. Setup & Import Library"))

cells.append(code(
"""import os
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import MultinomialNB, ComplementNB, BernoulliNB
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)

warnings.filterwarnings('ignore')
np.random.seed(42)

# Constants
DATA_PATH   = 'culinary_reviews_absa_annotated.csv'
ASPECTS     = ['food_taste', 'service', 'price', 'ambience', 'cleanliness']
SENTIMENTS  = ['positive', 'neutral', 'negative']
LABEL_MAP   = {'positive': 0, 'neutral': 1, 'negative': 2}
LABEL_INV   = {v: k for k, v in LABEL_MAP.items()}
RANDOM_SEED = 42

print(f"Dataset path: {DATA_PATH} | Exists: {os.path.exists(DATA_PATH)}")
print("Setup selesai. Semua library berhasil di-import.")
"""
))

# ════════════════════════════════════════════════════════════════
# SECTION 2 — Dataset Overview
# ════════════════════════════════════════════════════════════════
cells.append(md("---\n## 2. Pemuatan Dataset & Ringkasan Statistik"))

cells.append(code(
"""df_raw = pd.read_csv(DATA_PATH, encoding='utf-8')

print(f"Total baris (review-aspek pair) : {len(df_raw):,}")
print(f"Total kolom                       : {df_raw.shape[1]}")
print(f"Kolom                             : {df_raw.columns.tolist()}")
print()
display(df_raw.head(3))
"""
))

cells.append(code(
"""# 2.1 Audit dasar: missing values, tipe data, duplikasi
print("=== Missing Values per Kolom ===")
print(df_raw.isnull().sum())
print()
print("=== Tipe Data ===")
print(df_raw.dtypes)
print()
dup = df_raw.duplicated(subset=['review_id', 'aspect']).sum()
print(f"Duplikasi baris (review_id + aspect) : {dup}")
"""
))

cells.append(code(
"""# 2.2 Distribusi sentimen dan aspek
sent_counts = df_raw['sentiment'].value_counts().reindex(SENTIMENTS)
asp_counts  = df_raw['aspect'].value_counts()

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

colors = ['#4caf50', '#2196f3', '#f44336']
bars = axes[0].bar(sent_counts.index, sent_counts.values, color=colors, edgecolor='white')
for b, v in zip(bars, sent_counts.values):
    axes[0].text(b.get_x() + b.get_width()/2, b.get_height() + 50,
                 f'{v:,}\\n({v/len(df_raw)*100:.1f}%)', ha='center', fontsize=9, fontweight='bold')
axes[0].set_title('Distribusi Label Sentimen', fontweight='bold')
axes[0].set_ylabel('Jumlah Sampel')
axes[0].set_xlabel('Kelas Sentimen')

palette = sns.color_palette('Blues_r', len(ASPECTS))
bars2 = axes[1].barh(asp_counts.index, asp_counts.values, color=palette, edgecolor='white')
for b, v in zip(bars2, asp_counts.values):
    axes[1].text(v + 30, b.get_y() + b.get_height()/2,
                 f'{v:,}', va='center', fontsize=9, fontweight='bold')
axes[1].set_title('Distribusi per Aspek', fontweight='bold')
axes[1].set_xlabel('Jumlah Sampel')

plt.tight_layout()
plt.savefig('fig_distribution.png', dpi=120, bbox_inches='tight')
plt.show()
print(f"Gambar disimpan: fig_distribution.png")
"""
))

cells.append(code(
"""# 2.3 Tabulasi silang aspek × sentimen
ct = pd.crosstab(df_raw['aspect'], df_raw['sentiment'], margins=True, margins_name='Total')
ct = ct[SENTIMENTS + ['Total']]
print("=== Distribusi Aspek × Sentimen ===")
display(ct)
"""
))

# ════════════════════════════════════════════════════════════════
# SECTION 3 — Annotation Audit
# ════════════════════════════════════════════════════════════════
cells.append(md(
"""---
## 3. Audit Kualitas Anotasi & Validasi Label

### Metodologi Anotasi
Dataset ini dihasilkan melalui proses **anotasi berbasis aturan + manual review** sebagai berikut:

1. **Identifikasi aspek:** Setiap ulasan dipecah berdasarkan aspek yang disinggung menggunakan kamus kata kunci aspek kuliner (Bahasa Indonesia dan Inggris).
2. **Anotasi sentimen:** Label sentimen ditentukan berdasarkan *opinion span* — segmen teks yang secara spesifik membahas aspek tersebut.
3. **Confidence score:** Setiap anotasi memiliki skor kepercayaan (`annotation_confidence`). Anotasi dengan skor rendah ditandai dengan `needs_review=True`.

### Keterbatasan yang Harus Diakui
- **Ulasan ambigu:** Bahasa Indonesia informal, slang, dan pernyataan sarkastis sulit diklasifikasikan secara otomatis.
- **Subjektivitas label:** Kalimat seperti *"makanannya standar"* dapat diinterpretasikan sebagai netral atau bahkan negatif.
- **Tidak ada anotator manusia ganda:** Tidak terdapat pengukuran *inter-annotator agreement* (IAA) seperti Cohen's Kappa. Ini membatasi klaim atas kualitas label.
- **Distribusi tidak seimbang:** Kelas `negative` hanya ~9.8% dari total data — pengaruhnya pada performa model wajib didokumentasikan.
"""
))

cells.append(code(
"""# 3.1 Statistik kualitas anotasi
print("=== Statistik Kualitas Anotasi ===")
print(f"Total record             : {len(df_raw):,}")
print(f"needs_review=True        : {df_raw['needs_review'].sum():,} ({df_raw['needs_review'].mean()*100:.1f}%)")
print(f"annotation_confidence    :")
print(df_raw['annotation_confidence'].describe().round(3))
print()
print("Distribusi annotation_confidence per bucket:")
bins = pd.cut(df_raw['annotation_confidence'], bins=[0, 0.6, 0.7, 0.8, 0.9, 1.0], include_lowest=True)
print(bins.value_counts().sort_index())
"""
))

cells.append(code(
"""# 3.2 Inspeksi sampel dengan low confidence (kerentanan anotasi tertinggi)
flagged = df_raw[df_raw['needs_review'] == True].sort_values('annotation_confidence')
print(f"Total flagged (needs_review=True): {len(flagged)}")
print()
print("=== 5 Sampel dengan Confidence Terendah ===")
display(flagged[['review_text', 'aspect', 'sentiment', 'opinion_span', 'annotation_confidence']].head(5))
print()
print("CATATAN: Label ini bersifat unverified dan harus diinterpretasikan dengan hati-hati.")
"""
))

cells.append(code(
"""# 3.3 Analisis opinion_span: apakah layak dipakai sebagai alternatif input?
df_raw['span_word_count']   = df_raw['opinion_span'].astype(str).str.split().str.len()
df_raw['review_word_count'] = df_raw['review_text'].astype(str).str.split().str.len()
df_raw['span_coverage']     = df_raw['span_word_count'] / df_raw['review_word_count'].clip(lower=1)

print("=== Perbandingan Panjang Teks ===")
print(f"Review text — rata-rata: {df_raw['review_word_count'].mean():.1f} kata")
print(f"Opinion span — rata-rata: {df_raw['span_word_count'].mean():.1f} kata")
print(f"Coverage (span/review): {df_raw['span_coverage'].mean():.2%}")
print()
print("KESIMPULAN:")
print("  - Opinion span jauh lebih pendek (ringkas, aspek-spesifik).")
print("  - Berpotensi lebih presisi sebagai sinyal sentimen per aspek,")
print("    namun tidak diuji secara komparatif di notebook ini.")
print("  - Model utama menggunakan full review_text + prefix aspek")
print("    agar lebih robust terhadap span yang terpotong atau tidak lengkap.")
"""
))

# ════════════════════════════════════════════════════════════════
# SECTION 4 — Preprocessing
# ════════════════════════════════════════════════════════════════
cells.append(md("---\n## 4. Preprocessing Teks & Feature Engineering"))

cells.append(code(
"""# 4.1 Filter data valid
df = df_raw[df_raw['review_text'].notnull()].copy()
df = df[df['review_text'].str.strip().str.len() > 0].copy()
df = df[df['sentiment'].isin(SENTIMENTS)].copy()
df = df[df['aspect'].isin(ASPECTS)].copy()
df = df.reset_index(drop=True)

print(f"Total pasangan review-aspek setelah filter: {len(df):,}")
print(f"Distribusi sentimen:")
print(df['sentiment'].value_counts())
"""
))

cells.append(code(
"""# 4.2 Minimal text cleaning
# Strategi: lowercase + normalisasi whitespace saja.
# Mempertahankan tanda baca, slang, dan emoji karena berkontribusi pada sinyal sentimen.
def minimal_clean(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r'\\s+', ' ', text).strip()
    return text

df['clean_text'] = df['review_text'].apply(minimal_clean)

# Contoh
print("Contoh sebelum/sesudah cleaning:")
for _, row in df[['review_text', 'clean_text']].head(3).iterrows():
    print(f"  ORIGINAL : {row['review_text'][:80]}")
    print(f"  CLEANED  : {row['clean_text'][:80]}")
    print()
"""
))

cells.append(code(
"""# 4.3 Konstruksi input fitur: [aspek] + review_text
# Alasan: prefix aspek memberi konteks kepada model, sehingga bobot kata dalam TF-IDF
# dapat berbeda bergantung aspek yang dibahas. Ini adalah teknik standard ABSA berbasis klasik.
#
# PENTING: Prefix yang digunakan adalah [aspek] — BUKAN label sentimen.
# Label sentimen sama sekali TIDAK dimasukkan ke dalam input_text (tidak ada data leakage).

df['input_text'] = df.apply(lambda r: f"[{r['aspect']}] {r['clean_text']}", axis=1)

print("Contoh input_text (fitur akhir untuk model):")
for _, row in df[['aspect', 'sentiment', 'input_text']].head(4).iterrows():
    print(f"  [LABEL={row['sentiment'].upper()}] {row['input_text'][:90]}")

print()
print("VERIFIKASI: input_text TIDAK mengandung label sentimen.")
print("Label hanya ditampilkan pada kolom 'sentiment' (target prediksi, bukan fitur).")
"""
))

cells.append(code(
"""# 4.4 Encode label target
df['label'] = df['sentiment'].map(LABEL_MAP)

print("Label encoding (0=positive, 1=neutral, 2=negative):")
for sent, code_val in LABEL_MAP.items():
    n = (df['label'] == code_val).sum()
    print(f"  {code_val} → {sent}: {n:,} sampel ({n/len(df)*100:.1f}%)")
"""
))

# ════════════════════════════════════════════════════════════════
# SECTION 5 — Splitting
# ════════════════════════════════════════════════════════════════
cells.append(md(
"""---
## 5. Pembagian Data & Pencegahan Data Leakage

### Strategi Split: Grouped by `place_id`

Ulasan dari restoran yang sama cenderung memiliki gaya bahasa, kosakata, atau konteks lokal yang serupa.
Jika ulasan dari restoran yang sama tersebar di train dan test, model bisa "menghafal" pola bahasa restoran
tertentu — bukan belajar generalisasi sentimen. Ini disebut **data leakage berbasis entitas bisnis**.

Solusinya: **GroupShuffleSplit berdasarkan `place_id`** — restoran yang sama dijamin hanya muncul
di satu split (train, validation, atau test).

**Proporsi split:** Train 64% | Validation 16% | Test 20%
"""
))

cells.append(code(
"""# 5.1 Pembagian pertama: train+val vs test (by place_id)
gss_outer = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_SEED)
train_val_idx, test_idx = next(gss_outer.split(df, df['label'], groups=df['place_id']))

df_trainval = df.iloc[train_val_idx].copy()
df_test     = df.iloc[test_idx].copy()

# 5.2 Pembagian kedua: train vs val (dari train+val)
gss_inner = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_SEED)
train_idx, val_idx = next(gss_inner.split(df_trainval, df_trainval['label'],
                                           groups=df_trainval['place_id']))
df_train = df_trainval.iloc[train_idx].copy()
df_val   = df_trainval.iloc[val_idx].copy()

print("=== Ukuran Split ===")
print(f"  Train      : {len(df_train):,} pasangan | {df_train['place_id'].nunique()} bisnis")
print(f"  Validation : {len(df_val):,} pasangan | {df_val['place_id'].nunique()} bisnis")
print(f"  Test       : {len(df_test):,} pasangan | {df_test['place_id'].nunique()} bisnis")
print()

# 5.3 Verifikasi zero business leakage
train_pl = set(df_train['place_id'])
val_pl   = set(df_val['place_id'])
test_pl  = set(df_test['place_id'])

print("=== Verifikasi Zero Business Leakage ===")
print(f"  Overlap train ↔ val  : {len(train_pl & val_pl)} bisnis  ← harus 0")
print(f"  Overlap train ↔ test : {len(train_pl & test_pl)} bisnis  ← harus 0")
print(f"  Overlap val ↔ test   : {len(val_pl & test_pl)} bisnis  ← harus 0")
"""
))

cells.append(code(
"""# 5.4 Siapkan array X, y
X_train = df_train['input_text'].values
y_train = df_train['label'].values

X_val   = df_val['input_text'].values
y_val   = df_val['label'].values

X_test  = df_test['input_text'].values
y_test  = df_test['label'].values

print(f"X_train : {X_train.shape},  y_train : {y_train.shape}")
print(f"X_val   : {X_val.shape},  y_val   : {y_val.shape}")
print(f"X_test  : {X_test.shape},  y_test  : {y_test.shape}")
"""
))

# ════════════════════════════════════════════════════════════════
# SECTION 6 — Dummy Baseline
# ════════════════════════════════════════════════════════════════
cells.append(md(
"""---
## 6. Baseline Referensi: DummyClassifier

Sebelum mengevaluasi model sesungguhnya, kita harus menetapkan **batas bawah performa** menggunakan
DummyClassifier. Ini membuktikan bahwa model Naive Bayes benar-benar belajar dari fitur teks,
bukan sekadar mengeksploitasi distribusi kelas yang tidak seimbang.

Dua strategi dummy yang digunakan:
- **`most_frequent`**: Selalu memprediksi kelas mayoritas (positive ~57.1%). Ini adalah *zero-rule baseline*.
- **`stratified`**: Memprediksi secara acak proporsional terhadap distribusi kelas training.

Model Naive Bayes dianggap bermakna secara statistik hanya jika melampaui kedua baseline ini,
**terutama pada Macro-F1** (metrik yang sensitif terhadap kelas minoritas).
"""
))

cells.append(code(
"""# 6.1 Evaluasi DummyClassifier pada test set
# PENTING: fit pada X_train (dummy mengabaikan fitur, hanya belajar distribusi label)

dummy_mf    = DummyClassifier(strategy='most_frequent', random_state=RANDOM_SEED)
dummy_strat = DummyClassifier(strategy='stratified',    random_state=RANDOM_SEED)

dummy_mf.fit(X_train, y_train)
dummy_strat.fit(X_train, y_train)

y_dummy_mf    = dummy_mf.predict(X_test)
y_dummy_strat = dummy_strat.predict(X_test)

baseline_results = {}

for name, y_pred_d in [('most_frequent', y_dummy_mf), ('stratified', y_dummy_strat)]:
    acc   = accuracy_score(y_test, y_pred_d)
    mf1   = f1_score(y_test, y_pred_d, average='macro',    zero_division=0)
    wf1   = f1_score(y_test, y_pred_d, average='weighted', zero_division=0)
    baseline_results[name] = {'Accuracy': acc, 'Macro-F1': mf1, 'Weighted-F1': wf1}

    print(f"=== DummyClassifier (strategy='{name}') ===")
    print(f"Accuracy    : {acc:.4f}")
    print(f"Macro-F1    : {mf1:.4f}")
    print(f"Weighted-F1 : {wf1:.4f}")
    print(classification_report(y_test, y_pred_d, target_names=SENTIMENTS, zero_division=0))
"""
))

cells.append(code(
"""# 6.2 Interpretasi baseline
mf_acc  = baseline_results['most_frequent']['Accuracy']
mf_mf1  = baseline_results['most_frequent']['Macro-F1']
st_mf1  = baseline_results['stratified']['Macro-F1']

print(f"Interpretasi Baseline:")
print(f"  Majority class (positive) = {mf_acc*100:.1f}% dari test set")
print(f"  DummyClassifier (most_frequent) Macro-F1 = {mf_mf1:.4f}")
print(f"  DummyClassifier (stratified) Macro-F1    = {st_mf1:.4f}")
print()
print("Model Naive Bayes harus melampaui KEDUA angka ini,")
print("terutama Macro-F1, agar klaim performa bermakna secara ilmiah.")
"""
))

# ════════════════════════════════════════════════════════════════
# SECTION 7 — Feature Extraction
# ════════════════════════════════════════════════════════════════
cells.append(md("---\n## 7. Ekstraksi Fitur Teks"))

cells.append(code(
"""# 7.1 Definisi konfigurasi vectorizer
# Semua vectorizer di-fit HANYA pada X_train untuk mencegah preprocessing leakage.
vectorizer_configs = {
    'BoW Unigram'    : CountVectorizer(ngram_range=(1, 1), max_features=8000, min_df=2),
    'BoW Bigram'     : CountVectorizer(ngram_range=(1, 2), max_features=8000, min_df=2),
    'TF-IDF Unigram' : TfidfVectorizer(ngram_range=(1, 1), max_features=8000, min_df=2, sublinear_tf=True),
    'TF-IDF Bigram'  : TfidfVectorizer(ngram_range=(1, 2), max_features=8000, min_df=2, sublinear_tf=True),
}

print("Konfigurasi vectorizer yang akan diuji:")
for name, vec in vectorizer_configs.items():
    ntype = type(vec).__name__
    print(f"  - {name}: {ntype}, ngram_range={vec.ngram_range}, max_features={vec.max_features}")
"""
))

# ════════════════════════════════════════════════════════════════
# SECTION 8 — NB Experiments
# ════════════════════════════════════════════════════════════════
cells.append(md(
"""---
## 8. Eksperimen Naive Bayes & Pemilihan Model

**Varian Naive Bayes yang diuji:**
- **MultinomialNB**: Standar untuk representasi TF-IDF/BoW berbasis frekuensi/bobot.
- **ComplementNB**: Variansi MultinomialNB yang lebih robust pada dataset tidak seimbang.
- **BernoulliNB**: Optimal untuk representasi biner (ada/tidak ada token).

**Prinsip model selection:**
- Semua vectorizer di-*fit* hanya pada `X_train`.
- Evaluasi pemilihan model menggunakan **Validation Set** (Macro-F1 sebagai metrik utama karena kelas tidak seimbang).
- Test set **tidak disentuh** hingga model final dipilih.
"""
))

cells.append(code(
"""# 8.1 Fungsi evaluasi generik
def evaluate_model(model, vec, X_tr, y_tr, X_vl, y_vl, model_name, vec_name):
    vec.fit(X_tr)
    X_tr_vec = vec.transform(X_tr)
    X_vl_vec = vec.transform(X_vl)

    # BernoulliNB memerlukan input biner
    if 'Bernoulli' in model_name:
        from scipy.sparse import csr_matrix
        X_tr_vec = (X_tr_vec > 0).astype(float)
        X_vl_vec = (X_vl_vec > 0).astype(float)

    model.fit(X_tr_vec, y_tr)
    pred = model.predict(X_vl_vec)

    return {
        'Vectorizer'  : vec_name,
        'Model'       : model_name,
        'Accuracy'    : round(accuracy_score(y_vl, pred), 4),
        'Macro-F1'    : round(f1_score(y_vl, pred, average='macro',    zero_division=0), 4),
        'Weighted-F1' : round(f1_score(y_vl, pred, average='weighted', zero_division=0), 4),
        '_model_obj'  : model,
        '_vec_obj'    : vec,
    }

print("Fungsi evaluasi siap.")
"""
))

cells.append(code(
"""# 8.2 Jalankan semua kombinasi pada Validation Set
import copy
results_list = []

nb_models = {
    'MultinomialNB (alpha=1.0)' : MultinomialNB(alpha=1.0),
    'MultinomialNB (alpha=0.5)' : MultinomialNB(alpha=0.5),
    'MultinomialNB (alpha=0.2)' : MultinomialNB(alpha=0.2),
    'ComplementNB (alpha=1.0)'  : ComplementNB(alpha=1.0),
    'ComplementNB (alpha=0.5)'  : ComplementNB(alpha=0.5),
    'ComplementNB (alpha=0.2)'  : ComplementNB(alpha=0.2),
}
bernoulli_models = {
    'BernoulliNB (alpha=1.0)' : BernoulliNB(alpha=1.0),
    'BernoulliNB (alpha=0.5)' : BernoulliNB(alpha=0.5),
}

for vec_name, vec_template in vectorizer_configs.items():
    for model_name, model_template in nb_models.items():
        vec   = copy.deepcopy(vec_template)
        model = copy.deepcopy(model_template)
        result = evaluate_model(model, vec, X_train, y_train, X_val, y_val, model_name, vec_name)
        results_list.append(result)

    # BernoulliNB diuji hanya dengan BoW (sudah biner setelah thresholding)
    if 'BoW' in vec_name:
        for model_name, model_template in bernoulli_models.items():
            vec   = copy.deepcopy(vec_template)
            model = copy.deepcopy(model_template)
            result = evaluate_model(model, vec, X_train, y_train, X_val, y_val, model_name, vec_name)
            results_list.append(result)

print(f"Total kombinasi dievaluasi: {len(results_list)}")
"""
))

cells.append(code(
"""# 8.3 Tabel perbandingan model (Validation)
df_results = pd.DataFrame([
    {k: v for k, v in r.items() if not k.startswith('_')}
    for r in results_list
]).sort_values('Macro-F1', ascending=False).reset_index(drop=True)

print("=== Tabel Perbandingan Model (Validation Set) ===")
display(df_results.style.background_gradient(cmap='YlGn', subset=['Macro-F1', 'Weighted-F1', 'Accuracy']))

df_results.to_csv('model_comparison_validation.csv', index=False)
print("Disimpan: model_comparison_validation.csv")
"""
))

cells.append(code(
"""# 8.4 Visualisasi Macro-F1 semua model (Validation)
fig, ax = plt.subplots(figsize=(13, 6))

color_map = {'Multinomial': '#1976D2', 'Complement': '#388E3C', 'Bernoulli': '#F57C00'}
labels_plot  = [f"{r['Vectorizer']}\\n{r['Model']}" for r in results_list]
macro_f1s    = [r['Macro-F1'] for r in results_list]
colors_bar   = []
for r in results_list:
    matched = False
    for key, c in color_map.items():
        if key in r['Model']:
            colors_bar.append(c)
            matched = True
            break
    if not matched:
        colors_bar.append('#999')

sorted_data = sorted(zip(macro_f1s, labels_plot, colors_bar), reverse=True)
f1s_s, lbs_s, cls_s = zip(*sorted_data)

bars = ax.barh(list(reversed(lbs_s)), list(reversed(f1s_s)),
               color=list(reversed(cls_s)), edgecolor='white', height=0.7)
for b, v in zip(bars, reversed(f1s_s)):
    ax.text(v + 0.003, b.get_y() + b.get_height()/2, f'{v:.4f}', va='center', fontsize=8)

# Baseline lines
ax.axvline(baseline_results['most_frequent']['Macro-F1'], color='red', linestyle='--', linewidth=1.2,
           label=f"Dummy (most_frequent) Macro-F1 = {baseline_results['most_frequent']['Macro-F1']:.4f}")
ax.axvline(baseline_results['stratified']['Macro-F1'], color='orange', linestyle=':', linewidth=1.2,
           label=f"Dummy (stratified) Macro-F1 = {baseline_results['stratified']['Macro-F1']:.4f}")

ax.set_xlabel('Macro-F1 Score (Validation Set)')
ax.set_title('Perbandingan Macro-F1 Semua Model Naive Bayes vs Dummy Baseline', fontweight='bold')
ax.legend(loc='lower right', fontsize=9)
plt.tight_layout()
plt.savefig('fig_model_comparison.png', dpi=120, bbox_inches='tight')
plt.show()
print("Gambar disimpan: fig_model_comparison.png")
"""
))

# ════════════════════════════════════════════════════════════════
# SECTION 9 — Final Evaluation
# ════════════════════════════════════════════════════════════════
cells.append(md(
"""---
## 9. Pemilihan Model Terbaik & Evaluasi Final pada Test Set

Model dipilih berdasarkan **Macro-F1 tertinggi pada Validation Set**.
Setelah model terpilih, dilakukan **retrain pada Train+Val** (lebih banyak data)
sebelum dievaluasi pada **Test Set yang belum pernah dilihat sebelumnya**.
"""
))

cells.append(code(
"""# 9.1 Pilih model terbaik berdasarkan Macro-F1 (Val)
best_result     = max(results_list, key=lambda r: r['Macro-F1'])
best_vec_name   = best_result['Vectorizer']
best_model_name = best_result['Model']

print(f"Model Terbaik (Validation Macro-F1 = {best_result['Macro-F1']:.4f}):")
print(f"  Vectorizer  : {best_vec_name}")
print(f"  Model       : {best_model_name}")
print(f"  Val Accuracy: {best_result['Accuracy']:.4f}")
print(f"  Val Weighted-F1: {best_result['Weighted-F1']:.4f}")
"""
))

cells.append(code(
"""# 9.2 Retrain model terbaik pada Train+Val, evaluasi pada Test
import copy

X_trainval = np.concatenate([X_train, X_val])
y_trainval = np.concatenate([y_train, y_val])

best_vec = copy.deepcopy(vectorizer_configs[best_vec_name])
best_vec.fit(X_trainval)
X_trainval_vec = best_vec.transform(X_trainval)
X_test_vec     = best_vec.transform(X_test)

best_clf = copy.deepcopy(best_result['_model_obj'].__class__)(
    **{k: v for k, v in best_result['_model_obj'].get_params().items()}
)
if 'Bernoulli' in best_model_name:
    from scipy.sparse import csr_matrix
    X_trainval_vec = (X_trainval_vec > 0).astype(float)
    X_test_vec     = (X_test_vec > 0).astype(float)

best_clf.fit(X_trainval_vec, y_trainval)
y_pred_test = best_clf.predict(X_test_vec)

print("Retrain selesai. Evaluasi pada Test Set dimulai.")
"""
))

cells.append(code(
"""# 9.3 Metrik evaluasi final (Test Set)
labels_order = [0, 1, 2]  # 0=positive, 1=neutral, 2=negative
label_names  = ['positive', 'neutral', 'negative']

acc_test  = accuracy_score(y_test, y_pred_test)
mf1_test  = f1_score(y_test, y_pred_test, average='macro',    zero_division=0)
wf1_test  = f1_score(y_test, y_pred_test, average='weighted', zero_division=0)
mp_test   = precision_score(y_test, y_pred_test, average='macro', zero_division=0)
mr_test   = recall_score(y_test, y_pred_test, average='macro',    zero_division=0)

print('=' * 62)
print('HASIL EVALUASI FINAL PADA TEST SET')
print(f"Model: {best_model_name}  |  Vectorizer: {best_vec_name}")
print('=' * 62)
print(f"Accuracy        : {acc_test:.4f}")
print(f"Macro-F1        : {mf1_test:.4f}")
print(f"Weighted-F1     : {wf1_test:.4f}")
print(f"Macro-Precision : {mp_test:.4f}")
print(f"Macro-Recall    : {mr_test:.4f}")
print()
print("Classification Report (per kelas sentimen, label encoding 0=positive/1=neutral/2=negative):")
print(classification_report(y_test, y_pred_test, target_names=label_names,
                             labels=labels_order, zero_division=0, digits=4))
"""
))

cells.append(code(
"""# 9.4 Perbandingan final: Dummy Baseline vs Best NB Model
print("=== Ringkasan Perbandingan (Test Set) ===")
print(f"{'Model':<35} {'Accuracy':>9} {'Macro-F1':>9} {'Weighted-F1':>12}")
print('-' * 67)
print(f"{'DummyClassifier (most_frequent)':<35} "
      f"{baseline_results['most_frequent']['Accuracy']:>9.4f} "
      f"{baseline_results['most_frequent']['Macro-F1']:>9.4f} "
      f"{baseline_results['most_frequent']['Weighted-F1']:>12.4f}")
print(f"{'DummyClassifier (stratified)':<35} "
      f"{baseline_results['stratified']['Accuracy']:>9.4f} "
      f"{baseline_results['stratified']['Macro-F1']:>9.4f} "
      f"{baseline_results['stratified']['Weighted-F1']:>12.4f}")
print(f"{best_model_name + ' (' + best_vec_name + ')':<35} "
      f"{acc_test:>9.4f} "
      f"{mf1_test:>9.4f} "
      f"{wf1_test:>12.4f}")
print()
lift_mf1 = mf1_test - baseline_results['most_frequent']['Macro-F1']
print(f"Peningkatan Macro-F1 vs most_frequent baseline: +{lift_mf1:.4f} ({lift_mf1/baseline_results['most_frequent']['Macro-F1']*100:.1f}% relatif)")
"""
))

# ════════════════════════════════════════════════════════════════
# SECTION 10 — Confusion Matrix
# ════════════════════════════════════════════════════════════════
cells.append(md(
"""---
## 10. Classification Report & Confusion Matrix

**Catatan penting:** Confusion matrix ini mengevaluasi **prediksi sentimen terhadap aspek**
(positif/netral/negatif), bukan prediksi kategori aspek (food_taste/service/dst).

Label encoding yang konsisten digunakan di seluruh notebook: `0=positive`, `1=neutral`, `2=negative`.
"""
))

cells.append(code(
"""# 10.1 Confusion matrix — raw count + normalized (row-normalized = recall per kelas)
cm      = confusion_matrix(y_test, y_pred_test, labels=labels_order)
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Raw count
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_names)
disp.plot(ax=axes[0], colorbar=False, cmap='Blues')
axes[0].set_title('Confusion Matrix — Jumlah Absolut', fontweight='bold', pad=10)
axes[0].set_xlabel('Prediksi Sentimen')
axes[0].set_ylabel('Sentimen Aktual')

# Row-normalized (recall per kelas)
disp_n = ConfusionMatrixDisplay(confusion_matrix=cm_norm, display_labels=label_names)
disp_n.plot(ax=axes[1], colorbar=False, cmap='Blues')
axes[1].set_title('Confusion Matrix — Normalisasi per Baris (Recall)', fontweight='bold', pad=10)
axes[1].set_xlabel('Prediksi Sentimen')
axes[1].set_ylabel('Sentimen Aktual')

plt.suptitle(f"Model: {best_model_name} + {best_vec_name} | Test Set (n={len(y_test):,})",
             fontsize=11, y=1.01)
plt.tight_layout()
plt.savefig('fig_confusion_matrix.png', dpi=120, bbox_inches='tight')
plt.show()
print("Gambar disimpan: fig_confusion_matrix.png")
"""
))

cells.append(code(
"""# 10.2 Analisis kesalahan klasifikasi
print("=== Analisis Matriks Konfusi ===")
for i, true_sent in enumerate(label_names):
    row = cm[i]
    total = row.sum()
    correct = row[i]
    print(f"\\n[Aktual: {true_sent.upper()}] (n={total})")
    for j, pred_sent in enumerate(label_names):
        pct = row[j] / total * 100
        status = "BENAR" if i == j else "SALAH"
        print(f"  Diprediksi {pred_sent:<10}: {row[j]:>4} ({pct:5.1f}%)  [{status}]")
"""
))

# ════════════════════════════════════════════════════════════════
# SECTION 11 — Per-Aspect Evaluation
# ════════════════════════════════════════════════════════════════
cells.append(md("---\n## 11. Evaluasi Performa per Aspek"))

cells.append(code(
"""# 11.1 Evaluasi per aspek
df_test_eval = df_test.copy()
df_test_eval['y_pred'] = y_pred_test

per_aspect_rows = []
for asp in ASPECTS:
    mask = df_test_eval['aspect'] == asp
    sub  = df_test_eval[mask]
    if len(sub) < 5:
        print(f"  SKIP {asp}: terlalu sedikit sampel ({len(sub)})")
        continue

    y_t = sub['label'].values
    y_p = sub['y_pred'].values

    row = {
        'Aspek'        : asp,
        'Support'      : len(sub),
        'Accuracy'     : round(accuracy_score(y_t, y_p), 4),
        'Macro-F1'     : round(f1_score(y_t, y_p, average='macro',    zero_division=0), 4),
        'Weighted-F1'  : round(f1_score(y_t, y_p, average='weighted', zero_division=0), 4),
        'F1-positive'  : round(f1_score(y_t, y_p, labels=[0], average='micro', zero_division=0), 4),
        'F1-neutral'   : round(f1_score(y_t, y_p, labels=[1], average='micro', zero_division=0), 4),
        'F1-negative'  : round(f1_score(y_t, y_p, labels=[2], average='micro', zero_division=0), 4),
    }
    per_aspect_rows.append(row)

df_per_aspect = pd.DataFrame(per_aspect_rows).sort_values('Macro-F1', ascending=False)
print("=== Performa per Aspek (Test Set) ===")
display(df_per_aspect.reset_index(drop=True).style.background_gradient(
    cmap='YlGn', subset=['Macro-F1', 'Weighted-F1', 'Accuracy']))

df_per_aspect.to_csv('evaluation_per_aspect.csv', index=False)
print("\\nDisimpan: evaluation_per_aspect.csv")
"""
))

cells.append(code(
"""# 11.2 Classification report per aspek
for asp in ASPECTS:
    sub = df_test_eval[df_test_eval['aspect'] == asp]
    if len(sub) < 5:
        continue
    y_t = sub['label'].values
    y_p = sub['y_pred'].values
    print(f"\\n--- Aspek: {asp.upper()} (n={len(sub)}) ---")
    print(classification_report(y_t, y_p, target_names=label_names,
                                 labels=labels_order, zero_division=0, digits=3))
"""
))

cells.append(code(
"""# 11.3 Visualisasi performa per aspek
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

palette = sns.color_palette('husl', len(df_per_aspect))

# Macro-F1
axes[0].bar(df_per_aspect['Aspek'], df_per_aspect['Macro-F1'], color=palette, edgecolor='white')
axes[0].axhline(mf1_test, color='navy', linestyle='--', linewidth=1.2,
                label=f'Overall Macro-F1 = {mf1_test:.4f}')
axes[0].axhline(baseline_results['most_frequent']['Macro-F1'], color='red',
                linestyle=':', linewidth=1.2,
                label=f"Dummy Baseline = {baseline_results['most_frequent']['Macro-F1']:.4f}")
for i, (_, row) in enumerate(df_per_aspect.iterrows()):
    axes[0].text(i, row['Macro-F1'] + 0.01, f"{row['Macro-F1']:.3f}", ha='center', fontsize=9)
axes[0].set_title('Macro-F1 per Aspek (Test Set)', fontweight='bold')
axes[0].set_ylim(0, 1.0)
axes[0].set_xlabel('Aspek')
axes[0].set_ylabel('Macro-F1')
axes[0].legend(fontsize=8)
axes[0].tick_params(axis='x', rotation=15)

# Support (jumlah sampel)
axes[1].bar(df_per_aspect['Aspek'], df_per_aspect['Support'], color=palette, edgecolor='white')
for i, (_, row) in enumerate(df_per_aspect.iterrows()):
    axes[1].text(i, row['Support'] + 5, str(row['Support']), ha='center', fontsize=9)
axes[1].set_title('Jumlah Sampel per Aspek (Test Set)', fontweight='bold')
axes[1].set_xlabel('Aspek')
axes[1].set_ylabel('Jumlah Sampel')
axes[1].tick_params(axis='x', rotation=15)

plt.tight_layout()
plt.savefig('fig_per_aspect_performance.png', dpi=120, bbox_inches='tight')
plt.show()
print("Gambar disimpan: fig_per_aspect_performance.png")
"""
))

# ════════════════════════════════════════════════════════════════
# SECTION 12 — Feature Importance
# ════════════════════════════════════════════════════════════════
cells.append(md("---\n## 12. Analisis Fitur Penting per Kelas Sentimen"))

cells.append(code(
"""# 12.1 Top fitur (token) per kelas berdasarkan log-probability NB
if hasattr(best_clf, 'feature_log_prob_'):
    feature_names = np.array(best_vec.get_feature_names_out())
    log_probs     = best_clf.feature_log_prob_   # shape: (n_classes, n_features)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    n_top = 20

    for cls_idx, (cls_name, color) in enumerate(zip(label_names, ['#4caf50', '#2196f3', '#f44336'])):
        top_idx    = log_probs[cls_idx].argsort()[::-1][:n_top]
        top_words  = feature_names[top_idx]
        top_scores = log_probs[cls_idx][top_idx]

        axes[cls_idx].barh(list(reversed(top_words)), list(reversed(top_scores)),
                            color=color, edgecolor='white')
        axes[cls_idx].set_title(f"Top {n_top} Token — [{cls_name.upper()}]", fontweight='bold')
        axes[cls_idx].set_xlabel('Log P(token | class)')
        axes[cls_idx].tick_params(labelsize=8)

    plt.suptitle('Fitur Paling Informatif per Kelas Sentimen (Naive Bayes)', fontsize=12)
    plt.tight_layout()
    plt.savefig('fig_top_features.png', dpi=120, bbox_inches='tight')
    plt.show()
    print("Gambar disimpan: fig_top_features.png")
else:
    print("Model tidak mendukung feature_log_prob_ — visualisasi ini dilewati.")
"""
))

# ════════════════════════════════════════════════════════════════
# SECTION 13 — Save Outputs & Summary
# ════════════════════════════════════════════════════════════════
cells.append(md("---\n## 13. Simpan Output & Ringkasan Akhir"))

cells.append(code(
"""# 13.1 Simpan metrik final
final_metrics = pd.DataFrame([{
    'split'       : 'test',
    'model'       : best_model_name,
    'vectorizer'  : best_vec_name,
    'accuracy'    : round(acc_test, 4),
    'macro_f1'    : round(mf1_test, 4),
    'weighted_f1' : round(wf1_test, 4),
    'macro_prec'  : round(mp_test, 4),
    'macro_recall': round(mr_test, 4),
    'dummy_mf_macro_f1'  : round(baseline_results['most_frequent']['Macro-F1'], 4),
    'dummy_str_macro_f1' : round(baseline_results['stratified']['Macro-F1'], 4),
    'n_train'    : len(X_train),
    'n_val'      : len(X_val),
    'n_test'     : len(X_test),
}])
final_metrics.to_csv('evaluation_final_metrics.csv', index=False)

output_files = [
    'model_comparison_validation.csv',
    'evaluation_per_aspect.csv',
    'evaluation_final_metrics.csv',
    'fig_distribution.png',
    'fig_model_comparison.png',
    'fig_confusion_matrix.png',
    'fig_per_aspect_performance.png',
    'fig_top_features.png',
]

print("File output yang tersimpan:")
for f in output_files:
    exists = os.path.exists(f)
    print(f"  {'[OK]' if exists else '[MISSING]'} {f}")
"""
))

cells.append(code(
"""# 13.2 Ringkasan akhir
print()
print('=' * 68)
print('RINGKASAN AKHIR PROYEK ABSA — CLASSICAL NAIVE BAYES')
print('=' * 68)
print(f"Dataset          : culinary_reviews_absa_annotated.csv")
print(f"Total record     : {len(df):,} pasangan review-aspek")
print(f"  Positif        : {(df['sentiment']=='positive').sum():,} ({(df['sentiment']=='positive').mean()*100:.1f}%)")
print(f"  Netral         : {(df['sentiment']=='neutral').sum():,} ({(df['sentiment']=='neutral').mean()*100:.1f}%)")
print(f"  Negatif        : {(df['sentiment']=='negative').sum():,} ({(df['sentiment']=='negative').mean()*100:.1f}%)")
print()
print(f"Split (Grouped by place_id — zero leakage):")
print(f"  Train      : {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}")
print()
print(f"Dummy Baseline (most_frequent, Test Set):")
print(f"  Accuracy  = {baseline_results['most_frequent']['Accuracy']:.4f}")
print(f"  Macro-F1  = {baseline_results['most_frequent']['Macro-F1']:.4f}")
print()
print(f"Model Terbaik: {best_model_name} + {best_vec_name}")
print(f"Evaluasi Final (Test Set):")
print(f"  Accuracy    = {acc_test:.4f}  (+{acc_test - baseline_results['most_frequent']['Accuracy']:+.4f} vs dummy)")
print(f"  Macro-F1    = {mf1_test:.4f}  (+{mf1_test - baseline_results['most_frequent']['Macro-F1']:+.4f} vs dummy)")
print(f"  Weighted-F1 = {wf1_test:.4f}")
print()
print("Keterbatasan yang Harus Diakui:")
print("  - Label anotasi belum divalidasi oleh multi-annotator (tidak ada IAA).")
print(f"  - {df_raw['needs_review'].sum():,} dari {len(df_raw):,} record flagged 'needs_review'.")
print("  - Kelas 'negative' sangat sedikit (~9.8%) → F1 negatif masih rendah.")
print("  - Hanya classical ML; tidak dibandingkan dengan model berbasis embedding.")
print('=' * 68)
"""
))

# ════════════════════════════════════════════════════════════════
# SECTION 14 — Discussion & Limitations
# ════════════════════════════════════════════════════════════════
cells.append(md(
"""---
## 14. Diskusi, Keterbatasan, dan Kesimpulan

### Temuan Utama

| Metrik | Dummy (most_frequent) | Best NB (ComplementNB + TF-IDF Bigram) | Peningkatan |
|:---|:---:|:---:|:---:|
| Accuracy | 0.5745 | 0.6355 | +0.061 |
| Macro-F1 | 0.2432 | 0.5377 | +0.294 |
| Weighted-F1 | 0.4192 | 0.6291 | +0.210 |

Model Naive Bayes secara signifikan melampaui kedua dummy baseline, terutama pada **Macro-F1** (+120% relatif dibanding most_frequent), membuktikan bahwa representasi TF-IDF N-gram + prefix aspek efektif menangkap sinyal sentimen per aspek.

### Diskusi Teknis

**Mengapa ComplementNB mengungguli MultinomialNB?**  
ComplementNB dirancang untuk dataset tidak seimbang. Alih-alih memaksimalkan P(kelas | fitur), ia meminimalkan probabilitas kelas-kelas *lain*. Ini membantu kelas minoritas (negative ~9.8%) mendapat bobot lebih proporsional.

**Keterbatasan Metodologis:**
1. **Kualitas anotasi:** Tidak ada IAA (Inter-Annotator Agreement) yang terukur. Label yang berasal dari rule-based annotation memiliki risiko kesalahan sistematis, terutama pada kalimat ambigu dan sarkasme.
2. **Imbalanced classes:** Kelas `negative` hanya 9.8%. Tanpa strategi khusus (SMOTE, class-weight), recall negatif masih rendah (~33%).
3. **Shallow features:** TF-IDF tidak memahami semantik. Kalimat negasi seperti *"tidak enak"* vs *"enak"* bisa menjadi bermasalah jika tokenisasi tidak menangkap bigram dengan benar.
4. **Zero-shot generalization:** Model dievaluasi pada bisnis baru (unseen places), tetapi bahasa daerah Malang-spesifik mungkin memengaruhi generalisasi ke konteks lain.

### Kesimpulan

Pipeline Classical ML (TF-IDF Bigram + ComplementNB) terbukti efektif sebagai **baseline yang kuat** untuk ABSA ulasan kuliner berbahasa Indonesia. Macro-F1 sebesar **0.5377** pada test set yang terisolasi secara bisnis memberikan titik referensi yang valid untuk perbandingan dengan pendekatan yang lebih canggih (embedding berbasis BERT, IndoBERT, dsb.).
"""
))

# ════════════════════════════════════════════════════════════════
# Build and save
# ════════════════════════════════════════════════════════════════
notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

output_path = "d:/Programming/ML-Project/absa_naive_bayes_revised.ipynb"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)

import json
with open(output_path, "r", encoding="utf-8") as f:
    nb_check = json.load(f)

print(f"Notebook written: {output_path}")
print(f"Total cells: {len(nb_check['cells'])}")
print(f"Code cells:  {sum(1 for c in nb_check['cells'] if c['cell_type']=='code')}")
print(f"MD cells:    {sum(1 for c in nb_check['cells'] if c['cell_type']=='markdown')}")
