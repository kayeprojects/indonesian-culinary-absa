"""
build_colab_academic_notebook.py — Academic Google Colab Notebook Generator
============================================================================
Generates the clean, academic, 100% Colab-portable notebook covering E01–E32:
  - E01–E15: Classical ML (Decision Tree x BoW/N-gram/TF-IDF x 5 conditions)
  - E16–E20: Deep Learning (BiLSTM x 5 conditions)
  - E21–E25: Transfer Learning (IndoBERTweet Full FT, max_length=128)
  - E26–E30: Efficient Transfer Learning (IndoBERTweet + LoRA, r=8, max_length=128)
  - E31:     Optimization Study (Full FT, max_length=256, BERT_Trial_01–03)
  - E32:     Standard LoRA FP32 Optimization (max_length=256, linear warmup)

Output:
  - notebooks/ABSA Culinary Reviews based On Google Maps Review (Machine Learning Project).ipynb
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_PRIMARY = ROOT / "notebooks" / "ABSA Culinary Reviews based On Google Maps Review (Machine Learning Project).ipynb"


def md(text: str) -> dict:
    lines = text.strip("\n").splitlines()
    src = [l + "\n" if i < len(lines) - 1 else l for i, l in enumerate(lines)]
    return {"cell_type": "markdown", "metadata": {}, "source": src}


def code(text: str) -> dict:
    lines = text.strip("\n").splitlines()
    src = [l + "\n" if i < len(lines) - 1 else l for i, l in enumerate(lines)]
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src,
    }


cells = []

# ===========================================================================
# BAB 1 — PENDAHULUAN & TUJUAN EKSPERIMEN
# ===========================================================================
cells.append(md("""
# Aspect-Based Sentiment Analysis (ABSA) pada Ulasan Kuliner Berbahasa Indonesia
### Eksperimen End-to-End: Classical ML · Deep Learning · Transfer Learning · LoRA Optimization (`E01`–`E32`)

---

## 1. Pendahuluan dan Tujuan Eksperimen

Notebook ini merupakan runner eksperimen utama berbasis **Google Colab (GPU T4 / TPU)** untuk tugas *supervised multi-class classification* pada **Aspect-Based Sentiment Analysis (ABSA)** ulasan tempat kuliner berbahasa Indonesia.

### 1.1 Rumusan Tugas
- **Input terformat:** `[ASPECT: <aspek>] <teks_ulasan_bersih>` (aspek tersedia sebagai bagian dari skema anotasi).
- **Lima aspek tetap:** `food_taste`, `ambience`, `price`, `service`, `cleanliness`.
- **Empat kelas sentimen:** `positive`, `neutral`, `negative`, `others`.
- **Tujuan optimasi eksperimen:**
  1. Meningkatkan **Accuracy**, **Macro-F1**, dan **Weighted-F1** secara berkelanjutan melalui perbaikan panjang konteks, kapasitas adaptasi parameter, regularisasi, dan *tuning* berbasis *validation set*.
  2. Mengoptimalkan adaptasi parameter-efisien **standard LoRA FP32** berbasis `PEFT` agar melampaui *baseline* maupun *Full Fine-Tuning* pada *held-out test set* (`n = 1.727`).

### 1.2 Matriks 32 Eksperimen
| Rentang ID | Keluarga Model | Representasi / Adaptasi | Kondisi Data | Jumlah |
|---|---|---|---|---:|
| `E01–E15` | Decision Tree | BoW, N-gram (1–2), TF-IDF | Original + 4 Augmentasi | 15 |
| `E16–E20` | BiLSTM (2-layer) | Embedding + Mean Pool | Original + 4 Augmentasi | 5 |
| `E21–E25` | IndoBERTweet Full FT | BERT Tokenizer (`max_len=128`) | Original + 4 Augmentasi | 5 |
| `E26–E30` | IndoBERTweet + LoRA | `r=8, α=16, q/v` (`max_len=128`) | Original + 4 Augmentasi | 5 |
| `E31` | IndoBERTweet Optimized (Full FT) | `BERT_Trial_01–03` (`max_len=256`) | Original / Relabel Train | 1 |
| **`E32`** | **IndoBERTweet + LoRA FP32 Optimized** | **`r=8/16, q/v atau q/k/v atau encoder linear, FP32` (`max_len=256`)** | **Original** | **1** |

> **Prinsip Reproduksibilitas:** Seluruh checkpoint dan cache dimuat otomatis apabila `FORCE_RETRAIN = False`. Dataset *validation* dan *test* tidak pernah dimodifikasi ataupun diaugmentasi.
"""))

# ===========================================================================
# BAB 2 — PENGATURAN LINGKUNGAN, DEPENDENSI, DAN PATH
# ===========================================================================
cells.append(md("""
## 2. Pengaturan Lingkungan, Dependensi, dan Path Portabel

Sel ini menginstal seluruh dependensi yang kompatibel dengan Google Colab dalam satu langkah, mendeteksi runtime (Colab vs lokal), melakukan *mount* Google Drive **satu kali**, menyelesaikan seluruh path secara dinamis (mendukung struktur folder baru `data/`, `reports/`, `cache/` maupun struktur *flat*), dan menginisialisasi akselerator **GPU T4 / TPU / CPU**.
"""))

cells.append(code(r"""
# Instalasi dependensi terpadu (aman dijalankan ulang di Google Colab & lolos AST check)
import subprocess, sys

_REQUIRED_PACKAGES = [
    "transformers>=4.46,<6",
    "peft>=0.13",
    "accelerate>=0.34",
    "sentencepiece>=0.2.0",
    "openpyxl>=3.1.0",
    "scikit-learn>=1.5.0",
    "pandas>=2.2.0",
    "matplotlib>=3.8.0",
    "plotly>=5.24.0",
    "joblib>=1.4.0",
]
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *_REQUIRED_PACKAGES])
print("Dependensi selesai dipasang / diverifikasi.")
"""))

cells.append(code(r"""
import copy
import gc
import hashlib
import itertools
import json
import os
import random
import re
import shutil
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

warnings.filterwarnings("ignore")

# ── Seed & Mode Eksekusi ─────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# False: muat cache/checkpoint jika tersedia; True: latih ulang seluruh eksperimen
FORCE_RETRAIN = False
# Set True bila ingin melatih ulang khusus E32 (LoRA Optimized)
FORCE_RETRAIN_E32 = False

# ── Deteksi Runtime (Google Colab vs Lokal) ──────────────────────────────────
IN_COLAB = False
try:
    import google.colab  # type: ignore
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

if IN_COLAB:
    from google.colab import drive  # type: ignore
    if not Path("/content/drive/MyDrive").exists():
        drive.mount("/content/drive")
    BASE_DIR = Path(
        os.environ.get("ABSA_BASE_DIR", "/content/drive/MyDrive/ML-Project-ABSA-LoRA")
    )
else:
    cwd = Path.cwd().resolve()
    candidates = [
        cwd / "ML-Project-ABSA-LoRA",
        cwd.parent / "ML-Project-ABSA-LoRA",
        cwd,
    ]
    BASE_DIR = next((p for p in candidates if (p / "deployment_models").exists()), cwd)

BASE_DIR.mkdir(parents=True, exist_ok=True)


def first_existing(*paths) -> Path:
    for p in paths:
        pp = Path(p)
        if pp.exists():
            return pp
    return Path(paths[0])


# ── Resolver Path Fleksibel (mendukung layout terorganisir maupun flat) ──────
DATA_PATH = first_existing(
    BASE_DIR / "data" / "culinary_reviews_datasets.csv",
    BASE_DIR / "culinary_reviews_datasets.csv",
    BASE_DIR.parent / "data" / "exports" / "culinary_reviews_datasets.csv",
)
RELABEL_PATH = first_existing(
    BASE_DIR / "data" / "culinary_reviews_datasets_relabel_train.csv",
    BASE_DIR / "culinary_reviews_datasets_relabel_train.csv",
)
SPLIT_PATH = first_existing(
    BASE_DIR / "data" / "split_partition_ids.csv",
    BASE_DIR / "split_partition_ids.csv",
    BASE_DIR.parent / "data" / "exports" / "split_partition_ids.csv",
)

CACHE_DIR = first_existing(BASE_DIR / "cache", BASE_DIR)
CKPT_DIR = BASE_DIR / "checkpoints"
LORA_ROOT = BASE_DIR / "lora_results"
LORA_FINAL_DIR = LORA_ROOT / "final"
OPT_DIR = BASE_DIR / "optimization_results"
DEPLOY_DIR = BASE_DIR / "deployment_models"
REPORTS_DIR = BASE_DIR / "reports"
VIZ_DIR = BASE_DIR / "visualizations"

for d in [CACHE_DIR, CKPT_DIR, LORA_FINAL_DIR, OPT_DIR, DEPLOY_DIR, REPORTS_DIR, VIZ_DIR]:
    d.mkdir(parents=True, exist_ok=True)

BT_JP_CACHE = first_existing(
    BASE_DIR / "cache" / "bt_jp_cache.csv",
    BASE_DIR / "bt_jp_cache.csv",
)
BT_RU_CACHE = first_existing(
    BASE_DIR / "cache" / "bt_ru_cache.csv",
    BASE_DIR / "bt_ru_cache.csv",
)
BT_FAIL_PATH = first_existing(
    BASE_DIR / "cache" / "aug_bt_failures.json",
    BASE_DIR / "aug_bt_failures.json",
)
REGISTRY_PATH = DEPLOY_DIR / "model_registry.json"
XLS_LATEST_PATH = REPORTS_DIR / "experiment_results_latest.xlsx"
PLOT_LATEST_PATH = VIZ_DIR / "experiment_comparison_latest.png"

LABEL_ORDER = ["positive", "neutral", "negative", "others"]
LABEL2ID = {lbl: i for i, lbl in enumerate(LABEL_ORDER)}
ID2LABEL = {i: lbl for i, lbl in enumerate(LABEL_ORDER)}
ASPECT_LIST = ["food_taste", "ambience", "price", "service", "cleanliness"]
BERT_MODEL_NAME = "indolem/indobertweet-base-uncased"


# ── Deteksi Device: GPU (CUDA/T4) -> TPU (torch_xla) -> CPU ──────────────────
def detect_device():
    import torch
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024 ** 3)
        print(f"Device : CUDA GPU — {props.name} ({vram_gb:.2f} GB VRAM)")
        return torch.device("cuda"), "cuda"
    try:
        import torch_xla.core.xla_model as xm  # type: ignore
        dev = xm.xla_device()
        print(f"Device : TPU (XLA) — {dev}")
        return dev, "tpu"
    except Exception:
        print("Device : CPU (peringatan: training Transformer akan sangat lambat)")
        return torch.device("cpu"), "cpu"


try:
    import torch
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    DEVICE, DEVICE_KIND = detect_device()
    TORCH_OK = True
except ImportError:
    DEVICE, DEVICE_KIND, TORCH_OK = None, "none", False
    print("PyTorch tidak tersedia pada environment ini.")

print(f"Runtime   : {'Google Colab' if IN_COLAB else 'Lokal'}")
print(f"BASE_DIR  : {BASE_DIR}")
print(f"DATA_PATH : {DATA_PATH} (ada={DATA_PATH.is_file()})")
print(f"SPLIT_PATH: {SPLIT_PATH} (ada={SPLIT_PATH.is_file()})")
print(f"RELABEL   : {RELABEL_PATH} (ada={RELABEL_PATH.is_file()})")
"""))

# ===========================================================================
# BAB 3 — PEMUATAN DATA & EDA
# ===========================================================================
cells.append(md("""
## 3. Pemuatan Data dan Eksplorasi Data (EDA)

Dataset `culinary_reviews_datasets.csv` memuat pasangan `(review_id, aspect, sentiment)`. Deduplikasi dilakukan berdasarkan kombinasi `["review_text", "aspect", "sentiment"]` untuk menghilangkan anotasi identik berulang tanpa menghapus satu ulasan yang memiliki beberapa aspek berbeda.
"""))

cells.append(code(r"""
assert DATA_PATH.is_file(), f"Dataset tidak ditemukan di {DATA_PATH}. Pastikan folder project ada di BASE_DIR."

df_raw = pd.read_csv(DATA_PATH)
required_cols = {"review_id", "place_id", "place_name", "review_text", "aspect", "sentiment", "opinion_span"}
missing_cols = required_cols - set(df_raw.columns)
assert not missing_cols, f"Kolom wajib hilang: {missing_cols}"

# Hitung MD5 file dataset mentah untuk jejak reproduksibilitas
DATA_MD5 = hashlib.md5(DATA_PATH.read_bytes()).hexdigest()

df_clean = (
    df_raw.drop_duplicates(subset=["review_text", "aspect", "sentiment"])
    .reset_index(drop=True)
)

print(f"MD5 dataset mentah      : {DATA_MD5}")
print(f"Baris awal              : {len(df_raw):,} (review_id unik: {df_raw['review_id'].nunique():,})")
print(f"Duplikat dihapus        : {len(df_raw) - len(df_clean):,}")
print(f"Baris setelah dedup     : {len(df_clean):,} (review_id unik: {df_clean['review_id'].nunique():,})")
print(f"Jumlah place_id unik    : {df_clean['place_id'].nunique():,}")
print("\nNilai kosong per kolom utama:")
print(df_clean[["review_id", "review_text", "aspect", "sentiment"]].isna().sum().to_string())

print("\nDistribusi Aspek:")
asp_vc = df_clean["aspect"].value_counts()
for k, v in asp_vc.items():
    print(f"  {k:12s}: {v:5,d} ({v / len(df_clean) * 100:5.2f}%)")

print("\nDistribusi Sentimen (Ketidakseimbangan Kelas):")
sent_vc = df_clean["sentiment"].value_counts().reindex(LABEL_ORDER, fill_value=0)
for k, v in sent_vc.items():
    print(f"  {k:10s}: {v:5,d} ({v / len(df_clean) * 100:5.2f}%)")
"""))

# ===========================================================================
# BAB 4 — PEMBAGIAN DATA (ZERO LEAKAGE) & PREPROCESSING
# ===========================================================================
cells.append(md("""
## 4. Pembagian Data (*Stratified Group Split*) dan Preprocessing

Untuk mencegah *data leakage* antarulasan, seluruh baris yang berbagi `review_id` ditempatkan pada partisi yang sama menggunakan `StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)`:
- **Training:** Fold `0–13` (~70%, `7.838` baris, `3.493` ulasan unik)
- **Validation:** Fold `14–16` (~15%, `1.686` baris, `757` ulasan unik)
- **Testing:** Fold `17–19` (~15%, `1.727` baris, `740` ulasan unik)

Preprocessing mempertahankan kata negasi (mis. `tidak`, `bukan`, `kurang`, `ga`, `nggak`) dan menambahkan prefix aspek eksplisit `[ASPECT: <aspek>]` agar seluruh arsitektur model menerima sinyal aspek yang seragam. Selain itu, dilakukan audit panjang token IndoBERTweet untuk mengevaluasi tingkat pemotongan (*truncation*) antara `max_length=128` dan `max_length=256`.
"""))

cells.append(code(r"""
from sklearn.model_selection import StratifiedGroupKFold

def preprocess_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def make_input_text(aspect: str, clean_text: str) -> str:
    return f"[ASPECT: {aspect}] {clean_text}"


# Load split tersimpan agar identik dengan seluruh eksperimen sebelumnya
if SPLIT_PATH.is_file():
    df_split = pd.read_csv(SPLIT_PATH)
    split_map = df_split.drop_duplicates("review_id").set_index("review_id")["split"].to_dict()
    df_clean["split"] = df_clean["review_id"].map(split_map)
    assert df_clean["split"].notna().all(), "Sebagian review_id tidak ditemukan di split_partition_ids.csv!"
    print(f"Split dimuat dari: {SPLIT_PATH}")
else:
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
    df_clean["fold"] = -1
    for fold_idx, (_, val_idx) in enumerate(
        sgkf.split(df_clean, df_clean["sentiment"], groups=df_clean["review_id"])
    ):
        df_clean.loc[val_idx, "fold"] = fold_idx
    df_clean["split"] = df_clean["fold"].apply(
        lambda f: "train" if f <= 13 else ("val" if f <= 16 else "test")
    )
    df_clean[["review_id", "split"]].drop_duplicates().to_csv(SPLIT_PATH, index=False)
    print(f"Split baru dibuat dan disimpan ke: {SPLIT_PATH}")

# Normalisasi teks & pembentukan input_text ber-prefix aspek
df_clean["text_clean"] = df_clean["review_text"].apply(preprocess_text)
df_clean["input_text"] = [
    make_input_text(a, t) for a, t in zip(df_clean["aspect"], df_clean["text_clean"])
]

df_train_orig = df_clean[df_clean["split"] == "train"].reset_index(drop=True)
df_val = df_clean[df_clean["split"] == "val"].reset_index(drop=True)
df_test = df_clean[df_clean["split"] == "test"].reset_index(drop=True)

# Assert zero leakage
ids_tr = set(df_train_orig["review_id"])
ids_val = set(df_val["review_id"])
ids_te = set(df_test["review_id"])
assert ids_tr.isdisjoint(ids_val), "Leakage train vs val!"
assert ids_tr.isdisjoint(ids_te), "Leakage train vs test!"
assert ids_val.isdisjoint(ids_te), "Leakage val vs test!"

print("\nRingkasan Partisi (Zero Overlap Terverifikasi):")
for nm, part in [("Train", df_train_orig), ("Val", df_val), ("Test", df_test)]:
    dist = part["sentiment"].value_counts().reindex(LABEL_ORDER, fill_value=0).to_dict()
    print(f"  {nm:5s}: {len(part):5,d} baris ({part['review_id'].nunique():4,d} ulasan) | {dist}")

# Audit panjang token IndoBERTweet (alasan teknis kenaikan max_length 128 -> 256)
try:
    from transformers import AutoTokenizer
    _tok_audit = AutoTokenizer.from_pretrained(BERT_MODEL_NAME)
    _lens = [
        len(x) for x in _tok_audit(
            df_clean["input_text"].tolist(),
            add_special_tokens=True,
            truncation=False,
        )["input_ids"]
    ]
    _s = pd.Series(_lens)
    print(
        f"\nAudit panjang token ({BERT_MODEL_NAME}): "
        f"median={_s.median():.0f}, p90={_s.quantile(0.90):.0f}, p95={_s.quantile(0.95):.0f}, max={_s.max()}"
    )
    print(f"  Terpotong pada max_length=128: {(_s > 128).sum():,} baris ({(_s > 128).mean()*100:.2f}%)")
    print(f"  Terpotong pada max_length=256: {(_s > 256).sum():,} baris ({(_s > 256).mean()*100:.2f}%)")
except Exception as exc:
    print(f"\nAudit token dilewati: {exc}")
"""))

# ===========================================================================
# BAB 5 — AUGMENTASI DATA TEKS (TRAIN-ONLY, KELAS MINORITAS)
# ===========================================================================
cells.append(md("""
## 5. Augmentasi Data Teks (Khusus Data Training, Kelas Minoritas)

Empat perlakuan augmentasi diterapkan **setelah** split, **hanya** pada data training, dan berfokus pada dua kelas minoritas (`negative` dan `others`):
1. **EDA Semantic Replacement:** Penggantian maksimal 1 token dari kamus sinonim kuliner (25 entri), melindungi kata negasi.
2. **EDA Random Insertion:** Penyisipan 1 token acak dari kosakata training (frekuensi >= 2, tanpa kata negasi).
3. **Back-Translation Jepang (`BT_JP`):** `ind_Latn -> jpn_Jpan -> ind_Latn` via `facebook/nllb-200-distilled-600M` (2-hop langsung, FP16).
4. **Back-Translation Rusia (`BT_RU`):** `ind_Latn -> rus_Cyrl -> ind_Latn` via `facebook/nllb-200-distilled-600M`.

Jika file cache `bt_jp_cache.csv` dan `bt_ru_cache.csv` sudah tersedia di `cache/`, proses translasi dilewati secara otomatis untuk menghemat waktu komputasi.
"""))

cells.append(code(r"""
TARGET_CLASSES = {"negative", "others"}
NEGATION_WORDS = {
    "tidak", "bukan", "kurang", "ga", "nggak", "gak",
    "belum", "tak", "jangan", "tanpa", "tiada",
}

CULINARY_SYNONYMS = {
    "enak": ["lezat", "nikmat", "sedap"],
    "lezat": ["enak", "nikmat", "sedap"],
    "nikmat": ["enak", "lezat"],
    "mahal": ["pricy", "tinggi"],
    "murah": ["terjangkau", "ekonomis"],
    "bersih": ["rapi", "higienis"],
    "kotor": ["jorok", "kumuh"],
    "ramah": ["sopan", "hangat"],
    "cepat": ["sigap", "gesit"],
    "lama": ["lambat", "pelan"],
    "nyaman": ["enak", "asri"],
    "pelayanan": ["servis", "layanan"],
    "suasana": ["atmosfer", "nuansa"],
    "harga": ["tarif", "biaya"],
    "makanan": ["hidangan", "sajian"],
    "minuman": ["sajian", "menu"],
    "porsi": ["takaran", "ukuran"],
    "bumbu": ["rempah", "racikan"],
    "pedas": ["hot", "nendang"],
    "manis": ["legit"],
    "segar": ["fresh"],
    "restoran": ["resto", "rumah makan"],
    "warung": ["kedai", "depot"],
    "tempat": ["lokasi", "spot"],
    "parkir": ["parkiran"],
}


def eda_semantic_replacement(text: str, rng: random.Random) -> str:
    tokens = text.split()
    cands = [
        i for i, w in enumerate(tokens)
        if w.lower() in CULINARY_SYNONYMS and w.lower() not in NEGATION_WORDS
    ]
    if not cands:
        return text
    idx = rng.choice(cands)
    tokens[idx] = rng.choice(CULINARY_SYNONYMS[tokens[idx].lower()])
    return " ".join(tokens)


def eda_random_insertion(text: str, vocab: list, rng: random.Random, n: int = 1) -> str:
    tokens = text.split()
    if len(tokens) < 2 or not vocab:
        return text
    for _ in range(n):
        pos = rng.randint(1, len(tokens))
        tokens.insert(pos, rng.choice(vocab))
    return " ".join(tokens)


def build_vocab_eda(df_train: pd.DataFrame, min_freq: int = 2) -> list:
    freq = Counter(w.lower() for t in df_train["text_clean"].dropna() for w in t.split())
    return [w for w, c in freq.items() if c >= min_freq and w not in NEGATION_WORDS]


def apply_eda(df_train: pd.DataFrame, fn, method: str, **kwargs) -> tuple:
    rng = random.Random(SEED)
    target = df_train[df_train["sentiment"].isin(TARGET_CLASSES)].copy()
    aug_rows = []
    for _, row in target.iterrows():
        aug_clean = fn(row["text_clean"], rng=rng, **kwargs)
        if aug_clean.strip() != row["text_clean"].strip():
            nr = row.copy()
            nr["text_clean"] = aug_clean
            nr["input_text"] = make_input_text(row["aspect"], aug_clean)
            nr["is_augmented"] = True
            aug_rows.append(nr)
    base = df_train.copy()
    base["is_augmented"] = False
    if not aug_rows:
        return base, []
    df_aug = pd.DataFrame(aug_rows)
    comb = pd.concat([base, df_aug], ignore_index=True).drop_duplicates(
        subset=["text_clean", "aspect", "sentiment"]
    ).reset_index(drop=True)
    lkp = df_train.set_index(["review_id", "aspect", "sentiment"])["text_clean"].to_dict()
    smp = df_aug.sample(n=min(5, len(df_aug)), random_state=SEED)
    examples = [
        {
            "method": method,
            "review_id": r["review_id"],
            "aspect": r["aspect"],
            "label": r["sentiment"],
            "original_text": lkp.get((r["review_id"], r["aspect"], r["sentiment"]), ""),
            "augmented_text": r["text_clean"],
            "input_text_aug": r["input_text"],
            "check_status": "belum diperiksa",
        }
        for _, r in smp.iterrows()
    ]
    return comb, examples


NLLB_MODEL_ID = "facebook/nllb-200-distilled-600M"
NLLB_LANG_MAP = {"jp": "jpn_Jpan", "ru": "rus_Cyrl"}
BT_FAILURES = []
_nllb_cache = {}


def _nllb_translate_batch(texts: list, src_code: str, tgt_code: str, batch_size: int = 32) -> list:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    if "model" not in _nllb_cache:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if dev.type == "cuda" else torch.float32
        print(f"  Memuat {NLLB_MODEL_ID} ke {dev} ({dtype})...")
        tok = AutoTokenizer.from_pretrained(NLLB_MODEL_ID)
        mdl = AutoModelForSeq2SeqLM.from_pretrained(NLLB_MODEL_ID, torch_dtype=dtype).to(dev)
        mdl.eval()
        _nllb_cache["model"] = (tok, mdl, dev)
    tok, mdl, dev = _nllb_cache["model"]
    tok.src_lang = src_code
    forced_bos = tok.convert_tokens_to_ids(tgt_code)
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=128)
        enc = {k: v.to(dev) for k, v in enc.items()}
        with torch.no_grad():
            gen = mdl.generate(**enc, forced_bos_token_id=forced_bos, max_new_tokens=110, num_beams=1)
        out.extend([t.strip() for t in tok.batch_decode(gen, skip_special_tokens=True)])
    return out


def back_translate_nllb(df_target: pd.DataFrame, route: str, cache_path: Path) -> tuple:
    method = f"BT_{route.upper()}"
    if cache_path.is_file() and not FORCE_RETRAIN:
        df_syn = pd.read_csv(cache_path)
        print(f"  [{method}] cache dimuat dari {cache_path} ({len(df_syn):,} baris sintetis)")
    else:
        uniq = list(dict.fromkeys(df_target["text_clean"].tolist()))
        pivot = NLLB_LANG_MAP[route]
        mid = _nllb_translate_batch(uniq, "ind_Latn", pivot, batch_size=32)
        back = _nllb_translate_batch(mid, pivot, "ind_Latn", batch_size=32)
        mapping = {}
        for orig, trans in zip(uniq, back):
            o_c, t_c = orig.strip(), (trans or "").strip()
            if not t_c or t_c.lower() == o_c.lower():
                BT_FAILURES.append({"text": orig, "lang": route, "reason": "identical_or_empty"})
                continue
            ratio = len(t_c.split()) / max(1, len(o_c.split()))
            if ratio < 0.35 or ratio > 2.5:
                BT_FAILURES.append({"text": orig, "lang": route, "reason": f"length_ratio={ratio:.2f}"})
                continue
            if any(w in NEGATION_WORDS for w in o_c.lower().split()) and not any(w in NEGATION_WORDS for w in t_c.lower().split()):
                BT_FAILURES.append({"text": orig, "lang": route, "reason": "negation_lost"})
                continue
            mapping[orig] = t_c
        rows = []
        for _, r in df_target.iterrows():
            if r["text_clean"] in mapping:
                nr = r.copy()
                nr["text_clean"] = mapping[r["text_clean"]]
                nr["input_text"] = make_input_text(r["aspect"], nr["text_clean"])
                nr["is_augmented"] = True
                rows.append(nr)
        df_syn = pd.DataFrame(rows)
        if not df_syn.empty:
            df_syn.to_csv(cache_path, index=False)
            print(f"  [{method}] disimpan ke {cache_path} ({len(df_syn):,} baris sintetis)")
    base = df_train_orig.copy()
    base["is_augmented"] = False
    comb = pd.concat([base, df_syn], ignore_index=True).drop_duplicates(
        subset=["text_clean", "aspect", "sentiment"]
    ).reset_index(drop=True) if not df_syn.empty else base
    lkp = df_target.set_index(["review_id", "aspect", "sentiment"])["text_clean"].to_dict()
    smp = df_syn.sample(n=min(5, len(df_syn)), random_state=SEED) if len(df_syn) else pd.DataFrame()
    examples = [
        {
            "method": method,
            "review_id": r["review_id"],
            "aspect": r["aspect"],
            "label": r["sentiment"],
            "original_text": lkp.get((r["review_id"], r["aspect"], r["sentiment"]), ""),
            "augmented_text": r["text_clean"],
            "input_text_aug": r["input_text"],
            "check_status": "belum diperiksa",
        }
        for _, r in smp.iterrows()
    ]
    return comb, examples


# ── Bangun 5 kondisi training ────────────────────────────────────────────────
train_vocab = build_vocab_eda(df_train_orig)
_target_bt = df_train_orig[df_train_orig["sentiment"].isin(TARGET_CLASSES)].copy()

aug_conditions = {"Original": df_train_orig.copy()}
aug_examples = []

df_sem, ex_sem = apply_eda(df_train_orig, eda_semantic_replacement, "EDA_Semantic")
aug_conditions["EDA_Semantic"] = df_sem
aug_examples.extend(ex_sem)

df_ins, ex_ins = apply_eda(
    df_train_orig,
    lambda t, rng: eda_random_insertion(t, train_vocab, rng, n=1),
    "EDA_Insertion",
)
aug_conditions["EDA_Insertion"] = df_ins
aug_examples.extend(ex_ins)

df_btjp, ex_btjp = back_translate_nllb(_target_bt, "jp", BT_JP_CACHE)
aug_conditions["BT_JP"] = df_btjp
aug_examples.extend(ex_btjp)

df_btru, ex_btru = back_translate_nllb(_target_bt, "ru", BT_RU_CACHE)
aug_conditions["BT_RU"] = df_btru
aug_examples.extend(ex_btru)

if _nllb_cache:
    _nllb_cache.clear()
    if TORCH_OK and torch.cuda.is_available():
        torch.cuda.empty_cache()

if BT_FAILURES:
    BT_FAIL_PATH.write_text(json.dumps(BT_FAILURES, ensure_ascii=False, indent=2), encoding="utf-8")

print("\nRingkasan Ukuran Data Training per Kondisi:")
for name, d in aug_conditions.items():
    print(f"  {name:15s}: {len(d):,} baris train (tambahan: {len(d) - len(df_train_orig):,})")
"""))

# ===========================================================================
# BAB 6.1 — DECISION TREE (E01–E15)
# ===========================================================================
cells.append(md("""
## 6. Pemodelan dan Eksperimen (`E01–E32`)

### 6.1 Classical Machine Learning — Decision Tree (`E01–E15`)
Tiga representasi fitur (`BoW`, `N-gram (1–2)`, `TF-IDF`) dievaluasi pada lima kondisi data training. Vectorizer di-*fit* **hanya** pada data training masing-masing kondisi; pemilihan hyperparameter (`max_depth`, `min_samples_split`, `class_weight`) dilakukan pada *validation set*.
"""))

cells.append(code(r"""
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.tree import DecisionTreeClassifier

dt_ckpt_path = CKPT_DIR / "results_dt.json"
results_dt = []

if dt_ckpt_path.is_file() and not FORCE_RETRAIN:
    results_dt = json.loads(dt_ckpt_path.read_text(encoding="utf-8"))
    print(f"Decision Tree: dimuat dari checkpoint ({len(results_dt)} eksperimen).")
else:
    representations = [
        ("BoW", CountVectorizer, {"max_features": 20000}),
        ("Ngram", CountVectorizer, {"ngram_range": (1, 2), "max_features": 30000}),
        ("TF-IDF", TfidfVectorizer, {"max_features": 20000, "sublinear_tf": True}),
    ]
    hp_grid = list(itertools.product([20, 50, None], [5, 10], [None, "balanced"]))
    X_val_base, y_val = df_val["input_text"].values, df_val["sentiment"].values
    X_te_base, y_te = df_test["input_text"].values, df_test["sentiment"].values
    exp_id = 1
    for aug_name, df_tr in aug_conditions.items():
        for rep_name, VecCls, vec_kw in representations:
            vec = VecCls(**vec_kw)
            X_tr = vec.fit_transform(df_tr["input_text"].values)
            X_va = vec.transform(X_val_base)
            X_te = vec.transform(X_te_base)
            best_vf1, best_hp, best_clf = -1.0, None, None
            for md_, mss, cw in hp_grid:
                clf = DecisionTreeClassifier(
                    max_depth=md_, min_samples_split=mss, class_weight=cw, random_state=SEED
                )
                clf.fit(X_tr, df_tr["sentiment"].values)
                vf1 = f1_score(y_val, clf.predict(X_va), average="macro", labels=LABEL_ORDER)
                if vf1 > best_vf1:
                    best_vf1, best_hp, best_clf = vf1, (md_, mss, cw), clf
            yp = best_clf.predict(X_te)
            f1pp = f1_score(y_te, yp, average=None, labels=LABEL_ORDER)
            results_dt.append({
                "experiment_id": f"E{exp_id:02d}",
                "keluarga": "Classical",
                "model": "DecisionTree",
                "representasi": rep_name,
                "augmentasi": aug_name,
                "hyperparameters": json.dumps({"max_depth": best_hp[0], "min_samples_split": best_hp[1], "class_weight": best_hp[2]}),
                "train_size_before_aug": len(df_train_orig),
                "train_size_after_aug": len(df_tr),
                "val_size": len(df_val),
                "test_size": len(df_test),
                "seed": SEED,
                "accuracy": round(float(accuracy_score(y_te, yp)), 4),
                "macro_f1": round(float(f1_score(y_te, yp, average="macro", labels=LABEL_ORDER)), 4),
                "weighted_f1": round(float(f1_score(y_te, yp, average="weighted", labels=LABEL_ORDER)), 4),
                "f1_positive": round(float(f1pp[0]), 4),
                "f1_neutral": round(float(f1pp[1]), 4),
                "f1_negative": round(float(f1pp[2]), 4),
                "f1_others": round(float(f1pp[3]), 4),
                "delta_macro_f1": None,
                "notes": "",
            })
            exp_id += 1
    dt_ckpt_path.write_text(json.dumps(results_dt, indent=2), encoding="utf-8")
    print(f"Decision Tree: selesai & disimpan ({len(results_dt)} eksperimen).")

best_dt = max(results_dt, key=lambda r: r["macro_f1"])
print(f"Terbaik DT: {best_dt['experiment_id']} ({best_dt['representasi']} | {best_dt['augmentasi']}) -> acc={best_dt['accuracy']:.4f}, macro-F1={best_dt['macro_f1']:.4f}")
"""))

# ===========================================================================
# BAB 6.2 — BiLSTM (E16–E20)
# ===========================================================================
cells.append(md("""
### 6.2 Deep Learning — BiLSTM (`E16–E20`)
Arsitektur dua lapis *Bidirectional LSTM* dengan *mean pooling*, *dropout*, dan *linear classification head*. Tiga konfigurasi kapasitas (`Cfg-A`, `Cfg-B`, `Cfg-C`) dibandingkan melalui *validation Macro-F1* dengan *early stopping* (`patience=3`).
"""))

cells.append(code(r"""
lstm_ckpt_path = CKPT_DIR / "results_bilstm.json"
results_bilstm = []

if lstm_ckpt_path.is_file() and not FORCE_RETRAIN:
    results_bilstm = json.loads(lstm_ckpt_path.read_text(encoding="utf-8"))
    print(f"BiLSTM: dimuat dari checkpoint ({len(results_bilstm)} eksperimen).")
elif TORCH_OK:
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset

    class ABSADs(Dataset):
        def __init__(self, X, y):
            self.X, self.y = X, torch.tensor(y, dtype=torch.long)
        def __len__(self): return len(self.X)
        def __getitem__(self, i): return self.X[i], self.y[i]

    class BiLSTMNet(nn.Module):
        def __init__(self, vsz, edim, hdim, ncls, drop):
            super().__init__()
            self.emb = nn.Embedding(vsz, edim, padding_idx=0)
            self.lstm = nn.LSTM(edim, hdim, batch_first=True, bidirectional=True, num_layers=2, dropout=drop)
            self.drop = nn.Dropout(drop)
            self.fc = nn.Linear(hdim * 2, ncls)
        def forward(self, x):
            out, _ = self.lstm(self.emb(x))
            return self.fc(self.drop(out.mean(dim=1)))

    def encode_bilstm(texts, vocab, max_len=120):
        rows = []
        for t in texts:
            ids = [vocab.get(w, 1) for w in t.split()[:max_len]]
            ids += [0] * (max_len - len(ids))
            rows.append(ids)
        return torch.tensor(rows, dtype=torch.long)

    cfgs = [
        {"emb_dim": 64, "hidden_dim": 64, "dropout": 0.3, "name": "Cfg-A"},
        {"emb_dim": 128, "hidden_dim": 128, "dropout": 0.3, "name": "Cfg-B"},
        {"emb_dim": 128, "hidden_dim": 256, "dropout": 0.4, "name": "Cfg-C"},
    ]
    y_val_ids = [LABEL2ID[s] for s in df_val["sentiment"].values]
    y_te_ids = [LABEL2ID[s] for s in df_test["sentiment"].values]
    dev_t = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for eid_n, (aug_name, df_tr) in enumerate(aug_conditions.items(), start=16):
        cnt = Counter(w for t in df_tr["input_text"].values for w in t.split())
        vocab = {"<PAD>": 0, "<UNK>": 1}
        for w, c in cnt.items():
            if c >= 2:
                vocab[w] = len(vocab)
        dl_tr = DataLoader(ABSADs(encode_bilstm(df_tr["input_text"].values, vocab), [LABEL2ID[s] for s in df_tr["sentiment"].values]), batch_size=32, shuffle=True)
        dl_va = DataLoader(ABSADs(encode_bilstm(df_val["input_text"].values, vocab), y_val_ids), batch_size=64)
        dl_te = DataLoader(ABSADs(encode_bilstm(df_test["input_text"].values, vocab), y_te_ids), batch_size=64)
        best_cf1, best_cnm, best_tp = -1.0, None, None
        for cfg in cfgs:
            torch.manual_seed(SEED)
            mdl = BiLSTMNet(len(vocab), cfg["emb_dim"], cfg["hidden_dim"], len(LABEL_ORDER), cfg["dropout"]).to(dev_t)
            opt = torch.optim.Adam(mdl.parameters(), lr=1e-3)
            crit = nn.CrossEntropyLoss()
            bvf1, pat, bst = -1.0, 0, None
            for _ in range(20):
                mdl.train()
                for xb, yb in dl_tr:
                    xb, yb = xb.to(dev_t), yb.to(dev_t)
                    opt.zero_grad(); crit(mdl(xb), yb).backward(); opt.step()
                mdl.eval(); vp = []
                with torch.no_grad():
                    for xb, _ in dl_va: vp.extend(mdl(xb.to(dev_t)).argmax(1).cpu().tolist())
                vf1 = f1_score(y_val_ids, vp, average="macro")
                if vf1 > bvf1:
                    bvf1, pat, bst = vf1, 0, {k: v.cpu().clone() for k, v in mdl.state_dict().items()}
                else:
                    pat += 1
                    if pat >= 3: break
            if bvf1 > best_cf1:
                best_cf1, best_cnm = bvf1, cfg["name"]
                mdl.load_state_dict(bst); mdl.to(dev_t).eval()
                tp = []
                with torch.no_grad():
                    for xb, _ in dl_te: tp.extend(mdl(xb.to(dev_t)).argmax(1).cpu().tolist())
                best_tp = tp
        f1pp = f1_score(y_te_ids, best_tp, average=None, labels=[0, 1, 2, 3])
        results_bilstm.append({
            "experiment_id": f"E{eid_n:02d}",
            "keluarga": "Deep Learning",
            "model": "BiLSTM",
            "representasi": "Embedding",
            "augmentasi": aug_name,
            "hyperparameters": json.dumps({"config": best_cnm, "max_len": 120, "batch_size": 32, "lr": 1e-3}),
            "train_size_before_aug": len(df_train_orig),
            "train_size_after_aug": len(df_tr),
            "val_size": len(df_val),
            "test_size": len(df_test),
            "seed": SEED,
            "accuracy": round(float(accuracy_score(y_te_ids, best_tp)), 4),
            "macro_f1": round(float(f1_score(y_te_ids, best_tp, average="macro")), 4),
            "weighted_f1": round(float(f1_score(y_te_ids, best_tp, average="weighted")), 4),
            "f1_positive": round(float(f1pp[0]), 4),
            "f1_neutral": round(float(f1pp[1]), 4),
            "f1_negative": round(float(f1pp[2]), 4),
            "f1_others": round(float(f1pp[3]), 4),
            "delta_macro_f1": None,
            "notes": f"best_config={best_cnm}",
        })
    lstm_ckpt_path.write_text(json.dumps(results_bilstm, indent=2), encoding="utf-8")
    print(f"BiLSTM: selesai & disimpan ({len(results_bilstm)} eksperimen).")

if results_bilstm:
    best_lstm = max(results_bilstm, key=lambda r: r["macro_f1"])
    print(f"Terbaik BiLSTM: {best_lstm['experiment_id']} ({best_lstm['augmentasi']}) -> acc={best_lstm['accuracy']:.4f}, macro-F1={best_lstm['macro_f1']:.4f}")
"""))

# ===========================================================================
# BAB 6.3 — INDOBERTWEET FULL FT (E21–E25)
# ===========================================================================
cells.append(md("""
### 6.3 Transfer Learning — IndoBERTweet Full Fine-Tuning (`E21–E25`, `max_length=128`)
*Baseline* *Transfer Learning* menggunakan `indolem/indobertweet-base-uncased` dengan panjang urutan maksimum `128`, `batch_size=16`, `lr=2e-5`, `weight_decay=0.01`, dan maksimum `4` epoch pada lima kondisi data training.
"""))

cells.append(code(r"""
bert_ckpt_path = CKPT_DIR / "results_bert.json"
results_bert = []

if bert_ckpt_path.is_file() and not FORCE_RETRAIN:
    results_bert = json.loads(bert_ckpt_path.read_text(encoding="utf-8"))
    print(f"IndoBERTweet Full FT (E21–E25): dimuat dari checkpoint ({len(results_bert)} eksperimen).")
elif TORCH_OK:
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    tok_bert = AutoTokenizer.from_pretrained(BERT_MODEL_NAME)

    class BERTSeqDs(Dataset):
        def __init__(self, texts, labels, tok, maxlen):
            self.enc = tok(list(texts), padding="max_length", truncation=True, max_length=maxlen, return_tensors="pt")
            self.labels = torch.tensor(labels, dtype=torch.long)
        def __len__(self): return len(self.labels)
        def __getitem__(self, i): return {k: v[i] for k, v in self.enc.items()}, self.labels[i]

    y_val_ids = [LABEL2ID[s] for s in df_val["sentiment"].values]
    y_te_ids = [LABEL2ID[s] for s in df_test["sentiment"].values]
    dl_va = DataLoader(BERTSeqDs(df_val["input_text"].values, y_val_ids, tok_bert, 128), batch_size=64)
    dl_te = DataLoader(BERTSeqDs(df_test["input_text"].values, y_te_ids, tok_bert, 128), batch_size=64)
    dev_t = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for eid_n, (aug_name, df_tr) in enumerate(aug_conditions.items(), start=21):
        pt_p = CKPT_DIR / f"bert_{aug_name}.pt"
        if pt_p.is_file() and not FORCE_RETRAIN:
            ck = torch.load(pt_p, map_location="cpu", weights_only=False)
            tp = ck["test_preds"]
        else:
            torch.manual_seed(SEED)
            dl_tr = DataLoader(BERTSeqDs(df_tr["input_text"].values, [LABEL2ID[s] for s in df_tr["sentiment"].values], tok_bert, 128), batch_size=16, shuffle=True)
            mdl = AutoModelForSequenceClassification.from_pretrained(BERT_MODEL_NAME, num_labels=4, id2label=ID2LABEL, label2id=LABEL2ID).to(dev_t)
            opt = torch.optim.AdamW(mdl.parameters(), lr=2e-5, weight_decay=0.01)
            total_s = len(dl_tr) * 4
            sch = get_linear_schedule_with_warmup(opt, int(0.1 * total_s), total_s)
            bvf1, pat, bst = -1.0, 0, None
            for ep in range(4):
                mdl.train()
                for b, y in dl_tr:
                    b = {k: v.to(dev_t) for k, v in b.items()}; y = y.to(dev_t)
                    opt.zero_grad(); mdl(**b, labels=y).loss.backward()
                    torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                    opt.step(); sch.step()
                mdl.eval(); vp = []
                with torch.no_grad():
                    for b, _ in dl_va:
                        vp.extend(mdl(**{k: v.to(dev_t) for k, v in b.items()}).logits.argmax(1).cpu().tolist())
                vf1 = f1_score(y_val_ids, vp, average="macro")
                if vf1 > bvf1:
                    bvf1, pat, bst = vf1, 0, {k: v.cpu().clone() for k, v in mdl.state_dict().items()}
                else:
                    pat += 1
                    if pat >= 2: break
            mdl.load_state_dict(bst); mdl.to(dev_t).eval(); tp = []
            with torch.no_grad():
                for b, _ in dl_te:
                    tp.extend(mdl(**{k: v.to(dev_t) for k, v in b.items()}).logits.argmax(1).cpu().tolist())
            torch.save({"test_preds": tp, "best_val_f1": bvf1, "aug_name": aug_name, "seed": SEED}, pt_p)
            del mdl; gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()

        f1pp = f1_score(y_te_ids, tp, average=None, labels=[0, 1, 2, 3])
        results_bert.append({
            "experiment_id": f"E{eid_n:02d}",
            "keluarga": "Transfer Learning",
            "model": "IndoBERTweet",
            "representasi": "BERT Tokenizer",
            "augmentasi": aug_name,
            "hyperparameters": json.dumps({"checkpoint": BERT_MODEL_NAME, "max_len": 128, "batch_size": 16, "lr": 2e-5, "epochs_max": 4}),
            "train_size_before_aug": len(df_train_orig),
            "train_size_after_aug": len(df_tr),
            "val_size": len(df_val),
            "test_size": len(df_test),
            "seed": SEED,
            "accuracy": round(float(accuracy_score(y_te_ids, tp)), 4),
            "macro_f1": round(float(f1_score(y_te_ids, tp, average="macro")), 4),
            "weighted_f1": round(float(f1_score(y_te_ids, tp, average="weighted")), 4),
            "f1_positive": round(float(f1pp[0]), 4),
            "f1_neutral": round(float(f1pp[1]), 4),
            "f1_negative": round(float(f1pp[2]), 4),
            "f1_others": round(float(f1pp[3]), 4),
            "delta_macro_f1": None,
            "notes": "",
        })
    bert_ckpt_path.write_text(json.dumps(results_bert, indent=2), encoding="utf-8")

if results_bert:
    best_bert = max(results_bert, key=lambda r: r["macro_f1"])
    print(f"Terbaik Full FT (E21–E25): {best_bert['experiment_id']} ({best_bert['augmentasi']}) -> acc={best_bert['accuracy']:.4f}, macro-F1={best_bert['macro_f1']:.4f}")
"""))

# ===========================================================================
# BAB 6.4 — INDOBERTWEET + LoRA BASELINE (E26–E30)
# ===========================================================================
cells.append(md("""
### 6.4 Transfer Learning Efisien — IndoBERTweet + LoRA (`E26–E30`, `max_length=128`)
Adaptasi *Low-Rank Adaptation* (`PEFT`) menggunakan `r=8`, `lora_alpha=16`, `lora_dropout=0.1`, `target_modules=["query", "value"]`, dan `modules_to_save=["classifier"]` (`297.988` parameter *trainable* = **0,27%** dari 110,86M parameter; ukuran adapter `1,14 MiB`). Setelah *tuning* *learning rate* (`2e-5 -> 2e-4 -> 5e-4`), konfigurasi `lr=5e-4` dan `8` epoch dipilih untuk `E26–E30`.
"""))

cells.append(code(r"""
results_lora = []
lora_summary_path = LORA_FINAL_DIR / "results_lora.json"

if lora_summary_path.is_file() and not FORCE_RETRAIN:
    results_lora = json.loads(lora_summary_path.read_text(encoding="utf-8"))
    print(f"IndoBERTweet + LoRA (E26–E30): dimuat dari {lora_summary_path} ({len(results_lora)} eksperimen).")
else:
    for eid_n, aug_name in enumerate(aug_conditions.keys(), start=26):
        rp = LORA_FINAL_DIR / f"E{eid_n:02d}" / "results.json"
        if rp.is_file():
            results_lora.append(json.loads(rp.read_text(encoding="utf-8"))["result"])
    if results_lora:
        print(f"IndoBERTweet + LoRA (E26–E30): dimuat {len(results_lora)} hasil individual.")
    else:
        print("Belum ada hasil E26–E30 tersimpan; lewati atau jalankan ulang pelatihan LoRA baseline.")

for r in results_lora:
    print(f"  {r['experiment_id']} | {r['augmentasi']:14s} | acc={r['accuracy']:.4f} | macro-F1={r['macro_f1']:.4f} | ep={r.get('best_epoch')}/{r.get('epochs_run')}")
"""))

# ===========================================================================
# BAB 6.5 — STUDI OPTIMASI FULL FINE-TUNING (E31)
# ===========================================================================
cells.append(md("""
### 6.5 Studi Optimasi Full Fine-Tuning (`E31` — `max_length=256` & Uji Relabeling)
Berdasarkan audit pemotongan token (`7,72%` baris terpotong pada `max_length=128` vs hanya `0,69%` pada `max_length=256`), dilakukan tiga trial validasi Full Fine-Tuning:
- `BERT_Trial_01`: Data `Original`, `max_length=256`, `6` epoch → Val Macro-F1 `0,7410`
- `BERT_Trial_02`: Relabeling parsial *train-only*, `max_length=256`, `6` epoch → Val Macro-F1 `0,7345` *(lebih rendah)*
- `BERT_Trial_03`: Data `Original`, `max_length=256`, `8` epoch (*best epoch 7*) → Val Macro-F1 **`0,7575`** *(terpilih)*

Evaluasi akhir **`E31`** (`BERT_Trial_03`) pada *test set* menghasilkan **Accuracy `80,49%`** dan **Macro-F1 `75,45%`**.
"""))

cells.append(code(r"""
e31_path = OPT_DIR / "E31_BERT_final_results.json"
result_e31 = None

if e31_path.is_file():
    e31_data = json.loads(e31_path.read_text(encoding="utf-8"))
    r31 = e31_data["result"]
    cfg31 = e31_data.get("selected_config", {})
    yt31, yp31 = e31_data["y_true"], e31_data["y_pred"]
    f1pp31 = f1_score(yt31, yp31, average=None, labels=[0, 1, 2, 3])
    result_e31 = {
        "experiment_id": "E31",
        "keluarga": "Transfer Learning (Optimized)",
        "model": "IndoBERTweet Optimized",
        "representasi": "BERT Tokenizer",
        "augmentasi": "Original",
        "hyperparameters": json.dumps(cfg31),
        "train_size_before_aug": len(df_train_orig),
        "train_size_after_aug": len(df_train_orig),
        "val_size": len(df_val),
        "test_size": len(df_test),
        "seed": cfg31.get("seed", SEED),
        "accuracy": round(float(r31["accuracy"]), 4),
        "macro_f1": round(float(r31["macro_f1"]), 4),
        "weighted_f1": round(float(r31["weighted_f1"]), 4),
        "f1_positive": round(float(f1pp31[0]), 4),
        "f1_neutral": round(float(f1pp31[1]), 4),
        "f1_negative": round(float(f1pp31[2]), 4),
        "f1_others": round(float(f1pp31[3]), 4),
        "delta_macro_f1": None,
        "notes": f"selected_trial={r31.get('selected_trial', 'BERT_Trial_03')}",
    }
    print(f"E31 dimuat dari {e31_path}: acc={result_e31['accuracy']:.4f}, macro-F1={result_e31['macro_f1']:.4f}")
    # Tampilkan ringkasan BERT_Trial_01–03
    for tn in ["BERT_Trial_01", "BERT_Trial_02", "BERT_Trial_03"]:
        tp = OPT_DIR / tn / "results.json"
        if tp.is_file():
            tr = json.loads(tp.read_text(encoding="utf-8"))["result"]
            print(f"  {tr['trial_id']:14s} | {tr['condition']:8s} | max_len={tr['max_length']} | ep={tr['best_epoch']}/{tr['epochs']} | val_acc={tr['accuracy']:.4f} | val_mf1={tr['macro_f1']:.4f}")
else:
    print("E31_BERT_final_results.json tidak ditemukan; jalankan Full FT max_length=256 jika diperlukan.")
"""))

# ===========================================================================
# BAB 6.6 — PENINGKATAN PERFORMA MODEL BERBASIS LoRA / RS-LoRA (E32)
# ===========================================================================
cells.append(md("""
### 6.6 Evaluasi ulang LoRA E32 dengan FP32

Output run sebelumnya memperlihatkan collapse satu kelas pada ketiga trial. Run ini memakai standard LoRA (`use_rslora=False`, alpha/r=2), FP32, warmup 0.1, scheduler linear, batch 16, panjang 256, 10 epoch dan patience 3. Tujuannya mengevaluasi stabilitas serta target accuracy 80%; pencapaian target harus diukur setelah pelatihan.

| Trial | Rank / alpha | Target | Learning rate |
|---|---|---|---|
| A | 8 / 16 | query, value | 5e-4 |
| B | 16 / 32 | query, key, value | 2.5e-4 |
| C | 16 / 32 | query, key, value, dense pada encoder saja | 1e-4 |

Semua trial memakai dropout 0.1, weight decay 0.01, tanpa label smoothing. Trial A mengadopsi rank dan target E26, tetapi perubahan panjang konteks, jadwal pelatihan, dan jumlah epoch membuatnya bukan ablasi satu variabel yang ketat. Perubahan antartial juga mencakup lebih dari satu faktor, sehingga hasilnya merupakan perbandingan konfigurasi.

Checkpoint protokol lama otomatis diabaikan. Pemilihan checkpoint hanya memakai validation Macro-F1 dan accuracy sebagai pemecah seri. Promosi memerlukan validation Macro-F1 >= 0.65. Test hanya dievaluasi sekali pada checkpoint terpilih, tanpa dipakai untuk menyetel konfigurasi atau menentukan promosi. Jika seluruh trial gagal melewati batas, sel berhenti sebelum evaluasi test dan ekspor final. Riwayat, distribusi prediksi validation, dan alasan berhenti tersimpan di `E32_runs/<run_id>/`. Nilai loss/gradien/logits yang tidak finite serta prediksi satu kelas menghentikan trial. Versi final sebelumnya diarsipkan saat promosi berhasil.

Untuk rerun di Colab T4, biarkan `FORCE_RETRAIN=False` dan `FORCE_RETRAIN_E32=False`. Cache E32 lama tetap ditolak otomatis oleh versi protokol. Set `FORCE_RETRAIN_E32=True` hanya untuk mengulang protokol baru yang sudah valid.

"""))

cells.append(code(r"""
import math
from datetime import datetime, timezone
from uuid import uuid4

E32_PROTOCOL = "standard-lora-fp32-linear-v2"
E32_MIN_VAL_F1 = 0.65
e32_dir = LORA_FINAL_DIR / "E32"

def e32_cache_is_eligible(payload, directory):
    result = payload.get("result", {})
    score = result.get("best_val_f1", -1.0)
    return (
        payload.get("protocol_version") == E32_PROTOCOL
        and payload.get("promotion_status") == "validated"
        and isinstance(score, (float, int))
        and math.isfinite(score)
        and score >= E32_MIN_VAL_F1
        and (directory / "adapter_config.json").is_file()
        and any((directory / name).is_file() for name in
                ("adapter_model.safetensors", "adapter_model.bin"))
    )
e32_result_path = e32_dir / "results.json"
result_e32 = None
e32_saved_payload = None

if e32_result_path.is_file() and not FORCE_RETRAIN and not FORCE_RETRAIN_E32:
    try:
        candidate = json.loads(e32_result_path.read_text(encoding="utf-8"))
        if e32_cache_is_eligible(candidate, e32_dir):
            e32_saved_payload = candidate
            result_e32 = candidate["result"]
            print(f"E32 valid dimuat dari checkpoint: {e32_result_path}")
        else:
            print("Checkpoint E32 lama/tidak memenuhi protokol diabaikan. E32 akan dilatih ulang.")
    except (ValueError, TypeError, AttributeError) as exc:
        print(f"Checkpoint E32 tidak dapat digunakan: {exc}. Melatih ulang.")

if result_e32 is None and not TORCH_OK:
    raise RuntimeError("PyTorch belum tersedia. Jalankan sel instalasi sebelum E32.")

if result_e32 is None and TORCH_OK:
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    from tqdm.auto import tqdm
    from transformers import (
        AutoConfig,
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
        set_seed,
    )
    from peft import LoraConfig, TaskType, get_peft_model

    if DEVICE_KIND == "cpu":
        print("PERINGATAN: E32 dijalankan di CPU. Disarankan gunakan Google Colab GPU T4 atau TPU.")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    run_dir = LORA_ROOT / "E32_runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    E32_MAX_LEN = 256
    E32_BS = 16
    E32_EVAL_BS = 64
    E32_WARMUP = 0.1
    E32_PATIENCE = 3

    E32_TRIALS = [{'trial_name': 'E32_Trial_A', 'r': 8, 'lora_alpha': 16, 'use_rslora': False, 'lora_dropout': 0.1, 'target_modules': ['query', 'value'], 'exclude_pooler': False, 'lr': 0.0005, 'weight_decay': 0.01, 'label_smoothing': 0.0, 'epochs': 10}, {'trial_name': 'E32_Trial_B', 'r': 16, 'lora_alpha': 32, 'use_rslora': False, 'lora_dropout': 0.1, 'target_modules': ['query', 'key', 'value'], 'exclude_pooler': False, 'lr': 0.00025, 'weight_decay': 0.01, 'label_smoothing': 0.0, 'epochs': 10}, {'trial_name': 'E32_Trial_C', 'r': 16, 'lora_alpha': 32, 'use_rslora': False, 'lora_dropout': 0.1, 'target_modules': ['query', 'key', 'value', 'dense'], 'exclude_pooler': True, 'lr': 0.0001, 'weight_decay': 0.01, 'label_smoothing': 0.0, 'epochs': 10}]

    e32_tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_NAME)

    class E32Dataset(Dataset):
        def __init__(self, df: pd.DataFrame):
            self.enc = e32_tokenizer(
                df["input_text"].tolist(),
                padding="max_length",
                truncation=True,
                max_length=E32_MAX_LEN,
                return_tensors="pt",
            )
            self.labels = torch.tensor(
                df["sentiment"].map(LABEL2ID).tolist(),
                dtype=torch.long,
            )
        def __len__(self):
            return len(self.labels)
        def __getitem__(self, idx):
            item = {k: v[idx] for k, v in self.enc.items()}
            item["labels"] = self.labels[idx]
            return item

    ds_tr_32 = E32Dataset(df_train_orig)
    ds_va_32 = E32Dataset(df_val)
    ds_te_32 = E32Dataset(df_test)

    dl_tr_32 = DataLoader(ds_tr_32, batch_size=E32_BS, shuffle=True)
    dl_va_32 = DataLoader(ds_va_32, batch_size=E32_EVAL_BS, shuffle=False)
    dl_te_32 = DataLoader(ds_te_32, batch_size=E32_EVAL_BS, shuffle=False)

    use_xla = (DEVICE_KIND == "tpu")
    if use_xla:
        import torch_xla.core.xla_model as xm  # type: ignore

    @torch.no_grad()
    def eval_e32(model, loader):
        model.eval()
        y_t, y_p = [], []
        for batch in loader:
            labels = batch["labels"].to(DEVICE)
            inputs = {k: v.to(DEVICE) for k, v in batch.items() if k != "labels"}
            logits = model(**inputs).logits
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Non-finite evaluation logits")
            preds = logits.argmax(dim=-1)
            y_t.extend(labels.cpu().tolist())
            y_p.extend(preds.cpu().tolist())
        return {
            "accuracy": float(accuracy_score(y_t, y_p)),
            "macro_f1": float(f1_score(y_t, y_p, average="macro", labels=[0, 1, 2, 3], zero_division=0)),
            "weighted_f1": float(f1_score(y_t, y_p, average="weighted", labels=[0, 1, 2, 3], zero_division=0)),
        }, y_t, y_p

    trial_records = []
    best_overall_score = (-1.0, -1.0)
    best_trial_info = None

    for tcfg in E32_TRIALS:
        print(
            f"\n=== Menjalankan {tcfg['trial_name']} "
            f"(r={tcfg['r']}, α={tcfg['lora_alpha']}, rslora={tcfg['use_rslora']}, "
            f"lr={tcfg['lr']}, wd={tcfg['weight_decay']}, ls={tcfg['label_smoothing']}, ep={tcfg['epochs']}) ==="
        )
        set_seed(SEED)
        base_cfg = AutoConfig.from_pretrained(BERT_MODEL_NAME)
        base_cfg.num_labels = len(LABEL_ORDER)
        base_cfg.id2label = ID2LABEL
        base_cfg.label2id = LABEL2ID

        base_mdl = AutoModelForSequenceClassification.from_pretrained(
            BERT_MODEL_NAME, config=base_cfg
        )
        targets = tcfg["target_modules"]
        if tcfg["exclude_pooler"]:
            targets = [name for name, module in base_mdl.named_modules()
                       if ".encoder.layer." in name and isinstance(module, nn.Linear)
                       and name.rsplit(".", 1)[-1] in targets]
            assert len(targets) == 72 and not any("pooler" in name for name in targets)
        peft_cfg = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            inference_mode=False,
            r=tcfg["r"],
            lora_alpha=tcfg["lora_alpha"],
            use_rslora=tcfg["use_rslora"],
            lora_dropout=tcfg["lora_dropout"],
            target_modules=targets,
            modules_to_save=["classifier"],
            bias="none",
        )
        mdl = get_peft_model(base_mdl, peft_cfg).float().to(DEVICE)
        trainable_p = sum(p.numel() for p in mdl.parameters() if p.requires_grad)
        total_p = sum(p.numel() for p in mdl.parameters())
        print(f"  Trainable params: {trainable_p:,} / {total_p:,} ({trainable_p / total_p * 100:.2f}%)")

        criterion = nn.CrossEntropyLoss(label_smoothing=tcfg["label_smoothing"])
        opt = torch.optim.AdamW(mdl.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
        total_steps = len(dl_tr_32) * tcfg["epochs"]
        warmup_steps = int(E32_WARMUP * total_steps)
        sched = get_linear_schedule_with_warmup(opt, warmup_steps, total_steps)
        assert all(p.dtype == torch.float32 for p in mdl.parameters() if p.requires_grad)
        print(f"  Standard LoRA scaling={tcfg['lora_alpha'] / tcfg['r']:.2f}; FP32; linear scheduler")

        t0 = time.perf_counter()
        best_val_f1, best_val_acc, best_ep, pat_cnt = -1.0, -1.0, 0, 0
        history = []
        stop_reason = "completed"
        trial_dir = run_dir / tcfg["trial_name"]
        trial_dir.mkdir(parents=True, exist_ok=True)

        for ep in range(1, tcfg["epochs"] + 1):
            mdl.train()
            running_loss = 0.0
            for batch in tqdm(dl_tr_32, desc=f"{tcfg['trial_name']} Ep {ep}/{tcfg['epochs']}", leave=False):
                labels = batch["labels"].to(DEVICE)
                inputs = {k: v.to(DEVICE) for k, v in batch.items() if k != "labels"}
                opt.zero_grad()
                logits = mdl(**inputs).logits
                loss = criterion(logits, labels)
                if not torch.isfinite(loss):
                    stop_reason = "non_finite_loss"
                    break
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                if not torch.isfinite(grad_norm):
                    stop_reason = "non_finite_gradient"
                    break
                if use_xla:
                    xm.optimizer_step(opt)
                else:
                    opt.step()
                sched.step()
                running_loss += float(loss.item())

            if stop_reason.startswith("non_finite"):
                print(f"  Trial dihentikan: {stop_reason}")
                break
            avg_loss = running_loss / max(1, len(dl_tr_32))
            try:
                vm, _, val_predictions = eval_e32(mdl, dl_va_32)
            except FloatingPointError:
                stop_reason = "non_finite_validation"
                break
            prediction_counts = [val_predictions.count(i) for i in range(len(LABEL_ORDER))]
            collapsed = len(set(val_predictions)) <= 1
            history.append({
                "epoch": ep,
                "train_loss": avg_loss,
                "val_accuracy": vm["accuracy"],
                "val_macro_f1": vm["macro_f1"],
                "val_weighted_f1": vm["weighted_f1"],
                "prediction_counts": prediction_counts,
                "collapsed": collapsed,
            })
            print(f"  Ep {ep:02d}/{tcfg['epochs']} | loss={avg_loss:.4f} | val_acc={vm['accuracy']:.4f} | val_mf1={vm['macro_f1']:.4f}")

            if collapsed:
                stop_reason = "single_class_collapse"
                print(f"  Trial dihentikan: {stop_reason}, distribusi={prediction_counts}")
                break
            if (vm["macro_f1"], vm["accuracy"]) > (best_val_f1, best_val_acc):
                best_val_f1, best_val_acc, best_ep, pat_cnt = vm["macro_f1"], vm["accuracy"], ep, 0
                mdl.save_pretrained(str(trial_dir))
                e32_tokenizer.save_pretrained(str(trial_dir))
            else:
                pat_cnt += 1
                if pat_cnt >= E32_PATIENCE:
                    print(f"  Early stopping pada epoch {ep}.")
                    break

        elapsed = time.perf_counter() - t0
        trial_records.append({
            "trial_name": tcfg["trial_name"],
            "config": tcfg,
            "resolved_target_modules": targets,
            "stop_reason": stop_reason,
            "protocol_version": E32_PROTOCOL,
            "best_val_f1": best_val_f1,
            "best_val_acc": best_val_acc,
            "best_epoch": best_ep,
            "epochs_run": len(history),
            "trainable_params": trainable_p,
            "total_params": total_p,
            "trainable_percentage": trainable_p / total_p * 100.0,
            "training_time_seconds": elapsed,
            "history": history,
            "trial_dir": str(trial_dir),
        })
        (trial_dir / "trial_summary.json").write_text(
            json.dumps(trial_records[-1], indent=2), encoding="utf-8"
        )
        if (best_val_f1, best_val_acc) > best_overall_score:
            best_overall_score = (best_val_f1, best_val_acc)
            best_trial_info = trial_records[-1]

        del mdl, base_mdl, opt, sched
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    (run_dir / "all_trials.json").write_text(json.dumps(trial_records, indent=2), encoding="utf-8")
    if best_trial_info is None or best_trial_info["best_val_f1"] < E32_MIN_VAL_F1:
        raise RuntimeError(
            f"Tidak ada checkpoint E32 dengan validation Macro-F1 >= {E32_MIN_VAL_F1:.2f}. "
            f"Hasil trial tersimpan di {run_dir}. Test set dan promosi E32 dilewati."
        )

    # Evaluate the selected validation checkpoint once on the held-out test set.
    print(f"\nTrial terbaik (berdasarkan validation): {best_trial_info['trial_name']} (val_mf1={best_trial_info['best_val_f1']:.4f}, val_acc={best_trial_info['best_val_acc']:.4f})")
    from peft import PeftModel
    staging_dir = run_dir / "validated_final"
    shutil.copytree(best_trial_info["trial_dir"], staging_dir)

    final_base_cfg = AutoConfig.from_pretrained(BERT_MODEL_NAME)
    final_base_cfg.num_labels = len(LABEL_ORDER)
    final_base_cfg.id2label = ID2LABEL
    final_base_cfg.label2id = LABEL2ID
    final_base = AutoModelForSequenceClassification.from_pretrained(BERT_MODEL_NAME, config=final_base_cfg)
    final_mdl = PeftModel.from_pretrained(final_base, str(staging_dir), is_trainable=False).float().to(DEVICE)

    test_metrics, y_true_32, y_pred_32 = eval_e32(final_mdl, dl_te_32)
    f1pp_32 = f1_score(y_true_32, y_pred_32, average=None, labels=[0, 1, 2, 3], zero_division=0)
    adapter_file = staging_dir / "adapter_model.safetensors"
    adapter_mib = (adapter_file.stat().st_size / (1024 ** 2)) if adapter_file.is_file() else 0.0
    tc = best_trial_info["config"]

    result_e32 = {
        "experiment_id": "E32",
        "evaluation_split": "test",
        "keluarga": "Transfer Learning (LoRA Optimized)",
        "model": "IndoBERTweet + LoRA Optimized",
        "representasi": "BERT Tokenizer",
        "augmentasi": "Original",
        "hyperparameters": {
            "rank": tc["r"],
            "alpha": tc["lora_alpha"],
            "use_rslora": tc["use_rslora"],
            "lora_dropout": tc["lora_dropout"],
            "target_modules": tc["target_modules"],
            "max_length": E32_MAX_LEN,
            "batch_size": E32_BS,
            "learning_rate": tc["lr"],
            "epochs": tc["epochs"],
            "weight_decay": tc["weight_decay"],
            "label_smoothing": tc["label_smoothing"],
            "warmup_ratio": E32_WARMUP,
            "scheduler": "linear",
            "precision": "float32",
            "exclude_pooler": tc["exclude_pooler"],
            "patience": E32_PATIENCE,
        },
        "train_size_before_aug": len(df_train_orig),
        "train_size_after_aug": len(df_train_orig),
        "val_size": len(df_val),
        "test_size": len(df_test),
        "seed": SEED,
        "accuracy": test_metrics["accuracy"],
        "macro_f1": test_metrics["macro_f1"],
        "weighted_f1": test_metrics["weighted_f1"],
        "f1_positive": float(f1pp_32[0]),
        "f1_neutral": float(f1pp_32[1]),
        "f1_negative": float(f1pp_32[2]),
        "f1_others": float(f1pp_32[3]),
        "delta_macro_f1": None,
        "notes": f"selected_trial={best_trial_info['trial_name']}",
        "best_epoch": best_trial_info["best_epoch"],
        "epochs_run": best_trial_info["epochs_run"],
        "best_val_f1": best_trial_info["best_val_f1"],
        "trainable_params": best_trial_info["trainable_params"],
        "total_params": best_trial_info["total_params"],
        "trainable_percentage": best_trial_info["trainable_percentage"],
        "training_time_seconds": best_trial_info["training_time_seconds"],
        "adapter_size_mib": adapter_mib,
    }
    e32_saved_payload = {
        "protocol_version": E32_PROTOCOL,
        "promotion_status": "validated",
        "run_id": run_id,
        "result": result_e32,
        "history": best_trial_info["history"],
        "all_trials": [
            {k: v for k, v in tr.items() if k != "history"} for tr in trial_records
        ],
        "label_order": LABEL_ORDER,
        "y_true": y_true_32,
        "y_pred": y_pred_32,
    }
    (staging_dir / "results.json").write_text(json.dumps(e32_saved_payload, indent=2), encoding="utf-8")
    assert e32_cache_is_eligible(e32_saved_payload, staging_dir)
    archive_dir = run_dir / "previous_final"
    if e32_dir.exists():
        shutil.move(str(e32_dir), str(archive_dir))
    try:
        shutil.move(str(staging_dir), str(e32_dir))
    except OSError:
        if archive_dir.exists() and not e32_dir.exists():
            shutil.move(str(archive_dir), str(e32_dir))
        raise

    # Daftarkan E32 ke model_registry.json agar langsung siap di Dashboard
    if REGISTRY_PATH.is_file():
        reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        reg = [r for r in reg if r.get("experiment_id") != "E32"]
        reg.append({
            "experiment_id": "E32",
            "keluarga": result_e32["keluarga"],
            "model": result_e32["model"],
            "representasi": result_e32["representasi"],
            "augmentasi": result_e32["augmentasi"],
            "model_path": "lora_results/final/E32",
            "benchmark_accuracy": result_e32["accuracy"],
            "benchmark_macro_f1": result_e32["macro_f1"],
            "benchmark_weighted_f1": result_e32["weighted_f1"],
            "deployment_accuracy": result_e32["accuracy"],
            "deployment_macro_f1": result_e32["macro_f1"],
            "deployment_weighted_f1": result_e32["weighted_f1"],
            "status": "READY",
            "prediction": None,
            "error": None,
            "prob_positive": None,
            "prob_neutral": None,
            "prob_negative": None,
            "prob_others": None,
        })
        registry_tmp = REGISTRY_PATH.with_name(REGISTRY_PATH.name + "." + run_id + ".tmp")
        registry_tmp.write_text(json.dumps(reg, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")
        registry_tmp.replace(REGISTRY_PATH)
        print(f"E32 terdaftar di {REGISTRY_PATH}")

    del final_mdl, final_base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# ── Ringkasan Peningkatan Performa E32 vs E26 & E31 ──────────────────────────
if result_e32 is not None:
    acc_32 = result_e32["accuracy"] * 100
    mf1_32 = result_e32["macro_f1"] * 100
    wf1_32 = result_e32["weighted_f1"] * 100
    print("\n" + "=" * 68)
    print("RINGKASAN PENINGKATAN PERFORMA — E32 (IndoBERTweet + LoRA FP32)")
    print("=" * 68)
    print(f"  Parameter Trainable : {result_e32['trainable_percentage']:.2f}% | Adapter: {result_e32['adapter_size_mib']:.2f} MiB")
    print(f"  Test Accuracy       : {acc_32:.2f}%")
    print(f"  Test Macro-F1       : {mf1_32:.2f}%")
    print(f"  Test Weighted-F1    : {wf1_32:.2f}%")
    e26_ref = next((r for r in results_lora if r.get("experiment_id") == "E26"), None)
    if e26_ref is not None:
        print(
            f"  vs E26 (LoRA r=8)   : Acc {(result_e32['accuracy'] - e26_ref['accuracy']) * 100:+.2f} pp | "
            f"Macro-F1 {(result_e32['macro_f1'] - e26_ref['macro_f1']) * 100:+.2f} pp"
        )
    if result_e31 is not None:
        print(
            f"  vs E31 (Full FT)    : Acc {(result_e32['accuracy'] - result_e31['accuracy']) * 100:+.2f} pp | "
            f"Macro-F1 {(result_e32['macro_f1'] - result_e31['macro_f1']) * 100:+.2f} pp"
        )
    print("=" * 68)
"""))

# ===========================================================================
# BAB 7 — EVALUASI KOMPARATIF, ANALISIS PER-ASPEK & ERROR ANALYSIS
# ===========================================================================
cells.append(md("""
## 7. Evaluasi Komparatif, Analisis Per-Aspek, dan *Error Analysis*

Bab ini menyatukan seluruh hasil eksperimen (`E01–E32`), menghitung selisih `delta_macro_f1` terhadap baseline `Original` pada masing-masing keluarga model, menghasilkan grafik perbandingan, mengekspor spreadsheet hasil terbaru, serta menampilkan *Classification Report*, *Confusion Matrix*, evaluasi per aspek, dan contoh kesalahan prediksi untuk model terbaik.
"""))

cells.append(code(r"""
all_results = []
for lst in [results_dt, results_bilstm, results_bert, results_lora]:
    all_results.extend(lst)
if result_e31 is not None:
    all_results.append(result_e31)
if result_e32 is not None:
    all_results.append(result_e32)

df_all = pd.DataFrame(all_results)

# Normalisasi delta_macro_f1 terhadap baseline Original per (model, representasi)
baseline_map = {}
for _, r in df_all[df_all["augmentasi"] == "Original"].iterrows():
    baseline_map[(r["model"], r["representasi"])] = r["macro_f1"]

df_all["delta_macro_f1"] = df_all.apply(
    lambda r: None
    if r["augmentasi"] == "Original" or (r["model"], r["representasi"]) not in baseline_map
    else round(float(r["macro_f1"]) - float(baseline_map[(r["model"], r["representasi"])]), 4),
    axis=1,
)

# Pastikan kolom hyperparameters tersimpan sebagai string JSON
df_all["hyperparameters"] = df_all["hyperparameters"].apply(
    lambda x: json.dumps(x) if isinstance(x, dict) else x
)

show_cols = ["experiment_id", "keluarga", "model", "representasi", "augmentasi", "accuracy", "macro_f1", "weighted_f1", "delta_macro_f1"]
print("=== RINGKASAN SELURUH EKSPERIMEN TERSEDIA ===")
print(df_all[show_cols].sort_values(["macro_f1", "accuracy"], ascending=False).to_string(index=False))

# Simpan Excel terbaru
with pd.ExcelWriter(XLS_LATEST_PATH, engine="openpyxl") as writer:
    df_all.to_excel(writer, sheet_name="experiment_results", index=False)
    df_all.sort_values("macro_f1", ascending=False).to_excel(writer, sheet_name="experiment_ranking", index=False)
    if aug_examples:
        pd.DataFrame(aug_examples).to_excel(writer, sheet_name="augmentation_examples", index=False)
print(f"\nExcel terbaru disimpan ke: {XLS_LATEST_PATH} ({len(df_all)} eksperimen)")

# Grafik perbandingan model terbaik per pendekatan
df_all["approach"] = df_all.apply(
    lambda r: f"DT-{r['representasi']}" if r["model"] == "DecisionTree" else r["model"],
    axis=1,
)
best_per_app = (
    df_all.dropna(subset=["macro_f1"])
    .sort_values("macro_f1", ascending=False)
    .drop_duplicates("approach")
    .sort_values("macro_f1")
)
fig, ax = plt.subplots(figsize=(10, 5))
y_pos = np.arange(len(best_per_app))
ax.barh(y_pos - 0.18, best_per_app["accuracy"], height=0.35, label="Accuracy", color="#1a4d6e")
ax.barh(y_pos + 0.18, best_per_app["macro_f1"], height=0.35, label="Macro-F1", color="#28665c")
ax.set_yticks(y_pos)
ax.set_yticklabels([f"{r['experiment_id']} {r['approach']}" for _, r in best_per_app.iterrows()])
ax.set_xlim(0, 1.0)
ax.set_xlabel("Skor Evaluasi (Test Set)")
ax.set_title("Perbandingan Konfigurasi Terbaik per Pendekatan (E01–E32)")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(PLOT_LATEST_PATH, dpi=150, bbox_inches="tight")
plt.show()
print(f"Grafik disimpan ke: {PLOT_LATEST_PATH}")

# Classification report, Confusion Matrix, Evaluasi per Aspek, dan Error Analysis (E32 jika tersedia, else E31)
eval_payload = e32_saved_payload if e32_saved_payload is not None else (
    json.loads(e31_path.read_text(encoding="utf-8")) if e31_path.is_file() else None
)
eval_name = "E32 (IndoBERTweet + LoRA Optimized)" if e32_saved_payload is not None else "E31 (IndoBERTweet Optimized)"

if eval_payload is not None and "y_true" in eval_payload and "y_pred" in eval_payload:
    yt, yp = eval_payload["y_true"], eval_payload["y_pred"]
    print(f"\n=== CLASSIFICATION REPORT: {eval_name} ===")
    print(classification_report(yt, yp, target_names=LABEL_ORDER, digits=4))
    cm = confusion_matrix(yt, yp, labels=[0, 1, 2, 3])
    print(f"CONFUSION MATRIX: {eval_name}")
    print(pd.DataFrame(cm, index=[f"T_{l}" for l in LABEL_ORDER], columns=[f"P_{l}" for l in LABEL_ORDER]).to_string())

    if len(yt) == len(df_test):
        df_err = df_test[["review_id", "place_name", "aspect", "review_text", "sentiment"]].copy()
        df_err["y_true_lbl"] = [LABEL_ORDER[i] for i in yt]
        df_err["y_pred_lbl"] = [LABEL_ORDER[i] for i in yp]
        df_err["correct"] = df_err["y_true_lbl"] == df_err["y_pred_lbl"]
        print(f"\n=== EVALUASI PER ASPEK: {eval_name} ===")
        for asp, g in df_err.groupby("aspect"):
            acc_a = g["correct"].mean()
            mf1_a = f1_score(g["y_true_lbl"], g["y_pred_lbl"], labels=LABEL_ORDER, average="macro", zero_division=0)
            print(f"  {asp:12s} | n={len(g):3d} | acc={acc_a*100:5.2f}% | macro-F1={mf1_a*100:5.2f}%")
        print("\n=== CONTOH ERROR ANALYSIS (5 PREDIKSI SALAH) ===")
        for _, r in df_err[~df_err["correct"]].head(5).iterrows():
            print(f"  [{r['review_id']}] {r['aspect']} | true={r['y_true_lbl']} -> pred={r['y_pred_lbl']} | {str(r['review_text'])[:110]}")
"""))

# ===========================================================================
# BAB 8 — KESIMPULAN & VERIFIKASI REPRODUKSIBILITAS
# ===========================================================================
cells.append(md("""
## 8. Kesimpulan dan Verifikasi Reproduksibilitas

Sel akhir ini memvalidasi integritas data (*zero leakage* `review_id`), kelengkapan artefak output, serta merangkum pencapaian performa model terbaik dan peningkatan dari eksperimen **`E32`**.
"""))

cells.append(code(r"""
# Verifikasi akhir reproduksibilitas
assert ids_tr.isdisjoint(ids_val) and ids_tr.isdisjoint(ids_te) and ids_val.isdisjoint(ids_te)
print("[LULUS] Zero overlap review_id antar partisi train / val / test")
print(f"[INFO ] Dataset MD5 : {DATA_MD5}")
print(f"[INFO ] Total eksperimen tercatat: {len(df_all)}")
print(f"[INFO ] File Excel terbaru       : {XLS_LATEST_PATH} (ada={XLS_LATEST_PATH.is_file()})")
print(f"[INFO ] Grafik terbaru           : {PLOT_LATEST_PATH} (ada={PLOT_LATEST_PATH.is_file()})")

best_row = df_all.sort_values(["accuracy", "macro_f1"], ascending=False).iloc[0]
print(f"\nModel dengan Accuracy tertinggi  : {best_row['experiment_id']} ({best_row['model']} | {best_row['augmentasi']}) -> acc={best_row['accuracy']*100:.2f}%, macro-F1={best_row['macro_f1']*100:.2f}%")
if result_e32 is not None:
    print(f"Ringkasan E32 (LoRA FP32)          : acc={result_e32['accuracy']*100:.2f}%, macro-F1={result_e32['macro_f1']*100:.2f}%, weighted-F1={result_e32['weighted_f1']*100:.2f}%")
    e26_ref = next((r for r in results_lora if r.get("experiment_id") == "E26"), None)
    if e26_ref is not None:
        print(f"Peningkatan vs E26 (LoRA r=8)    : Acc {(result_e32['accuracy'] - e26_ref['accuracy']) * 100:+.2f} pp | Macro-F1 {(result_e32['macro_f1'] - e26_ref['macro_f1']) * 100:+.2f} pp")
    if result_e31 is not None:
        print(f"Perbandingan vs E31 (Full FT)    : Acc {(result_e32['accuracy'] - result_e31['accuracy']) * 100:+.2f} pp | Macro-F1 {(result_e32['macro_f1'] - result_e31['macro_f1']) * 100:+.2f} pp")
else:
    print("Ringkasan E32 (LoRA FP32)          : BELUM DIJALANKAN (jalankan sel 6.6 di Google Colab GPU T4)")
"""))

# ===========================================================================
# BUILD & WRITE NOTEBOOK
# ===========================================================================
nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.11"},
        "accelerator": "GPU",
    },
    "cells": cells,
}

OUT_PRIMARY.parent.mkdir(parents=True, exist_ok=True)
OUT_PRIMARY.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Written notebook: {OUT_PRIMARY} ({OUT_PRIMARY.stat().st_size:,} B, {len(cells)} cells)")
