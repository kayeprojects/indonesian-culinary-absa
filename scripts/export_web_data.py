"""
export_web_data.py — Build static JSON bundles for the React/Vite Web Dashboard
===============================================================================
Generates lightweight, CDN-ready JSON datasets under `web-dashboard/public/data/`
so the dashboard can be deployed directly to Vercel or Cloudflare Pages without
requiring a heavyweight backend, while supporting optional live FastAPI inference.

Outputs:
  - web-dashboard/public/data/places.json           (506 venues + 5-aspect radar + contrast counts)
  - web-dashboard/public/data/reviews_by_place.json (11,251 reviews + test preds E07/E26/E31[+E32])
  - web-dashboard/public/data/test_predictions.json (1,727 test rows for interactive Error Analysis)
  - web-dashboard/public/data/benchmarks.json       (E01–E31[+E32], LoRA, E31 trials, CMs, EDA, multi-aspect)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parent.parent
LORA_BASE = ROOT / "ML-Project-ABSA-LoRA"
OUT_DIR = ROOT / "web-dashboard" / "public" / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_CSV = ROOT / "data" / "exports" / "culinary_reviews_datasets.csv"
LOC_CSV = LORA_BASE / "data" / "place_locations.csv"
SPLIT_CSV = LORA_BASE / "data" / "split_partition_ids.csv"
XLS_30 = LORA_BASE / "reports" / "experiment_results_30.xlsx"
REG_JSON = LORA_BASE / "deployment_models" / "model_registry.json"
E31_JSON = LORA_BASE / "optimization_results" / "E31_BERT_final_results.json"
E32_JSON = LORA_BASE / "lora_results" / "final" / "E32" / "results.json"
E26_JSON = LORA_BASE / "lora_results" / "final" / "E26" / "results.json"
DT_PREDS_JSON = LORA_BASE / "checkpoints" / "dt_eval_preds.json"
LSTM_PREDS_JSON = LORA_BASE / "checkpoints" / "bilstm_eval_preds.json"
BERT_PREDS_JSON = LORA_BASE / "checkpoints" / "bert_eval_preds.json"

LABELS = ["positive", "neutral", "negative", "others"]
ASPECTS = ["food_taste", "ambience", "price", "service", "cleanliness"]


def clean_val(v):
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) or np.isinf(v) else round(float(v), 6)
    if isinstance(v, (np.integer, int)):
        return int(v)
    if pd.isna(v):
        return None
    return v


def df_to_records(df: pd.DataFrame) -> list:
    out = []
    for rec in df.to_dict(orient="records"):
        out.append({k: clean_val(v) for k, v in rec.items()})
    return out


def compute_cm(y_true, y_pred) -> list:
    if len(y_true) == 0:
        return []
    if isinstance(y_true[0], int):
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])
    else:
        cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    return cm.tolist()


def main() -> None:
    df_raw = pd.read_csv(DATA_CSV)
    df_clean = df_raw.drop_duplicates(subset=["review_text", "aspect", "sentiment"]).reset_index(drop=True)
    df_loc = pd.read_csv(LOC_CSV)
    df_split = pd.read_csv(SPLIT_CSV)

    split_map = df_split.drop_duplicates("review_id").set_index("review_id")["split"].to_dict()
    df_clean["split"] = df_clean["review_id"].map(split_map).fillna("train")

    # Identify multi-aspect contrasting reviews dynamically
    rev_grp = df_clean.groupby("review_id").agg(
        n_asp=("aspect", "nunique"),
        n_sent=("sentiment", "nunique"),
        pid=("place_id", "first"),
        sents=("sentiment", lambda s: set(s)),
    )
    contrast_ids = set(rev_grp[(rev_grp["n_asp"] >= 2) & (rev_grp["n_sent"] >= 2)].index)
    strict_pn_ids = set(
        rev_grp[rev_grp["sents"].apply(lambda s: {"positive", "negative"}.issubset(s))].index
    )

    multi_aspect_stats = {
        "total_reviews": int(len(rev_grp)),
        "multi_aspect_reviews": int((rev_grp["n_asp"] >= 2).sum()),
        "contrast_reviews": int(len(contrast_ids)),
        "strict_pos_neg_reviews": int(len(strict_pn_ids)),
        "contrast_places": int(rev_grp.loc[list(contrast_ids), "pid"].nunique()) if contrast_ids else 0,
    }

    # Pick 12 clear strict positive+negative multi-aspect examples (concise, readable)
    contrast_examples = []
    strict_df = df_clean[df_clean["review_id"].isin(strict_pn_ids)]
    for rid, g in strict_df.groupby("review_id"):
        if len(g) < 2 or len(g) > 5:
            continue
        rtext = str(g["review_text"].iloc[0])
        if len(rtext) < 55 or len(rtext) > 320:
            continue
        items = [
            {
                "aspect": str(rr["aspect"]),
                "sentiment": str(rr["sentiment"]),
                "opinion_span": "" if pd.isna(rr["opinion_span"]) else str(rr["opinion_span"]),
            }
            for _, rr in g.sort_values("sentiment").iterrows()
        ]
        contrast_examples.append({
            "review_id": str(rid),
            "place_id": str(g["place_id"].iloc[0]),
            "place_name": str(g["place_name"].iloc[0]),
            "review_text": rtext,
            "n_aspects": int(g["aspect"].nunique()),
            "items": items,
        })
    contrast_examples.sort(key=lambda x: (-x["n_aspects"], len(x["review_text"])))
    contrast_examples = contrast_examples[:12]

    # Align test-set predictions (n=1,727) back to clean test rows
    df_test_idx = df_clean[df_clean["split"] == "test"].index.tolist()
    test_preds_map = {}

    dt_preds = json.loads(DT_PREDS_JSON.read_text(encoding="utf-8"))
    lstm_preds = json.loads(LSTM_PREDS_JSON.read_text(encoding="utf-8"))
    bert_preds = json.loads(BERT_PREDS_JSON.read_text(encoding="utf-8"))
    e26_data = json.loads(E26_JSON.read_text(encoding="utf-8"))
    e31_data = json.loads(E31_JSON.read_text(encoding="utf-8"))
    e32_data = json.loads(E32_JSON.read_text(encoding="utf-8")) if E32_JSON.is_file() else None

    p_e07 = dt_preds.get("BoW|EDA_Insertion", [])
    p_e16 = [LABELS[i] for i in lstm_preds.get("Original", [])]
    p_e21 = [LABELS[i] for i in bert_preds.get("Original", [])]
    p_e26 = [LABELS[i] if isinstance(i, int) else str(i) for i in e26_data.get("y_pred", [])]
    p_e31 = [LABELS[i] if isinstance(i, int) else str(i) for i in e31_data.get("y_pred", [])]
    p_e32 = (
        [LABELS[i] if isinstance(i, int) else str(i) for i in e32_data.get("y_pred", [])]
        if e32_data and "y_pred" in e32_data
        else None
    )

    test_predictions_rows = []
    if len(df_test_idx) == len(p_e31):
        for pos, row_idx in enumerate(df_test_idx):
            rr = df_clean.loc[row_idx]
            pred_obj = {
                "E07": p_e07[pos] if pos < len(p_e07) else None,
                "E26": p_e26[pos] if pos < len(p_e26) else None,
                "E31": p_e31[pos] if pos < len(p_e31) else None,
            }
            if p_e32 and pos < len(p_e32):
                pred_obj["E32"] = p_e32[pos]
            test_preds_map[row_idx] = pred_obj

            tp_row = {
                "id": str(rr["review_id"]),
                "pid": str(rr["place_id"]),
                "place_name": str(rr["place_name"]),
                "a": str(rr["aspect"]),
                "s": str(rr["sentiment"]),
                "t": str(rr["review_text"]),
                "o": "" if pd.isna(rr["opinion_span"]) else str(rr["opinion_span"]),
                "E07": pred_obj["E07"],
                "E16": p_e16[pos] if pos < len(p_e16) else None,
                "E21": p_e21[pos] if pos < len(p_e21) else None,
                "E26": pred_obj["E26"],
                "E31": pred_obj["E31"],
            }
            if p_e32 and pos < len(p_e32):
                tp_row["E32"] = p_e32[pos]
            test_predictions_rows.append(tp_row)

    (OUT_DIR / "test_predictions.json").write_text(
        json.dumps(test_predictions_rows, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )

    # 1. Build places.json with 5-aspect radar scores, composite score & contrast/test counts
    places = []
    grouped = {pid: grp for pid, grp in df_clean.groupby("place_id")}

    for _, r in df_loc.iterrows():
        pid = str(r["place_id"])
        grp = grouped.get(pid)
        if grp is None or grp.empty:
            continue

        aspect_scores = {}
        aspect_counts = {}
        for asp in ASPECTS:
            sub = grp[grp["aspect"] == asp]
            n_sub = len(sub)
            aspect_counts[asp] = int(n_sub)
            if n_sub == 0:
                aspect_scores[asp] = None
            else:
                pos_c = int((sub["sentiment"] == "positive").sum())
                neu_c = int((sub["sentiment"] == "neutral").sum())
                neg_c = int((sub["sentiment"] == "negative").sum())
                oth_c = int((sub["sentiment"] == "others").sum())
                score = ((pos_c * 1.0) + (neu_c * 0.55) + (oth_c * 0.45) + (neg_c * 0.05)) / n_sub * 100
                aspect_scores[asp] = round(score, 1)

        total_ann = int(r["annotation_count"])
        pos_c = int(r["positive_count"])
        neu_c = int(r["neutral_count"])
        neg_c = int(r["negative_count"])
        oth_c = int(r["others_count"])
        composite = round(((pos_c * 1.0) + (neu_c * 0.55) + (oth_c * 0.45) + (neg_c * 0.05)) / max(1, total_ann) * 100)

        place_rids = set(grp["review_id"].unique())
        test_rev_count = int((grp["split"] == "test").sum())
        contrast_rev_count = int(len(place_rids & contrast_ids))
        strict_pn_count = int(len(place_rids & strict_pn_ids))

        tags = []
        if int(r["review_count"]) >= 12:
            tags.append("ramai")
        if aspect_scores.get("food_taste") is not None and aspect_scores["food_taste"] >= 80 and aspect_counts["food_taste"] >= 5:
            tags.append("rasa_terbaik")
        if aspect_scores.get("price") is not None and aspect_scores["price"] >= 75 and aspect_counts["price"] >= 3:
            tags.append("harga_ramah")
        if neg_c >= 3 or (total_ann > 0 and neg_c / total_ann >= 0.20):
            tags.append("kritis")
        if pos_c >= 3 and neg_c >= 2:
            tags.append("kontroversial")
        if strict_pn_count >= 1:
            tags.append("kontras_aspek")
        if test_rev_count >= 1:
            tags.append("test_pred")

        places.append({
            "place_id": pid,
            "place_name": str(r["place_name"]),
            "lat": round(float(r["latitude"]), 6),
            "lon": round(float(r["longitude"]), 6),
            "coord_source": str(r["coord_source"]),
            "address": "" if pd.isna(r["address"]) else str(r["address"]),
            "category": "Kuliner" if pd.isna(r["category"]) or not str(r["category"]).strip() else str(r["category"]),
            "avg_rating": clean_val(r["avg_rating"]),
            "google_maps_url": "" if pd.isna(r["google_maps_url"]) else str(r["google_maps_url"]),
            "review_count": int(r["review_count"]),
            "annotation_count": total_ann,
            "test_review_count": test_rev_count,
            "contrast_review_count": contrast_rev_count,
            "strict_pos_neg_count": strict_pn_count,
            "counts": {"positive": pos_c, "neutral": neu_c, "negative": neg_c, "others": oth_c},
            "positive_ratio": round(float(r["positive_ratio"]), 4),
            "dominant_sentiment": str(r["dominant_sentiment"]),
            "composite_score": int(composite),
            "aspect_scores": aspect_scores,
            "aspect_counts": aspect_counts,
            "aspects_present": [a for a in ASPECTS if aspect_counts[a] > 0],
            "tags": tags,
        })

    (OUT_DIR / "places.json").write_text(
        json.dumps(places, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )

    # 2. Build reviews_by_place.json
    reviews_by_place = {}
    for idx, row in df_clean.iterrows():
        pid = str(row["place_id"])
        item = {
            "id": str(row["review_id"]),
            "a": str(row["aspect"]),
            "s": str(row["sentiment"]),
            "t": str(row["review_text"]),
            "o": "" if pd.isna(row["opinion_span"]) else str(row["opinion_span"]),
            "sp": str(row["split"]),
        }
        if idx in test_preds_map:
            item["p"] = test_preds_map[idx]
        reviews_by_place.setdefault(pid, []).append(item)

    (OUT_DIR / "reviews_by_place.json").write_text(
        json.dumps(reviews_by_place, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )

    # 3. Build benchmarks.json (E01-E31 [+ E32], LoRA, E31 trials, CMs, Per-Aspect, Corpus, Contrast)
    df_bench = pd.read_excel(XLS_30, sheet_name="experiment_results")
    full_vs_lora = pd.read_excel(XLS_30, sheet_name="full_vs_lora")
    lora_eff = pd.read_excel(XLS_30, sheet_name="lora_efficiency")
    lora_tuning = pd.read_excel(XLS_30, sheet_name="lora_tuning")
    lora_history = pd.read_excel(XLS_30, sheet_name="lora_training_history")
    aug_examples = pd.read_excel(XLS_30, sheet_name="augmentation_examples")

    def get_approach(row):
        exp = str(row["experiment_id"])
        if exp == "E32" or row["model"] == "IndoBERTweet + LoRA Optimized":
            return "IndoBERTweet + LoRA Optimized"
        if exp == "E31" or row["model"] == "IndoBERTweet Optimized":
            return "IndoBERTweet Optimized"
        if exp in [f"E{i:02d}" for i in range(26, 31)]:
            return "IndoBERTweet + LoRA"
        if row["model"] == "DecisionTree":
            rep = str(row["representasi"])
            return "DT - " + ("N-gram" if rep.lower() in ["ngram", "n-gram"] else rep)
        return str(row["model"])

    r31 = e31_data["result"]
    cfg31 = e31_data.get("selected_config", {})
    f1pp31 = f1_score(e31_data["y_true"], e31_data["y_pred"], average=None, labels=[0, 1, 2, 3])
    e31_row = {
        "experiment_id": "E31",
        "keluarga": "Transfer Learning (Optimized)",
        "model": "IndoBERTweet Optimized",
        "representasi": "BERT Tokenizer",
        "augmentasi": "Original",
        "train_size_before_aug": 7838,
        "train_size_after_aug": 7838,
        "val_size": 1686,
        "test_size": 1727,
        "accuracy": float(r31["accuracy"]),
        "macro_f1": float(r31["macro_f1"]),
        "weighted_f1": float(r31["weighted_f1"]),
        "f1_positive": float(f1pp31[0]),
        "f1_neutral": float(f1pp31[1]),
        "f1_negative": float(f1pp31[2]),
        "f1_others": float(f1pp31[3]),
        "delta_macro_f1": None,
        "best_epoch": cfg31.get("best_epoch"),
        "epochs_run": cfg31.get("epochs"),
        "best_val_f1": cfg31.get("macro_f1"),
        "training_time_seconds": cfg31.get("training_time_seconds"),
    }
    df_bench = pd.concat([df_bench, pd.DataFrame([e31_row])], ignore_index=True)

    if e32_data:
        df_bench = pd.concat([df_bench, pd.DataFrame([e32_data["result"]])], ignore_index=True)

    df_bench["approach"] = df_bench.apply(get_approach, axis=1)
    bench_cols = [
        "experiment_id", "keluarga", "model", "approach", "representasi", "augmentasi",
        "train_size_before_aug", "train_size_after_aug", "val_size", "test_size",
        "accuracy", "macro_f1", "weighted_f1",
        "f1_positive", "f1_neutral", "f1_negative", "f1_others",
        "delta_macro_f1", "best_epoch", "epochs_run", "best_val_f1",
        "trainable_params", "total_params", "trainable_percentage",
        "training_time_seconds", "adapter_size_mib",
    ]
    bench_cols = [c for c in bench_cols if c in df_bench.columns]

    e31_trials = []
    e31_history = []
    for tn in ["BERT_Trial_01", "BERT_Trial_02", "BERT_Trial_03"]:
        tp = LORA_BASE / "optimization_results" / tn / "results.json"
        if not tp.is_file():
            continue
        td = json.loads(tp.read_text(encoding="utf-8"))
        tr = td["result"]
        e31_trials.append({
            "trial_id": tr["trial_id"],
            "condition": tr["condition"],
            "max_length": tr["max_length"],
            "epochs": tr["epochs"],
            "best_epoch": tr["best_epoch"],
            "learning_rate": tr["learning_rate"],
            "accuracy": tr["accuracy"],
            "macro_f1": tr["macro_f1"],
            "weighted_f1": tr["weighted_f1"],
            "training_time_minutes": round(tr["training_time_seconds"] / 60, 2),
            "selected": tn == "BERT_Trial_03",
        })
        for h in td.get("history", []):
            e31_history.append({
                "trial_id": tr["trial_id"],
                "condition": tr["condition"],
                "epochs_max": tr["epochs"],
                "epoch": h["epoch"],
                "train_loss": round(h["train_loss"], 4),
                "val_accuracy": round(h["accuracy"], 4),
                "val_macro_f1": round(h["macro_f1"], 4),
            })

    y_true_test_lbl = df_clean[df_clean["split"] == "test"]["sentiment"].tolist()
    confusion_matrices = {
        "E07": {"label": "E07 · Decision Tree (BoW + EDA Insertion)", "matrix": compute_cm(y_true_test_lbl, p_e07)},
        "E16": {"label": "E16 · BiLSTM (Original)", "matrix": compute_cm(y_true_test_lbl, p_e16)},
        "E21": {"label": "E21 · IndoBERTweet Full FT (Original)", "matrix": compute_cm(y_true_test_lbl, p_e21)},
        "E26": {"label": "E26 · IndoBERTweet + LoRA (Original)", "matrix": compute_cm(e26_data["y_true"], e26_data["y_pred"])},
        "E31": {"label": "E31 · IndoBERTweet Optimized (max_len=256)", "matrix": compute_cm(e31_data["y_true"], e31_data["y_pred"])},
    }
    if e32_data and "y_true" in e32_data and "y_pred" in e32_data:
        confusion_matrices["E32"] = {
            "label": "E32 · IndoBERTweet + LoRA Optimized (max_len=256)",
            "matrix": compute_cm(e32_data["y_true"], e32_data["y_pred"]),
        }

    df_te_eval = df_clean[df_clean["split"] == "test"][["aspect", "sentiment"]].reset_index(drop=True)
    per_aspect = []
    if len(df_te_eval) == len(p_e31):
        df_te_eval["E21"] = p_e21
        df_te_eval["E26"] = p_e26
        df_te_eval["E31"] = p_e31
        eval_models = ["E21", "E26", "E31"]
        if p_e32 and len(p_e32) == len(df_te_eval):
            df_te_eval["E32"] = p_e32
            eval_models.append("E32")
        for asp in ASPECTS:
            g = df_te_eval[df_te_eval["aspect"] == asp]
            entry = {"aspect": asp, "support": int(len(g))}
            for mid in eval_models:
                entry[f"{mid}_acc"] = round(float((g["sentiment"] == g[mid]).mean()), 4)
                entry[f"{mid}_mf1"] = round(float(f1_score(g["sentiment"], g[mid], labels=LABELS, average="macro", zero_division=0)), 4)
            per_aspect.append(entry)

    e32_trials = []
    lora_eff_records = df_to_records(lora_eff)
    lora_hist_records = df_to_records(lora_history)
    if e32_data:
        r32 = e32_data["result"]
        selected_note = str(r32.get("notes", ""))
        for tr in e32_data.get("all_trials", []):
            cfg = tr.get("config", {})
            tname = str(tr.get("trial_name", ""))
            e32_trials.append({
                "trial_name": tname,
                "r": int(cfg.get("r", 0)),
                "alpha": int(cfg.get("lora_alpha", 0)),
                "target_modules": list(cfg.get("target_modules", [])),
                "lr": float(cfg.get("lr", 0.0)),
                "best_epoch": int(tr.get("best_epoch", 0)),
                "epochs_run": int(tr.get("epochs_run", 0)),
                "best_val_acc": round(float(tr.get("best_val_acc", 0.0)), 6),
                "best_val_f1": round(float(tr.get("best_val_f1", 0.0)), 6),
                "trainable_percentage": round(float(tr.get("trainable_percentage", 0.0)), 4),
                "training_time_minutes": round(float(tr.get("training_time_seconds", 0.0)) / 60, 2),
                "stop_reason": str(tr.get("stop_reason", "")),
                "selected": f"selected_trial={tname}" in selected_note,
            })
        for h in e32_data.get("history", []):
            lora_hist_records.append({
                "experiment_id": "E32",
                "augmentasi": "Original",
                "epoch": int(h["epoch"]),
                "train_loss": round(float(h["train_loss"]), 6),
                "val_accuracy": round(float(h["val_accuracy"]), 6),
                "val_macro_f1": round(float(h["val_macro_f1"]), 6),
            })
        tot_p = int(r32.get("total_params", 0))
        trn_p = int(r32.get("trainable_params", 0))
        ttime = float(r32.get("training_time_seconds", 0.0))
        lora_eff_records.append({
            "experiment_id": "E32",
            "augmentasi": "Original",
            "total_params": tot_p,
            "trainable_params": trn_p,
            "trainable_percentage": round(float(r32.get("trainable_percentage", 0.0)), 6),
            "training_time_seconds": round(ttime, 4),
            "adapter_size_mib": round(float(r32.get("adapter_size_mib", 0.0)), 4),
            "best_epoch": int(r32.get("best_epoch", 0)),
            "frozen_params": tot_p - trn_p,
            "training_time_minutes": round(ttime / 60, 2),
        })

    split_summary = []
    for sp_k, sp_lbl in [("train", "Training"), ("val", "Validation"), ("test", "Testing")]:
        sub = df_clean[df_clean["split"] == sp_k]
        vc = sub["sentiment"].value_counts()
        split_summary.append({
            "split": sp_lbl,
            "rows": int(len(sub)),
            "unique_reviews": int(sub["review_id"].nunique()),
            "proportion": round(len(sub) / len(df_clean) * 100, 2),
            "positive": int(vc.get("positive", 0)),
            "neutral": int(vc.get("neutral", 0)),
            "negative": int(vc.get("negative", 0)),
            "others": int(vc.get("others", 0)),
        })

    aug_sizes = []
    for eid, aug_k in [("E01", "Original"), ("E04", "EDA_Semantic"), ("E07", "EDA_Insertion"), ("E10", "BT_JP"), ("E13", "BT_RU")]:
        row_m = df_bench[df_bench["experiment_id"] == eid]
        if not row_m.empty:
            rr = row_m.iloc[0]
            aug_sizes.append({
                "condition": aug_k,
                "train_before": int(rr["train_size_before_aug"]),
                "train_after": int(rr["train_size_after_aug"]),
                "synthetic_added": int(rr["train_size_after_aug"] - rr["train_size_before_aug"]),
                "val": int(rr["val_size"]),
                "test": int(rr["test_size"]),
            })

    registry = json.loads(REG_JSON.read_text(encoding="utf-8")) if REG_JSON.is_file() else []

    payload = {
        "labels": LABELS,
        "aspects": ASPECTS,
        "experiments": df_to_records(df_bench[bench_cols]),
        "registry": registry,
        "full_vs_lora": df_to_records(full_vs_lora),
        "lora_efficiency": lora_eff_records,
        "lora_tuning": df_to_records(lora_tuning),
        "lora_history": lora_hist_records,
        "e32_trials": e32_trials,
        "e31_trials": e31_trials,
        "e31_history": e31_history,
        "confusion_matrices": confusion_matrices,
        "per_aspect": per_aspect,
        "augmentation_sizes": aug_sizes,
        "augmentation_examples": df_to_records(aug_examples),
        "multi_aspect_stats": multi_aspect_stats,
        "contrast_examples": contrast_examples,
        "corpus_stats": {
            "raw_rows": int(len(df_raw)),
            "clean_rows": int(len(df_clean)),
            "duplicates_removed": int(len(df_raw) - len(df_clean)),
            "unique_reviews": int(df_clean["review_id"].nunique()),
            "unique_places": int(df_clean["place_id"].nunique()),
            "sentiment_counts": {l: int((df_clean["sentiment"] == l).sum()) for l in LABELS},
            "aspect_counts": {a: int((df_clean["aspect"] == a).sum()) for a in ASPECTS},
            "truncation_128_pct": 7.72,
            "truncation_256_pct": 0.69,
        },
        "split_summary": split_summary,
    }

    (OUT_DIR / "benchmarks.json").write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )

    for fn in ["places.json", "reviews_by_place.json", "test_predictions.json", "benchmarks.json"]:
        p = OUT_DIR / fn
        print(f"Exported {p.relative_to(ROOT)} ({p.stat().st_size / 1024:.1f} KB)")
    print(f"Places={len(places)}, Experiments={len(payload['experiments'])}, TestPreds={len(test_predictions_rows)}, ContrastEx={len(contrast_examples)}")


if __name__ == "__main__":
    main()
