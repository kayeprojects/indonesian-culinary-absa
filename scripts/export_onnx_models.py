"""
export_onnx_models.py — Export E07 (pure JSON), E26/E31/E32 (ONNX INT8), and tokenizer.json
===========================================================================================
Outputs lightweight, PyTorch-free inference artifacts to `models_onnx/` for Render Free Tier
(512 MB RAM, $0/month) via GitHub Releases (`models-onnx-v1`).
"""
import ctypes
import gc
import json
import re
import shutil
import time
from ctypes import wintypes
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from peft import PeftModel
from tokenizers import Tokenizer
from transformers import AutoConfig, AutoModelForSequenceClassification

ROOT = Path(__file__).resolve().parent.parent
LORA_BASE = ROOT / "ML-Project-ABSA-LoRA"
DEPLOY_DIR = LORA_BASE / "deployment_models"
LORA_FINAL_DIR = LORA_BASE / "lora_results" / "final"
OPT_DIR = LORA_BASE / "optimization_results"
OUT_DIR = ROOT / "models_onnx"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_CSV = ROOT / "data" / "exports" / "culinary_reviews_datasets.csv"
SPLIT_CSV = LORA_BASE / "data" / "split_partition_ids.csv"
BERT_MODEL_NAME = "indolem/indobertweet-base-uncased"
LABEL_ORDER = ["positive", "neutral", "negative", "others"]
LABEL2ID = {lbl: i for i, lbl in enumerate(LABEL_ORDER)}
ID2LABEL = {i: lbl for i, lbl in enumerate(LABEL_ORDER)}


def get_rss_mb() -> float:
    """Return current process RSS in MiB (Windows ctypes, POSIX fallback)."""
    try:
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        ok = psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
        return counters.WorkingSetSize / (1024 ** 2) if ok else -1.0
    except Exception:
        return -1.0


def preprocess_text(text: str) -> str:
    text = str(text).lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_test_samples(n: int = 50) -> list[str]:
    df = pd.read_csv(DATA_CSV).drop_duplicates(subset=["review_text", "aspect", "sentiment"]).reset_index(drop=True)
    sp = pd.read_csv(SPLIT_CSV).drop_duplicates("review_id").set_index("review_id")["split"].to_dict()
    df["split"] = df["review_id"].map(sp)
    df_te = df[df["split"] == "test"].reset_index(drop=True).head(n)
    return [f"[ASPECT: {r['aspect']}] {preprocess_text(r['review_text'])}" for _, r in df_te.iterrows()]


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def export_e07(samples: list[str]) -> None:
    print("\n=== Exporting E07 (pure JSON Decision Tree + BoW) ===")
    e07_dir = DEPLOY_DIR / "E07_DecisionTree"
    vec = joblib.load(e07_dir / "vectorizer.joblib")
    clf = joblib.load(e07_dir / "model.joblib")
    tr = clf.tree_

    raw_vals = tr.value[:, 0, :].astype(np.float64)
    row_sums = raw_vals.sum(axis=1, keepdims=True)
    probs = np.where(row_sums > 0, raw_vals / np.where(row_sums > 0, row_sums, 1.0), 0.0)

    payload = {
        "classes": [str(c) for c in clf.classes_],
        "token_pattern": str(vec.token_pattern),
        "vocabulary": {str(k): int(v) for k, v in vec.vocabulary_.items()},
        "tree": {
            "children_left": [int(x) for x in tr.children_left.tolist()],
            "children_right": [int(x) for x in tr.children_right.tolist()],
            "feature": [int(x) for x in tr.feature.tolist()],
            "threshold": [float(x) for x in tr.threshold.tolist()],
            "probs": [[round(float(p), 8) for p in row] for row in probs.tolist()],
        },
    }
    out_path = OUT_DIR / "E07_dt.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"  Saved {out_path.name} ({out_path.stat().st_size / 1024:.1f} KiB)")

    # Verify exact match against sklearn
    pat = re.compile(payload["token_pattern"])
    vocab = payload["vocabulary"]
    cl, cr, feat, thr, pr = (
        payload["tree"]["children_left"],
        payload["tree"]["children_right"],
        payload["tree"]["feature"],
        payload["tree"]["threshold"],
        payload["tree"]["probs"],
    )
    classes = payload["classes"]

    X_sk = vec.transform(samples)
    p_sk = clf.predict_proba(X_sk)
    max_diff = 0.0
    agree = 0
    for i, text in enumerate(samples):
        counts: dict[int, int] = {}
        for tok in pat.findall(text.lower()):
            idx = vocab.get(tok)
            if idx is not None:
                counts[idx] = counts.get(idx, 0) + 1
        node = 0
        while cl[node] != -1:
            f = feat[node]
            node = cl[node] if counts.get(f, 0) <= thr[node] else cr[node]
        pv = np.array(pr[node], dtype=np.float64)
        diff = float(np.max(np.abs(pv - p_sk[i])))
        max_diff = max(max_diff, diff)
        if classes[int(np.argmax(pv))] == classes[int(np.argmax(p_sk[i]))]:
            agree += 1
    print(f"  Verify E07 vs sklearn (n={len(samples)}): agree={agree}/{len(samples)} ({agree/len(samples)*100:.1f}%), max_prob_diff={max_diff:.2e}")
    assert agree == len(samples) and max_diff < 1e-6


def load_pt_model(exp_id: str) -> torch.nn.Module:
    if exp_id in ("E26", "E32"):
        adapter_dir = LORA_FINAL_DIR / exp_id
        cfg = AutoConfig.from_pretrained(BERT_MODEL_NAME)
        cfg.num_labels = len(LABEL_ORDER)
        cfg.label2id = LABEL2ID
        cfg.id2label = ID2LABEL
        base = AutoModelForSequenceClassification.from_pretrained(
            BERT_MODEL_NAME, config=cfg, attn_implementation="eager"
        ).float()
        peft_m = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False)
        merged = peft_m.merge_and_unload().eval().cpu().float()
        return merged
    if exp_id == "E31":
        model_dir = OPT_DIR / "BERT_Trial_03"
        return AutoModelForSequenceClassification.from_pretrained(
            str(model_dir), local_files_only=True, attn_implementation="eager"
        ).eval().cpu().float()
    raise ValueError(f"Unsupported model: {exp_id}")


class BertLogitsWrapper(torch.nn.Module):
    def __init__(self, m: torch.nn.Module):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.m(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        ).logits


def export_transformer_int8(exp_id: str, max_len: int, tok: Tokenizer, samples: list[str]) -> None:
    print(f"\n=== Exporting {exp_id} (max_len={max_len}) -> ONNX INT8 ===")
    fp32_path = OUT_DIR / f"{exp_id}_fp32.tmp.onnx"
    int8_path = OUT_DIR / f"{exp_id}_int8.onnx"

    pt_model = load_pt_model(exp_id)
    wrapped = BertLogitsWrapper(pt_model).eval()

    dummy_ids = torch.zeros((1, 16), dtype=torch.long)
    dummy_mask = torch.ones((1, 16), dtype=torch.long)
    dummy_tti = torch.zeros((1, 16), dtype=torch.long)

    torch.onnx.export(
        wrapped,
        (dummy_ids, dummy_mask, dummy_tti),
        str(fp32_path),
        input_names=["input_ids", "attention_mask", "token_type_ids"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "token_type_ids": {0: "batch", 1: "seq"},
            "logits": {0: "batch"},
        },
        opset_version=14,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"  Exported temp FP32 ONNX: {fp32_path.stat().st_size / (1024**2):.2f} MiB")

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
    )
    fp32_path.unlink(missing_ok=True)
    print(f"  Saved INT8 ONNX: {int8_path.name} ({int8_path.stat().st_size / (1024**2):.2f} MiB)")

    # Verify INT8 ONNX vs PyTorch FP32
    eval_samples = samples[:30]
    pt_preds = []
    pt_probs = []
    tok.enable_truncation(max_length=max_len)
    tok.enable_padding(pad_id=0, pad_token="[PAD]", length=max_len)
    with torch.inference_mode():
        for text in eval_samples:
            enc = tok.encode(text)
            inp_ids = torch.tensor([enc.ids], dtype=torch.long)
            att = torch.tensor([enc.attention_mask], dtype=torch.long)
            tti = torch.tensor([enc.type_ids], dtype=torch.long)
            lg = wrapped(inp_ids, att, tti).numpy()
            pr = softmax(lg)[0]
            pt_probs.append(pr)
            pt_preds.append(int(np.argmax(pr)))

    del wrapped, pt_model
    gc.collect()

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.enable_cpu_mem_arena = False
    so.enable_mem_pattern = True
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    sess = ort.InferenceSession(str(int8_path), sess_options=so, providers=["CPUExecutionProvider"])

    ort_preds = []
    max_pdiff = 0.0
    latencies = []
    for i, text in enumerate(eval_samples):
        enc = tok.encode(text)
        feed = {
            "input_ids": np.array([enc.ids], dtype=np.int64),
            "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
            "token_type_ids": np.array([enc.type_ids], dtype=np.int64),
        }
        t0 = time.perf_counter()
        lg = sess.run(["logits"], feed)[0]
        latencies.append((time.perf_counter() - t0) * 1000)
        pr = softmax(lg)[0]
        assert np.all(np.isfinite(pr)) and np.isclose(pr.sum(), 1.0, atol=1e-4)
        max_pdiff = max(max_pdiff, float(np.max(np.abs(pr - pt_probs[i]))))
        ort_preds.append(int(np.argmax(pr)))

    agree = sum(a == b for a, b in zip(pt_preds, ort_preds))
    rss = get_rss_mb()
    print(
        f"  Verify {exp_id} INT8 vs PyTorch FP32 (n={len(eval_samples)}): "
        f"agree={agree}/{len(eval_samples)} ({agree/len(eval_samples)*100:.1f}%), "
        f"max_prob_diff={max_pdiff:.4f}, median_latency={np.median(latencies):.1f} ms, RSS={rss:.1f} MiB"
    )
    del sess
    gc.collect()


def main() -> None:
    samples = load_test_samples(50)
    export_e07(samples)

    tok_src = LORA_FINAL_DIR / "E32" / "tokenizer.json"
    tok_dst = OUT_DIR / "tokenizer.json"
    shutil.copy2(tok_src, tok_dst)
    print(f"\nCopied tokenizer.json ({tok_dst.stat().st_size / 1024:.1f} KiB)")
    tok = Tokenizer.from_file(str(tok_dst))

    for exp_id, max_len in [("E26", 128), ("E32", 256), ("E31", 256)]:
        export_transformer_int8(exp_id, max_len, tok, samples)

    print("\n=== ALL EXPORTS COMPLETE ===")
    total_mb = 0.0
    for f in sorted(OUT_DIR.iterdir()):
        if f.is_file():
            sz_mb = f.stat().st_size / (1024 ** 2)
            total_mb += sz_mb
            print(f"  {f.name:20s}: {sz_mb:7.2f} MiB")
    print(f"  {'TOTAL':20s}: {total_mb:7.2f} MiB")


if __name__ == "__main__":
    main()

