"""
onnx_engine.py — Ultra-lightweight ONNX INT8 + pure-JSON inference engine
========================================================================
Zero PyTorch / Transformers / scikit-learn dependency so FastAPI fits comfortably
inside Render Free Tier (512 MB RAM, $0/month).

Models supported:
  - E07: Decision Tree + BoW (EDA Insertion) — pure JSON traversal (~0.6 MiB)
  - E26: IndoBERTweet + LoRA (r=8, max_len=128) — ONNX INT8 (~106 MiB)
  - E31: IndoBERTweet Optimized Full FT (max_len=256) — ONNX INT8 (~106 MiB)
  - E32: IndoBERTweet + LoRA FP32 (r=16, max_len=256) — ONNX INT8 (~106 MiB)

Strict memory guard: keeps at most ONE ONNX Runtime session in RAM at a time.
"""
import gc
import json
import os
import re
import threading
import time
import urllib.request
from pathlib import Path
from typing import Dict, List

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

LABEL_ORDER = ["positive", "neutral", "negative", "others"]
DEFAULT_RELEASE_BASE = (
    "https://github.com/kayeprojects/indonesian-culinary-absa/releases/download/models-onnx-v1"
)

MODELS_META: List[dict] = [
    {
        "experiment_id": "E07",
        "keluarga": "Classical",
        "model": "DecisionTree",
        "representasi": "BoW",
        "augmentasi": "EDA_Insertion",
        "benchmark_accuracy": 0.6804,
        "benchmark_macro_f1": 0.6165,
        "benchmark_weighted_f1": 0.6856,
        "deployment_accuracy": 0.6804,
        "deployment_macro_f1": 0.6165,
        "deployment_weighted_f1": 0.6856,
        "status": "READY",
        "asset": "E07_dt.json",
        "type": "dt_json",
    },
    {
        "experiment_id": "E26",
        "keluarga": "Transfer Learning (LoRA)",
        "model": "IndoBERTweet + LoRA",
        "representasi": "BERT Tokenizer",
        "augmentasi": "Original",
        "benchmark_accuracy": 0.7771,
        "benchmark_macro_f1": 0.7124,
        "benchmark_weighted_f1": 0.7766,
        "deployment_accuracy": 0.7771,
        "deployment_macro_f1": 0.7124,
        "deployment_weighted_f1": 0.7766,
        "status": "READY",
        "asset": "E26_int8.onnx",
        "type": "onnx",
        "max_length": 128,
    },
    {
        "experiment_id": "E31",
        "keluarga": "Transfer Learning (Optimized)",
        "model": "IndoBERTweet Optimized",
        "representasi": "BERT Tokenizer",
        "augmentasi": "Original",
        "benchmark_accuracy": 0.8049,
        "benchmark_macro_f1": 0.7545,
        "benchmark_weighted_f1": 0.8041,
        "deployment_accuracy": 0.8049,
        "deployment_macro_f1": 0.7545,
        "deployment_weighted_f1": 0.8041,
        "status": "READY",
        "asset": "E31_int8.onnx",
        "type": "onnx",
        "max_length": 256,
    },
    {
        "experiment_id": "E32",
        "keluarga": "Transfer Learning (LoRA Optimized)",
        "model": "IndoBERTweet + LoRA Optimized",
        "representasi": "BERT Tokenizer",
        "augmentasi": "Original",
        "benchmark_accuracy": 0.7962,
        "benchmark_macro_f1": 0.7423,
        "benchmark_weighted_f1": 0.7972,
        "deployment_accuracy": 0.7962,
        "deployment_macro_f1": 0.7423,
        "deployment_weighted_f1": 0.7972,
        "status": "READY",
        "asset": "E32_int8.onnx",
        "type": "onnx",
        "max_length": 256,
    },
]

META_BY_ID: Dict[str, dict] = {m["experiment_id"]: m for m in MODELS_META}


def get_onnx_registry() -> List[dict]:
    return [
        {k: v for k, v in m.items() if k not in ("asset", "type", "max_length")}
        for m in MODELS_META
    ]


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


class OnnxInferenceEngine:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        default_local = Path(__file__).resolve().parent.parent.parent / "models_onnx"
        env_cache = os.environ.get("ONNX_CACHE_DIR")
        if env_cache:
            self.cache_dir = Path(env_cache)
        elif default_local.is_dir():
            self.cache_dir = default_local
        else:
            self.cache_dir = Path("/tmp/onnx_models")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.release_base = os.environ.get("ONNX_RELEASE_BASE_URL", DEFAULT_RELEASE_BASE).rstrip("/")

        self.current_id: str | None = None
        self.current_session: ort.InferenceSession | None = None
        self.dt_bundle: dict | None = None
        self.dt_pattern: re.Pattern | None = None
        self.tokenizer: Tokenizer | None = None

    def _ensure_asset(self, filename: str) -> Path:
        target = self.cache_dir / filename
        if target.is_file() and target.stat().st_size > 0:
            return target
        url = f"{self.release_base}/{filename}"
        tmp = target.with_suffix(target.suffix + ".tmp")
        try:
            urllib.request.urlretrieve(url, str(tmp))
            os.replace(str(tmp), str(target))
        except Exception:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            raise
        return target

    def _ensure_tokenizer(self) -> Tokenizer:
        if self.tokenizer is None:
            path = self._ensure_asset("tokenizer.json")
            self.tokenizer = Tokenizer.from_file(str(path))
        return self.tokenizer

    def _ensure_dt(self) -> dict:
        if self.dt_bundle is None:
            path = self._ensure_asset("E07_dt.json")
            self.dt_bundle = json.loads(path.read_text(encoding="utf-8"))
            self.dt_pattern = re.compile(self.dt_bundle["token_pattern"])
        return self.dt_bundle

    def _load_onnx_session(self, exp_id: str) -> ort.InferenceSession:
        meta = META_BY_ID[exp_id]
        path = self._ensure_asset(meta["asset"])
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        so.enable_cpu_mem_arena = False
        so.enable_mem_pattern = True
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])

    def clear_onnx(self) -> None:
        self.current_session = None
        self.current_id = None
        gc.collect()

    def predict(self, exp_id: str, input_text: str) -> dict:
        if exp_id not in META_BY_ID:
            raise ValueError(f"Model {exp_id} tidak tersedia pada backend ONNX.")
        if not isinstance(input_text, str) or not input_text.strip():
            raise ValueError("Input teks tidak boleh kosong.")

        meta = META_BY_ID[exp_id]
        with self.lock:
            t_load = time.perf_counter()
            if meta["type"] == "dt_json":
                bundle = self._ensure_dt()
                loading_time = time.perf_counter() - t_load
                t_inf = time.perf_counter()
                vocab = bundle["vocabulary"]
                tr = bundle["tree"]
                cl, cr, feat, thr, pr = (
                    tr["children_left"],
                    tr["children_right"],
                    tr["feature"],
                    tr["threshold"],
                    tr["probs"],
                )
                counts: Dict[int, int] = {}
                assert self.dt_pattern is not None
                for tok in self.dt_pattern.findall(input_text.lower()):
                    idx = vocab.get(tok)
                    if idx is not None:
                        counts[idx] = counts.get(idx, 0) + 1
                node = 0
                while cl[node] != -1:
                    f = feat[node]
                    node = cl[node] if counts.get(f, 0) <= thr[node] else cr[node]
                raw_probs = pr[node]
                classes = bundle["classes"]
                probabilities = {
                    label: float(raw_probs[classes.index(label)])
                    for label in LABEL_ORDER
                }
                prediction = max(LABEL_ORDER, key=lambda l: probabilities[l])
                inference_time_ms = (time.perf_counter() - t_inf) * 1000.0
            else:
                tok = self._ensure_tokenizer()
                if self.current_id != exp_id or self.current_session is None:
                    self.clear_onnx()
                    self.current_session = self._load_onnx_session(exp_id)
                    self.current_id = exp_id
                loading_time = time.perf_counter() - t_load

                max_len = int(meta["max_length"])
                tok.enable_truncation(max_length=max_len)
                tok.enable_padding(pad_id=0, pad_token="[PAD]", length=max_len)
                enc = tok.encode(input_text)
                feed = {
                    "input_ids": np.array([enc.ids], dtype=np.int64),
                    "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
                    "token_type_ids": np.array([enc.type_ids], dtype=np.int64),
                }
                t_inf = time.perf_counter()
                logits = self.current_session.run(["logits"], feed)[0]
                probs = _softmax(logits)[0]
                inference_time_ms = (time.perf_counter() - t_inf) * 1000.0

                probabilities = {
                    label: float(probs[i]) for i, label in enumerate(LABEL_ORDER)
                }
                prediction = LABEL_ORDER[int(np.argmax(probs))]

            return {
                "experiment_id": exp_id,
                "prediction": prediction,
                "probabilities": probabilities,
                "confidence": probabilities[prediction],
                "inference_time_ms": inference_time_ms,
                "loading_time_seconds": loading_time,
                "metadata": meta,
            }

