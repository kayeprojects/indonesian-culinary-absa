
import json
import gc
import time
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import joblib

from transformers import (
    AutoConfig,
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from peft import PeftModel

# ==================================================
# 1. Konfigurasi project
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DEPLOY_DIR = BASE_DIR / "deployment_models"
LORA_DIR = BASE_DIR / "lora_results" / "final"
OPT_DIR = BASE_DIR / "optimization_results"

REGISTRY_PATH = DEPLOY_DIR / "model_registry.json"

DEVICE = torch.device("cpu")

LABEL_ORDER = [
    "positive",
    "neutral",
    "negative",
    "others"
]

LABEL2ID = {
    label: i for i, label in enumerate(LABEL_ORDER)
}

ID2LABEL = {
    i: label for i, label in enumerate(LABEL_ORDER)
}

BERT_MODEL_NAME = "indolem/indobertweet-base-uncased"


def read_json(path):

    with open(path, encoding="utf-8") as f:
        return json.load(f)


def get_registry():

    return read_json(REGISTRY_PATH)


def get_ready_models():

    return [
        row for row in get_registry()
        if row["status"] == "READY"
    ]


# ==================================================
# 2. Arsitektur BiLSTM
# ==================================================

class BiLSTMDeployment(nn.Module):

    def __init__(self, vsz, edim, hdim, ncls, drop):

        super().__init__()

        self.emb = nn.Embedding(
            vsz, edim, padding_idx=0
        )

        self.lstm = nn.LSTM(
            edim,
            hdim,
            batch_first=True,
            bidirectional=True,
            num_layers=2,
            dropout=drop
        )

        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(hdim * 2, ncls)

    def forward(self, x):

        out, _ = self.lstm(self.emb(x))

        return self.fc(
            self.drop(out.mean(dim=1))
        )


# ==================================================
# 3. Sistem pemuatan model
# ==================================================

def load_model(exp_id):

    registry = {
        row["experiment_id"]: row
        for row in get_registry()
    }

    if exp_id not in registry:

        raise ValueError(
            f"Experiment {exp_id} tidak ditemukan."
        )

    record = registry[exp_id]

    if record["status"] != "READY":

        raise ValueError(
            f"Model {exp_id} belum tersedia."
        )

    exp_num = int(exp_id[1:])

    # Decision Tree E01–E15
    if exp_num <= 15:

        path = DEPLOY_DIR / f"{exp_id}_DecisionTree"

        return {
            "type": "dt",
            "model": joblib.load(
                path / "model.joblib"
            ),
            "vectorizer": joblib.load(
                path / "vectorizer.joblib"
            ),
            "metadata": read_json(
                path / "metadata.json"
            )
        }

    # BiLSTM E16–E20
    elif exp_num <= 20:

        path = DEPLOY_DIR / f"{exp_id}_BiLSTM"

        m = read_json(path / "metadata.json")

        assert m["label_order"] == LABEL_ORDER

        vocab = read_json(path / "vocab.json")

        model = BiLSTMDeployment(
            m["vocab_size"],
            m["embedding_dim"],
            m["hidden_dim"],
            m["num_labels"],
            m["dropout"]
        )

        state = torch.load(
            path / "model.pt",
            map_location="cpu",
            weights_only=True
        )

        model.load_state_dict(state)
        model.eval()

        return {
            "type": "bilstm",
            "model": model,
            "vocab": vocab,
            "max_length": m["max_length"],
            "metadata": m
        }

    # IndoBERTweet Full Fine-Tuning E21–E25
    elif exp_num <= 25:

        path = DEPLOY_DIR / f"{exp_id}_IndoBERTweet"

        m = read_json(path / "metadata.json")

        assert m["label_order"] == LABEL_ORDER

        tokenizer = AutoTokenizer.from_pretrained(
            str(path),
            local_files_only=True
        )

        model = AutoModelForSequenceClassification.from_pretrained(
            str(path),
            local_files_only=True
        ).float().to(DEVICE)

        model.eval()

        return {
            "type": "bert",
            "model": model,
            "tokenizer": tokenizer,
            "max_length": m["max_length"],
            "metadata": m
        }

    # IndoBERTweet + LoRA E26–E30 & E32 Optimized
    elif exp_num <= 30 or exp_id == "E32":

        path = LORA_DIR / exp_id

        data = read_json(path / "results.json")
        m = data["result"]

        assert data["label_order"] == LABEL_ORDER

        tokenizer = AutoTokenizer.from_pretrained(
            str(path),
            local_files_only=True
        )

        config = AutoConfig.from_pretrained(
            BERT_MODEL_NAME
        )

        config.num_labels = len(LABEL_ORDER)
        config.label2id = LABEL2ID
        config.id2label = ID2LABEL

        base_model = AutoModelForSequenceClassification.from_pretrained(
            BERT_MODEL_NAME,
            config=config
        ).float()

        model = PeftModel.from_pretrained(
            base_model,
            str(path),
            is_trainable=False
        ).to(DEVICE)

        model.eval()

        return {
            "type": "lora",
            "model": model,
            "tokenizer": tokenizer,
            "max_length": m["hyperparameters"]["max_length"],
            "metadata": m
        }

    # IndoBERTweet Optimized E31 (BERT_Trial_03)
    elif exp_id == "E31":

        path = OPT_DIR / "BERT_Trial_03"
        data = read_json(OPT_DIR / "E31_BERT_final_results.json")

        assert data["label_order"] == LABEL_ORDER

        tokenizer = AutoTokenizer.from_pretrained(
            str(path),
            local_files_only=True
        )

        model = AutoModelForSequenceClassification.from_pretrained(
            str(path),
            local_files_only=True
        ).float().to(DEVICE)

        model.eval()

        max_length = int(data["selected_config"]["max_length"])

        return {
            "type": "bert",
            "model": model,
            "tokenizer": tokenizer,
            "max_length": max_length,
            "metadata": data["result"]
        }

    else:
        raise ValueError(
            f"Experiment {exp_id} belum didukung oleh inference engine."
        )


# ==================================================
# 4. Cache satu model untuk menghemat RAM
# ==================================================

class InferenceEngine:

    def __init__(self):

        self.current_id = None
        self.current_model = None
        self.lock = threading.RLock()

    def clear(self):

        with self.lock:

            self.current_model = None
            self.current_id = None

            gc.collect()

    def predict(self, exp_id, input_text):

        if not isinstance(input_text, str):
            raise ValueError("Input harus berupa teks.")

        if not input_text.strip():
            raise ValueError("Input teks tidak boleh kosong.")

        with self.lock:

            # Memuat model jika pilihan model berubah
            loading_start = time.perf_counter()

            if self.current_id != exp_id:

                self.clear()

                self.current_model = load_model(exp_id)
                self.current_id = exp_id

            loading_time = (
                time.perf_counter() - loading_start
            )

            bundle = self.current_model
            model = bundle["model"]

            inference_start = time.perf_counter()

            # Decision Tree
            if bundle["type"] == "dt":

                x = bundle["vectorizer"].transform(
                    [input_text]
                )

                prediction = str(model.predict(x)[0])

                probs = model.predict_proba(x)[0]

                probabilities = {
                    label: float(
                        probs[list(model.classes_).index(label)]
                    )
                    for label in LABEL_ORDER
                }

            # BiLSTM
            elif bundle["type"] == "bilstm":

                vocab = bundle["vocab"]
                max_len = bundle["max_length"]

                ids = [
                    vocab.get(word, 1)
                    for word in input_text.split()[:max_len]
                ]

                ids += [0] * (max_len - len(ids))

                x = torch.tensor(
                    [ids], dtype=torch.long
                )

                with torch.inference_mode():

                    probs = torch.softmax(
                        model(x), dim=1
                    )[0]

                prediction = LABEL_ORDER[
                    probs.argmax().item()
                ]

                probabilities = {
                    label: float(probs[i].item())
                    for i, label in enumerate(LABEL_ORDER)
                }

            # IndoBERTweet dan LoRA
            else:

                inputs = bundle["tokenizer"](
                    input_text,
                    padding="max_length",
                    truncation=True,
                    max_length=bundle["max_length"],
                    return_tensors="pt"
                )

                inputs = {
                    k: v.to(DEVICE)
                    for k, v in inputs.items()
                }

                with torch.inference_mode():

                    logits = model(**inputs).logits

                    probs = torch.softmax(
                        logits, dim=1
                    )[0].cpu()

                prediction = LABEL_ORDER[
                    probs.argmax().item()
                ]

                probabilities = {
                    label: float(probs[i].item())
                    for i, label in enumerate(LABEL_ORDER)
                }

            inference_time = (
                time.perf_counter() - inference_start
            )

            assert prediction in LABEL_ORDER

            assert all(
                np.isfinite(p) and 0 <= p <= 1
                for p in probabilities.values()
            )

            assert np.isclose(
                sum(probabilities.values()), 1.0
            )

            return {
                "experiment_id": exp_id,
                "prediction": prediction,
                "probabilities": probabilities,
                "confidence": probabilities[prediction],
                "inference_time_ms": inference_time * 1000,
                "loading_time_seconds": loading_time,
                "metadata": bundle["metadata"]
            }
