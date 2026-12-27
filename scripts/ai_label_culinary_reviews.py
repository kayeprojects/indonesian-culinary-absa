#!/usr/bin/env python3
"""Checkpointed AI-assisted labeling via a configured OpenAI-compatible API.

The model receives review_text only (plus local positional indices for joining).
This script does not use ratings, business names, categories, or other metadata
to determine labels. It refuses to create a final labeled file unless every
source row has exactly one valid model result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from urllib.parse import urlparse
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parent
EXPECTED_SOURCE_COLUMNS = [
    "review_id", "place_id", "place_name", "category", "rating",
    "review_text", "review_date", "source", "review_language",
]
ALLOWED_LABELS = {"Positif", "Netral", "Negatif", "PERLU_TINJAU"}
ALLOWED_CONFIDENCE = {"tinggi", "sedang", "rendah"}
SEED = 20261011
EXPECTED_V2_SHA256 = "c5539d8383487e3a240750004807e43aeac205235779109476d2afde13224501"
EXPECTED_TEMPLATE_V2_SHA256 = "d235ca19f3f4ff9f16dc28bc379ac1cd85994c2771c66398d82a3ed702fb2e32"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_expected_source(requested: Path, fallback: Path, expected_hash: str) -> Path:
    if requested.exists():
        return requested
    if fallback.exists() and sha256(fallback) == expected_hash:
        return fallback
    return requested


def parse_response(text: str, expected_n: int) -> list[dict[str, Any]]:
    data = json.loads(text)
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise ValueError("Response must be a JSON object with an 'items' array")
    items = data["items"]
    if len(items) != expected_n:
        raise ValueError(f"Expected {expected_n} items, received {len(items)}")
    normalized: dict[int, dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Each response item must be an object")
        index = item.get("index")
        if not isinstance(index, int) or index in normalized or not 0 <= index < expected_n:
            raise ValueError(f"Invalid/duplicate item index: {index!r}")
        label = item.get("sentiment_label")
        confidence = item.get("label_confidence")
        notes = item.get("annotation_notes")
        if label not in ALLOWED_LABELS:
            raise ValueError(f"Invalid label at batch index {index}: {label!r}")
        if confidence not in ALLOWED_CONFIDENCE:
            raise ValueError(f"Invalid confidence at batch index {index}: {confidence!r}")
        if not isinstance(notes, str) or not notes.strip():
            raise ValueError(f"Missing text-based rationale at batch index {index}")
        normalized[index] = {
            "sentiment_label": label,
            "label_confidence": confidence,
            "annotation_notes": notes.strip(),
        }
    if set(normalized) != set(range(expected_n)):
        raise ValueError("Response indices do not cover the complete batch")
    return [normalized[i] for i in range(expected_n)]


def call_model(base_url: str, api_key: str | None, model: str, texts: list[str], timeout: int) -> list[dict[str, Any]]:
    prompt = {
        "task": "Label sentiment for restaurant review text only.",
        "labels": {
            "Positif": "The understandable text overall expresses a positive experience or evaluation.",
            "Netral": "The text is understandable but factual or has no sufficiently clear polarity.",
            "Negatif": "The understandable text overall expresses a negative experience or evaluation.",
            "PERLU_TINJAU": "The text is uninterpretable, too ambiguous, irrelevant, or not responsibly classifiable.",
        },
        "rules": [
            "Use only the review_text strings. No rating, place, category, language metadata, or external assumptions are provided.",
            "Interpret Indonesian informal language, Javanese/Malang, code-switching, emojis, negation, sarcasm, and mixed opinions from context when possible.",
            "Do not force a class when a responsible interpretation is not possible; choose PERLU_TINJAU.",
            "Short text is not automatically Neutral.",
            "Provide confidence exactly as tinggi, sedang, or rendah.",
            "Give a short rationale grounded in the text, not a guessed user intent or external fact.",
            "Return exactly one result per input index, without omissions or extra indices.",
        ],
        "response_schema": {
            "items": [
                {"index": "integer", "sentiment_label": "one allowed label", "label_confidence": "tinggi|sedang|rendah", "annotation_notes": "short text-grounded reason"}
            ]
        },
        "reviews": [{"index": i, "review_text": text} for i, text in enumerate(texts)],
    }
    body = json.dumps({
        "model": model,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "Follow the labeling task exactly. Return valid JSON only."},
            {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
        ],
    }, ensure_ascii=False).encode("utf-8")
    endpoint = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    content = payload["choices"][0]["message"]["content"]
    return parse_response(content, len(texts))


def load_checkpoint(path: Path, n_rows: int, source_hash: str) -> dict[int, dict[str, str]]:
    results: dict[int, dict[str, str]] = {}
    if not path.exists():
        return results
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            index = record.get("index")
            if not isinstance(index, int) or not 0 <= index < n_rows:
                raise SystemExit(f"Invalid checkpoint index at line {line_number}")
            if index in results:
                raise SystemExit(f"Duplicate checkpoint row index {index}; refusing to continue")
            if record.get("source_sha256") != source_hash:
                raise SystemExit("Checkpoint berasal dari file sumber berbeda; refusing to resume")
            if record.get("sentiment_label") not in ALLOWED_LABELS:
                raise SystemExit(f"Invalid checkpoint label at line {line_number}")
            if record.get("label_confidence") not in ALLOWED_CONFIDENCE:
                raise SystemExit(f"Invalid checkpoint confidence at line {line_number}")
            results[index] = record
    return results


def write_report(path: Path, status: str, source: Path, rows: int, done: int, failed: int,
                 unprocessed: int, model_name: str, base_url: str, errors: list[str],
                 output_path: Path, qa_path: Path, counts: dict[str, int] | None = None,
                 confidence: dict[str, int] | None = None,
                 template_path: Path | None = None) -> None:
    count_table = "| Label | Jumlah |\n|---|---:|\n" + "\n".join(
        f"| {label} | {(counts or {}).get(label, 0):,} |" for label in ["Positif", "Netral", "Negatif", "PERLU_TINJAU"]
    )
    confidence_table = "| Keyakinan | Jumlah |\n|---|---:|\n" + "\n".join(
        f"| {level} | {(confidence or {}).get(level, 0):,} |" for level in ["tinggi", "sedang", "rendah"]
    )
    error_text = "\n".join(f"- {message}" for message in errors) if errors else "- Tidak ada kegagalan batch yang tercatat."
    unprocessed_text = "tidak dapat diverifikasi (sumber tidak tersedia)" if unprocessed < 0 else f"{unprocessed:,}"
    source_digest = sha256(source) if source.exists() else "tidak tersedia"
    template_digest = sha256(template_path) if template_path and template_path.exists() else "tidak tersedia"
    report = f"""# Laporan AI-assisted labeling

## Status proses

- Status: **{status}**.
- Sumber yang diminta: `{source}`.
- Baris sumber yang tervalidasi: **{rows:,}**.
- Baris berhasil diberi hasil model dan masuk checkpoint: **{done:,}**.
- Baris pada batch gagal: **{failed:,}**.
- Baris belum diproses: **{unprocessed_text}**.
- Sistem/model: `{model_name or '(belum dikonfigurasi)'}` melalui endpoint OpenAI-compatible `{base_url or '(belum dikonfigurasi)'}`.
- Hasil final yang hanya boleh dibuat setelah seluruh baris lolos: `{output_path}`.
- Sampel QA seed {SEED}: `{qa_path}`.
- SHA-256 sumber: `{source_digest}`; SHA-256 template: `{template_digest}`.

## Metode dan aturan

Script `ai_label_culinary_reviews.py` mengirim hanya `review_text` (dengan indeks batch untuk pencocokan) ke model. Rating, kategori, nama bisnis, ID bisnis, bahasa metadata, tanggal, dan metadata lainnya tidak disertakan pada prompt pelabelan. Model mengembalikan label, keyakinan, serta alasan singkat berbasis teks. Label yang diizinkan adalah Positif, Netral, Negatif, dan PERLU_TINJAU. Label bukan anotasi manual manusia dan penyelesaian pipeline bukan bukti bahwa kualitasnya telah tervalidasi.

Nama file bersufiks `_v2` tidak ditemukan setelah workspace ditata ulang. File modeling/template yang tersedia diterima hanya karena SHA-256-nya cocok persis dengan checksum v2 yang tercatat pada QA sebelumnya; kesesuaian `review_id`, `place_id`, dan `review_text` juga diverifikasi. File bersumber yang digunakan tetap read-only.

Hasil tiap batch yang valid ditulis ke checkpoint JSONL dan dapat dilanjutkan tanpa mengulang ID. Checkpoint diikat ke hash file sumber. File final/QA hanya dikeluarkan bila seluruh baris mempunyai tepat satu hasil valid. Kegagalan API atau respons tidak valid tidak diubah menjadi label. Jika nama file v2 tidak tersedia, script hanya menerima file alternatif bila hash-nya persis sama dengan hash v2 yang telah diverifikasi sebelumnya.

## Distribusi hasil aktual

{count_table}

### Tingkat keyakinan

{confidence_table}

Tabel distribusi adalah hasil aktual jika status selesai; pada proses belum selesai, distribusi ini hanya mencakup hasil checkpoint dan tidak mewakili seluruh dataset. Untuk status terhambat tanpa hasil model, angka nol berarti **belum ada label yang dihasilkan**, bukan distribusi kelas ulasan. Distribusi populasi tidak boleh disimpulkan dari sampel QA.

## Kegagalan / keterbatasan runtime

{error_text}

Keterbatasan mencakup kemampuan model memahami dialek/slang, konteks sarkasme, teks campuran, ketergantungan pada prompt, dan tidak adanya validasi manusia otomatis. Sampel QA acak 100 baris perlu ditinjau manusia sebelum label dipakai untuk training. Tidak ada model ML proyek yang dilatih oleh script ini.
"""
    path.write_text(report, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/processed/culinary_reviews_modeling_v2.csv")
    parser.add_argument("--template", type=Path, default=ROOT / "data/annotation/sentiment_annotation_template_v2.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/culinary_reviews_ai_labeled_v1.csv")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "data/processed/ai_labeling_checkpoint.jsonl")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/ai_labeling_report.md")
    parser.add_argument("--qa", type=Path, default=ROOT / "data/annotation/ai_labeling_qa.csv")
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--max-retries", type=int, default=3)
    args = parser.parse_args()

    # The workspace may organize/rename the exact v2 files. Accept an alternate
    # filename only when its full-file checksum matches the previously verified v2.
    args.input = resolve_expected_source(
        args.input, ROOT / "data/processed/culinary_reviews_modeling.csv", EXPECTED_V2_SHA256
    )
    args.template = resolve_expected_source(
        args.template, ROOT / "data/annotation/sentiment_annotation_template.csv", EXPECTED_TEMPLATE_V2_SHA256
    )

    base_url = os.environ.get("AI_LABELING_BASE_URL", "").strip()
    api_key = os.environ.get("AI_LABELING_API_KEY", "").strip()
    model_name = os.environ.get("AI_LABELING_MODEL", "").strip()
    local_hosts = {"localhost", "127.0.0.1", "::1"}
    local_backend = bool(base_url and urlparse(base_url).hostname in local_hosts)
    errors: list[str] = []
    if not args.input.exists():
        message = "Input culinary_reviews_modeling_v2.csv tidak ditemukan; template v2 juga tidak tersedia. Tidak ada baris yang diproses. Jangan gunakan dataset versi lain sebagai pengganti. Jumlah baris yang belum diproses tidak dapat diverifikasi tanpa file tersebut."
        if not (base_url and api_key and model_name):
            message += " Backend API juga belum dikonfigurasi; tidak ditemukan model lokal yang dapat digunakan."
        write_report(args.report, "TERHAMBAT", args.input, 0, 0, 0, -1, model_name, base_url, [message], args.output, args.qa, template_path=args.template)
        print(message, file=sys.stderr)
        return 2
    if not args.template.exists():
        message = "Template v2 tidak ditemukan; validasi silang sumber tidak dapat dilakukan dan labeling dihentikan."
        write_report(args.report, "TERHAMBAT", args.input, 0, 0, 0, -1, model_name, base_url, [message], args.output, args.qa, template_path=args.template)
        print(message, file=sys.stderr)
        return 2
    if args.batch_size < 1 or args.max_retries < 0:
        parser.error("batch-size harus positif dan max-retries tidak negatif")

    source = pd.read_csv(args.input, keep_default_na=False)
    template = pd.read_csv(args.template, keep_default_na=False)
    if list(source.columns) != EXPECTED_SOURCE_COLUMNS:
        raise SystemExit(f"Struktur kolom tidak sesuai: {list(source.columns)}")
    if source.review_id.eq("").any() or source.review_id.duplicated().any():
        raise SystemExit("review_id kosong/duplikat; tidak memulai proses labeling")
    if source.review_text.eq("").any() or source.review_text.str.strip().eq("").any():
        raise SystemExit("review_text kosong/whitespace ditemukan; perlu resolusi sebelum labeling")
    for column in ["review_id", "place_id", "review_text"]:
        if column not in template or not source[column].reset_index(drop=True).equals(template[column].reset_index(drop=True)):
            raise SystemExit(f"Template tidak cocok dengan sumber pada {column}; labeling dihentikan")
    if not (base_url and model_name) or (not api_key and not local_backend):
        message = (
            "Model AI yang melayani percakapan tersedia untuk interaksi langsung, tetapi environment tidak menyediakan "
            "tool/API untuk memanggil model percakapan tersebut dari script secara batch. Tidak ditemukan Ollama/LM Studio/llama runtime, "
            "endpoint lokal, paket inference, atau konfigurasi provider. Opsi lokal: jalankan Ollama lalu set AI_LABELING_BASE_URL "
            "dan AI_LABELING_MODEL (API key tidak diperlukan untuk localhost); provider non-lokal juga memerlukan AI_LABELING_API_KEY. "
            "Tidak ada teks yang dikirim ke mana pun."
        )
        write_report(args.report, "TERHAMBAT", args.input, len(source), 0, 0, len(source), model_name, base_url,
                     [message], args.output, args.qa, template_path=args.template)
        print(f"{message} Berhasil 0, gagal 0, belum diproses {len(source)}.", file=sys.stderr)
        return 2
    initial_hash = sha256(args.input)
    initial_template_hash = sha256(args.template)
    results = load_checkpoint(args.checkpoint, len(source), initial_hash)
    missing_indices = [i for i in range(len(source)) if i not in results]
    failures = 0
    for start in range(0, len(missing_indices), args.batch_size):
        batch_indices = missing_indices[start:start + args.batch_size]
        texts = [str(source.iloc[i].review_text) for i in batch_indices]
        batch_output: list[dict[str, Any]] | None = None
        last_error = ""
        for attempt in range(args.max_retries + 1):
            try:
                batch_output = call_model(base_url, api_key, model_name, texts, args.timeout)
                break
            except Exception as exc:  # network/model errors are recorded, never labeled by fallback heuristics
                last_error = f"batch start index {batch_indices[0]} attempt {attempt + 1}: {type(exc).__name__}: {exc}"
                if attempt < args.max_retries:
                    time.sleep(min(2 ** attempt, 10))
        if batch_output is None:
            failures += len(batch_indices)
            errors.append(last_error)
            continue
        records = []
        for local_index, output in enumerate(batch_output):
            source_index = batch_indices[local_index]
            record = {"index": source_index, "source_sha256": initial_hash, **output}
            records.append(record)
            results[source_index] = record
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        with args.checkpoint.open("a", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    if sha256(args.input) != initial_hash or sha256(args.template) != initial_template_hash:
        raise SystemExit("Sumber/template berubah saat labeling; hentikan dan periksa integritas.")
    done = len(results)
    unprocessed = len(source) - done
    if unprocessed:
        write_report(args.report, "BELUM LENGKAP", args.input, len(source), done, failures, unprocessed,
                     model_name, base_url, errors, args.output, args.qa,
                     pd.Series([r["sentiment_label"] for r in results.values()]).value_counts().to_dict(),
                     pd.Series([r["label_confidence"] for r in results.values()]).value_counts().to_dict(),
                     template_path=args.template)
        print(f"Belum lengkap: berhasil {done}, gagal batch {failures}, belum diproses {unprocessed}; final CSV tidak dibuat.")
        return 1

    output = source.copy()
    ordered = [results[i] for i in range(len(source))]
    output["sentiment_label"] = [r["sentiment_label"] for r in ordered]
    output["label_confidence"] = [r["label_confidence"] for r in ordered]
    output["annotation_notes"] = [r["annotation_notes"] for r in ordered]
    output["labeling_method"] = "AI-assisted"
    if output.review_id.duplicated().any() or output.sentiment_label.isin(ALLOWED_LABELS).sum() != len(source):
        raise SystemExit("Validasi ID/label gagal; final CSV tidak dibuat.")
    if not output.review_text.equals(source.review_text):
        raise SystemExit("Teks berubah; final CSV tidak dibuat.")

    rng = random.Random(SEED)
    chosen = sorted(rng.sample(range(len(output)), min(100, len(output))))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.qa.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False, encoding="utf-8-sig")
    output.iloc[chosen].to_csv(args.qa, index=False, encoding="utf-8-sig")
    label_counts = output.sentiment_label.value_counts().to_dict()
    confidence_counts = output.label_confidence.value_counts().to_dict()
    write_report(args.report, "SELESAI (label AI-assisted; belum tervalidasi manusia)", args.input,
                 len(source), done, failures, 0, model_name, base_url, errors, args.output, args.qa,
                 label_counts, confidence_counts, template_path=args.template)
    print(f"Selesai: {done} baris; label distribution={label_counts}; confidence={confidence_counts}")
    print(f"Output: {args.output}; QA sample: {args.qa}; report: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
