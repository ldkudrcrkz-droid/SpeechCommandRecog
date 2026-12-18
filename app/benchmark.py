"""
Benchmark mode: feeds recorded WAV files through the SAME streaming
pipeline as the live app (100 ms chunks) and measures accuracy + speed.

Usage (from the app/ folder):
    python benchmark.py --manifest ../data/benchmark.csv
    python benchmark.py --manifest ../data/benchmark.csv --model <model folder name>

Manifest CSV columns:
    wav        path to a WAV file (relative to the manifest file)
    reference  what was actually said (for WER)
    expected   optional, expected intents separated by '|'
               e.g. MOVE_LEFT|INTERACT   (for command accuracy)
    condition  optional label, e.g. clean / noise / fast / accent
    speaker    optional label

Outputs (in ../logs): benchmark_results_*.csv and benchmark_errors_*.csv
"""

import argparse
import csv
import time
import wave
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from asr_engine import (
    SAMPLE_RATE, DEFAULT_MODEL_NAME, discover_models, build_recognizer,
)
from command_interpreter import interpret_actions
from metrics import LOG_DIR, wer, align

CHUNK_SECONDS = 0.1
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_SECONDS)
TAIL_SILENCE_SECONDS = 2.0
ONSET_RMS = 0.015


def load_wav(path):
    """Load a PCM16 WAV as mono float32 at 16 kHz."""
    with wave.open(str(path), "rb") as wav:
        if wav.getsampwidth() != 2:
            raise ValueError(f"{path}: only 16-bit PCM WAV is supported")
        rate = wav.getframerate()
        channels = wav.getnchannels()
        frames = wav.readframes(wav.getnframes())

    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    if rate != SAMPLE_RATE:
        target_len = int(len(audio) * SAMPLE_RATE / rate)
        audio = np.interp(
            np.linspace(0, len(audio) - 1, target_len),
            np.arange(len(audio)),
            audio,
        ).astype(np.float32)

    return audio


def transcribe_streaming(recognizer, audio):
    """
    Stream audio chunk by chunk. Returns
    (text, rtf, first_partial_audio_seconds).
    first_partial is measured in audio time: how much speech had to be
    heard after onset before the first partial text appeared.
    """
    stream = recognizer.create_stream()
    tail = np.zeros(int(TAIL_SILENCE_SECONDS * SAMPLE_RATE), dtype=np.float32)
    signal = np.concatenate([audio, tail])

    segments = []
    proc_total = 0.0
    onset_index = None
    first_partial_index = None

    chunks = range(0, len(signal), CHUNK_SAMPLES)
    for index, start in enumerate(chunks):
        chunk = signal[start:start + CHUNK_SAMPLES]

        if onset_index is None and len(chunk) and \
                float(np.sqrt(np.mean(chunk ** 2))) > ONSET_RMS:
            onset_index = index

        t0 = time.perf_counter()
        stream.accept_waveform(SAMPLE_RATE, chunk)
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        text = recognizer.get_result(stream)
        endpoint = recognizer.is_endpoint(stream)
        proc_total += time.perf_counter() - t0

        if text and first_partial_index is None:
            first_partial_index = index

        if endpoint:
            if text:
                segments.append(text)
            recognizer.reset(stream)

    # Flush whatever remains.
    t0 = time.perf_counter()
    stream.input_finished()
    while recognizer.is_ready(stream):
        recognizer.decode_stream(stream)
    text = recognizer.get_result(stream)
    proc_total += time.perf_counter() - t0
    if text:
        segments.append(text)

    audio_seconds = len(signal) / SAMPLE_RATE
    rtf = proc_total / audio_seconds if audio_seconds else 0.0

    first_partial = None
    if onset_index is not None and first_partial_index is not None:
        first_partial = max(0, first_partial_index - onset_index) * CHUNK_SECONDS

    return " ".join(segments).strip(), rtf, first_partial


def read_manifest(path):
    path = Path(path)
    rows = []
    with open(path, newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            row["_wav"] = (path.parent / row["wav"]).resolve()
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description="SRFinal benchmark")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    args = parser.parse_args()

    models = discover_models()
    if args.model not in models:
        raise SystemExit(
            f"Model '{args.model}' not found. Available: {list(models)}"
        )

    print(f"Loading model: {args.model}")
    recognizer = build_recognizer(models[args.model])

    rows = read_manifest(args.manifest)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    results = []
    error_rows = []

    for number, row in enumerate(rows, start=1):
        audio = load_wav(row["_wav"])
        hypothesis, rtf, first_partial = transcribe_streaming(
            recognizer, audio
        )

        reference = row.get("reference", "")
        score = wer(reference, hypothesis)
        condition = row.get("condition") or "unspecified"

        expected = [
            e.strip() for e in (row.get("expected") or "").split("|")
            if e.strip()
        ]
        predicted_regex = [
            a.intent for a in interpret_actions(hypothesis, fuzzy=False)
        ]
        predicted_fuzzy = [
            a.intent for a in interpret_actions(hypothesis, fuzzy=True)
        ]

        results.append({
            "number": number,
            "wav": row["wav"],
            "condition": condition,
            "speaker": row.get("speaker", ""),
            "reference": reference,
            "hypothesis": hypothesis,
            "S": score["S"], "D": score["D"], "I": score["I"],
            "N": score["N"], "wer": round(score["wer"], 4),
            "rtf": round(rtf, 4),
            "first_partial_audio_s": first_partial,
            "expected": "|".join(expected),
            "predicted_regex": "|".join(predicted_regex),
            "predicted_fuzzy": "|".join(predicted_fuzzy),
            "intent_ok_regex": (predicted_regex == expected) if expected else "",
            "intent_ok_fuzzy": (predicted_fuzzy == expected) if expected else "",
        })

        for kind, ref_word, hyp_word in align(reference, hypothesis):
            if kind != "C":
                error_rows.append({
                    "number": number,
                    "condition": condition,
                    "reference_word": ref_word,
                    "system_word": hyp_word,
                    "error_type": {"S": "Substitution", "D": "Deletion",
                                   "I": "Insertion"}[kind],
                })

        print(f"[{number}/{len(rows)}] {condition:12s} "
              f"WER {score['wer']:.2%}  RTF {rtf:.3f}  | {hypothesis}")

    # ---- write files ----
    results_path = LOG_DIR / f"benchmark_results_{stamp}.csv"
    with open(results_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    errors_path = LOG_DIR / f"benchmark_errors_{stamp}.csv"
    with open(errors_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["number", "condition", "reference_word",
                        "system_word", "error_type"],
        )
        writer.writeheader()
        writer.writerows(error_rows)

    # ---- per-condition summary (corpus-level WER) ----
    groups = defaultdict(list)
    for r in results:
        groups[r["condition"]].append(r)

    print("\n=== Summary by condition ===")
    print(f"{'condition':14s}{'files':>6s}{'WER':>9s}{'RTF':>8s}"
          f"{'regex':>8s}{'fuzzy':>8s}")

    for condition, items in groups.items():
        errors = sum(r["S"] + r["D"] + r["I"] for r in items)
        words = sum(r["N"] for r in items)
        corpus_wer = errors / words if words else 0.0
        mean_rtf = sum(r["rtf"] for r in items) / len(items)

        labelled = [r for r in items if r["expected"]]
        if labelled:
            regex_acc = sum(1 for r in labelled if r["intent_ok_regex"]) / len(labelled)
            fuzzy_acc = sum(1 for r in labelled if r["intent_ok_fuzzy"]) / len(labelled)
            regex_text, fuzzy_text = f"{regex_acc:.0%}", f"{fuzzy_acc:.0%}"
        else:
            regex_text = fuzzy_text = "-"

        print(f"{condition:14s}{len(items):6d}{corpus_wer:9.2%}"
              f"{mean_rtf:8.3f}{regex_text:>8s}{fuzzy_text:>8s}")

    print(f"\nSaved: {results_path}")
    print(f"Saved: {errors_path}")


if __name__ == "__main__":
    main()
