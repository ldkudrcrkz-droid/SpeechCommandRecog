import csv
import json
import re
import threading
from datetime import datetime
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"


# ---------------------------------------------------------------------------
# Word Error Rate
# ---------------------------------------------------------------------------

def tokenize(text):
    text = text.lower()
    text = re.sub(r"[^\w\s']", " ", text)
    return text.split()


def align(reference, hypothesis):
    """
    Word-level alignment. Returns a list of (type, ref_word, hyp_word)
    where type is C (correct), S (substitution), D (deletion), I (insertion).
    """
    ref = tokenize(reference)
    hyp = tokenize(hypothesis)
    n, m = len(ref), len(hyp)

    dist = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dist[i][0] = i
    for j in range(1, m + 1):
        dist[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dist[i][j] = min(
                dist[i - 1][j - 1] + cost,
                dist[i - 1][j] + 1,
                dist[i][j - 1] + 1,
            )

    result = []
    i, j = n, m
    while i > 0 or j > 0:
        if (i > 0 and j > 0
                and dist[i][j] == dist[i - 1][j - 1]
                + (0 if ref[i - 1] == hyp[j - 1] else 1)):
            kind = "C" if ref[i - 1] == hyp[j - 1] else "S"
            result.append((kind, ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and dist[i][j] == dist[i - 1][j] + 1:
            result.append(("D", ref[i - 1], ""))
            i -= 1
        else:
            result.append(("I", "", hyp[j - 1]))
            j -= 1

    result.reverse()
    return result


def wer(reference, hypothesis):
    """WER = (S + D + I) / N. Returns a dict with the counts."""
    steps = align(reference, hypothesis)
    s = sum(1 for k, _, _ in steps if k == "S")
    d = sum(1 for k, _, _ in steps if k == "D")
    i = sum(1 for k, _, _ in steps if k == "I")
    n = len(tokenize(reference))
    rate = (s + d + i) / n if n else (0.0 if not tokenize(hypothesis) else 1.0)
    return {"wer": rate, "S": s, "D": d, "I": i, "N": n}


# ---------------------------------------------------------------------------
# Live session metrics
# ---------------------------------------------------------------------------

def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


class SessionMetrics:
    """
    Thread-safe collector for latency and real-time factor.

    - RTF: processing time / audio time per 100 ms chunk (< 1 = real-time).
    - first_partial_s: speech onset -> first partial transcription.
    - endpoint_delay_s: last text change -> endpoint (trailing-silence wait).
    - onset_to_command_s: speech onset -> command sent to the game.

    Onset is estimated with a simple energy threshold, so these latencies
    are approximations. State this in the report.
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.model_name = ""
        self.model_load_s = None
        self.reset()

    def reset(self):
        with self.lock:
            self.proc_total = 0.0
            self.audio_total = 0.0
            self.last_rtf = None
            self.rows = []

    def record_chunk(self, proc_seconds, audio_seconds):
        with self.lock:
            self.proc_total += proc_seconds
            self.audio_total += audio_seconds
            if audio_seconds > 0:
                self.last_rtf = proc_seconds / audio_seconds

    def add_utterance(self, row):
        with self.lock:
            self.rows.append(dict(row))

    def snapshot(self):
        with self.lock:
            rtf = (self.proc_total / self.audio_total
                   if self.audio_total > 0 else None)
            return {
                "rtf_avg": rtf,
                "rtf_last": self.last_rtf,
                "utterances": len(self.rows),
                "first_partial_s": _mean(
                    [r.get("first_partial_s") for r in self.rows]),
                "endpoint_delay_s": _mean(
                    [r.get("endpoint_delay_s") for r in self.rows]),
                "onset_to_command_s": _mean(
                    [r.get("onset_to_command_s") for r in self.rows]),
                "model": self.model_name,
                "model_load_s": self.model_load_s,
            }

    def export(self, directory=LOG_DIR):
        """Write session CSV + summary JSON. Returns the CSV path."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        csv_path = directory / f"session_{stamp}.csv"
        fields = [
            "number", "text", "actions", "executed",
            "first_partial_s", "endpoint_delay_s", "onset_to_command_s",
            "model",
        ]

        with self.lock:
            rows = list(self.rows)

        with open(csv_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields,
                                    extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow(row)

        summary_path = directory / f"session_{stamp}_summary.json"
        with open(summary_path, "w", encoding="utf-8") as file:
            json.dump(self.snapshot(), file, indent=2)

        return csv_path
