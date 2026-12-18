"""
Shared speech-recognition setup used by main.py, live_transcription.py
and benchmark.py, so every entry point loads models the same way.
"""

from dataclasses import dataclass
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_DIR / "models"

SAMPLE_RATE = 16000
DEFAULT_MODEL_NAME = "sherpa-onnx-streaming-zipformer-en-2023-06-21"

# Endpoint detection = how long a pause ends an utterance.
# Shorter values make commands fire sooner but may cut sentences.
# sherpa-onnx defaults are 2.4 / 1.2 / 20.0. These are good experiment
# variables for the report.
ENDPOINT_RULE1_SILENCE = 1.4   # silence even if nothing was decoded
ENDPOINT_RULE2_SILENCE = 0.7   # silence after speech was decoded
ENDPOINT_RULE3_MAX_UTTERANCE = 12.0


@dataclass
class ModelFiles:
    name: str
    encoder: Path
    decoder: Path
    joiner: Path
    tokens: Path


def _pick(folder, prefix):
    """Prefer the int8 file, fall back to the full-precision one."""
    int8 = sorted(folder.glob(f"{prefix}*int8.onnx"))
    if int8:
        return int8[0]
    plain = sorted(folder.glob(f"{prefix}*.onnx"))
    return plain[0] if plain else None


def discover_models():
    """
    Find streaming transducer models inside the models/ folder.
    A folder counts if its name contains 'streaming' and it holds
    tokens.txt plus encoder / decoder / joiner onnx files.
    Returns {model_name: ModelFiles}.
    """
    found = {}

    if not MODELS_DIR.is_dir():
        return found

    for folder in sorted(MODELS_DIR.iterdir()):
        if not folder.is_dir() or "streaming" not in folder.name.lower():
            continue

        tokens = folder / "tokens.txt"
        encoder = _pick(folder, "encoder")
        decoder = _pick(folder, "decoder")
        joiner = _pick(folder, "joiner")

        if tokens.is_file() and encoder and decoder and joiner:
            found[folder.name] = ModelFiles(
                folder.name, encoder, decoder, joiner, tokens
            )

    return found


def build_recognizer(files, num_threads=2):
    """Create an OnlineRecognizer for a ModelFiles entry."""
    import sherpa_onnx

    common = dict(
        tokens=str(files.tokens),
        encoder=str(files.encoder),
        decoder=str(files.decoder),
        joiner=str(files.joiner),
        num_threads=num_threads,
        sample_rate=SAMPLE_RATE,
        feature_dim=80,
        decoding_method="greedy_search",
        enable_endpoint_detection=True,
        provider="cpu",
    )

    try:
        return sherpa_onnx.OnlineRecognizer.from_transducer(
            rule1_min_trailing_silence=ENDPOINT_RULE1_SILENCE,
            rule2_min_trailing_silence=ENDPOINT_RULE2_SILENCE,
            rule3_min_utterance_length=ENDPOINT_RULE3_MAX_UTTERANCE,
            **common,
        )
    except TypeError:
        # Older sherpa-onnx versions: fall back to default endpoint rules.
        return sherpa_onnx.OnlineRecognizer.from_transducer(**common)
