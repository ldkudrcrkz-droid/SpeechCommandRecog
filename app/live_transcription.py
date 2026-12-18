import sys
import time

import sounddevice as sd

from asr_engine import (
    SAMPLE_RATE, DEFAULT_MODEL_NAME, discover_models, build_recognizer,
)
from command_interpreter import interpret_actions
from summary import describe_plan


# ==========================================
# SRFinal - Real-Time Speech Recognition (console)
# ==========================================

MICROPHONE_ID = 1
CHUNK_DURATION = 0.1
SAMPLES_PER_READ = int(SAMPLE_RATE * CHUNK_DURATION)


def main():
    models = discover_models()

    if DEFAULT_MODEL_NAME in models:
        model_name = DEFAULT_MODEL_NAME
    elif models:
        model_name = next(iter(models))
    else:
        raise FileNotFoundError(
            "No streaming model found in the models/ folder."
        )

    print(f"Loading model: {model_name}")
    recognizer = build_recognizer(models[model_name])
    stream = recognizer.create_stream()
    print("Model loaded successfully!")

    print("\n======================================")
    print(" SRFinal - Live Speech Recognition")
    print("======================================")
    print(f"Microphone ID: {MICROPHONE_ID}")
    print(f"Sample rate: {SAMPLE_RATE} Hz")
    print("Processing: Local CPU inference")
    print("\nSpeak into your microphone.")
    print("Press Ctrl+C to stop.\n")

    last_text = ""
    sentence_number = 1
    proc_total = 0.0
    audio_total = 0.0

    try:
        with sd.InputStream(
            device=MICROPHONE_ID,
            channels=1,
            samplerate=SAMPLE_RATE,
            blocksize=SAMPLES_PER_READ,
            dtype="float32",
        ) as microphone:

            print("Listening...\n")

            while True:
                samples, overflowed = microphone.read(SAMPLES_PER_READ)

                if overflowed:
                    print("\nWarning: Microphone input overflowed.")

                samples = samples.reshape(-1)

                t0 = time.perf_counter()
                stream.accept_waveform(SAMPLE_RATE, samples)

                while recognizer.is_ready(stream):
                    recognizer.decode_stream(stream)

                text = recognizer.get_result(stream)
                endpoint = recognizer.is_endpoint(stream)
                proc_total += time.perf_counter() - t0
                audio_total += CHUNK_DURATION

                if text and text != last_text:
                    print(f"\rLive transcription: {text}", end="", flush=True)
                    last_text = text

                if endpoint:
                    if text:
                        actions = interpret_actions(text)
                        print(f"\nFinal {sentence_number}: {text}")
                        print(f"Understood: {describe_plan(actions)}")
                        sentence_number += 1

                    recognizer.reset(stream)
                    last_text = ""
                    print("\nListening...\n")

    except KeyboardInterrupt:
        print("\n\nStopping speech recognition...")

    finally:
        if audio_total > 0:
            print(f"Average real-time factor: {proc_total / audio_total:.3f}")
        print("SRFinal stopped.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nApplication error: {error}")
        sys.exit(1)