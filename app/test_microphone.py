
import sounddevice as sd
import numpy as np

DEVICE_ID = 1
SAMPLE_RATE = 16000

def callback(indata, frames, time, status):
    if status:
        print("Status:", status)

    volume = np.sqrt(np.mean(indata ** 2))
    print(f"Microphone volume: {volume:.5f}")

print("Testing USB microphone...")
print("Speak into your microphone. Press Ctrl+C to stop.")

try:
    with sd.InputStream(
        device=DEVICE_ID,
        channels=1,
        samplerate=SAMPLE_RATE,
        dtype="float32",
        callback=callback
    ):
        while True:
            sd.sleep(1000)

except KeyboardInterrupt:
    print("\nMicrophone test stopped.")

except Exception as e:
    print("Microphone error:", repr(e))
