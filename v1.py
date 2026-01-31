#!/usr/bin/env python3
"""
Unified voice-to-text daemon: hotkey -> record -> Parakeet -> Cerebras -> clipboard
"""
import sys
import os
import json

# Preload CUDA libraries from venv site-packages (makes LD_LIBRARY_PATH unnecessary)
import ctypes
import site
_sp = site.getsitepackages()[0]
ctypes.CDLL(os.path.join(_sp, "nvidia/cudnn/lib/libcudnn.so.9"), mode=ctypes.RTLD_GLOBAL)
ctypes.CDLL(os.path.join(_sp, "nvidia/cublas/lib/libcublas.so.12"), mode=ctypes.RTLD_GLOBAL)
del _sp

import threading
import subprocess
import urllib.request
from pathlib import Path
from queue import Queue
from dataclasses import dataclass

# Audio
import sounddevice as sd
import numpy as np

# Hotkey detection
import evdev
from evdev import ecodes

# Transcription
import onnx_asr

# ============================================================================
# Configuration
# ============================================================================

HOTKEY = ecodes.KEY_F12
SAMPLE_RATE = 16000
MODEL_NAME = "nemo-parakeet-tdt-0.6b-v3"

SYSTEM_PROMPT = (Path(__file__).parent / "system.md").read_text()


def get_openrouter_key() -> str | None:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        env_file = Path.home() / ".env_vars"
        if env_file.exists():
            for line in env_file.read_text().splitlines():
                if line.startswith("export OPENROUTER_API_KEY="):
                    key = line.split("=", 1)[1].strip().strip('"').strip("'")
                    break
    return key


# ============================================================================
# Components
# ============================================================================

@dataclass
class State:
    recording: bool = False
    audio_data: list = None

    def __post_init__(self):
        self.audio_data = []


def load_model():
    """Load Parakeet model with CUDA."""
    sys.stdout.write("Loading Parakeet model... ")
    sys.stdout.flush()

    model = onnx_asr.load_model(MODEL_NAME, providers=["CUDAExecutionProvider"])
    print("done", flush=True)
    return model


def find_keyboards() -> list[evdev.InputDevice]:
    """Find keyboard devices."""
    keyboards = []
    for path in evdev.list_devices():
        try:
            dev = evdev.InputDevice(path)
            caps = dev.capabilities()
            if ecodes.EV_KEY in caps and HOTKEY in caps[ecodes.EV_KEY]:
                keyboards.append(dev)
                print(f"Found keyboard: {dev.name}")
        except Exception:
            pass
    return keyboards


def transcribe(model, audio: np.ndarray) -> str:
    """Transcribe audio with Parakeet."""
    return model.recognize(audio, sample_rate=SAMPLE_RATE).strip()


def post_process(text: str) -> str:
    """Post-process with Llama 3.3 70B via OpenRouter (Cerebras provider)."""
    api_key = get_openrouter_key()
    if not api_key:
        return text

    try:
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            data=json.dumps({
                "model": "meta-llama/llama-3.3-70b-instruct",
                "provider": {"only": ["Cerebras"]},
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": text},
                ],
                "max_tokens": 512,
                "temperature": 0,
            }).encode(),
        )
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            result = json.loads(resp.read().decode())
        return result["choices"][0]["message"]["content"].strip()
    except Exception as e:
        print(f"Post-processing failed: {e}")
        return text


def copy_to_clipboard(text: str):
    """Copy text to clipboard using wl-copy."""
    try:
        subprocess.run(["wl-copy", text], check=True, timeout=5)
        print(f"  Copied to clipboard ({len(text)} chars)")
        # Desktop notification
        subprocess.Popen(
            ["notify-send", "-t", "2000", "Voxtype", text[:100]],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception as e:
        print(f"  Clipboard failed: {e}")


def audio_callback(state: State):
    """Returns a callback for sounddevice."""
    def callback(indata, frames, time, status):
        if status:
            print(f"Audio status: {status}")
        if state.recording:
            state.audio_data.append(indata.copy())
    return callback


def process_recording(model, state: State):
    """Process recorded audio: transcribe -> post-process -> clipboard."""
    import time

    if not state.audio_data:
        print("No audio recorded")
        return

    total_start = time.perf_counter()

    # Concat and immediately free the chunk list
    audio = np.concatenate(state.audio_data).flatten()
    state.audio_data = []
    duration = len(audio) / SAMPLE_RATE
    samples = len(audio)

    print(f"\n{'─' * 50}")
    print(f"Processing: {duration:.2f}s audio ({samples:,} samples)")
    print(f"{'─' * 50}")

    # Transcribe
    t0 = time.perf_counter()
    raw_text = transcribe(model, audio)
    del audio  # Free audio buffer
    transcribe_ms = (time.perf_counter() - t0) * 1000
    print(f"  Transcribe:    {transcribe_ms:>6.0f}ms  ({len(raw_text)} chars)")
    print(f"    \"{raw_text}\"")

    if not raw_text:
        print("  Empty transcription, skipping")
        return

    # Post-process
    t0 = time.perf_counter()
    processed = post_process(raw_text)
    postproc_ms = (time.perf_counter() - t0) * 1000
    print(f"  Post-process:  {postproc_ms:>6.0f}ms  ({len(processed)} chars)")
    if processed != raw_text:
        print(f"    \"{processed}\"")

    # Clipboard
    t0 = time.perf_counter()
    copy_to_clipboard(processed)
    clipboard_ms = (time.perf_counter() - t0) * 1000
    print(f"  Clipboard:     {clipboard_ms:>6.0f}ms")

    # Log to history
    history_file = Path.home() / "Desktop/voxtype/history.txt"
    history_file.parent.mkdir(parents=True, exist_ok=True)
    with open(history_file, "a") as f:
        f.write(processed + "\n")

    total_ms = (time.perf_counter() - total_start) * 1000
    print(f"{'─' * 50}")
    print(f"  Total:         {total_ms:>6.0f}ms")
    print(f"{'─' * 50}\n")


def run_hotkey_listener(keyboards: list[evdev.InputDevice], event_queue: Queue):
    """Listen for hotkey events on all keyboards."""
    import select

    devices = {dev.fd: dev for dev in keyboards}

    while True:
        r, _, _ = select.select(devices.keys(), [], [])
        for fd in r:
            dev = devices[fd]
            for event in dev.read():
                if event.type == ecodes.EV_KEY and event.code == HOTKEY:
                    if event.value == 1:  # Key down
                        event_queue.put("toggle")


def main():
    print("=" * 60)
    print("Voxtype - Unified Voice-to-Text Daemon")
    print("=" * 60)

    # Load model
    model = load_model()

    # Find keyboards
    keyboards = find_keyboards()
    if not keyboards:
        print("No keyboards found with F12 key")
        sys.exit(1)

    # State
    state = State()
    event_queue = Queue()

    # Start hotkey listener thread
    hotkey_thread = threading.Thread(
        target=run_hotkey_listener,
        args=(keyboards, event_queue),
        daemon=True,
    )
    hotkey_thread.start()

    # Audio stream
    stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype=np.float32,
        callback=audio_callback(state),
    )

    print(f"\nReady! Press F12 to toggle recording.")
    print("=" * 60)

    with stream:
        while True:
            event = event_queue.get()

            if event == "toggle":
                if not state.recording:
                    # Start recording
                    state.recording = True
                    state.audio_data = []
                    print("\n[Recording...]")
                else:
                    # Stop recording and process
                    state.recording = False
                    print("[Stopped]")

                    # Process in separate thread to not block hotkey
                    threading.Thread(
                        target=process_recording,
                        args=(model, state),
                        daemon=True,
                    ).start()


if __name__ == "__main__":
    main()
