"""Cosimo local client — runs entirely on the Mac Mini, no API keys, nothing phones home.

    IDLE ──"Hey Cosimo"──► conversation (Pipecat pipeline, see pipeline.py) ──end──► IDLE

The conversation is a streaming Pipecat pipeline: Silero VAD → Voxtral Realtime STT →
local LLM (Ollama or MLX) with collection tools → Kokoro TTS, with barge-in.
Models load once at startup and stay resident between visitors.
"""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

# Models are downloaded during setup; at runtime nothing may reach the network.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import sounddevice as sd
import torch
import torchaudio
from dotenv import load_dotenv
from loguru import logger
from rich.console import Console

console = Console()

SAMPLE_RATE = 16000
FRAME_SIZE = 1280  # 80 ms at 16 kHz


# ---------------------------------------------------------------------------
# Wake word — interim PyTorch detector. Phase D replaces this with hey_cosimo.onnx on
# onnxruntime in its own thread with a numpy ring buffer.
# ---------------------------------------------------------------------------

class CustomWakeWordModel(torch.nn.Module):
    """Simple CNN model for wake word detection."""

    def __init__(self):
        super().__init__()
        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000, n_fft=512, hop_length=160, n_mels=40
        )
        self.conv1 = torch.nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = torch.nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = torch.nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.pool = torch.nn.AdaptiveAvgPool2d((4, 4))
        self.fc1 = torch.nn.Linear(64 * 4 * 4, 64)
        self.fc2 = torch.nn.Linear(64, 1)
        self.relu = torch.nn.ReLU()

    def forward(self, x):
        x = self.mel_spec(x)
        x = torch.log(x + 1e-9)
        x = x.unsqueeze(1)
        x = self.relu(self.conv1(x))
        x = torch.nn.functional.max_pool2d(x, 2)
        x = self.relu(self.conv2(x))
        x = torch.nn.functional.max_pool2d(x, 2)
        x = self.relu(self.conv3(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = torch.sigmoid(self.fc2(x))
        return x


class WakeWordDetector:
    """Listens continuously for the wake word. With no model, waits for Enter instead."""

    def __init__(self, model_path: str | None, threshold: float = 0.5):
        self.threshold = threshold
        self._model = None
        path = Path(model_path) if model_path else None
        if path and path.suffix == ".onnx":
            # ONNX runtime path lands in Phase D; until then use the matching PyTorch weights.
            path = path.with_name("hey_cosimo_weights.pt")
        if path and path.suffix == ".pt" and path.exists():
            self._model = CustomWakeWordModel()
            self._model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
            self._model.eval()
            console.print(f"  Wake word model: {path}")
        else:
            console.print("[yellow]  No wake word model — press Enter to start a conversation.[/]")

    def listen(self, stop: threading.Event) -> bool:
        """Block until the wake word is heard. Returns False if `stop` was set."""
        if self._model is None:
            try:
                input("  [Press Enter to start conversation]")
            except EOFError:
                return False
            return not stop.is_set()

        detected = threading.Event()
        buffer: list[float] = []

        def callback(indata, frames, time_info, status):
            nonlocal buffer
            if detected.is_set():
                return
            buffer.extend(indata[:, 0].tolist())
            buffer = buffer[-SAMPLE_RATE:]
            if len(buffer) >= SAMPLE_RATE:
                audio = torch.FloatTensor(buffer).unsqueeze(0)
                with torch.no_grad():
                    if self._model(audio).item() > self.threshold:
                        detected.set()

        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                            blocksize=FRAME_SIZE, callback=callback):
            while not detected.is_set() and not stop.is_set():
                detected.wait(0.1)
        return detected.is_set()


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------

class CosimoLocal:
    def __init__(self):
        load_dotenv()
        from cosimo_vapi.pipeline import Config, Engines, setup_logging

        self.config = Config.from_env()
        setup_logging(self.config.log_dir)
        self.engines = Engines(self.config)
        self.wake = WakeWordDetector(
            os.getenv("WAKE_WORD_MODEL", "hey_cosimo.onnx"),
            threshold=float(os.getenv("WAKE_THRESHOLD", "0.5")),
        )
        self._stop = threading.Event()
        self._caffeinate: subprocess.Popen | None = None

    def run(self):
        from cosimo_vapi.pipeline import run_session

        console.print("\n[bold green]╔══════════════════════════════════════════╗[/]")
        console.print("[bold green]║  COSIMO — Museum Docent (local)          ║[/]")
        console.print("[bold green]╚══════════════════════════════════════════╝[/]\n")
        c = self.config
        console.print(f"  STT: {c.stt_model}")
        console.print(f"  LLM: {c.llm_backend} / {c.llm_model}")
        console.print(f"  TTS: {c.tts_model} ({c.tts_voice})\n")

        try:
            self.engines.load()
        except Exception as e:
            logger.exception(f"Startup failed: {e}")
            if c.llm_backend == "ollama":
                console.print("[yellow]Is Ollama running?  ollama serve  /  "
                              f"ollama pull {c.llm_model}[/]")
            return

        try:
            self._caffeinate = subprocess.Popen(
                ["caffeinate", "-dimsu"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
        except FileNotFoundError:
            pass

        signal.signal(signal.SIGTERM, lambda *_: self._stop.set())

        try:
            while not self._stop.is_set():
                console.print("[dim]Listening for wake word...[/]  Say [bold]'Hey Cosimo'[/]")
                if not self.wake.listen(self._stop):
                    break
                console.print("[bold green]✦ Wake word detected![/]\n")
                try:
                    asyncio.run(run_session(self.engines))
                except Exception as e:
                    logger.exception(f"Session error: {e}")
                    time.sleep(2)
                console.print("[dim]Session ended — returning to wake word mode[/]\n")
        except KeyboardInterrupt:
            pass
        finally:
            self.engines.shutdown()
            if self._caffeinate:
                self._caffeinate.terminate()
            console.print("\n[dim]Cosimo has stopped. Goodbye![/]")


def main():
    CosimoLocal().run()


if __name__ == "__main__":
    main()
