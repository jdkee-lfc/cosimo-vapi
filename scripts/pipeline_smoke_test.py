"""Headless end-to-end test of Cosimo's conversation pipeline — no mic or speaker needed.

Speaks scripted visitor questions (synthesized with Kokoro, so a different voice from
Cosimo's) into the real pipeline: Silero VAD → Voxtral STT → LLM + tools → Kokoro TTS.
Waits for each reply to finish before asking the next question, and ends with a goodbye
to check that the session closes itself. Cosimo's replies are written to
logs/smoke_test.wav; per-turn LATENCY lines go to the console and logs/cosimo.log.

    python scripts/pipeline_smoke_test.py                 # Phase B retrieval questions
    python scripts/pipeline_smoke_test.py "Who painted Plato?" "Thanks, goodbye!"
    python scripts/pipeline_smoke_test.py --barge-in      # also interrupt one long reply
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
import wave
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
from dotenv import load_dotenv
from loguru import logger
from scipy.signal import resample_poly

from pipecat.frames.frames import InputAudioRawFrame, OutputAudioRawFrame, StartFrame
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import BaseTransport, TransportParams

from cosimo_vapi.pipeline import Config, Engines, run_session, setup_logging

QUESTIONS = [
    "Do you have anything by Giordano?",
    "Tell me about the round painting with the baby.",
    "What's in the East Gallery?",
    "Do you have any furniture from France?",
    "Is the Mona Lisa here?",
    "Thank you, goodbye!",
]
BARGE_IN_QUESTION = "Tell me everything you know about the history of the whole collection."
VISITOR_VOICE = "af_heart"
FRAME_MS = 20
REPLY_DONE_SILENCE = 1.5  # seconds without Cosimo audio that count as "reply finished"


class Playback:
    """Shared between the fake mic and speaker: when Cosimo last made a sound."""

    def __init__(self):
        self.last_audio = 0.0
        self.audio_since_question = False
        self.chunks: list[bytes] = []


class ScriptedInput(BaseInputTransport):
    def __init__(self, params, utterances: list[np.ndarray], playback: Playback, barge_in: set[int]):
        super().__init__(params)
        self._utterances = utterances
        self._playback = playback
        self._barge_in = barge_in
        self._task = None
        self.finished = False

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self.set_transport_ready(frame)
        self._task = self.create_task(self._feed(), name="scripted_mic")

    async def _push(self, samples: np.ndarray):
        frame = InputAudioRawFrame(
            audio=(samples * 32767).astype(np.int16).tobytes(), sample_rate=16000, num_channels=1
        )
        await self.push_audio_frame(frame)
        await asyncio.sleep(FRAME_MS / 1000)

    async def _silence(self, secs: float):
        n = int(16000 * FRAME_MS / 1000)
        for _ in range(int(secs * 1000 / FRAME_MS)):
            await self._push(np.zeros(n, dtype=np.float32))

    async def _wait_reply(self, interrupt_after: float | None = None):
        """Feed silence until Cosimo has spoken and gone quiet (or, for a barge-in, until
        he has been talking for `interrupt_after` seconds)."""
        n = int(16000 * FRAME_MS / 1000)
        started = None
        while True:
            await self._push(np.zeros(n, dtype=np.float32))
            pb = self._playback
            if pb.audio_since_question and started is None:
                started = time.monotonic()
            if interrupt_after is not None and started and time.monotonic() - started > interrupt_after:
                return
            if pb.audio_since_question and time.monotonic() - pb.last_audio > REPLY_DONE_SILENCE:
                return

    async def _feed(self):
        await self._wait_reply()  # greeting
        n = int(16000 * FRAME_MS / 1000)
        for i, utt in enumerate(self._utterances):
            self._playback.audio_since_question = False
            for j in range(0, len(utt), n):
                chunk = utt[j:j + n]
                await self._push(np.pad(chunk, (0, n - len(chunk))))
            await self._wait_reply(interrupt_after=2.0 if i in self._barge_in else None)
        await self._silence(2.0)
        self.finished = True
        while True:  # keep the mic "open" until the session ends itself
            await self._silence(1.0)


class RecordingOutput(BaseOutputTransport):
    def __init__(self, params, playback: Playback):
        super().__init__(params)
        self._playback = playback

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self.set_transport_ready(frame)

    async def write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        pb = self._playback
        pb.chunks.append(frame.audio)
        if any(frame.audio):
            pb.last_audio = time.monotonic()
            pb.audio_since_question = True
        await asyncio.sleep(len(frame.audio) / 2 / frame.sample_rate)  # play in real time
        return True


class ScriptedTransport(BaseTransport):
    def __init__(self, utterances, playback, barge_in):
        super().__init__()
        params = TransportParams(audio_in_enabled=True, audio_out_enabled=True,
                                 audio_in_sample_rate=16000, audio_out_sample_rate=24000)
        self._in = ScriptedInput(params, utterances, playback, barge_in)
        self._out = RecordingOutput(params, playback)

    def input(self):
        return self._in

    def output(self):
        return self._out


def main():
    load_dotenv()
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    barge = "--barge-in" in sys.argv
    questions = args or list(QUESTIONS)
    barge_in = set()
    if barge:
        questions.insert(len(questions) - 1, BARGE_IN_QUESTION)
        barge_in.add(len(questions) - 2)

    config = Config.from_env()
    setup_logging(config.log_dir)
    engines = Engines(config)
    engines.load()

    def visitor(text: str) -> np.ndarray:
        from cosimo_vapi.local_services import _kokoro_lang
        audio = np.concatenate([
            np.array(r.audio, dtype=np.float32).reshape(-1)
            for r in engines.tts_model.generate(text, voice=VISITOR_VOICE,
                                                lang_code=_kokoro_lang(VISITOR_VOICE))
        ])
        return resample_poly(audio, 2, 3).astype(np.float32) * 0.8  # 24 kHz → 16 kHz

    utterances = [engines.runner.call(visitor, q) for q in questions]
    playback = Playback()
    transport = ScriptedTransport(utterances, playback, barge_in)

    t0 = time.monotonic()
    try:
        asyncio.run(asyncio.wait_for(run_session(engines, transport), timeout=60 + 40 * len(questions)))
        ended_itself = True
    except asyncio.TimeoutError:
        ended_itself = False
    finally:
        engines.shutdown()

    out = Path(config.log_dir) / "smoke_test.wav"
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(b"".join(playback.chunks))
    logger.info(f"Cosimo's audio: {out}")
    logger.info(f"Session {'ended itself' if ended_itself else 'did NOT end (timeout)'} "
                f"after {time.monotonic() - t0:.0f}s")
    sys.exit(0 if ended_itself else 1)


if __name__ == "__main__":
    main()
