"""Local Pipecat services for Cosimo (UPGRADE_PLAN Phase C).

- SoundDeviceTransport: mic in / speaker out through sounddevice. Pipecat's own
  LocalAudioTransport needs pyaudio, which needs PortAudio headers from Homebrew;
  sounddevice ships its own PortAudio, so nothing extra to install on the Mini.
- VoxtralRealtimeSTTService: Voxtral-Mini-4B-Realtime (Apache 2.0) via mlx-audio, streaming.
  A session opens when VAD hears speech, is fed audio as it arrives, and is closed and
  flushed when VAD hears silence.
- KokoroTTSService: Kokoro-82M (Apache 2.0) via mlx-audio, one sentence at a time.

All MLX work runs on one dedicated thread (MLXRunner): MLX models are not safe to drive
from several threads at once, and STT and TTS both use the GPU.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import AsyncGenerator
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

import numpy as np
import sounddevice as sd
from loguru import logger

from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    OutputAudioRawFrame,
    StartFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameProcessor, FrameProcessorSetup
from pipecat.services.settings import STTSettings, TTSSettings
from pipecat.services.stt_service import STTService
from pipecat.services.tts_service import TTSService
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.utils.time import time_now_iso8601

KOKORO_SAMPLE_RATE = 24000


# ---------------------------------------------------------------------------
# MLX thread
# ---------------------------------------------------------------------------

class MLXRunner:
    """Single worker thread that owns every MLX call (model load, STT step, TTS)."""

    def __init__(self):
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")

    def call(self, fn: Callable[..., Any], *args, **kwargs) -> Any:
        """Run fn on the MLX thread and block for the result (for startup code)."""
        return self._executor.submit(fn, *args, **kwargs).result()

    async def run(self, fn: Callable[..., Any], *args, **kwargs) -> Any:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, lambda: fn(*args, **kwargs))

    def shutdown(self):
        self._executor.shutdown(wait=False, cancel_futures=True)


def load_stt_model(runner: MLXRunner, repo: str):
    from mlx_audio.stt.utils import load_model

    return runner.call(load_model, repo)


def load_tts_model(runner: MLXRunner, repo: str, voice: str):
    from mlx_audio.tts.utils import load_model

    model = runner.call(load_model, repo)
    # Warm up: builds the G2P pipeline and loads the voice so the first reply isn't slow.
    runner.call(lambda: list(model.generate("Hello.", voice=voice, lang_code=_kokoro_lang(voice))))
    return model


def _kokoro_lang(voice: str) -> str:
    # Kokoro voice names start with the language code: a=US English, b=UK English, ...
    return voice[0] if voice else "a"


# ---------------------------------------------------------------------------
# Transport (sounddevice)
# ---------------------------------------------------------------------------

class SoundDeviceTransportParams(TransportParams):
    input_device: int | str | None = None
    output_device: int | str | None = None


class _SoundDeviceInput(BaseInputTransport):
    _params: SoundDeviceTransportParams

    def __init__(self, params: SoundDeviceTransportParams):
        super().__init__(params)
        self._stream: sd.RawInputStream | None = None

    async def setup(self, setup: FrameProcessorSetup):
        await super().setup(setup)
        loop = self.get_event_loop()

        def callback(indata, frames, time_info, status):
            frame = InputAudioRawFrame(
                audio=bytes(indata),
                sample_rate=self.sample_rate,
                num_channels=self._params.audio_in_channels,
            )
            asyncio.run_coroutine_threadsafe(self.push_audio_frame(frame), loop)

        self._stream = sd.RawInputStream(
            samplerate=self.sample_rate,
            channels=self._params.audio_in_channels,
            dtype="int16",
            blocksize=int(self.sample_rate / 50),  # 20 ms
            device=self._params.input_device,
            callback=callback,
        )

    async def start(self, frame: StartFrame):
        await super().start(frame)
        if self._stream:
            self._stream.start()
            await self.set_transport_ready(frame)

    async def cleanup(self):
        await super().cleanup()
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None


class _SoundDeviceOutput(BaseOutputTransport):
    _params: SoundDeviceTransportParams

    def __init__(self, params: SoundDeviceTransportParams):
        super().__init__(params)
        self._stream: sd.RawOutputStream | None = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="speaker")

    async def setup(self, setup: FrameProcessorSetup):
        await super().setup(setup)
        self._stream = sd.RawOutputStream(
            samplerate=self.sample_rate,
            channels=self._params.audio_out_channels,
            dtype="int16",
            device=self._params.output_device,
        )

    async def start(self, frame: StartFrame):
        await super().start(frame)
        if self._stream:
            self._stream.start()
            await self.set_transport_ready(frame)

    async def write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        if not self._stream:
            return False
        # Pipecat writes small chunks (40 ms) so a barge-in stops playback almost at once.
        await self.get_event_loop().run_in_executor(self._executor, self._stream.write, frame.audio)
        return True

    async def cleanup(self):
        try:
            await super().cleanup()
            if self._stream:
                self._stream.stop()
                self._stream.close()
                self._stream = None
        finally:
            self._executor.shutdown(wait=False)


class SoundDeviceTransport(BaseTransport):
    def __init__(self, params: SoundDeviceTransportParams):
        super().__init__()
        self._params = params
        self._input: _SoundDeviceInput | None = None
        self._output: _SoundDeviceOutput | None = None

    def input(self) -> FrameProcessor:
        if not self._input:
            self._input = _SoundDeviceInput(self._params)
        return self._input

    def output(self) -> FrameProcessor:
        if not self._output:
            self._output = _SoundDeviceOutput(self._params)
        return self._output


# ---------------------------------------------------------------------------
# STT: Voxtral Realtime (streaming)
# ---------------------------------------------------------------------------

class VoxtralRealtimeSTTService(STTService):
    """Streams mic audio into a Voxtral Realtime session.

    A session opens when VAD hears speech. VAD only reports speech after `start_secs` of it,
    so the last `preroll_secs` of audio are kept and fed in first; otherwise the first
    syllable is lost. The session is stepped continuously, keeping up with live audio.

    Voxtral emits each word `transcription_delay_ms` after it is spoken. So when VAD reports
    silence the session is NOT closed (closing pads and flushes ~1.4 s of audio, about 1 s of
    compute); it keeps listening to the live mic, and the transcript is final once the audio up
    to speech-end + delay has been decoded. That lands inside the turn-end timer, so STT adds
    almost nothing to the response time. If the visitor resumes before then, the same session
    simply carries on.
    """

    # how many tokens each MLX step may decode before yielding the thread back
    STEP_TOKENS = 16
    # extra audio to decode past the transcription delay before calling the text final
    FINALIZE_MARGIN_SECS = 0.1

    def __init__(
        self,
        *,
        model,
        runner: MLXRunner,
        transcription_delay_ms: int | None = None,
        preroll_secs: float = 0.5,
        **kwargs,
    ):
        super().__init__(
            sample_rate=16000,
            settings=STTSettings(model=None, language=None),
            **kwargs,
        )
        self._model = model
        self._runner = runner
        self._delay_ms = transcription_delay_ms or model.config.transcription_delay_ms
        self._preroll: deque[np.ndarray] = deque()
        self._preroll_samples = 0
        self._preroll_max = int(16000 * preroll_secs)
        self._session = None
        self._text = ""
        self._step_task: asyncio.Task | None = None
        self._finalize_at: float | None = None
        self._vad_stopped_at: float | None = None

    def can_generate_metrics(self) -> bool:
        return True

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        samples = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0
        if self._session is not None:
            self._session.feed(samples)
        else:
            self._preroll.append(samples)
            self._preroll_samples += samples.size
            while self._preroll and self._preroll_samples - self._preroll[0].size >= self._preroll_max:
                self._preroll_samples -= self._preroll.popleft().size
        yield None

    async def _handle_vad_user_started_speaking(self, frame: VADUserStartedSpeakingFrame):
        await super()._handle_vad_user_started_speaking(frame)
        if self._session is not None:
            self._finalize_at = None  # a short pause: keep going in the same session
            return
        self._text = ""
        self._session = self._model.create_streaming_session(transcription_delay_ms=self._delay_ms)
        for chunk in self._preroll:
            self._session.feed(chunk)
        self._preroll.clear()
        self._preroll_samples = 0
        self._step_task = self.create_task(self._step_loop(), name="voxtral_step")

    async def _handle_vad_user_stopped_speaking(self, frame: VADUserStoppedSpeakingFrame):
        await super()._handle_vad_user_stopped_speaking(frame)
        if self._session is not None:
            # VAD fires stop_secs after speech ended; words trail the audio by the delay
            hold = self._delay_ms / 1000 + self.FINALIZE_MARGIN_SECS - (frame.stop_secs or 0)
            self._vad_stopped_at = time.monotonic()
            self._finalize_at = self._vad_stopped_at + max(0.0, hold)

    async def _step_loop(self):
        session = self._session
        try:
            while not session.done:
                finalize = self._finalize_at is not None and time.monotonic() >= self._finalize_at
                # step() first ingests every sample fed so far, then decodes
                deltas = await self._runner.run(session.step, max_decode_tokens=self.STEP_TOKENS)
                if deltas:
                    self._text += "".join(deltas)
                    if self._text.strip() and not finalize:
                        await self.push_frame(
                            InterimTranscriptionFrame(
                                text=self._text.strip(),
                                user_id=self._user_id,
                                timestamp=time_now_iso8601(),
                            )
                        )
                if finalize:
                    break
                if not deltas:
                    await asyncio.sleep(0.02)  # caught up with live audio; wait for more
        except Exception as e:
            logger.exception(f"Voxtral STT error: {e}")
            await self.push_error(f"STT error: {e}", exception=e)
        finally:
            text = self._text.strip()
            if self._vad_stopped_at is not None:
                logger.debug(f"STT final {1000 * (time.monotonic() - self._vad_stopped_at):.0f} ms "
                             f"after VAD stop: {text!r}")
            # the session is just dropped: closing it would make it flush, which is wasted work
            self._session = None
            self._finalize_at = None
            self._vad_stopped_at = None
            self._text = ""
            if text:
                await self.push_frame(
                    TranscriptionFrame(
                        text=text,
                        user_id=self._user_id,
                        timestamp=time_now_iso8601(),
                        finalized=True,
                    )
                )
            else:
                await self.stop_ttfb_metrics()

    async def cleanup(self):
        if self._step_task:
            await self.cancel_task(self._step_task)
            self._step_task = None
        await super().cleanup()


# ---------------------------------------------------------------------------
# TTS: Kokoro via mlx-audio
# ---------------------------------------------------------------------------

class KokoroTTSService(TTSService):
    """Kokoro-82M on MLX. Pipecat's sentence aggregator hands this one sentence at a time,
    so the first sentence is speaking while the LLM is still writing the second."""

    def __init__(self, *, model, runner: MLXRunner, voice: str, speed: float = 1.0, **kwargs):
        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            sample_rate=KOKORO_SAMPLE_RATE,
            settings=TTSSettings(model=None, voice=voice, language=None),
            **kwargs,
        )
        self._model = model
        self._runner = runner
        self._voice = voice
        self._speed = speed

    def can_generate_metrics(self) -> bool:
        return True

    def _synthesize(self, text: str) -> list[np.ndarray]:
        chunks = []
        for result in self._model.generate(
            text, voice=self._voice, speed=self._speed, lang_code=_kokoro_lang(self._voice)
        ):
            chunks.append(np.array(result.audio, dtype=np.float32).reshape(-1))
        return chunks

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        try:
            await self.start_tts_usage_metrics(text)
            chunks = await self._runner.run(self._synthesize, text)
            await self.stop_ttfb_metrics()
            for samples in chunks:
                audio = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
                yield TTSAudioRawFrame(
                    audio=audio,
                    sample_rate=KOKORO_SAMPLE_RATE,
                    num_channels=1,
                    context_id=context_id,
                )
        except Exception as e:
            logger.exception(f"Kokoro TTS error: {e}")
            yield ErrorFrame(error=f"TTS error: {e}")
        finally:
            await self.stop_ttfb_metrics()
