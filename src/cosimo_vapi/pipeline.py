"""Cosimo's streaming conversation pipeline on Pipecat (UPGRADE_PLAN Phase C).

    mic ─► Silero VAD ─► Voxtral Realtime STT ─► LLM (Ollama / MLX, streaming, tools)
        ─► end-marker filter ─► sentence aggregator ─► Kokoro TTS ─► speaker

- Barge-in: when VAD hears the visitor while Cosimo is talking, Pipecat interrupts — the
  LLM stream and TTS are cancelled and queued audio is dropped.
- End of turn: Silero VAD silence (VAD_STOP_SECS total, default 0.7 s).
- End of conversation: `[END_CONVERSATION]` from the LLM, a goodbye from the visitor, or
  MAX_SILENT_TURNS unanswered turns.
- Per-stage timings are logged for every turn (STT / LLM / TTS / tools / total).

Models are loaded once (Engines) and reused for every session; a session is one visitor
conversation, started after the wake word.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EndFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
)
from pipecat.observers.user_bot_latency_observer import LatencyBreakdown, UserBotLatencyObserver
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.worker import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.ollama.llm import OLLamaLLMService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.turns.user_start.min_words_user_turn_start_strategy import (
    MinWordsUserTurnStartStrategy,
)
from pipecat.turns.user_start.vad_user_turn_start_strategy import VADUserTurnStartStrategy
from pipecat.turns.user_stop.speech_timeout_user_turn_stop_strategy import (
    SpeechTimeoutUserTurnStopStrategy,
)
from pipecat.turns.user_turn_strategies import UserTurnStrategies

from cosimo_vapi.knowledge import TOOLS, Collection, run_tool
from cosimo_vapi.local_services import (
    KokoroTTSService,
    MLXRunner,
    SoundDeviceTransport,
    SoundDeviceTransportParams,
    VoxtralRealtimeSTTService,
    load_stt_model,
    load_tts_model,
)
from cosimo_vapi.persona import END_MARKER, FIRST_MESSAGE, LOCAL_SYSTEM_PROMPT

# Silero needs a little silence to say "stopped"; the rest of the end-of-turn wait is a
# turn-stop timer, during which STT is already finishing the transcript.
VAD_STOP_SECS_MIN = 0.2

GOODBYE_RE = re.compile(
    r"\b(good\s*bye|bye|farewell|see you|take care|that'?s all|i'?m done|that will be all)\b",
    re.IGNORECASE,
)

NUDGES = [
    "Is there anything else you'd like to know about what you're seeing?",
    "I'm still here if you have another question.",
]
SILENT_FAREWELL = "It was lovely chatting with you. Feel free to call on me again!"


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class Config:
    collection_path: str = "data/collection_optimized.json"
    stt_model: str = "mlx-community/Voxtral-Mini-4B-Realtime-2602-fp16"
    stt_delay_ms: int | None = None
    llm_backend: str = "ollama"
    llm_model: str = "mistral-small3.2"
    llm_base_url: str | None = None
    llm_max_tokens: int = 200
    llm_num_ctx: int = 32768
    tts_model: str = "mlx-community/Kokoro-82M-bf16"
    tts_voice: str = "am_michael"
    tts_speed: float = 1.0
    vad_stop_secs: float = 0.7
    max_silent_turns: int = 3
    idle_secs: float = 12.0
    interrupt_min_words: int = 0
    input_device: int | str | None = None
    output_device: int | str | None = None
    log_dir: str = "logs"

    @classmethod
    def from_env(cls) -> "Config":
        def env(name, default=None):
            value = os.getenv(name, "").strip()
            return value if value else default

        def device(name):
            value = env(name)
            return int(value) if value and value.isdigit() else value

        delay = env("STT_DELAY_MS")
        return cls(
            collection_path=env("COLLECTION_PATH", cls.collection_path),
            stt_model=env("STT_MODEL", cls.stt_model),
            stt_delay_ms=int(delay) if delay else None,
            llm_backend=env("LLM_BACKEND", cls.llm_backend).lower(),
            llm_model=env("LLM_MODEL", cls.llm_model),
            llm_base_url=env("LLM_BASE_URL"),
            llm_max_tokens=int(env("LLM_MAX_TOKENS", cls.llm_max_tokens)),
            llm_num_ctx=int(env("LLM_NUM_CTX", cls.llm_num_ctx)),
            tts_model=env("TTS_MODEL", cls.tts_model),
            tts_voice=env("TTS_VOICE", cls.tts_voice),
            tts_speed=float(env("TTS_SPEED", cls.tts_speed)),
            vad_stop_secs=float(env("VAD_STOP_SECS", cls.vad_stop_secs)),
            max_silent_turns=int(env("MAX_SILENT_TURNS", cls.max_silent_turns)),
            idle_secs=float(env("IDLE_SECS", cls.idle_secs)),
            interrupt_min_words=int(env("INTERRUPT_MIN_WORDS", cls.interrupt_min_words)),
            input_device=device("AUDIO_INPUT_DEVICE"),
            output_device=device("AUDIO_OUTPUT_DEVICE"),
            log_dir=env("LOG_DIR", cls.log_dir),
        )


# ---------------------------------------------------------------------------
# Engines: everything that is loaded once and shared by every session
# ---------------------------------------------------------------------------

class Engines:
    def __init__(self, config: Config):
        self.config = config
        self.runner = MLXRunner()
        self.collection: Collection | None = None
        self.stt_model = None
        self.tts_model = None
        self.llm_model_name = config.llm_model
        self.system_prompt = ""

    def load(self):
        c = self.config
        t0 = time.perf_counter()

        self.collection = Collection(c.collection_path)
        self.collection.build()
        logger.info(f"Collection: {len(self.collection.items)} items "
                    f"(embeddings {'on' if self.collection.embeddings_available else 'OFF'})")
        self.system_prompt = (
            LOCAL_SYSTEM_PROMPT
            + "\n\nCOLLECTION CATALOG — every item in the building, one per line as "
            "`id | title | artist | room | period`, grouped by room. Anything not listed here is NOT "
            "in the collection. The catalog does not include culture, country, material or subject: "
            "for any question about those, or about what is in a room, call search_collection first. "
            "Call get_artwork(id) before stating any detail about an item (date, culture, medium, "
            "origin, provenance), and only state details that the tool result contains.\n\n"
            + self.collection.catalog_index()
        )

        if c.llm_backend == "ollama":
            self.llm_model_name = ensure_ollama_context(c.llm_model, c.llm_num_ctx)

        logger.info(f"Loading STT {c.stt_model}")
        self.stt_model = load_stt_model(self.runner, c.stt_model)
        logger.info(f"Loading TTS {c.tts_model} ({c.tts_voice})")
        self.tts_model = load_tts_model(self.runner, c.tts_model, c.tts_voice)

        self.warm_llm()
        logger.info(f"Engines ready in {time.perf_counter() - t0:.1f}s")

    def make_llm(self):
        c = self.config
        if c.llm_backend == "ollama":
            return OLLamaLLMService(
                base_url=c.llm_base_url or "http://localhost:11434/v1",
                settings=OLLamaLLMService.Settings(
                    model=self.llm_model_name, max_tokens=c.llm_max_tokens
                ),
            )
        if c.llm_backend == "mlx":
            # `mlx_lm.server --model <repo>` exposes an OpenAI-compatible endpoint locally.
            return OpenAILLMService(
                base_url=c.llm_base_url or "http://localhost:8080/v1",
                api_key="local",
                settings=OpenAILLMService.Settings(
                    model=c.llm_model, max_tokens=c.llm_max_tokens
                ),
            )
        raise ValueError(f"Unknown LLM_BACKEND {c.llm_backend!r} (use ollama or mlx)")

    def warm_llm(self):
        """Load the LLM and prefill the system prompt so the first visitor doesn't pay for it."""
        if self.config.llm_backend != "ollama":
            return
        import ollama

        t0 = time.perf_counter()
        ollama.chat(
            model=self.llm_model_name,
            messages=[{"role": "system", "content": self.system_prompt},
                      {"role": "user", "content": "Hello"}],
            options={"num_predict": 1},
            keep_alive=-1,  # keep the model resident for the life of the kiosk
        )
        logger.info(f"LLM warm ({self.llm_model_name}) in {time.perf_counter() - t0:.1f}s")

    def shutdown(self):
        self.runner.shutdown()


def ensure_ollama_context(model: str, num_ctx: int) -> str:
    """Ollama's OpenAI-compatible endpoint ignores `num_ctx`, and its default context is far
    smaller than the ~10k-token persona + catalog prompt. Create (once, locally) a variant of
    the model with a big enough context and use that."""
    import ollama

    derived = f"cosimo-{model.replace(':', '-').replace('/', '-')}-{num_ctx // 1024}k"
    names = {m.model for m in ollama.list().models}
    if derived not in names and f"{derived}:latest" not in names:
        logger.info(f"Creating Ollama model {derived} (num_ctx={num_ctx}) from {model}")
        ollama.create(model=derived, from_=model, parameters={"num_ctx": num_ctx})
    return derived


# ---------------------------------------------------------------------------
# Session control
# ---------------------------------------------------------------------------

@dataclass
class SessionState:
    end_requested: bool = False
    silent_turns: int = 0
    turns: int = 0
    started: float = field(default_factory=time.monotonic)


class GoodbyeDetector(FrameProcessor):
    """Sits after STT: a visitor's goodbye ends the session once Cosimo has answered it."""

    def __init__(self, state: SessionState):
        super().__init__()
        self._state = state

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TranscriptionFrame):
            self._state.silent_turns = 0
            logger.info(f"Visitor: {frame.text}")
            if GOODBYE_RE.search(frame.text):
                self._state.end_requested = True
        await self.push_frame(frame, direction)


class EndMarkerFilter(FrameProcessor):
    """Sits between the LLM and TTS. Removes `[END_CONVERSATION]` from the streamed text so it
    is never spoken (it may arrive split across several tokens), and once Cosimo has finished
    speaking a reply that contained it — or answered a goodbye — ends the session."""

    END_GRACE_SECS = 0.4  # BotStoppedSpeaking can come between sentences; wait to be sure

    def __init__(self, state: SessionState, on_end):
        super().__init__()
        self._state = state
        self._on_end = on_end
        self._pending = ""
        self._reply = ""
        self._response_done = False
        self._end_task: asyncio.Task | None = None

    def _split_safe(self, text: str) -> tuple[str, str]:
        """Return (text that can be spoken now, suffix that might be the start of the marker)."""
        for n in range(min(len(END_MARKER) - 1, len(text)), 0, -1):
            if END_MARKER.startswith(text[-n:]):
                return text[:-n], text[-n:]
        return text, ""

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMFullResponseStartFrame):
            self._pending, self._reply, self._response_done = "", "", False
            await self.push_frame(frame, direction)
        elif isinstance(frame, LLMTextFrame):
            text = self._pending + frame.text
            if END_MARKER in text:
                self._state.end_requested = True
                text = text.replace(END_MARKER, "")
            text, self._pending = self._split_safe(text)
            self._reply += text
            if text:
                frame.text = text  # keep the frame's other attributes
                await self.push_frame(frame, direction)
        elif isinstance(frame, LLMFullResponseEndFrame):
            if self._pending:
                self._reply += self._pending
                await self.push_frame(LLMTextFrame(self._pending), direction)
                self._pending = ""
            if self._reply.strip():
                self._state.turns += 1
                logger.info(f"Cosimo: {self._reply.strip()}")
            self._response_done = True
            await self.push_frame(frame, direction)
        elif isinstance(frame, InterruptionFrame):
            self._pending = ""
            await self._cancel_end()
            await self.push_frame(frame, direction)
        elif isinstance(frame, BotStartedSpeakingFrame):
            await self._cancel_end()
            await self.push_frame(frame, direction)
        elif isinstance(frame, BotStoppedSpeakingFrame):
            if self._state.end_requested and self._response_done and self._end_task is None:
                self._end_task = self.create_task(self._end_after_grace(), name="end_session")
            await self.push_frame(frame, direction)
        else:
            await self.push_frame(frame, direction)

    async def _end_after_grace(self):
        await asyncio.sleep(self.END_GRACE_SECS)
        self._end_task = None
        await self._on_end()

    async def _cancel_end(self):
        if self._end_task:
            await self.cancel_task(self._end_task)
            self._end_task = None

    async def cleanup(self):
        await self._cancel_end()
        await super().cleanup()


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

def tools_schema() -> ToolsSchema:
    functions = []
    for tool in TOOLS:
        fn = tool["function"]
        params = fn["parameters"]
        functions.append(
            FunctionSchema(
                name=fn["name"],
                description=fn["description"],
                properties=params["properties"],
                required=params.get("required", []),
            )
        )
    return ToolsSchema(standard_tools=functions)


def register_tools(llm, collection: Collection):
    async def handler(params: FunctionCallParams):
        t0 = time.perf_counter()
        result = await asyncio.to_thread(
            run_tool, collection, params.function_name, dict(params.arguments or {})
        )
        logger.info(f"tool {params.function_name}({dict(params.arguments or {})}) "
                    f"{1000 * (time.perf_counter() - t0):.0f} ms")
        await params.result_callback(json.loads(result))

    for tool in TOOLS:
        llm.register_function(tool["function"]["name"], handler)


# ---------------------------------------------------------------------------
# Latency log
# ---------------------------------------------------------------------------

def _stage(processor: str) -> str:
    p = processor.lower()
    for key, label in (("stt", "stt"), ("voxtral", "stt"), ("llm", "llm"), ("ollama", "llm"),
                       ("openai", "llm"), ("tts", "tts"), ("kokoro", "tts")):
        if key in p:
            return label
    return processor


def latency_observer() -> UserBotLatencyObserver:
    observer = UserBotLatencyObserver()

    @observer.event_handler("on_latency_breakdown")
    async def on_breakdown(_obs, breakdown: LatencyBreakdown):
        parts = []
        seen = set()
        for t in breakdown.ttfb:
            stage = _stage(t.processor)
            # the first TTFB of each stage is the one on the critical path
            if stage not in seen:
                seen.add(stage)
                parts.append(f"{stage} {1000 * t.duration_secs:.0f}")
        for fc in breakdown.function_calls:
            parts.append(f"tool:{fc.function_name} {1000 * fc.duration_secs:.0f}")
        flag = "" if breakdown.total_secs <= 1.0 else "  ⚠ over 1 s target"
        logger.info(f"LATENCY end-of-speech→audio {1000 * breakdown.total_secs:.0f} ms "
                    f"[{' | '.join(parts)}] ms{flag}")

    return observer


# ---------------------------------------------------------------------------
# One conversation
# ---------------------------------------------------------------------------

async def run_session(engines: Engines, transport=None) -> SessionState:
    """Greet the visitor, talk until the conversation ends, return when it has.

    `transport` defaults to the mic and speaker; scripts/pipeline_smoke_test.py passes a
    scripted one instead."""
    c = engines.config
    state = SessionState()

    transport = transport or SoundDeviceTransport(
        SoundDeviceTransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=16000,
            audio_out_sample_rate=24000,
            input_device=c.input_device,
            output_device=c.output_device,
        )
    )
    stt = VoxtralRealtimeSTTService(
        model=engines.stt_model, runner=engines.runner, transcription_delay_ms=c.stt_delay_ms
    )
    llm = engines.make_llm()
    register_tools(llm, engines.collection)
    tts = KokoroTTSService(
        model=engines.tts_model, runner=engines.runner, voice=c.tts_voice, speed=c.tts_speed
    )

    context = LLMContext(
        messages=[{"role": "system", "content": engines.system_prompt}],
        tools=tools_schema(),
    )
    vad_stop = min(c.vad_stop_secs, VAD_STOP_SECS_MIN)
    start_strategies = (
        [MinWordsUserTurnStartStrategy(min_words=c.interrupt_min_words)]
        if c.interrupt_min_words > 0
        else [VADUserTurnStartStrategy()]
    )
    aggregators = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=vad_stop)),
            user_turn_strategies=UserTurnStrategies(
                start=start_strategies,
                stop=[SpeechTimeoutUserTurnStopStrategy(
                    user_speech_timeout=max(0.0, c.vad_stop_secs - vad_stop)
                )],
            ),
            user_idle_timeout=c.idle_secs,
        ),
    )

    task: PipelineTask | None = None

    async def end_session():
        logger.info("Ending session")
        await task.queue_frame(EndFrame())

    end_filter = EndMarkerFilter(state, end_session)

    pipeline = Pipeline([
        transport.input(),
        stt,
        GoodbyeDetector(state),
        aggregators.user(),
        llm,
        end_filter,
        tts,
        transport.output(),
        aggregators.assistant(),
    ])

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=16000,
            audio_out_sample_rate=24000,
            enable_metrics=True,
        ),
        observers=[latency_observer()],
        idle_timeout_secs=None,  # the session ends itself; never cancel mid-conversation
    )

    user_aggregator = aggregators.user()

    @user_aggregator.event_handler("on_user_turn_idle")
    async def on_idle(_aggregator):
        state.silent_turns += 1
        logger.info(f"No reply from visitor ({state.silent_turns}/{c.max_silent_turns})")
        if state.silent_turns >= c.max_silent_turns:
            await task.queue_frames([TTSSpeakFrame(SILENT_FAREWELL), EndFrame()])
        else:
            await task.queue_frame(TTSSpeakFrame(NUDGES[(state.silent_turns - 1) % len(NUDGES)]))

    @task.event_handler("on_pipeline_started")
    async def on_started(_task, _frame):
        await task.queue_frame(TTSSpeakFrame(FIRST_MESSAGE))

    runner = PipelineRunner(handle_sigint=False)
    await runner.run(task)
    logger.info(f"Session over: {state.turns} replies, {time.monotonic() - state.started:.0f}s")
    return state


def setup_logging(log_dir: str):
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    logger.add(
        Path(log_dir) / "cosimo.log",
        level="INFO",
        rotation="10 MB",
        retention=10,
        enqueue=True,
    )
