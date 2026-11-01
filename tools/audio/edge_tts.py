"""Microsoft Edge text-to-speech provider tool.

Uses the free Edge browser TTS endpoint via the `edge-tts` package.
This is an unofficial endpoint with no SLA — best for drafts and
high-volume work, not hero narration. Alongside the audio it captures
WordBoundary events and writes word-level timings JSON next to the
audio file (same stem, `.words.json`), so subtitles can be generated
without re-transcribing the narration.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

from tools.base_tool import (
    BaseTool,
    Determinism,
    ExecutionMode,
    ResourceProfile,
    RetryPolicy,
    ToolResult,
    ToolRuntime,
    ToolStability,
    ToolTier,
)


class EdgeTTS(BaseTool):
    name = "edge_tts"
    version = "0.1.0"
    tier = ToolTier.VOICE
    capability = "tts"
    provider = "edge"
    stability = ToolStability.EXPERIMENTAL
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.DETERMINISTIC
    runtime = ToolRuntime.API

    dependencies = ["python:edge_tts"]
    install_instructions = (
        "Install the edge-tts package:\n"
        "  pip install edge-tts\n"
        "Free Microsoft neural voices — no API key required.\n"
        "Unofficial endpoint (no SLA); network access is required."
    )
    fallback = "piper_tts"
    fallback_tools = ["piper_tts"]
    agent_skills = ["text-to-speech"]

    capabilities = [
        "text_to_speech",
        "voice_selection",
        "word_timestamps",
    ]
    supports = {
        "voice_cloning": False,
        "multilingual": True,
        "offline": False,
        "native_audio": True,
        "word_timestamps": True,
    }
    best_for = [
        "free draft narration and high-volume batch work",
        "subtitle generation from word timings without re-transcription",
    ]
    not_good_for = [
        "hero narration (unofficial endpoint, no SLA)",
        "voice clone matching",
        "fully offline production",
    ]

    input_schema = {
        "type": "object",
        "required": ["text", "output_path"],
        "properties": {
            "text": {"type": "string"},
            "voice": {
                "type": "string",
                "default": "en-US-AriaNeural",
                "description": "Edge neural voice name (e.g. en-US-AriaNeural, de-DE-KatjaNeural).",
            },
            "rate": {
                "type": ["string", "number"],
                "default": "+0%",
                "description": (
                    "Speaking rate as a percentage string ('+10%', '-5%') or a "
                    "float multiplier (1.0 = normal, matching other TTS tools)."
                ),
            },
            "volume": {
                "type": ["string", "number"],
                "default": "+0%",
                "description": "Volume as a percentage string ('+0%') or a float multiplier.",
            },
            "output_path": {"type": "string"},
        },
    }

    resource_profile = ResourceProfile(
        cpu_cores=1, ram_mb=256, vram_mb=0, disk_mb=50, network_required=True
    )
    retry_policy = RetryPolicy(max_retries=2, retryable_errors=["timeout", "connection"])
    idempotency_key_fields = ["text", "voice", "rate", "volume"]
    side_effects = [
        "writes audio file to output_path",
        "writes word timings JSON next to output_path",
        "calls Microsoft Edge TTS endpoint",
    ]
    user_visible_verification = ["Listen to generated audio for intelligibility and tone"]

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        return 0.0

    @staticmethod
    def _as_percent(value: Any, default: str = "+0%") -> str:
        """Convert a float multiplier (1.1) or percent string ('+10%') to edge-tts format."""
        if value is None:
            return default
        if isinstance(value, (int, float)):
            return f"{(float(value) - 1.0) * 100:+.0f}%"
        return str(value)

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        if not inputs.get("output_path"):
            return ToolResult(success=False, error="edge_tts requires an explicit output_path.")

        start = time.time()
        try:
            result = self._generate(inputs)
        except Exception as exc:
            return ToolResult(success=False, error=f"Edge TTS failed: {exc}")

        result.duration_seconds = round(time.time() - start, 2)
        return result

    def _generate(self, inputs: dict[str, Any]) -> ToolResult:
        import edge_tts

        from tools.analysis.audio_probe import probe_duration

        text = inputs["text"]
        voice = inputs.get("voice", "en-US-AriaNeural")
        rate = self._as_percent(inputs.get("rate"))
        volume = self._as_percent(inputs.get("volume"))

        output_path = Path(inputs["output_path"])
        output_path.parent.mkdir(parents=True, exist_ok=True)
        word_timings_path = output_path.with_suffix(".words.json")

        words: list[dict[str, Any]] = []

        async def _stream() -> None:
            # edge-tts 7.x defaults to SentenceBoundary; request word-level events.
            communicate = edge_tts.Communicate(
                text, voice, rate=rate, volume=volume, boundary="WordBoundary"
            )
            with open(output_path, "wb") as audio_file:
                async for chunk in communicate.stream():
                    if chunk["type"] == "audio":
                        audio_file.write(chunk["data"])
                    elif chunk["type"] == "WordBoundary":
                        # offset/duration arrive in 100-nanosecond units
                        word_start = chunk["offset"] / 10_000_000
                        words.append({
                            "word": chunk["text"],
                            "start": round(word_start, 3),
                            "end": round(word_start + chunk["duration"] / 10_000_000, 3),
                        })

        # edge_tts is async; run in a fresh event loop for sync execute().
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(_stream())
        finally:
            loop.close()

        if not output_path.exists() or output_path.stat().st_size == 0:
            return ToolResult(success=False, error=f"Edge TTS produced no audio: {output_path}")

        word_timings_path.write_text(
            json.dumps(words, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        audio_duration = probe_duration(output_path)
        if audio_duration is None and words:
            audio_duration = words[-1]["end"]

        return ToolResult(
            success=True,
            data={
                "provider": self.provider,
                "voice": voice,
                "rate": rate,
                "volume": volume,
                "format": "mp3",
                "text_length": len(text),
                "word_count": len(words),
                "audio_path": str(output_path),
                "word_timings_path": str(word_timings_path),
                "duration_seconds": round(audio_duration, 2) if audio_duration else None,
                "output": str(output_path),
            },
            artifacts=[str(output_path), str(word_timings_path)],
            model=voice,
        )
