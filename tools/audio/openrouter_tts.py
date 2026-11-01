"""Text-to-speech via the OpenRouter /audio/speech gateway.

Defaults to Gemini 3.1 Flash TTS Preview: 70+ languages, natively PCM 24 kHz /
16-bit mono, and steerable with inline audio tags such as ``[whispers]``,
``[laughs]``, or ``[excited]`` embedded directly in the input text.
"""

from __future__ import annotations

import os
import time
import wave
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
    ToolStatus,
    ToolTier,
)

API_BASE = "https://openrouter.ai/api/v1"

# Token rates from GET /api/v1/models/<model>/endpoints. Speech models bill
# input text as prompt tokens and generated audio as completion tokens.
TOKEN_RATES: dict[str, dict[str, float]] = {
    "google/gemini-3.1-flash-tts-preview": {"prompt": 0.000001, "completion": 0.00002},
}
DEFAULT_TOKEN_RATES = {"prompt": 0.000002, "completion": 0.00003}

# Estimation constants, calibrated against a measured generation: 163 characters
# of narration produced 13s of audio billed at $0.006896, which back-solves to
# ~12.5 spoken characters/second and ~26.5 audio tokens/second. The formula
# reproduces that charge to within 1%, erring slightly high so the budget cap
# is never breached by an underestimate.
CHARS_PER_SECOND = 12.5
AUDIO_TOKENS_PER_SECOND = 26.5
CHARS_PER_PROMPT_TOKEN = 4.0

# Gemini TTS returns headerless PCM at 24 kHz / 16-bit mono.
PCM_SAMPLE_RATE = 24000
PCM_SAMPLE_WIDTH = 2
PCM_CHANNELS = 1


class OpenRouterTTS(BaseTool):
    name = "openrouter_tts"
    version = "0.1.0"
    tier = ToolTier.VOICE
    capability = "tts"
    provider = "openrouter"
    stability = ToolStability.EXPERIMENTAL
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.STOCHASTIC
    runtime = ToolRuntime.API

    dependencies = []
    install_instructions = (
        "Set OPENROUTER_API_KEY to your OpenRouter API key.\n"
        "  Get one at https://openrouter.ai/settings/keys"
    )
    agent_skills = ["elevenlabs"]

    capabilities = ["text_to_speech"]
    supports = {
        "text_to_speech": True,
        "voice_selection": True,
        "emotion_tags": True,
        "multilingual": True,
        "voice_cloning": False,
    }
    best_for = [
        "budget narration with expressive inline audio tags",
        "multilingual voiceover from the same key as video generation",
    ]
    not_good_for = ["offline narration", "voice cloning"]
    fallback_tools = ["google_tts", "openai_tts", "piper_tts"]

    input_schema = {
        "type": "object",
        "required": ["text"],
        "properties": {
            "text": {
                "type": "string",
                "description": (
                    "Text to synthesize. Supports inline audio tags for delivery, "
                    "e.g. '[whispers] the library burned [excited] but the ideas survived'."
                ),
            },
            "model": {"type": "string", "default": "google/gemini-3.1-flash-tts-preview"},
            "voice": {
                "type": "string",
                "default": "Zephyr",
                "description": "Voice identifier (provider-specific).",
            },
            "response_format": {
                "type": "string",
                "enum": ["mp3", "pcm"],
                "default": "pcm",
                "description": (
                    "Gemini TTS accepts 'pcm' only. Raw PCM is headerless, so it is "
                    "wrapped in a WAV container on write for downstream ffmpeg/Remotion use."
                ),
            },
            "speed": {
                "type": "number",
                "description": "Playback speed multiplier. Ignored by models that do not support it.",
            },
            "output_path": {"type": "string"},
        },
    }

    resource_profile = ResourceProfile(
        cpu_cores=1, ram_mb=256, vram_mb=0, disk_mb=50, network_required=True
    )
    retry_policy = RetryPolicy(max_retries=2, retryable_errors=["rate_limit", "timeout"])
    idempotency_key_fields = ["text", "model", "voice"]
    side_effects = ["writes audio file to output_path", "calls OpenRouter API"]
    user_visible_verification = ["Listen to generated audio for pronunciation and delivery"]

    def _get_api_key(self) -> str | None:
        return os.environ.get("OPENROUTER_API_KEY")

    def get_status(self) -> ToolStatus:
        if self._get_api_key():
            return ToolStatus.AVAILABLE
        return ToolStatus.UNAVAILABLE

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        text = inputs.get("text", "")
        rates = TOKEN_RATES.get(inputs.get("model", ""), DEFAULT_TOKEN_RATES)
        prompt_tokens = len(text) / CHARS_PER_PROMPT_TOKEN
        audio_tokens = (len(text) / CHARS_PER_SECOND) * AUDIO_TOKENS_PER_SECOND
        return round(
            prompt_tokens * rates["prompt"] + audio_tokens * rates["completion"], 4
        )

    def estimate_runtime(self, inputs: dict[str, Any]) -> float:
        return 5.0 + len(inputs.get("text", "")) / 200.0

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        api_key = self._get_api_key()
        if not api_key:
            return ToolResult(
                success=False,
                error="OPENROUTER_API_KEY not set. " + self.install_instructions,
            )

        import requests

        start = time.time()
        model = inputs.get("model", "google/gemini-3.1-flash-tts-preview")
        response_format = inputs.get("response_format", "pcm")

        payload: dict[str, Any] = {
            "model": model,
            "input": inputs["text"],
            "voice": inputs.get("voice", "Zephyr"),
            "response_format": response_format,
        }
        if inputs.get("speed") is not None:
            payload["speed"] = float(inputs["speed"])

        # Raw PCM lands in a WAV container so ffmpeg and Remotion can read it
        # without being told the sample format out of band.
        extension = "wav" if response_format == "pcm" else response_format
        output_path = Path(inputs.get("output_path", f"openrouter_tts_output.{extension}"))
        if output_path.suffix.lower() != f".{extension}":
            output_path = output_path.with_suffix(f".{extension}")

        try:
            response = requests.post(
                f"{API_BASE}/audio/speech",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=180,
            )
            if not response.ok:
                # Errors arrive as {"error": {"code": ..., "message": ...}}; surface
                # the message rather than the bare status code.
                try:
                    detail = response.json().get("error", {}).get("message", response.text)
                except ValueError:
                    detail = response.text
                return ToolResult(
                    success=False,
                    error=f"OpenRouter TTS failed ({response.status_code}): {detail}",
                )

            output_path.parent.mkdir(parents=True, exist_ok=True)
            if response_format == "pcm":
                with wave.open(str(output_path), "wb") as wav:
                    wav.setnchannels(PCM_CHANNELS)
                    wav.setsampwidth(PCM_SAMPLE_WIDTH)
                    wav.setframerate(PCM_SAMPLE_RATE)
                    wav.writeframes(response.content)
            else:
                output_path.write_bytes(response.content)
        except Exception as e:
            return ToolResult(success=False, error=f"OpenRouter TTS failed: {e}")

        return ToolResult(
            success=True,
            data={
                "provider": "openrouter",
                "model": model,
                "voice": payload["voice"],
                "response_format": response_format,
                "characters": len(inputs["text"]),
                "output": str(output_path),
            },
            artifacts=[str(output_path)],
            cost_usd=self.estimate_cost(inputs),
            duration_seconds=round(time.time() - start, 2),
            model=model,
        )
