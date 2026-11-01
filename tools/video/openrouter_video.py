"""Video generation via the OpenRouter /videos gateway.

One API key reaches every video model OpenRouter fronts (Veo, Kling, Seedance,
Wan, Runway, Grok, ...). Defaults to Veo 3.1 Lite, which carries native
synchronized audio and is the cheapest tier that still lands 9:16 short-form.

Billing is per output second, not per clip, and the rate depends on resolution
and whether audio is generated — see PRICING_SKUS.
"""

from __future__ import annotations

import os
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
    ToolStatus,
    ToolTier,
)

API_BASE = "https://openrouter.ai/api/v1"

# Per-second rates keyed by (model, resolution, generate_audio), mirroring the
# `pricing_skus` block from GET /api/v1/videos/models. Refresh with:
#   curl -s https://openrouter.ai/api/v1/videos/models
PRICING_SKUS: dict[str, dict[tuple[str, bool], float]] = {
    "google/veo-3.1-lite": {
        ("720p", False): 0.03,
        ("720p", True): 0.05,
        ("1080p", False): 0.05,
        ("1080p", True): 0.08,
    },
    "google/veo-3.1-fast": {
        ("720p", False): 0.08,
        ("720p", True): 0.10,
        ("1080p", False): 0.10,
        ("1080p", True): 0.12,
    },
}

# Fallback per-second rate when a model has no PRICING_SKUS entry. Deliberately
# pessimistic so an unpriced model never silently underruns the budget cap.
DEFAULT_RATE_PER_SECOND = 0.15


class OpenRouterVideo(BaseTool):
    name = "openrouter_video"
    version = "0.1.0"
    tier = ToolTier.GENERATE
    capability = "video_generation"
    provider = "openrouter"
    stability = ToolStability.EXPERIMENTAL
    execution_mode = ExecutionMode.ASYNC
    determinism = Determinism.SEEDED
    runtime = ToolRuntime.API

    dependencies = []
    install_instructions = (
        "Set OPENROUTER_API_KEY to your OpenRouter API key.\n"
        "  Get one at https://openrouter.ai/settings/keys"
    )
    agent_skills = ["ai-video-gen"]

    capabilities = ["text_to_video", "image_to_video"]
    supports = {
        "text_to_video": True,
        "image_to_video": True,
        "native_audio": True,
        "first_last_frame": True,
        "vertical": True,
        "seeded": True,
    }
    best_for = [
        "budget short-form vertical video with native synchronized audio",
        "single-key access to many video models without per-provider signup",
        "high-volume iteration at the cheapest per-second tier",
    ]
    not_good_for = [
        "offline generation",
        "clips longer than the model's supported_durations",
    ]
    fallback_tools = ["kling_video", "minimax_video", "veo_video"]

    input_schema = {
        "type": "object",
        "required": ["prompt"],
        "properties": {
            "prompt": {"type": "string"},
            "model": {"type": "string", "default": "google/veo-3.1-lite"},
            "duration": {
                "type": "integer",
                "default": 8,
                "description": "Seconds. Must be one of the model's supported_durations (Veo 3.1 Lite: 4, 6, 8).",
            },
            "resolution": {"type": "string", "enum": ["720p", "1080p"], "default": "720p"},
            "aspect_ratio": {
                "type": "string",
                "enum": ["16:9", "9:16", "1:1", "4:3", "3:4", "3:2", "2:3", "21:9", "9:21"],
                "default": "9:16",
            },
            "generate_audio": {
                "type": "boolean",
                "default": False,
                "description": "Native synchronized audio. Raises the per-second rate — see PRICING_SKUS.",
            },
            "seed": {"type": "integer"},
            "first_frame": {
                "type": "string",
                "description": "https URL or base64 data URL to condition the first frame on.",
            },
            "last_frame": {
                "type": "string",
                "description": "https URL or base64 data URL to condition the last frame on.",
            },
            "output_path": {"type": "string"},
            "poll_interval": {"type": "number", "default": 5.0},
            "timeout": {"type": "number", "default": 900.0},
        },
    }

    resource_profile = ResourceProfile(
        cpu_cores=1, ram_mb=512, vram_mb=0, disk_mb=500, network_required=True
    )
    retry_policy = RetryPolicy(max_retries=2, retryable_errors=["rate_limit", "timeout"])
    idempotency_key_fields = ["prompt", "model", "duration", "resolution", "aspect_ratio", "seed"]
    side_effects = ["writes video file to output_path", "calls OpenRouter API"]
    user_visible_verification = [
        "Watch generated clip for motion coherence and prompt adherence",
        "Confirm aspect ratio matches the target platform profile",
    ]

    def _get_api_key(self) -> str | None:
        return os.environ.get("OPENROUTER_API_KEY")

    def get_status(self) -> ToolStatus:
        if self._get_api_key():
            return ToolStatus.AVAILABLE
        return ToolStatus.UNAVAILABLE

    def _rate_per_second(self, inputs: dict[str, Any]) -> float:
        model = inputs.get("model", "google/veo-3.1-lite")
        resolution = inputs.get("resolution", "720p")
        audio = bool(inputs.get("generate_audio", False))
        skus = PRICING_SKUS.get(model)
        if not skus:
            return DEFAULT_RATE_PER_SECOND
        # Fall back to the with-audio rate for the tier so an unlisted
        # combination estimates high rather than low.
        return skus.get((resolution, audio)) or skus.get((resolution, True), DEFAULT_RATE_PER_SECOND)

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        duration = int(inputs.get("duration", 8))
        return round(self._rate_per_second(inputs) * duration, 4)

    def estimate_runtime(self, inputs: dict[str, Any]) -> float:
        # Generation wall-clock scales roughly with clip length.
        return 45.0 + 10.0 * int(inputs.get("duration", 8))

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        api_key = self._get_api_key()
        if not api_key:
            return ToolResult(
                success=False,
                error="OPENROUTER_API_KEY not set. " + self.install_instructions,
            )

        import requests

        start = time.time()
        model = inputs.get("model", "google/veo-3.1-lite")
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

        payload: dict[str, Any] = {
            "model": model,
            "prompt": inputs["prompt"],
            "duration": int(inputs.get("duration", 8)),
            "resolution": inputs.get("resolution", "720p"),
            "aspect_ratio": inputs.get("aspect_ratio", "9:16"),
            "generate_audio": bool(inputs.get("generate_audio", False)),
        }
        if inputs.get("seed") is not None:
            payload["seed"] = int(inputs["seed"])
        frame_images = [
            {
                "type": "image_url",
                "image_url": {"url": inputs[key]},
                "frame_type": key,
            }
            for key in ("first_frame", "last_frame")
            if inputs.get(key)
        ]
        if frame_images:
            payload["frame_images"] = frame_images

        poll_interval = float(inputs.get("poll_interval", 5.0))
        timeout = float(inputs.get("timeout", 900.0))

        try:
            submit = requests.post(
                f"{API_BASE}/videos", headers=headers, json=payload, timeout=60
            )
            submit.raise_for_status()
            job = submit.json()
            job_id = job["id"]
            # polling_url comes back as a host-relative path (e.g. "/api/v1/videos/<id>").
            polling_url = job.get("polling_url") or f"/api/v1/videos/{job_id}"
            if polling_url.startswith("/"):
                polling_url = f"https://openrouter.ai{polling_url}"

            deadline = time.time() + timeout
            while True:
                if time.time() > deadline:
                    return ToolResult(
                        success=False,
                        error=f"OpenRouter video job {job_id} timed out after {timeout}s",
                    )
                time.sleep(poll_interval)
                poll = requests.get(polling_url, headers=headers, timeout=30)
                poll.raise_for_status()
                status_data = poll.json()
                status = status_data.get("status")
                if status == "completed":
                    break
                if status in ("failed", "cancelled", "expired"):
                    return ToolResult(
                        success=False,
                        error=(
                            f"OpenRouter video job {job_id} {status}: "
                            f"{status_data.get('error', 'no error detail')}"
                        ),
                    )

            # The authenticated content endpoint is canonical; unsigned_urls is a fallback.
            video_response = requests.get(
                f"{API_BASE}/videos/{job_id}/content", headers=headers, timeout=300
            )
            if not video_response.ok:
                urls = status_data.get("unsigned_urls") or []
                if not urls:
                    return ToolResult(
                        success=False,
                        error=f"OpenRouter job {job_id} completed but no video could be downloaded",
                    )
                video_response = requests.get(urls[0], timeout=300)
            video_response.raise_for_status()

            output_path = Path(inputs.get("output_path", "openrouter_output.mp4"))
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(video_response.content)

        except Exception as e:
            return ToolResult(success=False, error=f"OpenRouter video generation failed: {e}")

        # usage.cost is the authoritative USD charge; the SKU table is only a
        # pre-flight estimate for budget reservation.
        actual_cost = (status_data.get("usage") or {}).get("cost")
        cost = float(actual_cost) if actual_cost is not None else self.estimate_cost(inputs)

        return ToolResult(
            success=True,
            data={
                "provider": "openrouter",
                "model": model,
                "job_id": job_id,
                "prompt": inputs["prompt"],
                "duration": payload["duration"],
                "resolution": payload["resolution"],
                "aspect_ratio": payload["aspect_ratio"],
                "generate_audio": payload["generate_audio"],
                "rate_per_second": self._rate_per_second(inputs),
                "output": str(output_path),
            },
            artifacts=[str(output_path)],
            cost_usd=cost,
            duration_seconds=round(time.time() - start, 2),
            seed=inputs.get("seed"),
            model=model,
        )
