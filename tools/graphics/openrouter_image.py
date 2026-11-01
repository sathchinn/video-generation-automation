"""Image generation via the OpenRouter /images gateway.

Defaults to Nano Banana 2 Lite (Gemini 3.1 Flash Lite Image) — Google's cheapest
image model, which keeps still-frame scenes affordable enough to stretch a
short-form budget that would otherwise go entirely to video seconds.
"""

from __future__ import annotations

import base64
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

# Per-token rates from GET /api/v1/models/<model>/endpoints.
IMAGE_OUTPUT_RATES: dict[str, float] = {
    "google/gemini-3.1-flash-lite-image": 0.00003,
    "google/gemini-3.1-flash-image": 0.00003,
}
DEFAULT_IMAGE_OUTPUT_RATE = 0.00006

# Gemini bills a generated image as a fixed block of output tokens.
IMAGE_OUTPUT_TOKENS = 1290


class OpenRouterImage(BaseTool):
    name = "openrouter_image"
    version = "0.1.0"
    tier = ToolTier.GENERATE
    capability = "image_generation"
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
    agent_skills = ["flux-best-practices"]

    capabilities = ["text_to_image"]
    supports = {
        "text_to_image": True,
        "image_editing": True,
        "batch": True,
    }
    best_for = [
        "cheap still frames that stretch a per-video budget",
        "story beats that only need camera motion, not generated motion",
        "first-frame conditioning images for video generation",
    ]
    not_good_for = ["offline generation", "photoreal fine detail at the lite tier"]
    fallback_tools = ["google_imagen", "flux_image", "openai_image"]

    input_schema = {
        "type": "object",
        "required": ["prompt"],
        "properties": {
            "prompt": {"type": "string"},
            "model": {"type": "string", "default": "google/gemini-3.1-flash-lite-image"},
            "aspect_ratio": {
                "type": "string",
                "enum": [
                    "1:1", "1:4", "1:8", "2:3", "3:2", "3:4", "4:1", "4:3",
                    "4:5", "5:4", "8:1", "9:16", "16:9", "21:9",
                ],
                "default": "9:16",
            },
            "resolution": {"type": "string", "enum": ["1K"], "default": "1K"},
            "input_references": {
                "type": "array",
                "description": "Up to 14 reference image URLs or data URLs for image-to-image.",
                "items": {"type": "string"},
            },
            "output_path": {
                "type": "string",
                "description": "Output file. The extension is corrected to match the returned media_type.",
            },
        },
    }

    resource_profile = ResourceProfile(
        cpu_cores=1, ram_mb=256, vram_mb=0, disk_mb=100, network_required=True
    )
    retry_policy = RetryPolicy(max_retries=2, retryable_errors=["rate_limit", "timeout"])
    idempotency_key_fields = ["prompt", "model", "n"]
    side_effects = ["writes image files to output_path", "calls OpenRouter API"]
    user_visible_verification = ["View generated image for prompt adherence and composition"]

    def _get_api_key(self) -> str | None:
        return os.environ.get("OPENROUTER_API_KEY")

    def get_status(self) -> ToolStatus:
        if self._get_api_key():
            return ToolStatus.AVAILABLE
        return ToolStatus.UNAVAILABLE

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        rate = IMAGE_OUTPUT_RATES.get(
            inputs.get("model", ""), DEFAULT_IMAGE_OUTPUT_RATE
        )
        return round(rate * IMAGE_OUTPUT_TOKENS, 4)

    def estimate_runtime(self, inputs: dict[str, Any]) -> float:
        # Nano Banana 2 Lite returns in roughly 4 seconds.
        return 8.0

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        api_key = self._get_api_key()
        if not api_key:
            return ToolResult(
                success=False,
                error="OPENROUTER_API_KEY not set. " + self.install_instructions,
            )

        import requests

        start = time.time()
        model = inputs.get("model", "google/gemini-3.1-flash-lite-image")

        payload: dict[str, Any] = {
            "model": model,
            "prompt": inputs["prompt"],
            "aspect_ratio": inputs.get("aspect_ratio", "9:16"),
            "resolution": inputs.get("resolution", "1K"),
        }
        if inputs.get("input_references"):
            payload["input_references"] = [
                {"type": "image_url", "image_url": {"url": url}}
                for url in inputs["input_references"]
            ]

        output_path = Path(inputs.get("output_path", "openrouter_image.png"))

        try:
            response = requests.post(
                f"{API_BASE}/images",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=180,
            )
            response.raise_for_status()
            result = response.json()

            images = result.get("data") or []
            if not images:
                return ToolResult(success=False, error="OpenRouter returned no images")

            image = images[0]
            # media_type is authoritative for the extension (e.g. "image/png").
            media_type = image.get("media_type", "image/png")
            suffix = "." + media_type.rsplit("/", 1)[-1]
            if output_path.suffix.lower() != suffix:
                output_path = output_path.with_suffix(suffix)

            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(base64.b64decode(image["b64_json"]))
        except Exception as e:
            return ToolResult(success=False, error=f"OpenRouter image generation failed: {e}")

        actual_cost = (result.get("usage") or {}).get("cost")
        cost = float(actual_cost) if actual_cost is not None else self.estimate_cost(inputs)

        return ToolResult(
            success=True,
            data={
                "provider": "openrouter",
                "model": model,
                "prompt": inputs["prompt"],
                "aspect_ratio": payload["aspect_ratio"],
                "media_type": media_type,
                "output": str(output_path),
            },
            artifacts=[str(output_path)],
            cost_usd=cost,
            duration_seconds=round(time.time() - start, 2),
            model=model,
        )
