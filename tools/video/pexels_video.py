"""Stock video acquisition from Pexels API (free)."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Optional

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


class PexelsVideo(BaseTool):
    name = "pexels_video"
    version = "0.1.0"
    tier = ToolTier.SOURCE
    capability = "video_generation"
    provider = "pexels"
    stability = ToolStability.BETA
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.DETERMINISTIC
    runtime = ToolRuntime.API

    dependencies = []
    install_instructions = (
        "Set PEXELS_API_KEY to your Pexels API key.\n"
        "  Get one free at https://www.pexels.com/api/"
    )
    agent_skills = []

    capabilities = ["search_video", "download_video", "stock_video"]
    supports = {
        "orientation_filter": True,
        "size_filter": True,
        "free_commercial_use": True,
    }
    best_for = [
        "real-world B-roll footage (cities, nature, people, offices)",
        "establishing shots and transitions",
        "free stock video — no cost, no attribution required",
    ]
    not_good_for = [
        "custom/specific scenes",
        "animated or stylized content",
        "offline use",
    ]
    fallback_tools = ["pixabay_video"]

    input_schema = {
        "type": "object",
        "required": ["query"],
        "properties": {
            "query": {"type": "string", "description": "Search term"},
            "orientation": {
                "type": "string",
                "enum": ["landscape", "portrait", "square"],
            },
            "size": {
                "type": "string",
                "enum": ["large", "medium", "small"],
                "description": "large=4K, medium=Full HD, small=HD",
            },
            "min_duration": {
                "type": "integer",
                "description": "Minimum duration in seconds",
            },
            "max_duration": {
                "type": "integer",
                "description": "Maximum duration in seconds",
            },
            "per_page": {"type": "integer", "default": 5, "minimum": 1, "maximum": 80},
            "page": {"type": "integer", "default": 1},
            "preferred_quality": {
                "type": "string",
                "enum": ["hd", "sd"],
                "default": "hd",
            },
            "min_resolution": {
                "type": "integer",
                "default": 720,
                "description": (
                    "Reject video files whose shortest side is below this "
                    "many pixels. Set 0 to disable the floor."
                ),
            },
            "output_path": {"type": "string"},
        },
    }

    resource_profile = ResourceProfile(
        cpu_cores=1, ram_mb=256, vram_mb=0, disk_mb=200, network_required=True
    )
    retry_policy = RetryPolicy(max_retries=2, retryable_errors=["rate_limit", "timeout"])
    idempotency_key_fields = [
        "query", "orientation", "size", "page", "per_page",
        "min_duration", "max_duration", "preferred_quality", "min_resolution",
    ]
    side_effects = ["writes video file to output_path", "calls Pexels API"]
    user_visible_verification = ["Watch downloaded clip to verify it matches the intended scene"]

    def get_status(self) -> ToolStatus:
        if os.environ.get("PEXELS_API_KEY"):
            return ToolStatus.AVAILABLE
        return ToolStatus.UNAVAILABLE

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        return 0.0

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        api_key = os.environ.get("PEXELS_API_KEY")
        if not api_key:
            return ToolResult(
                success=False,
                error="PEXELS_API_KEY not set. " + self.install_instructions,
            )

        import requests

        start = time.time()
        query = inputs["query"]

        params: dict[str, Any] = {
            "query": query,
            "per_page": inputs.get("per_page", 5),
            "page": inputs.get("page", 1),
        }
        if inputs.get("orientation"):
            params["orientation"] = inputs["orientation"]
        if inputs.get("size"):
            params["size"] = inputs["size"]

        from tools.video.clip_cache import get_default_cache, url_clip_id
        from tools.video.search_cache import (
            invalidate_cached_search,
            load_cached_search,
            save_cached_search,
            search_cache_key,
        )
        from tools.video._shared import validate_video_file

        # Search-result cache (24h TTL). The API key travels in a
        # header, so `params` is secret-free and safe to key on.
        cache_key = search_cache_key("pexels_api", query, params)
        search_cached = False

        try:
            data = load_cached_search(cache_key)
            search_cached = data is not None
            if not search_cached:
                search_response = requests.get(
                    "https://api.pexels.com/videos/search",
                    headers={"Authorization": api_key},
                    params=params,
                    timeout=30,
                )
                search_response.raise_for_status()
                data = search_response.json()
                save_cached_search(cache_key, data)

            videos = data.get("videos", [])

            # Filter by duration if specified
            min_dur = inputs.get("min_duration")
            max_dur = inputs.get("max_duration")
            if min_dur or max_dur:
                filtered = []
                for v in videos:
                    dur = v.get("duration", 0)
                    if min_dur and dur < min_dur:
                        continue
                    if max_dur and dur > max_dur:
                        continue
                    filtered.append(v)
                videos = filtered

            if not videos:
                return ToolResult(
                    success=False,
                    error=f"No videos found for query: {query}",
                    data={"total_results": data.get("total_results", 0)},
                )

            preferred_quality = inputs.get("preferred_quality", "hd")
            min_resolution = int(inputs.get("min_resolution", 720))

            # Pick the first result with a file meeting the quality
            # preference and the resolution floor.
            video = None
            selected_file = None
            for v in videos:
                vf = _pick_video_file(
                    v.get("video_files", []), preferred_quality, min_resolution
                )
                if vf is not None:
                    video, selected_file = v, vf
                    break

            if not selected_file:
                return ToolResult(
                    success=False,
                    error=(
                        "No downloadable video file with shortest side >= "
                        f"{min_resolution}px found. Pass a lower min_resolution "
                        "to relax the floor."
                    ),
                )

            output_path = Path(inputs.get("output_path", f"pexels_video_{video['id']}.mp4"))
            output_path.parent.mkdir(parents=True, exist_ok=True)

            # Clip bytes cache keyed by the download URL (sans query
            # string) — a hit hard-links the cached blob into
            # output_path and skips the network fetch entirely.
            video_url = selected_file["link"]
            clip_id = url_clip_id("pexels", video_url)
            clip_cache = get_default_cache()
            cache_hit = False
            try:
                cache_hit = clip_cache.try_link(clip_id, output_path)
            except Exception:
                cache_hit = False

            if not cache_hit:
                video_response = requests.get(video_url, timeout=120)
                video_response.raise_for_status()
                output_path.write_bytes(video_response.content)

                if not validate_video_file(output_path):
                    try:
                        output_path.unlink()
                    except OSError:
                        pass
                    if search_cached:
                        invalidate_cached_search(cache_key)
                    return ToolResult(
                        success=False,
                        error=f"Downloaded file is not a readable video (deleted): {video_url}",
                    )

                try:
                    clip_cache.ingest(clip_id, output_path, metadata={
                        "source": "pexels",
                        "source_id": str(video["id"]),
                        "source_url": video.get("url", ""),
                        "license": "Pexels License (free, no attribution required)",
                        "creator": video.get("user", {}).get("name", ""),
                    })
                except Exception:
                    pass

        except Exception as e:
            # A stale cached search may carry dead URLs — drop it so
            # the next attempt searches live.
            if search_cached:
                invalidate_cached_search(cache_key)
            return ToolResult(success=False, error=f"Pexels video search failed: {e}")

        return ToolResult(
            success=True,
            data={
                "provider": "pexels",
                "video_id": video["id"],
                "user": video.get("user", {}).get("name", "Unknown"),
                "duration_seconds": video.get("duration"),
                "width": selected_file.get("width"),
                "height": selected_file.get("height"),
                "fps": selected_file.get("fps"),
                "quality": selected_file.get("quality"),
                "query": query,
                "output": str(output_path),
                "total_results": data.get("total_results", 0),
                "results_returned": len(videos),
                "license": "Pexels License (free, no attribution required)",
                "pexels_url": video.get("url", ""),
                "cache_hit": cache_hit,
                "search_cached": search_cached,
            },
            artifacts=[str(output_path)],
            cost_usd=0.0,
            duration_seconds=round(time.time() - start, 2),
        )


# ----------------------------------------------------------------------
# Module-level helpers (kept outside the class so tests can hit them)
# ----------------------------------------------------------------------


def _pick_video_file(
    video_files: list[dict], preferred_quality: str, min_resolution: int
) -> Optional[dict]:
    """Pick the largest file matching quality preference and resolution floor.

    Files below the floor (shortest side < min_resolution) are rejected
    outright. Among the survivors, prefer the preferred quality tier,
    falling back to the largest remaining file.
    """
    usable = sorted(
        (
            vf for vf in video_files
            if min(int(vf.get("width") or 0), int(vf.get("height") or 0))
            >= min_resolution
        ),
        key=lambda x: x.get("width", 0),
        reverse=True,
    )
    for vf in usable:
        if vf.get("quality") == preferred_quality:
            return vf
    return usable[0] if usable else None
