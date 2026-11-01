"""Stock video acquisition from Pixabay API (free)."""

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


class PixabayVideo(BaseTool):
    name = "pixabay_video"
    version = "0.1.0"
    tier = ToolTier.SOURCE
    capability = "video_generation"
    provider = "pixabay"
    stability = ToolStability.BETA
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.DETERMINISTIC
    runtime = ToolRuntime.API

    dependencies = []
    install_instructions = (
        "Set PIXABAY_API_KEY to your Pixabay API key.\n"
        "  Get one free at https://pixabay.com/api/docs/"
    )
    agent_skills = []

    capabilities = ["search_video", "download_video", "stock_video"]
    supports = {
        "video_type_filter": True,
        "category_filter": True,
        "editors_choice": True,
        "free_commercial_use": True,
    }
    best_for = [
        "large royalty-free video library",
        "category-based filtering",
        "free stock video — no cost, no attribution required",
    ]
    not_good_for = [
        "4K footage (max 1080p on standard API)",
        "custom scenes",
        "offline use",
    ]
    fallback_tools = ["pexels_video"]

    input_schema = {
        "type": "object",
        "required": ["query"],
        "properties": {
            "query": {"type": "string", "description": "Search term (max 100 chars)"},
            "video_type": {
                "type": "string",
                "enum": ["all", "film", "animation"],
                "default": "all",
            },
            "category": {
                "type": "string",
                "enum": [
                    "backgrounds", "fashion", "nature", "science", "education",
                    "feelings", "health", "people", "religion", "places",
                    "animals", "industry", "computer", "food", "sports",
                    "transportation", "travel", "buildings", "business", "music",
                ],
            },
            "min_duration": {
                "type": "integer",
                "description": "Minimum duration in seconds",
            },
            "max_duration": {
                "type": "integer",
                "description": "Maximum duration in seconds",
            },
            "orientation": {
                "type": "string",
                "enum": ["landscape", "portrait", "square"],
                "description": (
                    "Pixabay has no server-side orientation filter; hits "
                    "are filtered client-side by their video dimensions."
                ),
            },
            "min_resolution": {
                "type": "integer",
                "default": 720,
                "description": (
                    "Reject video renditions whose shortest side is below "
                    "this many pixels. Set 0 to disable the floor."
                ),
            },
            "editors_choice": {"type": "boolean", "default": False},
            "safesearch": {"type": "boolean", "default": True},
            "per_page": {"type": "integer", "default": 5, "minimum": 3, "maximum": 200},
            "page": {"type": "integer", "default": 1},
            "preferred_quality": {
                "type": "string",
                "enum": ["large", "medium", "small", "tiny"],
                "default": "large",
            },
            "output_path": {"type": "string"},
        },
    }

    resource_profile = ResourceProfile(
        cpu_cores=1, ram_mb=256, vram_mb=0, disk_mb=200, network_required=True
    )
    retry_policy = RetryPolicy(max_retries=2, retryable_errors=["rate_limit", "timeout"])
    idempotency_key_fields = [
        "query", "video_type", "category", "page", "per_page", "safesearch",
        "min_duration", "max_duration", "orientation",
        "editors_choice", "preferred_quality", "min_resolution",
    ]
    side_effects = ["writes video file to output_path", "calls Pixabay API"]
    user_visible_verification = ["Watch downloaded clip to verify it matches the intended scene"]

    def get_status(self) -> ToolStatus:
        if os.environ.get("PIXABAY_API_KEY"):
            return ToolStatus.AVAILABLE
        return ToolStatus.UNAVAILABLE

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        return 0.0

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        api_key = os.environ.get("PIXABAY_API_KEY")
        if not api_key:
            return ToolResult(
                success=False,
                error="PIXABAY_API_KEY not set. " + self.install_instructions,
            )

        import requests

        start = time.time()
        query = inputs["query"]

        params: dict[str, Any] = {
            "key": api_key,
            "q": query,
            # Pixabay rejects per_page outside 3-200 with HTTP 400
            "per_page": max(3, min(inputs.get("per_page", 5), 200)),
            "page": inputs.get("page", 1),
            "safesearch": str(inputs.get("safesearch", True)).lower(),
        }
        if inputs.get("video_type") and inputs["video_type"] != "all":
            params["video_type"] = inputs["video_type"]
        if inputs.get("category"):
            params["category"] = inputs["category"]
        if inputs.get("editors_choice"):
            params["editors_choice"] = "true"

        from tools.video.clip_cache import get_default_cache, url_clip_id
        from tools.video.search_cache import (
            invalidate_cached_search,
            load_cached_search,
            save_cached_search,
            search_cache_key,
        )
        from tools.video._shared import validate_video_file

        # Search-result cache (24h TTL). The API key rides in `params`
        # here — strip it so the cache key and payload stay secret-free.
        cache_params = {k: v for k, v in params.items() if k != "key"}
        cache_key = search_cache_key("pixabay_api", query, cache_params)
        search_cached = False

        try:
            data = load_cached_search(cache_key)
            search_cached = data is not None
            if not search_cached:
                search_response = requests.get(
                    "https://pixabay.com/api/videos/",
                    params=params,
                    timeout=30,
                )
                search_response.raise_for_status()
                data = search_response.json()
                save_cached_search(cache_key, data)

            hits = data.get("hits", [])

            # Filter by duration if specified
            min_dur = inputs.get("min_duration")
            max_dur = inputs.get("max_duration")
            if min_dur or max_dur:
                filtered = []
                for h in hits:
                    dur = h.get("duration", 0)
                    if min_dur and dur < min_dur:
                        continue
                    if max_dur and dur > max_dur:
                        continue
                    filtered.append(h)
                hits = filtered

            if not hits:
                return ToolResult(
                    success=False,
                    error=f"No videos found for query: {query}",
                    data={"total_results": data.get("total", 0)},
                )

            preferred = inputs.get("preferred_quality", "large")
            orientation = inputs.get("orientation")
            min_resolution = int(inputs.get("min_resolution", 720))

            # Pick the first hit with a rendition matching the requested
            # orientation and the resolution floor.
            hit = None
            video_info = None
            for h in hits:
                vi = _pick_rendition(h.get("videos", {}), preferred, min_resolution)
                if vi is None:
                    continue
                if not _matches_orientation(
                    int(vi.get("width") or 0), int(vi.get("height") or 0), orientation
                ):
                    continue
                hit, video_info = h, vi
                break

            if not video_info:
                return ToolResult(
                    success=False,
                    error=(
                        "No downloadable video file matching "
                        f"orientation={orientation or 'any'} with shortest side >= "
                        f"{min_resolution}px found. Pass a lower min_resolution "
                        "to relax the floor."
                    ),
                )

            output_path = Path(inputs.get("output_path", f"pixabay_video_{hit['id']}.mp4"))
            output_path.parent.mkdir(parents=True, exist_ok=True)

            # Clip bytes cache keyed by the download URL (sans query
            # string — Pixabay URLs expire via their query tokens, the
            # path identifies the bytes).
            video_url = video_info["url"]
            clip_id = url_clip_id("pixabay", video_url)
            clip_cache = get_default_cache()
            cache_hit = False
            try:
                cache_hit = clip_cache.try_link(clip_id, output_path)
            except Exception:
                cache_hit = False

            if not cache_hit:
                # Download immediately — Pixabay URLs expire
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
                        "source": "pixabay",
                        "source_id": str(hit["id"]),
                        "source_url": hit.get("pageURL", ""),
                        "license": "Pixabay Content License (free, no attribution required)",
                        "creator": str(hit.get("user", "")),
                        "source_tags": hit.get("tags", ""),
                    })
                except Exception:
                    pass

        except Exception as e:
            # A stale cached search may carry expired URLs — drop it so
            # the next attempt searches live.
            if search_cached:
                invalidate_cached_search(cache_key)
            return ToolResult(success=False, error=f"Pixabay video search failed: {e}")

        return ToolResult(
            success=True,
            data={
                "provider": "pixabay",
                "video_id": hit["id"],
                "user": hit.get("user", "Unknown"),
                "tags": hit.get("tags", ""),
                "duration_seconds": hit.get("duration"),
                "width": video_info.get("width"),
                "height": video_info.get("height"),
                "query": query,
                "output": str(output_path),
                "total_results": data.get("total", 0),
                "results_returned": len(hits),
                "license": "Pixabay Content License (free, no attribution required)",
                "page_url": hit.get("pageURL", ""),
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


def _pick_rendition(
    videos: dict, preferred_quality: str, min_resolution: int
) -> Optional[dict]:
    """Pick the best rendition meeting the resolution floor.

    Tries the preferred quality first, then walks down the quality
    ladder. Renditions below the floor (shortest side < min_resolution)
    are rejected.
    """
    order = [preferred_quality] + [
        q for q in ["large", "medium", "small", "tiny"] if q != preferred_quality
    ]
    for quality in order:
        vi = videos.get(quality)
        if not vi:
            continue
        if min(int(vi.get("width") or 0), int(vi.get("height") or 0)) >= min_resolution:
            return vi
    return None


def _matches_orientation(width: int, height: int, orientation: Optional[str]) -> bool:
    """Client-side orientation check (Pixabay has no server-side filter)."""
    if not orientation or not width or not height:
        return True
    actual = (
        "landscape" if width > height
        else "portrait" if height > width
        else "square"
    )
    return actual == orientation
