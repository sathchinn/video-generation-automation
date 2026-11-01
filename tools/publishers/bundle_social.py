"""bundle.social publisher — networked PUBLISH-tier tool.

Uploads a finished render to bundle.social and creates a (scheduled or
immediate) post on the connected social accounts of ONE team.

HARD SCOPE RULES (user mandate — do not weaken):
  * The team ID comes ONLY from the BUNDLE_SOCIAL_TEAM_ID environment variable.
    This tool never lists teams, never accepts a teamId input, and never makes
    any org-level call. The user's bundle.social organization manages other
    clients' accounts; those must be unreachable from this codebase.
  * The API key (BUNDLE_SOCIAL_API_KEY) and team ID are secrets: never log
    them, never include them in ToolResult data or error strings.

API (verified against info.bundle.social/api-reference, 2026-08-17):
  base       https://api.bundle.social/api/v1
  auth       header  x-api-key: <BUNDLE_SOCIAL_API_KEY>
  upload     POST /upload/   multipart form: teamId, file  -> {"id": ...}
  post       POST /post/     JSON: teamId, title, postDate (ISO-8601 UTC),
             status ("SCHEDULED"|"DRAFT"|...), socialAccountTypes ["YOUTUBE",...],
             data per platform, e.g. YOUTUBE: {type: "SHORT"|"VIDEO", uploadIds,
             text, description, privacy PRIVATE|PUBLIC|UNLISTED, madeForKids,
             containsSyntheticMedia, hasPaidProductPlacement}
  status     GET /post/{id}/ and GET /upload/{id}/
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tools.base_tool import (
    BaseTool,
    Determinism,
    ExecutionMode,
    ToolResult,
    ToolRuntime,
    ToolStability,
    ToolTier,
)

API_BASE = "https://api.bundle.social/api/v1"


class BundleSocial(BaseTool):
    name = "bundle_social"
    version = "0.1.0"
    tier = ToolTier.PUBLISH
    capability = "publish"
    provider = "bundle_social"
    stability = ToolStability.BETA
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.STOCHASTIC
    runtime = ToolRuntime.API

    dependencies = ["env:BUNDLE_SOCIAL_API_KEY", "env:BUNDLE_SOCIAL_TEAM_ID"]
    install_instructions = (
        "Set BUNDLE_SOCIAL_API_KEY and BUNDLE_SOCIAL_TEAM_ID in .env.\n"
        "  Get them from your bundle.social organization settings.\n"
        "  The team ID scopes ALL publishing — this tool only ever touches that one team."
    )

    agent_skills = []

    capabilities = ["upload_media", "create_post", "schedule_post", "get_post_status"]
    supports = {
        "platforms": [
            "YOUTUBE", "TIKTOK", "INSTAGRAM", "FACEBOOK", "TWITTER",
            "THREADS", "LINKEDIN", "PINTEREST", "BLUESKY",
        ],
        "scheduling": True,
        "free": False,
        "single_team_scope": True,
    }
    best_for = [
        "scheduling/publishing a finished vertical video to connected social accounts",
        "hands-off publish stage after export packaging",
    ]
    not_good_for = [
        "managing bundle.social teams or org settings (deliberately unsupported)",
        "editing already-published posts",
    ]

    input_schema = {
        "type": "object",
        "required": ["operation"],
        "properties": {
            "operation": {
                "type": "string",
                "enum": ["publish_video", "get_post", "get_upload"],
                "description": "publish_video = upload file + create post in one call.",
            },
            "video_path": {"type": "string", "description": "publish_video: path to the video file."},
            "title": {"type": "string", "description": "publish_video: internal post title (also YouTube title)."},
            "description": {"type": "string", "description": "Caption / YouTube description."},
            "platforms": {
                "type": "array",
                "items": {"type": "string"},
                "description": "socialAccountTypes, e.g. ['YOUTUBE']. Default ['YOUTUBE'].",
            },
            "youtube_type": {"type": "string", "enum": ["SHORT", "VIDEO"], "description": "Default SHORT."},
            "privacy": {"type": "string", "enum": ["PUBLIC", "PRIVATE", "UNLISTED"], "description": "Default PUBLIC."},
            "post_date_iso": {
                "type": "string",
                "description": "ISO-8601 UTC datetime to schedule at (e.g. 2026-08-17T10:30:00.000Z). Omit for now+2min.",
            },
            "status": {"type": "string", "enum": ["SCHEDULED", "DRAFT"], "description": "Default SCHEDULED."},
            "contains_synthetic_media": {
                "type": "boolean",
                "description": "YouTube altered-content disclosure. Default true (this pipeline generates AI media).",
            },
            "first_comment": {"type": "string", "description": "Optional first comment text (platform support varies)."},
            "platform_text": {
                "type": "object",
                "description": "Optional per-platform caption overrides, e.g. {'TIKTOK': '...'}; falls back to title+description.",
            },
            "post_id": {"type": "string", "description": "get_post: id to fetch."},
            "upload_id": {"type": "string", "description": "get_upload: id to fetch."},
        },
    }
    output_schema = {
        "type": "object",
        "properties": {
            "post_id": {"type": "string"},
            "upload_id": {"type": "string"},
            "status": {"type": "string"},
            "post_date": {"type": "string"},
            "platforms": {"type": "array"},
        },
    }

    # ------------------------------------------------------------------
    def _creds(self) -> tuple[str, str] | None:
        key = os.getenv("BUNDLE_SOCIAL_API_KEY", "").strip()
        team = os.getenv("BUNDLE_SOCIAL_TEAM_ID", "").strip()
        if not key or not team:
            return None
        return key, team

    def check_availability(self) -> bool:
        return self._creds() is not None

    @staticmethod
    def _redact(text: str) -> str:
        """Strip secrets from any error text before it leaves the tool."""
        out = str(text)
        for var in ("BUNDLE_SOCIAL_API_KEY", "BUNDLE_SOCIAL_TEAM_ID"):
            val = os.getenv(var, "")
            if val:
                out = out.replace(val, f"<{var}>")
        return out

    # ------------------------------------------------------------------
    # curl-based transport: Python's ssl stack hits SSLEOFError against
    # api.bundle.social on this machine while curl succeeds. Secrets travel
    # in a chmod-600 curl config file, never on the command line.
    def _curl(self, url: str, *, key: str, extra_cfg: list[str] | None = None,
              json_body: str | None = None, timeout: int = 1800) -> dict:
        import json as _json
        import subprocess, tempfile, os as _os
        cfg_lines = [f'header = "x-api-key: {key}"']
        if json_body is not None:
            cfg_lines.append('header = "Content-Type: application/json"')
        cfg_lines += (extra_cfg or [])
        fd, cfg_path = tempfile.mkstemp(prefix="bsc_", suffix=".cfg")
        body_path = None
        try:
            _os.write(fd, "\n".join(cfg_lines).encode())
            _os.close(fd)
            _os.chmod(cfg_path, 0o600)
            cmd = ["curl", "-sS", "--fail-with-body", "--max-time", str(timeout),
                   "--config", cfg_path]
            if json_body is not None:
                fd2, body_path = tempfile.mkstemp(prefix="bsb_", suffix=".json")
                _os.write(fd2, json_body.encode())
                _os.close(fd2)
                _os.chmod(body_path, 0o600)
                cmd += ["-X", "POST", "--data", f"@{body_path}"]
            cmd.append(url)
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 60)
            if r.returncode != 0:
                raise RuntimeError(f"curl exit {r.returncode}: {(r.stdout or r.stderr)[:400]}")
            return _json.loads(r.stdout)
        finally:
            for f in (cfg_path, body_path):
                if f and _os.path.exists(f):
                    _os.remove(f)

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        creds = self._creds()
        if creds is None:
            return ToolResult(
                success=False,
                error="bundle_social unavailable: BUNDLE_SOCIAL_API_KEY / BUNDLE_SOCIAL_TEAM_ID not set",
            )
        key, team = creds
        op = inputs.get("operation")
        try:
            if op == "publish_video":
                return self._publish_video(inputs, key, team)
            if op == "get_post":
                d = self._curl(f"{API_BASE}/post/{inputs['post_id']}/", key=key, timeout=60)
                if d.get("teamId") not in (None, team):
                    return ToolResult(success=False, error="Post belongs to a different team — refusing (single-team scope)")
                return ToolResult(success=True, data={"post_id": d.get("id"), "status": d.get("status"),
                                                      "errors": d.get("errors") or d.get("error")})
            if op == "get_upload":
                d = self._curl(f"{API_BASE}/upload/{inputs['upload_id']}/", key=key, timeout=60)
                return ToolResult(success=True, data={"upload_id": d.get("id"), "type": d.get("type"),
                                                      "videoLength": d.get("videoLength")})
            return ToolResult(success=False, error=f"Unknown operation: {op}")
        except Exception as e:  # noqa: BLE001
            return ToolResult(success=False, error=self._redact(f"bundle_social failed: {e}"))

    # ------------------------------------------------------------------
    def _multipart_upload(self, video: Path, size: int, key: str, team: str) -> dict:
        """Chunked large-file upload: init -> PUT 64MiB parts -> complete."""
        import json as _json
        import subprocess, tempfile, os as _os

        # step annotation for diagnosis
        init = self._curl(
            f"{API_BASE}/upload/multipart/init",
            key=key,
            json_body=_json.dumps({
                "fileName": video.name,
                "mimeType": "video/mp4",
                "fileSize": size,
                "teamId": team,
            }),
            timeout=120,
        )
        upload_id = init["uploadId"]
        path = init["path"]
        part_size = int(init.get("partSize", 64 * 1024 * 1024))
        parts_info = init["parts"]

        etags: list[dict] = []
        with open(video, "rb") as fh:
            for idx, part in enumerate(parts_info):
                url = part.get("url") or part.get("signedUrl") or part.get("uploadUrl")
                part_number = part.get("partNumber", idx + 1)
                chunk = fh.read(part_size)
                if not chunk:
                    break
                fd, chunk_path = tempfile.mkstemp(prefix="bsp_")
                try:
                    _os.write(fd, chunk)
                    _os.close(fd)
                    etag = None
                    last_err = ""
                    for attempt in range(5):
                        r = subprocess.run(
                            ["curl", "-sS", "--fail", "--http1.1",
                             "--retry", "2", "--retry-all-errors", "--retry-delay", "3",
                             "--max-time", "1200", "--connect-timeout", "30",
                             "-X", "PUT", "--data-binary", f"@{chunk_path}",
                             "-D", "-", "-o", "/dev/null", url],
                            capture_output=True, text=True, timeout=1300,
                        )
                        if r.returncode == 0:
                            for line in r.stdout.splitlines():
                                if line.lower().startswith("etag:"):
                                    etag = line.split(":", 1)[1].strip().strip('"')
                            if etag:
                                break
                        last_err = (r.stderr or "")[:150]
                        import time as _time
                        _time.sleep(4 + attempt * 4)
                    if not etag:
                        raise RuntimeError(f"part {part_number} upload failed after 5 attempts: {last_err}")
                    etags.append({"partNumber": part_number, "etag": etag})
                finally:
                    if _os.path.exists(chunk_path):
                        _os.remove(chunk_path)

        done = self._curl(
            f"{API_BASE}/upload/multipart/complete",
            key=key,
            json_body=_json.dumps({"path": path, "uploadId": upload_id,
                                   "parts": etags, "teamId": team}),
            timeout=300,
        )
        return done

    def _publish_video(self, inputs: dict[str, Any], key: str, team: str) -> ToolResult:
        video = Path(inputs["video_path"])
        if not video.exists():
            return ToolResult(success=False, error=f"video not found: {video}")
        title = inputs.get("title") or video.stem

        # 1) upload media (teamId from env ONLY; secrets in cfg file).
        #    Files beyond ~90MB hit Cloudflare's 413 on the simple endpoint —
        #    use the chunked multipart flow (init -> PUT 64MiB parts -> complete).
        size = video.stat().st_size
        if size <= 90 * 1024 * 1024:
            up = self._curl(
                f"{API_BASE}/upload/",
                key=key,
                extra_cfg=[
                    f'form-string = "teamId={team}"',
                    f'form = "file=@{video.resolve()};type=video/mp4"',
                ],
                timeout=1800,
            )
        else:
            up = self._multipart_upload(video, size, key, team)
        upload_id = up.get("id")
        if not upload_id:
            return ToolResult(success=False, error="upload succeeded but no upload id in response")

        # 2) create post
        platforms = inputs.get("platforms") or ["YOUTUBE"]
        post_date = inputs.get("post_date_iso")
        if not post_date:
            post_date = (
                datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "")
                + ".000Z"
            )
        desc = inputs.get("description") or ""
        data: dict[str, Any] = {}
        if "YOUTUBE" in platforms:
            data["YOUTUBE"] = {
                "type": inputs.get("youtube_type") or "SHORT",
                "uploadIds": [upload_id],
                "text": title,
                "description": desc,
                "privacy": inputs.get("privacy") or "PUBLIC",
                "madeForKids": False,
                "containsSyntheticMedia": bool(inputs.get("contains_synthetic_media", True)),
                "hasPaidProductPlacement": False,
            }
        ai = bool(inputs.get("contains_synthetic_media", True))
        overrides = inputs.get("platform_text") or {}
        caption = f"{title}\n\n{desc}".strip()
        if "TIKTOK" in platforms:
            data["TIKTOK"] = {
                "type": "VIDEO",
                "uploadIds": [upload_id],
                "text": (overrides.get("TIKTOK") or caption)[:2100],
                "isAiGenerated": ai,
                "privacy": "PUBLIC_TO_EVERYONE",
            }
        if "INSTAGRAM" in platforms:
            data["INSTAGRAM"] = {
                "type": "REEL",
                "uploadIds": [upload_id],
                "text": (overrides.get("INSTAGRAM") or caption)[:2100],
                "isAiGenerated": ai,
                "shareToFeed": True,
            }
        for p in platforms:
            if p not in data:
                data[p] = {"uploadIds": [upload_id], "text": caption}

        payload: dict[str, Any] = {
            "teamId": team,
            "title": title,
            "postDate": post_date,
            "status": inputs.get("status") or "SCHEDULED",
            "socialAccountTypes": platforms,
            "data": data,
        }
        if inputs.get("first_comment"):
            # API expects a plain string per platform, not an object
            payload["firstComment"] = {p: inputs["first_comment"] for p in platforms}

        import json as _json
        d = self._curl(f"{API_BASE}/post/", key=key, json_body=_json.dumps(payload), timeout=180)
        return ToolResult(
            success=True,
            data={
                "post_id": d.get("id"),
                "upload_id": upload_id,
                "status": d.get("status"),
                "post_date": post_date,
                "platforms": platforms,
                "errors": d.get("errors") or d.get("error"),
            },
        )
