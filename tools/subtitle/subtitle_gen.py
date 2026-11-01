"""Subtitle generation tool.

Converts word-level timestamps from the transcriber into SRT, VTT,
or caption JSON formats. Also accepts a word-timings JSON file (as
written by TTS tools like edge_tts) via `word_timings_path`, and can
correct an existing SRT against the original script text via
`operation: "correct"`. Pure Python — no external dependencies beyond
the standard library.
"""

from __future__ import annotations

import json
import re
import time
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from tools.base_tool import (
    BaseTool,
    Determinism,
    ExecutionMode,
    ResourceProfile,
    ToolResult,
    ToolStability,
    ToolTier,
)


class SubtitleGen(BaseTool):
    name = "subtitle_gen"
    version = "0.1.0"
    tier = ToolTier.CORE
    capability = "subtitle"
    provider = "videogen"
    stability = ToolStability.EXPERIMENTAL
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.DETERMINISTIC

    dependencies = []  # pure Python
    install_instructions = "No external dependencies required."
    agent_skills = ["remotion-best-practices"]

    capabilities = [
        "generate_srt",
        "generate_vtt",
        "generate_caption_json",
        "correct_against_script",
    ]

    input_schema = {
        "type": "object",
        "properties": {
            "operation": {
                "type": "string",
                "enum": ["generate", "correct"],
                "default": "generate",
                "description": (
                    "'generate' builds subtitles from segments or word_timings_path. "
                    "'correct' rewrites an existing SRT's cue text against script_text."
                ),
            },
            "segments": {
                "type": "array",
                "description": "Transcript segments from transcriber (with words and timestamps)",
            },
            "word_timings_path": {
                "type": "string",
                "description": (
                    "Path to a word-timings JSON file (list of {word, start, end} "
                    "in seconds, as written by TTS tools like edge_tts). "
                    "Alternative to segments."
                ),
            },
            "format": {
                "type": "string",
                "enum": ["srt", "vtt", "json"],
                "default": "srt",
            },
            "output_path": {"type": "string"},
            "max_chars_per_line": {"type": "integer", "default": 42},
            "max_words_per_cue": {"type": "integer", "default": 8},
            "max_cue_seconds": {"type": "number", "default": 5.0},
            "subtitle_path": {
                "type": "string",
                "description": "Existing SRT file to correct (operation='correct').",
            },
            "script_text": {
                "type": "string",
                "description": "Original script text to correct cues against (operation='correct').",
            },
            "similarity_threshold": {
                "type": "number",
                "default": 0.8,
                "description": (
                    "Minimum SequenceMatcher ratio for a cue's text to be replaced "
                    "by the matching script segment (operation='correct')."
                ),
            },
            "highlight_style": {
                "type": "string",
                "enum": ["none", "word_by_word", "karaoke"],
                "default": "none",
            },
            "corrections": {
                "type": "object",
                "description": (
                    "Dictionary of word corrections for common ASR misrecognitions. "
                    "Keys are the wrong word (case-insensitive), values are the "
                    "correct replacement. Applied before generating subtitles. "
                    "Example: {\"cloud\": \"Claude\", \"co-pilot\": \"Copilot\"}."
                ),
            },
        },
    }

    resource_profile = ResourceProfile(cpu_cores=1, ram_mb=128, vram_mb=0, disk_mb=10)
    idempotency_key_fields = ["segments", "format", "max_words_per_cue"]
    side_effects = ["writes subtitle file to output_path"]
    user_visible_verification = [
        "Play video with generated subtitles and verify timing",
    ]

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        if inputs.get("operation") == "correct":
            return self._correct(inputs)

        segments = inputs.get("segments")
        if segments is None:
            word_timings_path = inputs.get("word_timings_path")
            if not word_timings_path:
                return ToolResult(
                    success=False,
                    error="Provide either segments or word_timings_path.",
                )
            words = json.loads(Path(word_timings_path).read_text(encoding="utf-8"))
            segments = [{"words": words}]
        fmt = inputs.get("format", "srt")
        max_words = inputs.get("max_words_per_cue", 8)
        max_chars = inputs.get("max_chars_per_line", 42)
        max_seconds = inputs.get("max_cue_seconds", 5.0)
        highlight_style = inputs.get("highlight_style", "none")
        output_path = inputs.get("output_path")
        corrections = inputs.get("corrections")

        start = time.time()

        # Apply word corrections if provided
        if corrections:
            segments = self._apply_corrections(segments, corrections)

        # Build cues from word-level timestamps
        cues = self._build_cues(segments, max_words, max_chars, max_seconds)

        if fmt == "srt":
            content = self._render_srt(cues, highlight_style)
            ext = ".srt"
        elif fmt == "vtt":
            content = self._render_vtt(cues, highlight_style)
            ext = ".vtt"
        elif fmt == "json":
            content = json.dumps({"cues": cues, "highlight_style": highlight_style}, indent=2)
            ext = ".caption.json"
        else:
            return ToolResult(success=False, error=f"Unknown format: {fmt}")

        if output_path is None:
            output_path = f"subtitles{ext}"
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(content, encoding="utf-8")

        elapsed = time.time() - start

        return ToolResult(
            success=True,
            data={
                "format": fmt,
                "cue_count": len(cues),
                "output": str(out),
            },
            artifacts=[str(out)],
            duration_seconds=round(elapsed, 2),
        )

    def _correct(self, inputs: dict[str, Any]) -> ToolResult:
        """Replace each cue's text with the best-matching script segment.

        Fixes ASR typos when subtitles came from Whisper: cue timings are
        kept, cue text is swapped for the script's wording when similarity
        is high enough.
        """
        subtitle_path = inputs.get("subtitle_path")
        script_text = inputs.get("script_text")
        if not subtitle_path or not script_text:
            return ToolResult(
                success=False,
                error="operation='correct' requires subtitle_path and script_text.",
            )
        threshold = inputs.get("similarity_threshold", 0.8)
        output_path = inputs.get("output_path", subtitle_path)

        start = time.time()
        sub = Path(subtitle_path)
        if sub.suffix.lower() != ".srt":
            return ToolResult(
                success=False, error="operation='correct' supports SRT files only."
            )
        cues = self._parse_srt(sub.read_text(encoding="utf-8"))
        if not cues:
            return ToolResult(success=False, error=f"No cues parsed from {sub}")

        corrected = self._correct_cues(cues, script_text, threshold)

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self._render_srt(cues), encoding="utf-8")

        return ToolResult(
            success=True,
            data={
                "format": "srt",
                "cue_count": len(cues),
                "corrected_count": corrected,
                "output": str(out),
            },
            artifacts=[str(out)],
            duration_seconds=round(time.time() - start, 2),
        )

    @staticmethod
    def _parse_srt(content: str) -> list[dict]:
        """Parse SRT content into cue dicts compatible with _render_srt."""
        ts = r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})"
        pattern = re.compile(ts + r"\s*-->\s*" + ts)
        cues = []
        for block in re.split(r"\n\s*\n", content.strip()):
            lines = [line for line in block.splitlines() if line.strip()]
            match = None
            text_start = 0
            for i, line in enumerate(lines[:2]):
                match = pattern.search(line)
                if match:
                    text_start = i + 1
                    break
            if not match:
                continue
            g = [int(x) for x in match.groups()]
            cues.append({
                "index": len(cues) + 1,
                "start": g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000,
                "end": g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000,
                "text": " ".join(lines[text_start:]),
            })
        return cues

    @staticmethod
    def _correct_cues(cues: list[dict], script_text: str, threshold: float) -> int:
        """Sequentially align cues to script phrases; replace text on strong match."""
        phrases = [p.strip() for p in re.split(
            r"(?<=[.!?,;:。！？，；：…])\s+", " ".join(script_text.split())
        ) if p.strip()]
        if not phrases:
            return 0

        def norm(s: str) -> str:
            return re.sub(r"[^\w\s]", "", s).lower().strip()

        corrected = 0
        pos = 0
        for cue in cues:
            cue_norm = norm(cue["text"])
            best_ratio, best_text, best_next = 0.0, None, pos
            # Allow skipping up to 2 phrases and joining up to 4 per cue.
            for begin in range(pos, min(pos + 3, len(phrases))):
                for count in range(1, 5):
                    if begin + count > len(phrases):
                        break
                    candidate = " ".join(phrases[begin:begin + count])
                    ratio = SequenceMatcher(None, cue_norm, norm(candidate)).ratio()
                    if ratio > best_ratio:
                        best_ratio, best_text, best_next = ratio, candidate, begin + count
            if best_text is not None and best_ratio >= threshold:
                if best_text != cue["text"]:
                    cue["text"] = best_text
                    corrected += 1
                pos = best_next
        return corrected

    @staticmethod
    def _apply_corrections(
        segments: list[dict], corrections: dict[str, str]
    ) -> list[dict]:
        """Apply word-level corrections to transcript segments.

        Handles case-insensitive matching and preserves punctuation.
        """
        import copy

        corr = {k.lower(): v for k, v in corrections.items()}
        result = copy.deepcopy(segments)

        for seg in result:
            words = seg.get("words", [])
            for w in words:
                raw = w.get("word", "").strip()
                # Strip punctuation for lookup, preserve it
                stripped = raw.lower().rstrip(".,!?;:'\"")
                if stripped in corr:
                    trailing = raw[len(stripped):]
                    w["word"] = corr[stripped] + trailing
            # Also fix segment-level text
            if "text" in seg and words:
                seg["text"] = " ".join(w["word"] for w in words)
            elif "text" in seg:
                for wrong, right in corr.items():
                    import re as _re
                    seg["text"] = _re.sub(
                        r"\b" + _re.escape(wrong) + r"\b",
                        right,
                        seg["text"],
                        flags=_re.IGNORECASE,
                    )

        return result

    def _build_cues(
        self, segments: list[dict], max_words: int, max_chars: int,
        max_seconds: float = 5.0,
    ) -> list[dict]:
        """Group words into display cues respecting max_words, max_chars,
        and max_seconds, breaking at sentence punctuation when possible."""
        # Collect all words with timestamps
        all_words = []
        for seg in segments:
            words = seg.get("words", [])
            if words:
                all_words.extend(words)
            elif "text" in seg:
                # Fallback: segment-level only (no word timestamps)
                all_words.append({
                    "word": seg["text"],
                    "start": seg["start"],
                    "end": seg["end"],
                })

        if not all_words:
            return []

        cues = []
        buf: list[dict] = []
        buf_text = ""

        def flush() -> None:
            nonlocal buf, buf_text
            cues.append({
                "index": len(cues) + 1,
                "start": buf[0]["start"],
                "end": buf[-1]["end"],
                "text": buf_text,
                "words": [
                    {"word": b["word"].strip(), "start": b["start"], "end": b["end"]}
                    for b in buf
                ],
            })
            buf = []
            buf_text = ""

        for w in all_words:
            word_text = w["word"].strip()
            candidate = f"{buf_text} {word_text}".strip() if buf_text else word_text

            if buf and (
                len(buf) >= max_words
                or len(candidate) > max_chars
                or w["end"] - buf[0]["start"] > max_seconds
                # A long inter-word gap marks a sentence pause — the only
                # break signal when word events carry no punctuation (TTS
                # word timings such as edge_tts).
                or w["start"] - buf[-1]["end"] > 0.6
            ):
                flush()

            buf.append(w)
            buf_text = f"{buf_text} {word_text}".strip() if buf_text else word_text

            # Break at sentence punctuation when possible
            if word_text.endswith((".", "!", "?", "…", "。", "！", "？")):
                flush()

        # Flush remaining
        if buf:
            flush()

        return cues

    def _render_srt(self, cues: list[dict], highlight_style: str = "none") -> str:
        lines = []
        if highlight_style == "word_by_word":
            # Emit one cue per word for word-by-word reveal
            idx = 1
            for cue in cues:
                for word_info in cue.get("words", []):
                    lines.append(str(idx))
                    lines.append(
                        f"{self._ts_srt(word_info['start'])} --> {self._ts_srt(word_info['end'])}"
                    )
                    lines.append(word_info["word"])
                    lines.append("")
                    idx += 1
        elif highlight_style == "karaoke":
            # Show full cue text but bold the active word using SRT HTML tags
            for cue in cues:
                words = cue.get("words", [])
                if not words:
                    lines.append(str(cue["index"]))
                    lines.append(f"{self._ts_srt(cue['start'])} --> {self._ts_srt(cue['end'])}")
                    lines.append(cue["text"])
                    lines.append("")
                    continue
                for wi, word_info in enumerate(words):
                    lines.append(str(cue["index"] * 100 + wi))
                    lines.append(
                        f"{self._ts_srt(word_info['start'])} --> {self._ts_srt(word_info['end'])}"
                    )
                    parts = []
                    for wj, w in enumerate(words):
                        if wj == wi:
                            parts.append(f"<b>{w['word']}</b>")
                        else:
                            parts.append(w["word"])
                    lines.append(" ".join(parts))
                    lines.append("")
        else:
            for cue in cues:
                lines.append(str(cue["index"]))
                lines.append(f"{self._ts_srt(cue['start'])} --> {self._ts_srt(cue['end'])}")
                lines.append(cue["text"])
                lines.append("")
        return "\n".join(lines)

    def _render_vtt(self, cues: list[dict], highlight_style: str = "none") -> str:
        lines = ["WEBVTT", ""]
        if highlight_style == "word_by_word":
            for cue in cues:
                for word_info in cue.get("words", []):
                    lines.append(
                        f"{self._ts_vtt(word_info['start'])} --> {self._ts_vtt(word_info['end'])}"
                    )
                    lines.append(word_info["word"])
                    lines.append("")
        elif highlight_style == "karaoke":
            for cue in cues:
                words = cue.get("words", [])
                if not words:
                    lines.append(f"{self._ts_vtt(cue['start'])} --> {self._ts_vtt(cue['end'])}")
                    lines.append(cue["text"])
                    lines.append("")
                    continue
                for wi, word_info in enumerate(words):
                    lines.append(
                        f"{self._ts_vtt(word_info['start'])} --> {self._ts_vtt(word_info['end'])}"
                    )
                    parts = []
                    for wj, w in enumerate(words):
                        if wj == wi:
                            parts.append(f"<b>{w['word']}</b>")
                        else:
                            parts.append(w["word"])
                    lines.append(" ".join(parts))
                    lines.append("")
        else:
            for cue in cues:
                lines.append(f"{self._ts_vtt(cue['start'])} --> {self._ts_vtt(cue['end'])}")
                lines.append(cue["text"])
                lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _hmsms(seconds: float) -> tuple[int, int, int, int]:
        """Decompose seconds into (h, m, s, ms), rounding to whole ms first.

        Rounding to total milliseconds before splitting the fields lets the
        carry propagate: 0.9995s+ must become the next second (…,000), not a
        malformed 4-digit …,1000 with the seconds field left unincremented.
        """
        total_ms = int(round(max(0.0, seconds) * 1000))
        h, rem = divmod(total_ms, 3_600_000)
        m, rem = divmod(rem, 60_000)
        s, ms = divmod(rem, 1_000)
        return h, m, s, ms

    @classmethod
    def _ts_srt(cls, seconds: float) -> str:
        """Format seconds as SRT timestamp: HH:MM:SS,mmm"""
        h, m, s, ms = cls._hmsms(seconds)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    @classmethod
    def _ts_vtt(cls, seconds: float) -> str:
        """Format seconds as VTT timestamp: HH:MM:SS.mmm"""
        h, m, s, ms = cls._hmsms(seconds)
        return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"
