"""Whisper AI speech-to-text transcription with word-level timestamps,
punctuation, sentence segmentation, and SRT/VTT/JSON subtitle export.

Supports two backends:
  - local  (default): OpenAI's open-source `openai-whisper` Python package (no API key required)
  - openai           : OpenAI Whisper API (`whisper-1`) using OPENAI_API_KEY env var
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


def require_binary(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise RuntimeError(
            f"Required binary '{name}' was not found on PATH. "
            f"Install it (e.g. `sudo apt-get install -y ffmpeg`) and try again."
        )
    return path


def probe_media(media_path: str | Path) -> dict[str, Any]:
    """Return video duration, dimensions, fps, and whether an audio stream exists."""
    ffprobe = require_binary("ffprobe")
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(media_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)
    streams = data.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration = float(data.get("format", {}).get("duration", 0.0) or 0.0)
    width = int(v_stream.get("width", 0)) if v_stream else 0
    height = int(v_stream.get("height", 0)) if v_stream else 0
    fps = 30.0
    if v_stream and v_stream.get("r_frame_rate"):
        num, den = v_stream["r_frame_rate"].split("/")
        if float(den) > 0:
            fps = float(num) / float(den)

    return {
        "duration": round(duration, 3),
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "has_video": v_stream is not None,
        "has_audio": a_stream is not None,
    }


def extract_audio_wav(video_path: str | Path, out_wav: str | Path, sample_rate: int = 16000) -> Path:
    """Extract mono PCM WAV audio suitable for Whisper transcription."""
    ffmpeg = require_binary("ffmpeg")
    info = probe_media(video_path)
    if not info["has_audio"]:
        raise RuntimeError(
            f"Input file '{video_path}' has no audio stream to transcribe. "
            "Provide a video with voiceover audio or pass --audio <file>."
        )
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(out_wav),
    ]
    subprocess.run(cmd, check=True)
    return out_wav


def _clean_token(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _transcribe_local(
    audio_path: Path,
    model_name: str,
    language: str | None,
) -> dict[str, Any]:
    try:
        import whisper
    except ImportError as exc:
        raise RuntimeError(
            "Local Whisper backend requires `openai-whisper`. "
            "Install it with `pip install openai-whisper` or pass --whisper-backend openai."
        ) from exc

    # Helpful domain prompt improves Roblox proper-noun accuracy ("BloxTown", "Roblox")
    initial_prompt = "Roblox, BloxTown, noob, server drama, free house, Brookhaven, Bloxburg, Part 2."
    model = whisper.load_model(model_name)
    result = model.transcribe(
        str(audio_path),
        language=language or None,
        word_timestamps=True,
        fp16=False,  # safe on CPU
        initial_prompt=initial_prompt,
        condition_on_previous_text=True,
    )

    words: list[dict[str, Any]] = []
    segments: list[dict[str, Any]] = []

    for idx, seg in enumerate(result.get("segments", [])):
        seg_words: list[dict[str, Any]] = []
        for w in seg.get("words") or []:
            wt = _clean_token(str(w.get("word", "")))
            if not wt:
                continue
            item = {
                "word": wt,
                "start": round(max(0.0, float(w["start"])), 3),
                "end": round(max(float(w["start"]) + 0.05, float(w["end"])), 3),
                "probability": round(float(w.get("probability", 1.0)), 3),
            }
            seg_words.append(item)
            words.append(item)

        seg_text = _clean_token(str(seg.get("text", "")))
        if seg_text:
            segments.append(
                {
                    "id": idx,
                    "text": seg_text,
                    "start": round(max(0.0, float(seg["start"])), 3),
                    "end": round(max(float(seg["start"]) + 0.1, float(seg["end"])), 3),
                    "words": seg_words,
                }
            )

    return {
        "backend": "local",
        "model": model_name,
        "language": result.get("language") or language or "en",
        "text": _clean_token(str(result.get("text", ""))),
        "segments": segments,
        "words": words,
    }


def _transcribe_openai_api(
    audio_path: Path,
    language: str | None,
) -> dict[str, Any]:
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key or api_key == "your_openai_api_key_here":
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Add it to your environment or .env file "
            "(never hardcode it in source code), or use --whisper-backend local."
        )
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "OpenAI API backend requires the `openai` package. Install with `pip install openai`."
        ) from exc

    client = OpenAI(api_key=api_key)
    with open(audio_path, "rb") as f:
        resp = client.audio.transcriptions.create(
            model="whisper-1",
            file=f,
            language=language or None,
            response_format="verbose_json",
            timestamp_granularities=["word", "segment"],
            prompt="Roblox, BloxTown, noob, server drama, free house, Part 2.",
        )

    raw_words = getattr(resp, "words", None) or []
    raw_segments = getattr(resp, "segments", None) or []

    words: list[dict[str, Any]] = []
    for w in raw_words:
        wt = _clean_token(str(getattr(w, "word", None) or (w.get("word") if isinstance(w, dict) else "")))
        if not wt:
            continue
        ws = float(getattr(w, "start", None) if not isinstance(w, dict) else w.get("start", 0.0))
        we = float(getattr(w, "end", None) if not isinstance(w, dict) else w.get("end", ws + 0.1))
        words.append({"word": wt, "start": round(ws, 3), "end": round(max(ws + 0.05, we), 3), "probability": 1.0})

    segments: list[dict[str, Any]] = []
    for idx, s in enumerate(raw_segments):
        st = _clean_token(str(getattr(s, "text", None) or (s.get("text") if isinstance(s, dict) else "")))
        ss = float(getattr(s, "start", None) if not isinstance(s, dict) else s.get("start", 0.0))
        se = float(getattr(s, "end", None) if not isinstance(s, dict) else s.get("end", ss + 0.2))
        seg_words = [w for w in words if ss - 0.05 <= w["start"] <= se + 0.05]
        if st:
            segments.append({"id": idx, "text": st, "start": round(ss, 3), "end": round(se, 3), "words": seg_words})

    return {
        "backend": "openai",
        "model": "whisper-1",
        "language": getattr(resp, "language", None) or language or "en",
        "text": _clean_token(str(getattr(resp, "text", ""))),
        "segments": segments,
        "words": words,
    }


def _realign_punctuation_from_segments(transcript: dict[str, Any]) -> dict[str, Any]:
    """Ensure word tokens retain punctuation from segment text for accurate caption breaks."""
    for seg in transcript.get("segments", []):
        tokens = seg.get("text", "").split()
        words = seg.get("words", [])
        if tokens and words and len(tokens) == len(words):
            for tok, w in zip(tokens, words):
                w["word"] = tok
    # Rebuild flat word list from segments if populated
    all_words = [w for seg in transcript.get("segments", []) for w in seg.get("words", [])]
    if all_words:
        transcript["words"] = all_words
    return transcript


def segment_into_sentences(transcript: dict[str, Any]) -> list[dict[str, Any]]:
    """Group word-level tokens into crisp punctuated sentences."""
    words = transcript.get("words", [])
    if not words:
        return transcript.get("segments", [])

    sentences: list[dict[str, Any]] = []
    cur: list[dict[str, Any]] = []
    for i, w in enumerate(words):
        cur.append(w)
        ended_punct = bool(re.search(r"[.!?…]+[\"')]*$", w["word"]))
        long_pause = (
            i + 1 < len(words)
            and (words[i + 1]["start"] - w["end"]) > 0.65
            and len(cur) >= 3
        )
        if ended_punct or long_pause:
            sentences.append(
                {
                    "id": len(sentences),
                    "text": " ".join(x["word"] for x in cur),
                    "start": cur[0]["start"],
                    "end": cur[-1]["end"],
                    "words": cur,
                }
            )
            cur = []
    if cur:
        sentences.append(
            {
                "id": len(sentences),
                "text": " ".join(x["word"] for x in cur),
                "start": cur[0]["start"],
                "end": cur[-1]["end"],
                "words": cur,
            }
        )
    return sentences


def group_caption_chunks(
    words: list[dict[str, Any]],
    max_words: int = 3,
    max_chars: int = 18,
    max_gap: float = 0.55,
) -> list[dict[str, Any]]:
    """Create mobile-friendly short-form caption bursts (2–3 words per beat)."""
    chunks: list[dict[str, Any]] = []
    cur: list[dict[str, Any]] = []
    cur_len = 0

    for i, w in enumerate(words):
        wt = w["word"].strip()
        if not wt:
            continue
        gap = (w["start"] - cur[-1]["end"]) if cur else 0.0
        add_len = len(wt) + (1 if cur else 0)
        if cur and (len(cur) >= max_words or cur_len + add_len > max_chars or gap > max_gap):
            chunks.append(
                {
                    "id": len(chunks),
                    "start": cur[0]["start"],
                    "end": cur[-1]["end"],
                    "text": " ".join(x["word"] for x in cur),
                    "words": cur,
                }
            )
            cur = [w]
            cur_len = len(wt)
        else:
            cur.append(w)
            cur_len += add_len

        if re.search(r"[.!?…,]+[\"')]*$", wt) and len(cur) >= 2:
            chunks.append(
                {
                    "id": len(chunks),
                    "start": cur[0]["start"],
                    "end": cur[-1]["end"],
                    "text": " ".join(x["word"] for x in cur),
                    "words": cur,
                }
            )
            cur = []
            cur_len = 0

    if cur:
        chunks.append(
            {
                "id": len(chunks),
                "start": cur[0]["start"],
                "end": cur[-1]["end"],
                "text": " ".join(x["word"] for x in cur),
                "words": cur,
            }
        )
    return chunks


def _fmt_srt_time(seconds: float) -> str:
    ms = int(round(max(0.0, seconds) * 1000))
    hrs, ms = divmod(ms, 3_600_000)
    mins, ms = divmod(ms, 60_000)
    secs, ms = divmod(ms, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def _fmt_vtt_time(seconds: float) -> str:
    return _fmt_srt_time(seconds).replace(",", ".")


def write_srt(cues: list[dict[str, Any]], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for i, c in enumerate(cues, start=1):
        lines.append(f"{i}\n{_fmt_srt_time(c['start'])} --> {_fmt_srt_time(c['end'])}\n{c['text']}\n")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_vtt(cues: list[dict[str, Any]], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["WEBVTT\n"]
    for i, c in enumerate(cues, start=1):
        lines.append(f"{i}\n{_fmt_vtt_time(c['start'])} --> {_fmt_vtt_time(c['end'])}\n{c['text']}\n")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def transcribe_video(
    media_path: str | Path,
    output_dir: str | Path,
    backend: str | None = None,
    model_name: str | None = None,
    language: str | None = None,
) -> dict[str, Any]:
    """Run full Whisper transcription pipeline and export JSON, SRT, and VTT files."""
    media_path = Path(media_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    backend = (backend or os.environ.get("WHISPER_BACKEND") or "local").lower().strip()
    model_name = model_name or os.environ.get("WHISPER_MODEL") or "base.en"
    language = language if language is not None else (os.environ.get("WHISPER_LANGUAGE") or "en")

    if not media_path.exists():
        raise FileNotFoundError(f"Input media not found: {media_path}")

    wav_path = output_dir / "extracted_16k.wav"
    extract_audio_wav(media_path, wav_path, sample_rate=16000)

    if backend == "openai":
        transcript = _transcribe_openai_api(wav_path, language)
    elif backend == "local":
        transcript = _transcribe_local(wav_path, model_name, language)
    else:
        raise ValueError(f"Unsupported Whisper backend '{backend}'. Choose 'local' or 'openai'.")

    transcript = _realign_punctuation_from_segments(transcript)
    sentences = segment_into_sentences(transcript)
    caption_chunks = group_caption_chunks(transcript["words"])

    info = probe_media(media_path)
    transcript["media"] = {
        "path": str(media_path),
        "duration": info["duration"],
        "width": info["width"],
        "height": info["height"],
        "fps": info["fps"],
    }
    transcript["sentences"] = sentences
    transcript["caption_chunks"] = caption_chunks

    # Save structured JSON + SRT + VTT
    json_path = output_dir / "transcript.json"
    srt_path = output_dir / "subtitles.srt"
    vtt_path = output_dir / "subtitles.vtt"

    json_path.write_text(json.dumps(transcript, indent=2, ensure_ascii=False), encoding="utf-8")
    write_srt(sentences if sentences else caption_chunks, srt_path)
    write_vtt(sentences if sentences else caption_chunks, vtt_path)

    return transcript
