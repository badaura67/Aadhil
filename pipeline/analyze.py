"""Automatic editing & moment analyzer for Roblox short-form videos.

Reads a Whisper transcript (with word-level timestamps & sentences) and emits
an `edit_plan.json` containing:
  - emphasis word styles (red / yellow / normal)
  - dynamic camera motions (zoom_in, zoom_out, punch, shake, tilt, eerie_push)
  - transition flashes & speed-lines cues
  - meme / callout badge overlays synced to spoken keywords
  - sound effect triggers synced to words & scene beats
  - end-screen CTA timing
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

RED_KEYWORDS = {
    "wrong", "drama", "nah", "never", "strangers", "stranger", "again",
    "inside", "trap", "scam", "scammed", "banned", "hacked", "busted",
    "caught", "crazy", "insane", "terrifying", "creepy", "scary", "dead",
    "lost", "worst", "mistake", "ruined", "police", "run", "running", "bro",
    "stop", "help", "what", "wait", "plot", "twist", "danger", "evil",
}

YELLOW_KEYWORDS = {
    "bloxtown", "blox", "town", "roblox", "free", "money", "rich", "broke",
    "nothing", "house", "mansion", "friends", "job", "server", "lucky",
    "secret", "key", "door", "part", "two", "2", "normal", "today", "first",
    "biggest", "random", "player", "million", "robux", "vip", "admin",
}

# Keyword -> (badge text, badge style, sfx, emoji)
KEYWORD_BADGES: list[tuple[set[str], str, str, str, str]] = [
    ({"wrong"}, "GONE WRONG", "danger", "vine_boom", "💀"),
    ({"money", "broke", "dollars"}, "$0 MONEY", "error", "pop_down", "❌"),
    ({"house", "mansion"}, "NO HOUSE", "error", "pop_down", "❌"),
    ({"friends", "friend"}, "NO FRIENDS", "error", "pop_down", "❌"),
    ({"job", "work"}, "JOB ATTEMPT", "success", "pop_up", "💼"),
    ({"drama", "fight", "argument"}, "SERVER DRAMA", "danger", "record_scratch", "🚨"),
    ({"free"}, "FREE HOUSE?!", "gold", "sparkle", "🔑"),
    ({"inside", "revealed", "reveal"}, "WHAT'S INSIDE?!", "horror", "heartbeat", "👁️"),
    ({"never", "again"}, "NEVER AGAIN", "danger", "bass_drop", "💀"),
    ({"scam", "scammed"}, "SCAMMED!", "danger", "vine_boom", "🤡"),
    ({"banned"}, "BANNED!", "danger", "vine_boom", "⛔"),
    ({"hacked"}, "HACKED!", "danger", "record_scratch", "⚠️"),
]

DRAMA_WORDS = {"drama", "chaos", "fight", "crazy", "insane", "screaming", "police", "server", "boom", "explode"}
HORROR_WORDS = {"inside", "creepy", "scary", "dark", "shadow", "eyes", "door", "ghost", "haunted", "secret", "until"}
RUN_WORDS = {"nah", "never", "again", "run", "running", "escape", "nope", "leaving", "out"}


def _norm(word: str) -> str:
    return re.sub(r"[^a-z0-9]", "", word.lower())


def classify_word(word: str) -> str:
    key = _norm(word)
    if key in RED_KEYWORDS:
        return "red"
    if key in YELLOW_KEYWORDS:
        return "yellow"
    return "normal"


def _classify_sentence_mood(text: str, idx: int, total: int, start: float) -> str:
    toks = {_norm(t) for t in text.split()}
    if idx == total - 1 and ("part" in toks or "two" in toks or "2" in toks or len(toks) <= 3):
        return "endscreen"
    if idx == 0 or start < 3.5:
        return "hook"
    if toks & HORROR_WORDS and ("until" in toks or "inside" in toks or "saw" in toks):
        return "reveal"
    if toks & DRAMA_WORDS and "job" not in toks:
        return "drama"
    if toks & RUN_WORDS:
        return "ending"
    if "free" in toks or "player" in toks or "stranger" in toks or "offered" in toks or "house" in toks and "no" not in toks:
        return "stranger"
    if "job" in toks or "tried" in toks:
        return "job"
    return "intro"


def build_edit_plan(transcript: dict[str, Any], output_dir: str | Path | None = None) -> dict[str, Any]:
    """Generate a full automated HyperFrames + SFX edit plan from Whisper output."""
    duration = float(transcript.get("media", {}).get("duration", 0.0) or 0.0)
    words = transcript.get("words", [])
    sentences = transcript.get("sentences", [])
    chunks = transcript.get("caption_chunks", [])

    if duration <= 0.0 and words:
        duration = float(words[-1]["end"]) + 1.0

    # Style each caption chunk word
    styled_chunks = []
    for ch in chunks:
        styled_words = []
        for w in ch.get("words", []):
            styled_words.append(
                {
                    "word": w["word"],
                    "start": w["start"],
                    "end": w["end"],
                    "style": classify_word(w["word"]),
                }
            )
        styled_chunks.append(
            {
                "id": ch["id"],
                "start": ch["start"],
                "end": ch["end"],
                "text": ch["text"],
                "words": styled_words,
            }
        )

    # Detect narrative sections / mood segments
    segments: list[dict[str, Any]] = []
    n_sent = max(1, len(sentences))
    for idx, sent in enumerate(sentences):
        mood = _classify_sentence_mood(sent["text"], idx, n_sent, sent["start"])
        s_start = 0.0 if idx == 0 else sent["start"]
        s_end = duration if idx == n_sent - 1 else sentences[idx + 1]["start"]
        # Split mixed sentences (e.g. "First I tried getting a job... but ended up in drama")
        if mood == "job" and any(_norm(w["word"]) in DRAMA_WORDS for w in sent.get("words", [])):
            split_w = next(
                (w for w in sent["words"] if _norm(w["word"]) in {"but", "somehow", "then"}),
                None,
            )
            if split_w and split_w["start"] - s_start > 0.8:
                segments.append(
                    {"id": f"seg_{len(segments)}", "mood": "job", "start": round(s_start, 3), "end": round(split_w["start"], 3)}
                )
                segments.append(
                    {"id": f"seg_{len(segments)}", "mood": "drama", "start": round(split_w["start"], 3), "end": round(s_end, 3)}
                )
                continue
        segments.append(
            {"id": f"seg_{len(segments)}", "mood": mood, "start": round(s_start, 3), "end": round(max(s_start + 0.3, s_end), 3)}
        )

    if not segments:
        segments.append({"id": "seg_0", "mood": "intro", "start": 0.0, "end": round(duration, 3)})

    # Camera motions, flashes, speed-lines, meme badges & SFX cues
    camera_cues: list[dict[str, Any]] = []
    flashes: list[dict[str, Any]] = []
    sfx_cues: list[dict[str, Any]] = []
    badges: list[dict[str, Any]] = []
    speed_lines: list[dict[str, Any]] = []
    meme_callouts: list[dict[str, Any]] = []

    sfx_cues.append({"type": "whoosh", "time": 0.0, "gain": 0.45, "reason": "hook_open"})

    for seg in segments:
        st, en, mood = seg["start"], seg["end"], seg["mood"]
        seg_dur = max(0.2, en - st)

        if mood == "hook":
            camera_cues.append({"time": st, "duration": seg_dur, "mode": "punch_zoom_in", "scale_from": 1.16, "scale_to": 1.04})
            speed_lines.append({"start": st, "end": en})
        elif mood == "intro":
            camera_cues.append({"time": st, "duration": seg_dur, "mode": "slow_pull_out", "scale_from": 1.15, "scale_to": 1.02})
            flashes.append({"time": st, "color": "#ffffff", "duration": 0.16, "opacity": 0.4})
            sfx_cues.append({"type": "whoosh", "time": max(0.0, st - 0.05), "gain": 0.28, "reason": "intro_cut"})
        elif mood == "job":
            camera_cues.append({"time": st, "duration": seg_dur, "mode": "gentle_push", "scale_from": 1.0, "scale_to": 1.11})
            sfx_cues.append({"type": "pop_up", "time": st + 0.05, "gain": 0.30, "reason": "job_start"})
        elif mood == "drama":
            camera_cues.append({"time": st, "duration": seg_dur, "mode": "shake_zoom", "scale_from": 1.04, "scale_to": 1.19})
            flashes.append({"time": st, "color": "#ffffff", "duration": 0.18, "opacity": 0.72})
            sfx_cues.append({"type": "record_scratch", "time": max(0.0, st - 0.03), "gain": 0.56, "reason": "drama_cut"})
            meme_callouts.append({"text": "OH NO...", "start": round(st + 0.08, 3), "end": round(min(en, st + 0.95), 3), "style": "glitch"})
        elif mood == "stranger":
            camera_cues.append({"time": st, "duration": seg_dur, "mode": "mystery_drift", "scale_from": 1.02, "scale_to": 1.14})
            flashes.append({"time": st, "color": "#64d8ff", "duration": 0.18, "opacity": 0.28})
            sfx_cues.append({"type": "whoosh", "time": max(0.0, st - 0.05), "gain": 0.28, "reason": "stranger_cut"})
        elif mood == "reveal":
            camera_cues.append({"time": st, "duration": seg_dur, "mode": "eerie_push", "scale_from": 1.0, "scale_to": 1.24})
            flashes.append({"time": st, "color": "#ff1e2d", "duration": 0.22, "opacity": 0.62})
            sfx_cues.append({"type": "riser", "time": max(0.0, st - 0.18), "gain": 0.35, "reason": "reveal_riser"})
            sfx_cues.append({"type": "vine_boom", "time": st + 0.12, "gain": 0.68, "reason": "reveal_hit"})
            sfx_cues.append({"type": "heartbeat", "time": st + 0.75, "gain": 0.58, "reason": "reveal_hb1"})
            if seg_dur > 1.7:
                sfx_cues.append({"type": "heartbeat", "time": st + 1.55, "gain": 0.52, "reason": "reveal_hb2"})
        elif mood == "ending":
            camera_cues.append({"time": st, "duration": seg_dur, "mode": "shake_zoom", "scale_from": 1.05, "scale_to": 1.20})
            flashes.append({"time": st, "color": "#ff3838", "duration": 0.18, "opacity": 0.55})
            speed_lines.append({"start": st, "end": en})
            sfx_cues.append({"type": "bass_drop", "time": st, "gain": 0.72, "reason": "ending_drop"})
            sfx_cues.append({"type": "footsteps", "time": st + 0.2, "gain": 0.38, "reason": "ending_run"})
        elif mood == "endscreen":
            camera_cues.append({"time": st, "duration": seg_dur, "mode": "slow_pull_in", "scale_from": 1.08, "scale_to": 1.18})
            flashes.append({"time": st, "color": "#ff2436", "duration": 0.20, "opacity": 0.50})
            sfx_cues.append({"type": "vine_boom", "time": st + 0.12, "gain": 0.55, "reason": "endscreen_hit"})
            sfx_cues.append({"type": "pop_up", "time": st + 0.50, "gain": 0.34, "reason": "cta_pop"})

    # Keyword-triggered badges & meme hits (avoid overlapping spam)
    seen_badge_text: set[str] = set()
    intro_checklist_count = 0
    for w in words:
        key = _norm(w["word"])
        for kw_set, b_text, b_style, b_sfx, b_emoji in KEYWORD_BADGES:
            if key in kw_set and b_text not in seen_badge_text:
                seen_badge_text.add(b_text)
                t = w["start"]
                # Keep checklist badges ($0 MONEY / NO HOUSE / NO FRIENDS) stacked cleanly in intro
                if b_style == "error":
                    slot = intro_checklist_count
                    intro_checklist_count += 1
                    end_t = next((s["end"] for s in segments if s["start"] <= t <= s["end"]), t + 3.0)
                    badges.append(
                        {
                            "text": f"{b_emoji} {b_text}",
                            "style": b_style,
                            "start": round(t, 3),
                            "end": round(max(t + 1.0, end_t - 0.05), 3),
                            "slot": slot,
                            "is_checklist": True,
                        }
                    )
                else:
                    end_t = next((s["end"] for s in segments if s["start"] <= t <= s["end"]), t + 2.2)
                    badges.append(
                        {
                            "text": f"{b_emoji} {b_text}",
                            "style": b_style,
                            "start": round(t, 3),
                            "end": round(min(duration, max(t + 1.1, end_t - 0.05)), 3),
                            "slot": 0,
                            "is_checklist": False,
                        }
                    )
                sfx_cues.append({"type": b_sfx, "time": round(t, 3), "gain": 0.55 if b_sfx == "vine_boom" else 0.38, "reason": f"kw:{key}"})
                if key in {"wrong", "never"}:
                    flashes.append({"time": round(t, 3), "color": "#ff3535", "duration": 0.16, "opacity": 0.45})
                    meme_callouts.append({"text": "💀 BRUH", "start": round(t, 3), "end": round(min(duration, t + 0.85), 3), "style": "pop"})

    # Add sad horn near end of intro checklist if present
    if intro_checklist_count >= 2:
        intro_seg = next((s for s in segments if s["mood"] == "intro"), None)
        if intro_seg:
            sfx_cues.append({"type": "sad_horn", "time": max(0.0, intro_seg["end"] - 1.25), "gain": 0.24, "reason": "broke_punchline"})

    # Determine endscreen beat
    end_seg = next((s for s in segments if s["mood"] == "endscreen"), None)
    if end_seg:
        endscreen = {
            "enabled": True,
            "start": end_seg["start"],
            "end": duration,
            "title": "PART 2?",
            "emoji": "👀",
            "cta": "COMMENT BELOW!",
            "sub": "LIKE FOR PART 2",
        }
    else:
        # Add brief 2s outro card only at tail if footage allows
        endscreen = {
            "enabled": False,
            "start": max(0.0, duration - 2.0),
            "end": duration,
            "title": "PART 2?",
            "emoji": "👀",
            "cta": "COMMENT BELOW!",
            "sub": "LIKE FOR PART 2",
        }

    plan = {
        "duration": round(duration, 3),
        "width": 1080,
        "height": 1920,
        "fps": 30,
        "title": "BloxTown Short",
        "segments": segments,
        "caption_chunks": styled_chunks,
        "camera_cues": camera_cues,
        "flashes": sorted(flashes, key=lambda x: x["time"]),
        "speed_lines": speed_lines,
        "badges": sorted(badges, key=lambda x: x["start"]),
        "meme_callouts": sorted(meme_callouts, key=lambda x: x["start"]),
        "sfx_cues": sorted(sfx_cues, key=lambda x: x["time"]),
        "endscreen": endscreen,
    }

    if output_dir is not None:
        out_path = Path(output_dir) / "edit_plan.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")

    return plan
