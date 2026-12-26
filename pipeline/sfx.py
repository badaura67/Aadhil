"""Programmatic SFX synthesizer and audio mixer with voiceover ducking
and loudness normalization (-14 LUFS) for YouTube Shorts / Reels / TikTok.
"""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np

from .transcribe import require_binary

SR = 44100


def _mix_into(buf: np.ndarray, sig: np.ndarray, t_sec: float, gain: float = 1.0) -> None:
    i0 = int(t_sec * SR)
    if i0 >= len(buf):
        return
    if i0 < 0:
        sig = sig[-i0:]
        i0 = 0
    n = min(len(sig), len(buf) - i0)
    if n > 0:
        buf[i0 : i0 + n] += sig[:n] * gain


def _vine_boom(dur: float = 1.05) -> np.ndarray:
    t = np.linspace(0, dur, int(SR * dur), endpoint=False)
    freq = 115 * np.exp(-t * 4.5) + 34
    ph = 2 * np.pi * np.cumsum(freq) / SR
    sat = np.tanh(np.sin(ph) * 2.6 + 0.35 * np.sin(2 * ph))
    env = np.exp(-t * 3.1) * (1 - np.exp(-t * 180))
    click = np.random.RandomState(1).randn(len(t)) * np.exp(-t * 95) * 0.25
    return np.tanh((sat * env + click) * 1.15)


def _whoosh(dur: float = 0.26, f0: float = 240, f1: float = 2600) -> np.ndarray:
    t = np.linspace(0, dur, int(SR * dur), endpoint=False)
    noise = np.random.RandomState(42).randn(len(t))
    freqs = np.linspace(f0, f1, len(t))
    mod = np.sin(2 * np.pi * np.cumsum(freqs) / SR)
    env = np.sin(np.pi * (t / dur)) ** 1.7
    sig = (noise * 0.45 + noise * mod * 0.55) * env
    return np.convolve(sig, np.ones(9) / 9.0, mode="same")


def _record_scratch(dur: float = 0.36) -> np.ndarray:
    t = np.linspace(0, dur, int(SR * dur), endpoint=False)
    freq = 1800 * np.exp(-t * 7.0) + 120 + 260 * np.sin(2 * np.pi * 16 * t) * np.exp(-t * 3.0)
    ph = 2 * np.pi * np.cumsum(freq) / SR
    grit = np.random.RandomState(7).randn(len(t)) * 0.22
    tone = np.sign(np.sin(ph)) * 0.4 + np.sin(ph) * 0.6
    env = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 0.5 * (1 - 0.5 * (t / dur))
    return (tone * 0.7 + grit) * env


def _pop(f0: float = 440, f1: float = 960, dur: float = 0.11) -> np.ndarray:
    t = np.linspace(0, dur, int(SR * dur), endpoint=False)
    ph = 2 * np.pi * np.cumsum(np.linspace(f0, f1, len(t))) / SR
    return np.sin(ph) * np.exp(-t * 34) * (1 - np.exp(-t * 300))


def _sparkle() -> np.ndarray:
    buf = np.zeros(int(SR * 1.1))
    for i, f in enumerate([880, 1174.66, 1396.91, 1760, 2093]):
        d = 0.6
        t = np.linspace(0, d, int(SR * d), endpoint=False)
        sig = (np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t)) * np.exp(-t * 5.4)
        _mix_into(buf, sig, i * 0.08, 0.25)
    return buf


def _sad_horn() -> np.ndarray:
    buf = np.zeros(int(SR * 1.4))
    for f, s, d in zip([293.66, 277.18, 261.63, 220.0], [0.0, 0.27, 0.54, 0.81], [0.23, 0.23, 0.23, 0.56]):
        t = np.linspace(0, d, int(SR * d), endpoint=False)
        ph = 2 * np.pi * np.cumsum(f * (1.0 + 0.008 * np.sin(2 * np.pi * 6 * t))) / SR
        sig = (0.6 * np.sin(ph) + 0.28 * np.sin(2 * ph) + 0.12 * np.sin(3 * ph)) * np.minimum(1.0, t * 40) * np.exp(-t * (4.0 if d < 0.3 else 2.2))
        _mix_into(buf, sig, s, 0.28)
    return buf


def _heartbeat() -> np.ndarray:
    buf = np.zeros(int(SR * 0.8))
    for t0, f, g in [(0.0, 62, 0.9), (0.24, 54, 0.68)]:
        d = 0.22
        t = np.linspace(0, d, int(SR * d), endpoint=False)
        ph = 2 * np.pi * np.cumsum(f * np.exp(-t * 8) + 32) / SR
        _mix_into(buf, np.tanh(np.sin(ph) * np.exp(-t * 14) * 2.0), t0, g)
    return buf


def _riser(dur: float = 0.6) -> np.ndarray:
    t = np.linspace(0, dur, int(SR * dur), endpoint=False)
    f1 = 120 * (2.8 ** (t / dur))
    f2 = 126 * (2.8 ** (t / dur))
    s = np.sin(2 * np.pi * np.cumsum(f1) / SR) + 0.7 * np.sin(2 * np.pi * np.cumsum(f2) / SR)
    sh = np.random.RandomState(11).randn(len(t)) * 0.12
    env = (t / dur) ** 2.2 * np.clip((dur - t) * 20, 0, 1)
    return (s * 0.4 + sh) * env


def _footsteps(dur: float = 2.0) -> np.ndarray:
    buf = np.zeros(int(SR * dur))
    rng = np.random.RandomState(23)
    t_step = 0.0
    i = 0
    while t_step < dur - 0.1:
        t = np.linspace(0, 0.06, int(SR * 0.06), endpoint=False)
        thump = np.sin(2 * np.pi * (140 + (i % 2) * 25) * t) * np.exp(-t * 55)
        gravel = rng.randn(len(t)) * np.exp(-t * 70) * 0.24
        _mix_into(buf, thump + gravel, t_step, 0.34)
        t_step += 0.135
        i += 1
    return buf


def _get_sfx(sfx_type: str) -> np.ndarray:
    if sfx_type == "vine_boom":
        return _vine_boom(1.05)
    if sfx_type == "bass_drop":
        return _vine_boom(1.25)
    if sfx_type == "record_scratch":
        return _record_scratch(0.36)
    if sfx_type == "whoosh":
        return _whoosh(0.26)
    if sfx_type == "pop_up":
        return _pop(460, 980, 0.11)
    if sfx_type == "pop_down":
        return _pop(420, 220, 0.13)
    if sfx_type == "sparkle":
        return _sparkle()
    if sfx_type == "sad_horn":
        return _sad_horn()
    if sfx_type == "heartbeat":
        return _heartbeat()
    if sfx_type == "riser":
        return _riser(0.55)
    if sfx_type == "footsteps":
        return _footsteps(2.0)
    return _pop()


def _build_music_bed(segments: list[dict[str, Any]], total_len: int) -> tuple[np.ndarray, np.ndarray]:
    ml = np.zeros(total_len, dtype=np.float32)
    mr = np.zeros(total_len, dtype=np.float32)

    def tone(t0: float, dur: float, freq: float, gain: float, kind: str, pan: float = 0.0) -> None:
        i0 = int(t0 * SR)
        if i0 < 0 or i0 >= total_len:
            return
        m = min(int(dur * SR), total_len - i0)
        tt = np.arange(m, dtype=np.float32) / SR
        if kind == "pad":
            sig = np.sin(2 * np.pi * freq * tt) + 0.25 * np.sin(2 * np.pi * freq * 1.004 * tt)
            env = np.minimum(1.0, tt / 0.16) * np.minimum(1.0, (dur - tt) / 0.22)
        elif kind == "bass":
            sig = np.tanh((np.sin(2 * np.pi * freq * tt) + 0.5 * np.sin(4 * np.pi * freq * tt)) * 1.8)
            env = np.minimum(1.0, tt * 80) * np.exp(-tt * 6.5)
        else:
            sig = np.sin(2 * np.pi * freq * tt) + 0.3 * np.sin(4 * np.pi * freq * tt)
            env = np.minimum(1.0, tt * 120) * np.exp(-tt * 7.5)
        gl = gain * np.sqrt(0.5 * (1 - pan))
        gr = gain * np.sqrt(0.5 * (1 + pan))
        ml[i0 : i0 + m] += sig * env * gl
        mr[i0 : i0 + m] += sig * env * gr

    for seg in segments:
        s, e, mood = seg["start"], seg["end"], seg["mood"]
        if mood == "hook":
            tone(s, e - s, 55.0, 0.12, "pad")
        elif mood in ("intro", "job"):
            beat = 60.0 / (116.0 if mood == "intro" else 124.0)
            notes = [261.63, 329.63, 392.0, 329.63, 293.66, 349.23, 392.0, 246.94]
            k, cur = 0, s
            while cur < e - 0.08:
                tone(cur, beat * 0.85, notes[k % len(notes)], 0.055, "pluck", -0.25 if k % 2 == 0 else 0.25)
                if k % 2 == 0:
                    tone(cur, beat * 0.75, 130.81 if (k // 2) % 2 == 0 else 146.83, 0.09, "bass")
                cur += beat * 0.5
                k += 1
        elif mood == "drama":
            beat = 60.0 / 148.0
            notes = [329.63, 349.23, 392.0, 493.88, 392.0, 349.23, 311.13, 440.0]
            k, cur = 0, s + 0.15
            while cur < e - 0.05:
                tone(cur, beat * 0.45, notes[k % len(notes)], 0.075, "pluck", -0.35 if k % 2 else 0.35)
                if k % 2 == 0:
                    tone(cur, beat * 0.55, 110.0 if (k // 4) % 2 == 0 else 123.47, 0.14, "bass")
                cur += beat * 0.5
                k += 1
        elif mood == "stranger":
            tone(s, e - s, 220.0, 0.065, "pad", -0.2)
            tone(s, e - s, 261.63, 0.055, "pad", 0.2)
            tone(s, e - s, 311.13, 0.035, "pad", 0.3)
        elif mood == "reveal":
            tone(s, e - s, 55.0, 0.15, "pad", -0.15)
            tone(s, e - s, 58.27, 0.12, "pad", 0.15)
        elif mood == "ending":
            beat = 60.0 / 156.0
            k, cur = 0, s
            while cur < e - 0.05:
                f = 110.0 if k % 4 < 2 else (130.81 if k % 4 == 2 else 98.0)
                tone(cur, beat * 0.48, f, 0.15, "bass")
                cur += beat * 0.5
                k += 1
        elif mood == "endscreen":
            tone(s, e - s, 110.0, 0.11, "pad", -0.2)
            tone(s, e - s, 164.81, 0.07, "pad", 0.2)

    return ml, mr


def mix_audio_with_sfx(
    source_video: str | Path,
    edit_plan: dict[str, Any],
    output_wav: str | Path,
    enable_bgm: bool = True,
) -> Path:
    """Extract source audio, add auto-triggered SFX & optional BGM, duck under VO, and normalize."""
    ffmpeg = require_binary("ffmpeg")
    output_wav = Path(output_wav)
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    vo_wav = output_wav.with_name(output_wav.stem + "_vo44k.wav")
    raw_wav = output_wav.with_name(output_wav.stem + "_raw.wav")

    subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-i", str(source_video), "-vn", "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", str(vo_wav)],
        check=True,
    )

    with wave.open(str(vo_wav), "rb") as wf:
        vo = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0

    target_len = max(len(vo), int(edit_plan["duration"] * SR))
    if len(vo) < target_len:
        vo = np.pad(vo, (0, target_len - len(vo)))

    sfx_l = np.zeros(target_len, dtype=np.float32)
    sfx_r = np.zeros(target_len, dtype=np.float32)

    # Deduplicate very close identical SFX hits
    last_time: dict[str, float] = {}
    for cue in edit_plan.get("sfx_cues", []):
        st = cue["type"]
        t = float(cue["time"])
        if st in last_time and abs(t - last_time[st]) < 0.22:
            continue
        last_time[st] = t
        sig = _get_sfx(st)
        g = float(cue.get("gain", 0.45))
        _mix_into(sfx_l, sig, t, g)
        _mix_into(sfx_r, sig, t, g)

    if enable_bgm:
        mus_l, mus_r = _build_music_bed(edit_plan.get("segments", []), target_len)
        env = np.abs(vo)
        win = int(0.16 * SR)
        smooth = np.convolve(env, np.ones(win) / win, mode="same")
        duck = np.clip(1.0 - smooth * 8.0, 0.34, 1.0)
        mus_l *= duck
        mus_r *= duck
    else:
        mus_l = np.zeros(target_len, dtype=np.float32)
        mus_r = np.zeros(target_len, dtype=np.float32)

    mix_l = vo * 1.08 + mus_l * 0.85 + sfx_l * 0.78
    mix_r = vo * 1.08 + mus_r * 0.85 + sfx_r * 0.78

    peak = max(float(np.max(np.abs(mix_l))), float(np.max(np.abs(mix_r))), 1e-6)
    if peak > 0.95:
        mix_l *= 0.95 / peak
        mix_r *= 0.95 / peak

    interleaved = np.empty(target_len * 2, dtype=np.int16)
    interleaved[0::2] = (np.clip(mix_l, -1.0, 1.0) * 32767.0).astype(np.int16)
    interleaved[1::2] = (np.clip(mix_r, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(raw_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(interleaved.tobytes())

    subprocess.run(
        [
            ffmpeg, "-y", "-loglevel", "error", "-i", str(raw_wav),
            "-af", "loudnorm=I=-14:TP=-1.0:LRA=9",
            "-ar", str(SR), "-ac", "2", str(output_wav),
        ],
        check=True,
    )
    vo_wav.unlink(missing_ok=True)
    raw_wav.unlink(missing_ok=True)
    return output_wav
