import asyncio
import json
import math
import os
import subprocess
import wave
import edge_tts
import numpy as np

WORK_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/16912ffe-efa7-4f67-9ed1-37583c014daa/scratch/bloxtown_video"
AUDIO_DIR = os.path.join(WORK_DIR, "audio")
os.makedirs(AUDIO_DIR, exist_ok=True)

SR = 44100
VOICE = "en-US-AndrewMultilingualNeural"

# Each beat maps directly to the user's exact script lines
SEGMENTS = [
    {
        "id": "hook",
        "image": "bloxtown_hook",
        "tts": "Bro... I thought BloxTown was a normal Roblox game. I WAS WRONG!",
        "display_text": "Bro... I thought BloxTown was a normal Roblox game. I WAS WRONG 💀",
        "rate": "+12%",
        "pitch": "+2Hz",
        "pre_pad": 0.12,
        "post_pad": 0.30,
        "mood": "hook",
    },
    {
        "id": "intro",
        "image": "bloxtown_intro",
        "tts": "Today, I'm entering BloxTown with absolutely nothing. No money, no house, no friends.",
        "display_text": "Today, I'm entering BloxTown with absolutely nothing. No money, no house, no friends.",
        "rate": "+6%",
        "pitch": "+0Hz",
        "pre_pad": 0.12,
        "post_pad": 0.32,
        "mood": "intro",
    },
    {
        "id": "job",
        "image": "bloxtown_job_walk",
        "tts": "First, I tried getting a job...",
        "display_text": "First, I tried getting a job...",
        "rate": "+6%",
        "pitch": "+2Hz",
        "pre_pad": 0.10,
        "post_pad": 0.22,
        "mood": "job",
    },
    {
        "id": "drama",
        "image": "bloxtown_drama",
        "tts": "but somehow I ended up in the biggest drama of the server!",
        "display_text": "but somehow I ended up in the biggest drama of the server!",
        "rate": "+14%",
        "pitch": "+3Hz",
        "pre_pad": 0.24,
        "post_pad": 0.35,
        "mood": "drama",
    },
    {
        "id": "stranger",
        "image": "bloxtown_stranger",
        "tts": "Then this random player offered me a free house. I thought I was lucky...",
        "display_text": "Then this random player offered me a free house. I thought I was lucky...",
        "rate": "+5%",
        "pitch": "+0Hz",
        "pre_pad": 0.15,
        "post_pad": 0.28,
        "mood": "stranger",
    },
    {
        "id": "reveal",
        "image": "bloxtown_reveal",
        "tts": "until I saw what was inside.",
        "display_text": "until I saw what was inside...",
        "rate": "-8%",
        "pitch": "-5Hz",
        "pre_pad": 0.38,
        "post_pad": 0.95,
        "mood": "reveal",
    },
    {
        "id": "ending",
        "image": "bloxtown_ending",
        "tts": "NAH BRO! I am never trusting strangers in BloxTown again!",
        "display_text": "NAH BRO 💀 I am never trusting strangers in BloxTown again!",
        "rate": "+16%",
        "pitch": "+4Hz",
        "pre_pad": 0.12,
        "post_pad": 0.38,
        "mood": "ending",
    },
    {
        "id": "endscreen",
        "image": "bloxtown_reveal",
        "tts": "Part two?",
        "display_text": "Part 2? 👀",
        "rate": "-4%",
        "pitch": "+2Hz",
        "pre_pad": 0.28,
        "post_pad": 1.85,
        "mood": "endscreen",
    },
]


def load_wav_mono(path):
    with wave.open(path, "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == SR
        data = wf.readframes(wf.getnframes())
    return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0


def save_wav_stereo(path, left, right):
    left = np.clip(left, -1.0, 1.0)
    right = np.clip(right, -1.0, 1.0)
    interleaved = np.empty(left.size * 2, dtype=np.int16)
    interleaved[0::2] = (left * 32767.0).astype(np.int16)
    interleaved[1::2] = (right * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(interleaved.tobytes())


async def synth_segment(seg):
    mp3_path = os.path.join(AUDIO_DIR, f"{seg['id']}.mp3")
    words_path = os.path.join(AUDIO_DIR, f"{seg['id']}.words.json")
    wav_path = os.path.join(AUDIO_DIR, f"{seg['id']}.wav")

    words = None
    if os.path.exists(mp3_path) and os.path.getsize(mp3_path) > 1000 and os.path.exists(words_path):
        with open(words_path) as wf:
            words = json.load(wf)
    else:
        voices_to_try = [VOICE, VOICE, "en-US-AndrewNeural", "en-US-GuyNeural", "en-US-BrianNeural"]
        last_err = None
        for attempt, v in enumerate(voices_to_try):
            try:
                if attempt > 0:
                    await asyncio.sleep(1.2 * attempt)
                communicate = edge_tts.Communicate(
                    seg["tts"],
                    v,
                    rate=seg["rate"],
                    pitch=seg["pitch"],
                    boundary="WordBoundary",
                )
                tmp_words = []
                tmp_mp3 = mp3_path + ".tmp"
                with open(tmp_mp3, "wb") as f:
                    async for chunk in communicate.stream():
                        if chunk["type"] == "audio":
                            f.write(chunk["data"])
                        elif chunk["type"] == "WordBoundary":
                            tmp_words.append({
                                "word": chunk["text"],
                                "start": chunk["offset"] / 10_000_000.0,
                                "duration": chunk["duration"] / 10_000_000.0,
                            })
                if os.path.getsize(tmp_mp3) > 500:
                    os.replace(tmp_mp3, mp3_path)
                    words = tmp_words
                    with open(words_path, "w") as wf:
                        json.dump(words, wf)
                    if v != VOICE:
                        print(f"    (used fallback voice {v} for {seg['id']})")
                    break
            except Exception as e:
                last_err = e
                print(f"    retry {attempt+1} for {seg['id']} ({v}): {e}")
        if words is None:
            raise RuntimeError(f"Failed TTS for {seg['id']}: {last_err}")
        await asyncio.sleep(0.5)

    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", mp3_path, "-ar", str(SR), "-ac", "1", wav_path],
        check=True,
    )
    audio = load_wav_mono(wav_path)

    # Trim dead silence at head/tail gently
    abs_a = np.abs(audio)
    thresh = 0.008
    nz = np.where(abs_a > thresh)[0]
    if nz.size > 0:
        head = max(0, nz[0] - int(0.03 * SR))
        tail = min(len(audio), nz[-1] + int(0.06 * SR))
        shift_s = head / SR
        audio = audio[head:tail]
        for w in words:
            w["start"] = max(0.0, w["start"] - shift_s)
    return audio, words


# ---------------- SFX SYNTHESIS ----------------
def mix_into(buf, sig, t_sec, gain=1.0):
    i0 = int(t_sec * SR)
    if i0 >= len(buf):
        return
    if i0 < 0:
        sig = sig[-i0:]
        i0 = 0
    n = min(len(sig), len(buf) - i0)
    if n > 0:
        buf[i0 : i0 + n] += sig[:n] * gain


def vine_boom(dur=1.1):
    t = np.linspace(0, dur, int(SR * dur), endpoint=False)
    freq = 115 * np.exp(-t * 4.5) + 34
    phase = 2 * np.pi * np.cumsum(freq) / SR
    sub = np.sin(phase)
    sat = np.tanh(sub * 2.7 + 0.35 * np.sin(2 * phase))
    env = np.exp(-t * 3.1) * (1 - np.exp(-t * 180))
    # slight punch click
    click = np.random.RandomState(1).randn(len(t)) * np.exp(-t * 95) * 0.28
    return np.tanh((sat * env + click) * 1.15)


def whoosh(dur=0.28, f0=220, f1=2600):
    t = np.linspace(0, dur, int(SR * dur), endpoint=False)
    rng = np.random.RandomState(42)
    noise = rng.randn(len(t))
    # simple resonant sweep approximation via AM + lowpass smoothing
    freqs = np.linspace(f0, f1, len(t))
    mod = np.sin(2 * np.pi * np.cumsum(freqs) / SR)
    env = np.sin(np.pi * (t / dur)) ** 1.7
    sig = (noise * 0.45 + noise * mod * 0.55) * env
    # smooth slightly
    kernel = np.ones(9) / 9.0
    return np.convolve(sig, kernel, mode="same")


def record_scratch(dur=0.38):
    t = np.linspace(0, dur, int(SR * dur), endpoint=False)
    freq = 1800 * np.exp(-t * 7.0) + 120 + 260 * np.sin(2 * np.pi * 16 * t) * np.exp(-t * 3.0)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    rng = np.random.RandomState(7)
    grit = rng.randn(len(t)) * 0.22
    tone = np.sign(np.sin(phase)) * 0.4 + np.sin(phase) * 0.6
    env = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 0.5 * (1 - 0.5 * (t / dur))
    return (tone * 0.7 + grit) * env


def pop_sfx(f0=420, f1=920, dur=0.09):
    t = np.linspace(0, dur, int(SR * dur), endpoint=False)
    freq = np.linspace(f0, f1, len(t))
    phase = 2 * np.pi * np.cumsum(freq) / SR
    env = np.exp(-t * 38) * (1 - np.exp(-t * 300))
    return np.sin(phase) * env


def sparkle_chime():
    notes = [880, 1174.66, 1396.91, 1760, 2093]
    dur = 1.15
    buf = np.zeros(int(SR * dur))
    for i, f in enumerate(notes):
        t0 = i * 0.085
        d = 0.65
        t = np.linspace(0, d, int(SR * d), endpoint=False)
        sig = (np.sin(2 * np.pi * f * t) + 0.35 * np.sin(2 * np.pi * f * 2 * t)) * np.exp(-t * 5.2)
        mix_into(buf, sig, t0, 0.26)
    return buf


def sad_horn():
    # 3 quick descending muted tones
    freqs = [293.66, 277.18, 261.63, 220.0]
    buf = np.zeros(int(SR * 1.45))
    starts = [0.0, 0.28, 0.56, 0.84]
    durs = [0.24, 0.24, 0.24, 0.58]
    for f, s, d in zip(freqs, starts, durs):
        t = np.linspace(0, d, int(SR * d), endpoint=False)
        vib = 1.0 + 0.008 * np.sin(2 * np.pi * 6 * t)
        ph = 2 * np.pi * np.cumsum(f * vib) / SR
        sig = 0.6 * np.sin(ph) + 0.28 * np.sin(2 * ph) + 0.12 * np.sin(3 * ph)
        env = np.minimum(1.0, t * 40) * np.exp(-t * (4.0 if d < 0.3 else 2.2))
        mix_into(buf, sig * env, s, 0.28)
    return buf


def heartbeat_pair():
    buf = np.zeros(int(SR * 0.9))
    for t0, f, g in [(0.0, 62, 0.9), (0.24, 54, 0.68)]:
        d = 0.22
        t = np.linspace(0, d, int(SR * d), endpoint=False)
        freq = f * np.exp(-t * 8) + 32
        ph = 2 * np.pi * np.cumsum(freq) / SR
        sig = np.sin(ph) * np.exp(-t * 14) * (1 - np.exp(-t * 150))
        mix_into(buf, np.tanh(sig * 2.0), t0, g)
    return buf


def creepy_riser(dur=1.4):
    t = np.linspace(0, dur, int(SR * dur), endpoint=False)
    f1 = 110 * (2.6 ** (t / dur))
    f2 = 116 * (2.6 ** (t / dur))
    s = np.sin(2 * np.pi * np.cumsum(f1) / SR) + 0.8 * np.sin(2 * np.pi * np.cumsum(f2) / SR)
    rng = np.random.RandomState(11)
    sh = rng.randn(len(t)) * 0.12
    env = (t / dur) ** 2.2 * np.clip((dur - t) * 20, 0, 1)
    return (s * 0.4 + sh) * env


def running_steps(dur=2.2):
    buf = np.zeros(int(SR * dur))
    rng = np.random.RandomState(23)
    t_step = 0.0
    i = 0
    while t_step < dur - 0.1:
        d = 0.06
        t = np.linspace(0, d, int(SR * d), endpoint=False)
        thump = np.sin(2 * np.pi * (140 + (i % 2) * 25) * t) * np.exp(-t * 55)
        gravel = rng.randn(len(t)) * np.exp(-t * 70) * 0.25
        mix_into(buf, thump + gravel, t_step, 0.35)
        t_step += 0.135
        i += 1
    return buf


# ---------------- DYNAMIC MUSIC BED ----------------
def build_music_bed(timeline, total_dur):
    n = int(total_dur * SR) + SR
    t = np.arange(n, dtype=np.float32) / SR
    music_l = np.zeros(n, dtype=np.float32)
    music_r = np.zeros(n, dtype=np.float32)

    def add_tone(t0, dur, freq, gain=0.08, wave_type="sine", pan=0.0):
        i0 = int(t0 * SR)
        if i0 >= n or i0 < 0:
            return
        m = min(int(dur * SR), n - i0)
        tt = np.arange(m, dtype=np.float32) / SR
        if wave_type == "sine":
            sig = np.sin(2 * np.pi * freq * tt)
        elif wave_type == "pluck":
            sig = (np.sin(2 * np.pi * freq * tt) + 0.35 * np.sin(4 * np.pi * freq * tt) + 0.12 * np.sin(6 * np.pi * freq * tt))
        elif wave_type == "bass":
            sig = np.tanh((np.sin(2 * np.pi * freq * tt) + 0.5 * np.sin(4 * np.pi * freq * tt)) * 1.8)
        elif wave_type == "pad":
            sig = (np.sin(2 * np.pi * freq * tt) + 0.25 * np.sin(2 * np.pi * freq * 1.004 * tt) + 0.2 * np.sin(2 * np.pi * freq * 2.0 * tt))
        else:
            sig = np.sin(2 * np.pi * freq * tt)

        if wave_type == "pad":
            env = np.minimum(1.0, tt / 0.18) * np.minimum(1.0, (dur - tt) / 0.25)
        elif wave_type == "bass":
            env = np.minimum(1.0, tt * 80) * np.exp(-tt * 6.5)
        else:
            env = np.minimum(1.0, tt * 120) * np.exp(-tt * 7.5)

        gl = gain * np.sqrt(0.5 * (1 - pan))
        gr = gain * np.sqrt(0.5 * (1 + pan))
        music_l[i0 : i0 + m] += sig * env * gl
        music_r[i0 : i0 + m] += sig * env * gr

    for seg in timeline:
        s = seg["start"]
        e = seg["end"]
        mood = seg["mood"]

        if mood == "hook":
            # tense pulsing low drone
            add_tone(s, e - s, 55.0, 0.14, "pad", 0.0)
            add_tone(s, e - s, 82.41, 0.07, "pad", 0.2)

        elif mood == "intro":
            # quirky bouncy Roblox suburban groove (115 BPM)
            beat = 60.0 / 115.0
            scale = [261.63, 329.63, 392.0, 329.63, 293.66, 349.23, 392.0, 246.94]
            basses = [130.81, 130.81, 146.83, 123.47]
            k = 0
            cur = s
            while cur < e - 0.1:
                add_tone(cur, beat * 0.9, scale[k % len(scale)], 0.065, "pluck", -0.25 if k % 2 == 0 else 0.25)
                if k % 2 == 0:
                    add_tone(cur, beat * 0.8, basses[(k // 2) % len(basses)], 0.11, "bass", 0.0)
                cur += beat * 0.5
                k += 1

        elif mood == "job":
            # cheerful sunny melody (124 BPM)
            beat = 60.0 / 124.0
            mel = [392.0, 440.0, 523.25, 440.0, 392.0, 523.25, 659.25, 523.25]
            k = 0
            cur = s
            while cur < e - 0.05:
                add_tone(cur, beat * 0.75, mel[k % len(mel)], 0.075, "pluck", 0.2 if k % 2 else -0.2)
                if k % 2 == 0:
                    add_tone(cur, beat * 0.65, 130.81 if (k // 2) % 2 == 0 else 196.0, 0.10, "bass", 0.0)
                cur += beat * 0.5
                k += 1

        elif mood == "drama":
            # chaotic frantic fast upbeat groove (148 BPM)
            beat = 60.0 / 148.0
            mel = [329.63, 349.23, 392.0, 493.88, 392.0, 349.23, 311.13, 440.0]
            k = 0
            cur = s + 0.18
            while cur < e - 0.05:
                add_tone(cur, beat * 0.45, mel[k % len(mel)], 0.08, "pluck", -0.35 if k % 2 else 0.35)
                if k % 2 == 0:
                    add_tone(cur, beat * 0.55, 110.0 if (k // 4) % 2 == 0 else 123.47, 0.15, "bass", 0.0)
                # hi-hat noise tick
                i0 = int(cur * SR)
                hm = int(0.03 * SR)
                if i0 + hm < n:
                    ht = np.arange(hm) / SR
                    tick = np.random.RandomState(k + 99).randn(hm) * np.exp(-ht * 120) * 0.045
                    music_l[i0 : i0 + hm] += tick
                    music_r[i0 : i0 + hm] += tick
                cur += beat * 0.5
                k += 1

        elif mood == "stranger":
            # mysterious shimmering twilight pad
            add_tone(s, (e - s) * 0.55, 220.0, 0.075, "pad", -0.2)
            add_tone(s, (e - s) * 0.55, 261.63, 0.065, "pad", 0.2)
            add_tone(s, (e - s) * 0.55, 329.63, 0.055, "pad", 0.0)
            mid = s + (e - s) * 0.5
            add_tone(mid, e - mid, 174.61, 0.075, "pad", -0.2)
            add_tone(mid, e - mid, 220.0, 0.065, "pad", 0.2)
            add_tone(mid, e - mid, 261.63, 0.055, "pad", 0.0)
            add_tone(mid, e - mid, 311.13, 0.04, "pad", 0.3)  # spooky flat 5 tension

        elif mood == "reveal":
            # eerie dark drone (no happy music!)
            add_tone(s, e - s, 55.0, 0.16, "pad", -0.15)
            add_tone(s, e - s, 58.27, 0.13, "pad", 0.15)  # dissonant minor 2nd
            add_tone(s, e - s, 110.0, 0.07, "pad", 0.0)

        elif mood == "ending":
            # fast chase beat (156 BPM)
            beat = 60.0 / 156.0
            k = 0
            cur = s
            while cur < e - 0.05:
                freq = 110.0 if k % 4 < 2 else (130.81 if k % 4 == 2 else 98.0)
                add_tone(cur, beat * 0.5, freq, 0.17, "bass", 0.0)
                add_tone(cur, beat * 0.4, freq * 3, 0.05, "pluck", 0.35 if k % 2 else -0.35)
                cur += beat * 0.5
                k += 1

        elif mood == "endscreen":
            # suspenseful lingering chord
            add_tone(s, e - s, 110.0, 0.12, "pad", -0.2)
            add_tone(s, e - s, 164.81, 0.08, "pad", 0.2)
            add_tone(s, e - s, 261.63, 0.06, "pad", 0.0)

    return music_l[: int(total_dur * SR)], music_r[: int(total_dur * SR)]


async def main():
    print("Generating voiceover segments via edge-tts...")
    timeline = []
    vo_chunks = []
    cur_t = 0.0

    for seg in SEGMENTS:
        audio, words = await synth_segment(seg)
        pre = np.zeros(int(seg["pre_pad"] * SR), dtype=np.float32)
        post = np.zeros(int(seg["post_pad"] * SR), dtype=np.float32)
        chunk = np.concatenate([pre, audio, post])
        seg_dur = len(chunk) / SR

        adj_words = []
        for w in words:
            adj_words.append({
                "word": w["word"],
                "start": round(cur_t + seg["pre_pad"] + w["start"], 3),
                "end": round(cur_t + seg["pre_pad"] + w["start"] + max(w["duration"], 0.08), 3),
            })

        timeline.append({
            "id": seg["id"],
            "image": seg["image"],
            "display_text": seg["display_text"],
            "mood": seg["mood"],
            "start": round(cur_t, 3),
            "voice_start": round(cur_t + seg["pre_pad"], 3),
            "end": round(cur_t + seg_dur, 3),
            "duration": round(seg_dur, 3),
            "words": adj_words,
        })
        vo_chunks.append(chunk)
        cur_t += seg_dur
        print(f"  [{seg['id']:9s}] {timeline[-1]['start']:5.2f}s -> {timeline[-1]['end']:5.2f}s ({seg_dur:.2f}s, {len(adj_words)} words)")

    vo = np.concatenate(vo_chunks)
    total_dur = len(vo) / SR
    print(f"Total video duration: {total_dur:.2f}s")

    # Build music bed
    mus_l, mus_r = build_music_bed(timeline, total_dur)

    # Smooth sidechain-style ducking whenever narrator speaks
    env = np.abs(vo)
    win = int(0.16 * SR)
    kernel = np.ones(win) / win
    smooth_env = np.convolve(env, kernel, mode="same")
    duck = np.clip(1.0 - smooth_env * 8.0, 0.36, 1.0)
    mus_l *= duck
    mus_r *= duck

    # Build SFX bus
    sfx_l = np.zeros(len(vo), dtype=np.float32)
    sfx_r = np.zeros(len(vo), dtype=np.float32)

    def add_sfx(sig, t_sec, gain=0.6, pan=0.0):
        gl = gain * np.sqrt(0.5 * (1 - pan))
        gr = gain * np.sqrt(0.5 * (1 + pan))
        mix_into(sfx_l, sig, t_sec, gl)
        mix_into(sfx_r, sig, t_sec, gr)

    by_id = {s["id"]: s for s in timeline}

    # HOOK SFX
    add_sfx(whoosh(0.28, 300, 2800), 0.0, 0.45)
    # Find "WRONG" word timestamp
    hook_wrong_t = next((w["start"] for w in by_id["hook"]["words"] if "wrong" in w["word"].lower()), by_id["hook"]["end"] - 0.8)
    add_sfx(vine_boom(1.15), hook_wrong_t - 0.03, 0.88)

    # INTRO SFX
    add_sfx(whoosh(0.25, 1800, 400), by_id["intro"]["start"] - 0.05, 0.30)
    for kw, pitch_base in [("money", 420), ("house", 360), ("friends", 300)]:
        wt = next((w["start"] for w in by_id["intro"]["words"] if kw in w["word"].lower()), None)
        if wt is not None:
            add_sfx(pop_sfx(pitch_base, pitch_base * 0.55, 0.14), wt, 0.38)
    add_sfx(sad_horn(), by_id["intro"]["end"] - 1.15, 0.25)

    # JOB SFX
    add_sfx(pop_sfx(480, 960, 0.10), by_id["job"]["start"] + 0.05, 0.35)

    # DRAMA SFX: Record scratch on the hard cut!
    add_sfx(record_scratch(0.36), by_id["drama"]["start"] - 0.03, 0.55)
    add_sfx(vine_boom(0.75), by_id["drama"]["start"] + 0.18, 0.38)

    # STRANGER SFX
    add_sfx(whoosh(0.32, 350, 2200), by_id["stranger"]["start"] - 0.05, 0.30)
    free_t = next((w["start"] for w in by_id["stranger"]["words"] if "free" in w["word"].lower()), by_id["stranger"]["start"] + 1.4)
    add_sfx(sparkle_chime(), free_t - 0.05, 0.42)

    # REVEAL SFX: creepy riser -> heartbeat -> boom
    add_sfx(creepy_riser(0.55), by_id["reveal"]["start"] - 0.18, 0.36)
    add_sfx(vine_boom(1.2), by_id["reveal"]["start"] + 0.22, 0.72)
    add_sfx(heartbeat_pair(), by_id["reveal"]["start"] + 1.05, 0.65)
    add_sfx(heartbeat_pair(), by_id["reveal"]["start"] + 1.95, 0.58)

    # ENDING SFX
    add_sfx(vine_boom(0.95), by_id["ending"]["start"], 0.75)
    add_sfx(running_steps(min(2.6, by_id["ending"]["duration"])), by_id["ending"]["start"] + 0.25, 0.42)

    # END SCREEN SFX
    add_sfx(whoosh(0.24, 2400, 320), by_id["endscreen"]["start"] - 0.04, 0.38)
    add_sfx(vine_boom(1.3), by_id["endscreen"]["start"] + 0.24, 0.58)
    add_sfx(pop_sfx(520, 1250, 0.14), by_id["endscreen"]["start"] + 0.65, 0.35)

    # Combine stems
    vo_gain = 1.08
    mix_l = vo * vo_gain + mus_l * 0.9 + sfx_l * 0.85
    mix_r = vo * vo_gain + mus_r * 0.9 + sfx_r * 0.85

    peak = max(np.max(np.abs(mix_l)), np.max(np.abs(mix_r)), 1e-6)
    if peak > 0.95:
        scale = 0.95 / peak
        mix_l *= scale
        mix_r *= scale

    raw_mix = os.path.join(AUDIO_DIR, "master_raw.wav")
    final_mix = os.path.join(AUDIO_DIR, "master.wav")
    save_wav_stereo(raw_mix, mix_l, mix_r)

    # Loudness normalize cleanly to -14 LUFS (Shorts/TikTok standard)
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", raw_mix,
            "-af", "loudnorm=I=-14:TP=-1.0:LRA=9",
            "-ar", str(SR), "-ac", "2",
            final_mix,
        ],
        check=True,
    )

    meta = {
        "total_duration": round(total_dur, 3),
        "voice": VOICE,
        "segments": timeline,
    }
    meta_path = os.path.join(WORK_DIR, "timeline.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved master audio -> {final_mix}")
    print(f"Saved timeline -> {meta_path}")


if __name__ == "__main__":
    asyncio.run(main())
