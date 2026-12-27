"""Generate Edge TTS dialogue, custom horror music bed, SFX, and master mix
for THE LAST PLAYER ONLINE (Roblox Horror/Mystery/Thriller, ~3m30s).

Outputs:
  - last_player_online/assets/audio/clips/*.wav
  - last_player_online/assets/audio/master_audio.wav   (48kHz stereo, -14 LUFS)
  - last_player_online/timeline.json                   (exact locked timing manifest)
"""

from __future__ import annotations

import asyncio
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import edge_tts
import numpy as np
from scipy.io import wavfile

ROOT = Path("/home/antigravity/badaura67/Aadhil/last_player_online")
AUDIO_DIR = ROOT / "assets" / "audio"
CLIPS_DIR = AUDIO_DIR / "clips"
CLIPS_DIR.mkdir(parents=True, exist_ok=True)
SR = 48000

# Voice casting (Edge TTS neural voices)
VOICES = {
    "narrator": {"voice": "en-US-ChristopherNeural", "rate": "-9%", "pitch": "-5Hz", "fx": "narrator"},
    "alex": {"voice": "en-US-AndrewNeural", "rate": "+1%", "pitch": "+1Hz", "fx": "clean"},
    "alex_whisper": {"voice": "en-US-AndrewNeural", "rate": "-12%", "pitch": "-4Hz", "fx": "whisper"},
    "caller": {"voice": "en-US-EricNeural", "rate": "-15%", "pitch": "-16Hz", "fx": "phone"},
    "clone": {"voice": "en-US-EricNeural", "rate": "-15%", "pitch": "-18Hz", "fx": "clone"},
    "chat_entity": {"voice": "en-US-EricNeural", "rate": "-18%", "pitch": "-20Hz", "fx": "clone"},
}

# Ordered dialogue & story beats. Each beat specifies:
#   id, scene, shot, speaker (or None for silent pause/action), text, subtitle,
#   pause_before (s), pause_after (s), plus optional ui/fx/camera tags.
BEATS: list[dict[str, Any]] = [
    # ── COLD OPEN / TITLE CARD ──────────────────────────────────────────
    {
        "id": "open_01",
        "scene": 0,
        "shot": "s0_title_street.jpg",
        "speaker": None,
        "text": "",
        "pause_before": 0.0,
        "pause_after": 3.4,
        "camera": "slow_push",
        "title_card": True,
        "sfx": [("boom", 0.3, 0.85), ("wind_gust", 0.0, 0.40), ("heartbeat", 1.8, 0.50)],
    },
    {
        "id": "open_02",
        "scene": 0,
        "shot": "s0_title_street.jpg",
        "speaker": "narrator",
        "text": "Some servers aren't meant to be found. And some players... never log out.",
        "pause_before": 0.4,
        "pause_after": 1.8,
        "camera": "slow_push",
        "title_card": True,
        "sfx": [("heartbeat", 0.6, 0.45), ("drone_swell", 2.2, 0.55)],
    },

    # ── SCENE 1: THE STRANGE MESSAGE ────────────────────────────────────
    {
        "id": "s1_01",
        "scene": 1,
        "shot": "s0_title_street.jpg",
        "speaker": "narrator",
        "text": "11:47 PM. Alex joined what looked like a normal town server.",
        "pause_before": 0.8,
        "pause_after": 1.0,
        "camera": "mystery_pan_right",
        "chapter": ("SCENE 1", "THE STRANGE MESSAGE"),
        "timestamp_hud": "11:47 PM • SERVER: BLOXTOWN_04",
        "sfx": [("ui_chime", 0.1, 0.35), ("footstep_wet", 2.5, 0.28)],
    },
    {
        "id": "s1_02",
        "scene": 1,
        "shot": "s1_alex_walking.jpg",
        "speaker": "narrator",
        "text": "The houses were dark. The cars sat abandoned. Not a single soul was anywhere in sight.",
        "pause_before": 0.4,
        "pause_after": 1.2,
        "camera": "track_push",
        "timestamp_hud": "11:47 PM • SERVER: BLOXTOWN_04",
        "sfx": [("footstep_wet", 0.3, 0.32), ("footstep_wet", 1.1, 0.28), ("footstep_wet", 1.9, 0.30), ("footstep_wet", 2.7, 0.25)],
    },
    {
        "id": "s1_03",
        "scene": 1,
        "shot": "s1_alex_walking.jpg",
        "speaker": "alex",
        "text": "Hello? Anyone here? Weird... usually this server is packed.",
        "pause_before": 0.5,
        "pause_after": 1.4,
        "camera": "slow_push",
        "timestamp_hud": "11:47 PM • SERVER: BLOXTOWN_04",
        "sfx": [("footstep_wet", 0.1, 0.25), ("wind_gust", 2.0, 0.30)],
    },
    {
        "id": "s1_04",
        "scene": 1,
        "shot": "s1_alex_walking.jpg",
        "speaker": "narrator",
        "text": "Then, right as he turned past the last flickering streetlamp, a chat message flashed on his screen.",
        "pause_before": 0.3,
        "pause_after": 1.2,
        "camera": "zoom_in_tense",
        "timestamp_hud": "11:48 PM • SERVER: BLOXTOWN_04",
        "chat_event": {"id": "c1", "sender": "???", "msg": "Don't go near the hospital.", "style": "creep"},
        "sfx": [("chat_ping", 4.6, 0.80), ("sub_drop", 4.65, 0.55)],
    },
    {
        "id": "s1_05",
        "scene": 1,
        "shot": "s1_alex_phone.jpg",
        "speaker": "alex",
        "text": "Wait... don't go near the hospital? Somebody is online.",
        "pause_before": 0.6,
        "pause_after": 0.8,
        "camera": "slow_push",
        "chat_persist": ["c1"],
        "sfx": [("heartbeat", 0.2, 0.45), ("typing_burst", 3.6, 0.50)],
    },
    {
        "id": "s1_06",
        "scene": 1,
        "shot": "s1_alex_phone.jpg",
        "speaker": "alex",
        "text": "Who's even online?",
        "pause_before": 0.6,
        "pause_after": 2.4,
        "camera": "zoom_in_tense",
        "chat_persist": ["c1"],
        "chat_event": {"id": "c2", "sender": "Alex", "msg": "Who's even online?", "style": "alex"},
        "sfx": [("chat_ping", 0.05, 0.55), ("heartbeat", 1.8, 0.55), ("heartbeat", 2.7, 0.65)],
    },
    {
        "id": "s1_07",
        "scene": 1,
        "shot": "s1_alex_phone.jpg",
        "speaker": "chat_entity",
        "text": "I'm not a player.",
        "pause_before": 0.3,
        "pause_after": 2.2,
        "camera": "dramatic_zoom",
        "glitch_pulse": True,
        "red_edge": True,
        "chat_persist": ["c1", "c2"],
        "chat_event": {"id": "c3", "sender": "???", "msg": "I'M NOT A PLAYER.", "style": "danger"},
        "sfx": [("stinger", 0.0, 0.90), ("glitch_short", 0.05, 0.70), ("boom", 0.02, 0.85)],
    },

    # ── SCENE 2: THE HOSPITAL ───────────────────────────────────────────
    {
        "id": "s2_01",
        "scene": 2,
        "shot": "s2_hospital_ext.jpg",
        "speaker": "narrator",
        "text": "Every instinct told him to disconnect. Instead, Alex drove straight to the abandoned hospital.",
        "pause_before": 0.9,
        "pause_after": 1.1,
        "camera": "slow_push",
        "chapter": ("SCENE 2", "THE HOSPITAL"),
        "timestamp_hud": "11:53 PM • ST. BLOX HOSPITAL",
        "sfx": [("car_door", 0.4, 0.60), ("wind_gust", 1.5, 0.38)],
    },
    {
        "id": "s2_02",
        "scene": 2,
        "shot": "s2_hospital_window.jpg",
        "speaker": "narrator",
        "text": "Every window was boarded shut and dead... except one single light glowing on the third floor.",
        "pause_before": 0.3,
        "pause_after": 1.2,
        "camera": "zoom_in_tense",
        "sfx": [("drone_swell", 0.5, 0.55), ("heartbeat", 3.8, 0.55)],
    },
    {
        "id": "s2_03",
        "scene": 2,
        "shot": "s2_hospital_ext.jpg",
        "speaker": "alex",
        "text": "Why is that window still on? I have to see what's inside.",
        "pause_before": 0.4,
        "pause_after": 1.4,
        "camera": "slow_pull_out",
        "sfx": [("footstep_wet", 3.0, 0.30), ("footstep_wet", 3.7, 0.25)],
    },
    {
        "id": "s2_04",
        "scene": 2,
        "shot": "s2_corridor.jpg",
        "speaker": "narrator",
        "text": "Inside, the air smelled of rust and damp concrete. Fluorescent lights buzzed overhead, barely fighting back the dark.",
        "pause_before": 0.5,
        "pause_after": 1.2,
        "camera": "corridor_creep",
        "flicker": True,
        "sfx": [("fluorescent_buzz", 0.0, 0.32), ("footstep_tile", 1.6, 0.34), ("footstep_tile", 2.8, 0.30), ("metal_creak", 4.8, 0.42)],
    },
    {
        "id": "s2_05",
        "scene": 2,
        "shot": "s2_corridor.jpg",
        "speaker": "alex",
        "text": "Hello? Is anyone in here? I can hear machines humming beneath the floor.",
        "pause_before": 0.4,
        "pause_after": 1.6,
        "camera": "zoom_in_tense",
        "flicker": True,
        "sfx": [("footstep_tile", 0.2, 0.30), ("fluorescent_buzz", 0.0, 0.25)],
    },
    {
        "id": "s2_06",
        "scene": 2,
        "shot": "s2_corridor.jpg",
        "speaker": None,
        "text": "",
        "pause_before": 0.1,
        "pause_after": 2.9,
        "camera": "shake_subtle",
        "phone_ring": True,
        "sfx": [("phone_ring", 0.15, 0.85), ("heartbeat", 1.8, 0.60)],
    },
    {
        "id": "s2_07",
        "scene": 2,
        "shot": "s2_alex_phone_call.jpg",
        "speaker": "narrator",
        "text": "His phone lit up the corridor. Unknown caller.",
        "pause_before": 0.3,
        "pause_after": 1.0,
        "camera": "slow_push",
        "phone_active": True,
        "sfx": [("phone_click", 0.05, 0.65), ("phone_static", 0.1, 0.22)],
    },
    {
        "id": "s2_08",
        "scene": 2,
        "shot": "s2_alex_phone_call.jpg",
        "speaker": "caller",
        "text": "Alex... why did you come back?",
        "pause_before": 0.4,
        "pause_after": 1.4,
        "camera": "dramatic_zoom",
        "phone_active": True,
        "red_edge": True,
        "sfx": [("sub_drop", 0.0, 0.65), ("phone_static", 0.0, 0.25), ("heartbeat", 2.1, 0.72)],
    },
    {
        "id": "s2_09",
        "scene": 2,
        "shot": "s2_alex_phone_call.jpg",
        "speaker": "alex",
        "text": "Who are you? How do you know my name?",
        "pause_before": 0.3,
        "pause_after": 2.0,
        "camera": "zoom_in_tense",
        "phone_active": True,
        "sfx": [("call_disconnect", 2.8, 0.78), ("boom", 3.5, 0.70)],
    },
    {
        "id": "s2_10",
        "scene": 2,
        "shot": "s2_corridor.jpg",
        "speaker": "narrator",
        "text": "The call disconnected. Silence swallowed the entire hallway.",
        "pause_before": 0.5,
        "pause_after": 1.6,
        "camera": "slow_pull_out",
        "flicker": True,
        "sfx": [("metal_creak", 2.2, 0.45)],
    },

    # ── SCENE 3: THE SECRET BASEMENT ────────────────────────────────────
    {
        "id": "s3_01",
        "scene": 3,
        "shot": "s3_elevator.jpg",
        "speaker": "narrator",
        "text": "Behind the hospital, half-buried in concrete and vines, Alex discovered a hidden service elevator.",
        "pause_before": 0.8,
        "pause_after": 1.2,
        "camera": "slow_push",
        "chapter": ("SCENE 3", "THE SECRET BASEMENT"),
        "timestamp_hud": "11:58 PM • RESTRICTED ACCESS",
        "sfx": [("elevator_clunk", 4.5, 0.70), ("wind_gust", 0.0, 0.25)],
    },
    {
        "id": "s3_02",
        "scene": 3,
        "shot": "s3_elevator.jpg",
        "speaker": "alex",
        "text": "This wasn't on the map... why is it waiting open?",
        "pause_before": 0.4,
        "pause_after": 1.8,
        "camera": "zoom_in_tense",
        "sfx": [("elevator_descend", 2.6, 0.72), ("boom", 3.8, 0.50)],
    },
    {
        "id": "s3_03",
        "scene": 3,
        "shot": "s3_lab_wide.jpg",
        "speaker": "narrator",
        "text": "Deep beneath the hospital lay an underground laboratory, packed wall to wall with humming computers.",
        "pause_before": 0.6,
        "pause_after": 1.1,
        "camera": "mystery_pan_left",
        "sfx": [("server_hum", 0.0, 0.30), ("drone_swell", 2.0, 0.50)],
    },
    {
        "id": "s3_04",
        "scene": 3,
        "shot": "s3_lab_monitors.jpg",
        "speaker": "alex",
        "text": "No way... every single monitor in here is watching me. That's my avatar on every screen.",
        "pause_before": 0.4,
        "pause_after": 1.4,
        "camera": "slow_push",
        "sfx": [("heartbeat", 1.2, 0.52), ("heartbeat", 2.1, 0.58), ("server_hum", 0.0, 0.25)],
    },
    {
        "id": "s3_05",
        "scene": 3,
        "shot": "s3_monitor_closeup.jpg",
        "speaker": "narrator",
        "text": "One main terminal flickered to life in front of him.",
        "pause_before": 0.3,
        "pause_after": 4.2,
        "camera": "static_hold",
        "crt_terminal": True,
        "sfx": [("typing_burst", 2.6, 0.60), ("typing_burst", 3.7, 0.60), ("alarm_beep", 4.9, 0.85), ("stinger", 4.95, 0.85)],
    },
    {
        "id": "s3_06",
        "scene": 3,
        "shot": "s3_monitor_closeup.jpg",
        "speaker": "alex",
        "text": "Player joined, Alex. Location, basement. Status... trapped?",
        "pause_before": 0.2,
        "pause_after": 1.0,
        "camera": "static_hold",
        "crt_terminal_hold": True,
        "red_edge": True,
        "sfx": [("heartbeat", 1.6, 0.68), ("heartbeat", 2.5, 0.74)],
    },
    {
        "id": "s3_07",
        "scene": 3,
        "shot": "s3_door_slam.jpg",
        "speaker": None,
        "text": "",
        "pause_before": 0.0,
        "pause_after": 2.6,
        "camera": "impact_shake",
        "flash_red": True,
        "red_edge": True,
        "sfx": [("door_slam", 0.05, 1.00), ("boom", 0.08, 0.95), ("alarm_beep", 1.2, 0.55)],
    },
    {
        "id": "s3_08",
        "scene": 3,
        "shot": "s3_door_slam.jpg",
        "speaker": "narrator",
        "text": "The heavy steel basement door slammed shut behind him. He wasn't alone down here.",
        "pause_before": 0.2,
        "pause_after": 1.6,
        "camera": "zoom_in_tense",
        "red_edge": True,
        "sfx": [("riser", 1.5, 0.65), ("heartbeat", 0.6, 0.68)],
    },

    # ── SCENE 4: THE CLONE ──────────────────────────────────────────────
    {
        "id": "s4_01",
        "scene": 4,
        "shot": "s4_clone_reveal.jpg",
        "speaker": "narrator",
        "text": "Slowly, Alex turned around. Through the cold blue mist between the servers... a figure stood waiting.",
        "pause_before": 0.7,
        "pause_after": 1.5,
        "camera": "slow_push",
        "chapter": ("SCENE 4", "THE CLONE"),
        "timestamp_hud": "11:59 PM • SECTOR B3",
        "sfx": [("riser", 1.2, 0.75), ("heartbeat", 3.5, 0.72), ("boom", 5.2, 0.80)],
    },
    {
        "id": "s4_02",
        "scene": 4,
        "shot": "s4_face_to_face.jpg",
        "speaker": "narrator",
        "text": "It wore his hoodie. It had his hair. It looked exactly like him.",
        "pause_before": 0.3,
        "pause_after": 1.1,
        "camera": "slow_push",
        "sfx": [("sub_drop", 0.2, 0.62), ("heartbeat", 2.0, 0.65)],
    },
    {
        "id": "s4_03",
        "scene": 4,
        "shot": "s4_alex_closeup.jpg",
        "speaker": "alex",
        "text": "Who are you?!",
        "pause_before": 0.2,
        "pause_after": 1.0,
        "camera": "dramatic_zoom",
        "sfx": [("heartbeat", 0.5, 0.72)],
    },
    {
        "id": "s4_04",
        "scene": 4,
        "shot": "s4_clone_closeup.jpg",
        "speaker": "clone",
        "text": "I'm the first version of you.",
        "pause_before": 0.3,
        "pause_after": 1.5,
        "camera": "dramatic_zoom",
        "red_edge": True,
        "sfx": [("stinger", 0.0, 0.85), ("glitch_short", 0.05, 0.50)],
    },
    {
        "id": "s4_05",
        "scene": 4,
        "shot": "s4_alex_closeup.jpg",
        "speaker": "alex",
        "text": "No... that's impossible. This is just a Roblox server!",
        "pause_before": 0.3,
        "pause_after": 0.9,
        "camera": "slow_push",
        "sfx": [("heartbeat", 1.2, 0.65)],
    },
    {
        "id": "s4_06",
        "scene": 4,
        "shot": "s4_clone_closeup.jpg",
        "speaker": "clone",
        "text": "This town is an abandoned server, Alex... where deleted players are trapped forever.",
        "pause_before": 0.4,
        "pause_after": 1.4,
        "camera": "zoom_in_tense",
        "sfx": [("drone_swell", 0.2, 0.65), ("sub_drop", 4.1, 0.68)],
    },
    {
        "id": "s4_07",
        "scene": 4,
        "shot": "s4_face_to_face.jpg",
        "speaker": "alex",
        "text": "Stay back! I'm leaving this game right now!",
        "pause_before": 0.2,
        "pause_after": 0.7,
        "camera": "dutch_shake",
        "sfx": [("footstep_tile", 0.8, 0.45), ("footstep_tile", 1.2, 0.45), ("riser", 0.6, 0.85)],
    },
    {
        "id": "s4_08",
        "scene": 4,
        "shot": "s4_alex_glitch.jpg",
        "speaker": "narrator",
        "text": "He sprinted toward the exit... but the menu was gone. His avatar began tearing apart.",
        "pause_before": 0.1,
        "pause_after": 1.8,
        "camera": "glitch_violent",
        "glitch_heavy": True,
        "red_edge": True,
        "sfx": [("glitch_long", 0.0, 0.95), ("stinger", 2.6, 0.90), ("boom", 4.4, 0.95)],
    },

    # ── SCENE 5: THE TWIST ──────────────────────────────────────────────
    {
        "id": "s5_01",
        "scene": 5,
        "shot": "s5_spawn_street.jpg",
        "speaker": "narrator",
        "text": "Then... sunlight. Warm morning air. The quiet hum of an ordinary town spawn.",
        "pause_before": 1.0,
        "pause_after": 1.2,
        "camera": "slow_pull_out",
        "chapter": ("SCENE 5", "THE TWIST"),
        "timestamp_hud": "07:12 AM • TOWN SPAWN",
        "morning_mode": True,
        "sfx": [("morning_chime", 0.2, 0.50)],
    },
    {
        "id": "s5_02",
        "scene": 5,
        "shot": "s5_spawn_alex.jpg",
        "speaker": "alex",
        "text": "Wait... I'm back at spawn. Everything looks normal. It... it was just a nightmare.",
        "pause_before": 0.4,
        "pause_after": 1.6,
        "camera": "slow_push",
        "morning_mode": True,
        "sfx": [],
    },
    {
        "id": "s5_03",
        "scene": 5,
        "shot": "s5_alex_uneasy.jpg",
        "speaker": "narrator",
        "text": "Just to be sure... Alex opened the player list.",
        "pause_before": 0.5,
        "pause_after": 1.3,
        "camera": "slow_push",
        "player_list_stage": 1,
        "sfx": [("ui_chime", 1.8, 0.55), ("drone_swell", 2.2, 0.65)],
    },
    {
        "id": "s5_04",
        "scene": 5,
        "shot": "s5_alex_uneasy.jpg",
        "speaker": None,
        "text": "",
        "pause_before": 0.1,
        "pause_after": 3.0,
        "camera": "dramatic_zoom",
        "player_list_stage": 2,
        "red_edge": True,
        "glitch_pulse": True,
        "sfx": [("stinger", 0.1, 0.95), ("boom", 0.12, 0.95), ("heartbeat", 1.4, 0.78), ("heartbeat", 2.2, 0.85)],
    },
    {
        "id": "s5_05",
        "scene": 5,
        "shot": "s5_alex_uneasy.jpg",
        "speaker": "alex_whisper",
        "text": "No... there are two of me online.",
        "pause_before": 0.1,
        "pause_after": 1.2,
        "camera": "dramatic_zoom",
        "player_list_stage": 2,
        "red_edge": True,
        "sfx": [("heartbeat", 0.3, 0.80)],
    },
    {
        "id": "s5_06",
        "scene": 5,
        "shot": "s5_alex_uneasy.jpg",
        "speaker": "chat_entity",
        "text": "Now it's your turn to stay.",
        "pause_before": 0.2,
        "pause_after": 1.9,
        "camera": "glitch_violent",
        "player_list_stage": 2,
        "red_edge": True,
        "glitch_heavy": True,
        "chat_event": {"id": "c_final", "sender": "Alex", "msg": "Now it's your turn to stay.", "style": "danger"},
        "sfx": [("chat_ping", 0.0, 0.90), ("glitch_long", 0.15, 0.98), ("boom", 2.0, 1.00)],
    },

    # ── END CARD: TO BE CONTINUED ───────────────────────────────────────
    {
        "id": "end_card",
        "scene": 6,
        "shot": "BLACK",
        "speaker": None,
        "text": "",
        "pause_before": 0.3,
        "pause_after": 6.2,
        "camera": "static_hold",
        "end_card": True,
        "sfx": [("tick", 1.2, 0.45), ("tick", 2.2, 0.45), ("tick", 3.2, 0.45), ("tick", 4.2, 0.40), ("boom", 0.05, 0.70)],
    },
]


def ffprobe_duration(path: Path) -> float:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        text=True,
    ).strip()
    return float(out)


async def synth_tts(text: str, voice: str, rate: str, pitch: str, out_mp3: Path) -> None:
    last_err: Exception | None = None
    for attempt in range(5):
        try:
            comm = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
            await comm.save(str(out_mp3))
            await asyncio.sleep(0.35)
            return
        except Exception as exc:
            last_err = exc
            wait = 1.5 * (attempt + 1)
            print(f"    retry {attempt + 1}/5 for {out_mp3.name} after {exc.__class__.__name__} ({wait:.1f}s)")
            await asyncio.sleep(wait)
    raise last_err if last_err else RuntimeError(f"Failed to synthesize {out_mp3.name}")


def convert_with_fx(in_mp3: Path, out_wav: Path, fx: str) -> float:
    """Convert MP3 voice to 48kHz stereo WAV with cinematic horror vocal processing."""
    if fx == "narrator":
        af = "highpass=f=75,equalizer=f=180:t=q:w=1.2:g=3.0,aecho=0.8:0.75:35:0.14,aformat=channel_layouts=stereo"
    elif fx == "phone":
        # Telephone bandpass + slight grit/distortion + eerie crackle presence
        af = "highpass=f=360,lowpass=f=2750,acompressor=threshold=-22dB:ratio=4,volume=1.55,aecho=0.8:0.7:28:0.18,aformat=channel_layouts=stereo"
    elif fx == "clone":
        # Resample 24kHz Edge TTS to 48kHz FIRST, then pitch down ~10% with uncanny dual echo
        af = (
            "aresample=48000,"
            "highpass=f=85,equalizer=f=135:t=q:w=1.0:g=4.5,"
            "asetrate=48000*0.89,aresample=48000,atempo=1.04,"
            "aecho=0.8:0.86:55|115:0.30|0.18,"
            "aformat=channel_layouts=stereo"
        )
    elif fx == "whisper":
        af = "highpass=f=180,volume=1.1,aecho=0.8:0.7:45:0.20,aformat=channel_layouts=stereo"
    else:
        af = "highpass=f=85,equalizer=f=3200:t=q:w=1.5:g=2.0,aformat=channel_layouts=stereo"

    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(in_mp3), "-af", af, "-ar", str(SR), "-ac", "2", str(out_wav)],
        check=True,
    )
    return ffprobe_duration(out_wav)


def load_wav(path: Path) -> np.ndarray:
    sr, data = wavfile.read(str(path))
    assert sr == SR
    if data.dtype == np.int16:
        arr = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        arr = data.astype(np.float32) / 2147483648.0
    else:
        arr = data.astype(np.float32)
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    return arr


def env_ad(n: int, attack_s: float = 0.01, decay_pow: float = 2.0) -> np.ndarray:
    t = np.linspace(0, 1, n, endpoint=False)
    att = max(1, int(attack_s * SR))
    e = np.ones(n, dtype=np.float32)
    e[: min(att, n)] = np.linspace(0, 1, min(att, n))
    e = e * np.power(np.clip(1.0 - t, 0.0, 1.0), decay_pow)
    return e


def make_sfx(kind: str, rng: np.random.Generator) -> np.ndarray:
    """Synthesize crisp stereo horror/UI sound effects at 48kHz."""
    if kind == "boom":
        n = int(2.6 * SR)
        t = np.arange(n) / SR
        freq = 105.0 * np.exp(-t * 3.8) + 30.0
        sig = np.sin(2 * np.pi * np.cumsum(freq) / SR) * np.exp(-t * 1.9)
        sub = np.sin(2 * np.pi * 42.0 * t) * np.exp(-t * 1.3) * 0.65
        noise = rng.normal(0, 0.14, n) * np.exp(-t * 4.5)
        mono = np.tanh((sig + sub + noise) * 1.55) * 0.85
        return np.column_stack([mono, mono])

    if kind == "sub_drop":
        n = int(2.0 * SR)
        t = np.arange(n) / SR
        freq = 92.0 * np.exp(-t * 1.45) + 28.0
        mono = np.sin(2 * np.pi * np.cumsum(freq) / SR) * env_ad(n, 0.02, 1.2) * 0.8
        return np.column_stack([mono, mono])

    if kind == "stinger":
        n = int(2.2 * SR)
        t = np.arange(n) / SR
        # Dissonant horror string cluster (minor 2nd + tritone!)
        freqs = [293.66, 311.13, 415.30, 622.25, 1174.66]
        left = np.zeros(n, dtype=np.float32)
        right = np.zeros(n, dtype=np.float32)
        for i, f in enumerate(freqs):
            wave = (np.sin(2 * np.pi * f * t) + 0.3 * np.sin(2 * np.pi * f * 2.01 * t)) * np.exp(-t * (1.2 + i * 0.2))
            pan = i / max(1, len(freqs) - 1)
            left += wave * (1.0 - 0.5 * pan)
            right += wave * (0.5 + 0.5 * pan)
        env = np.minimum(1.0, t / 0.015)
        return np.tanh(np.column_stack([left, right]) * env[:, None] * 0.48) * 0.9

    if kind == "heartbeat":
        n = int(0.85 * SR)
        t = np.arange(n) / SR
        def beat(t0, amp):
            dt = np.maximum(0, t - t0)
            m = (t >= t0) & (t < t0 + 0.22)
            return m * amp * np.sin(2 * np.pi * (58 * np.exp(-dt * 8) + 28) * dt) * np.exp(-dt * 18)
        mono = np.tanh((beat(0.0, 0.95) + beat(0.24, 0.65)) * 1.4) * 0.78
        return np.column_stack([mono, mono])

    if kind == "chat_ping":
        n = int(0.45 * SR)
        t = np.arange(n) / SR
        tone = (
            np.sin(2 * np.pi * 880 * t) * np.exp(-t * 14)
            + 0.65 * np.sin(2 * np.pi * 1318.5 * np.maximum(0, t - 0.055)) * (t >= 0.055) * np.exp(-np.maximum(0, t - 0.055) * 12)
        )
        mono = tone * 0.55
        return np.column_stack([mono, mono])

    if kind == "ui_chime":
        n = int(0.6 * SR)
        t = np.arange(n) / SR
        tone = np.sin(2 * np.pi * 587.3 * t) * np.exp(-t * 9) + 0.5 * np.sin(2 * np.pi * 880 * t) * np.exp(-t * 11)
        return np.column_stack([tone * 0.35, tone * 0.35])

    if kind == "morning_chime":
        n = int(3.8 * SR)
        t = np.arange(n) / SR
        # Warm unsettlingly-calm major 7th chord
        notes = [261.63, 329.63, 392.00, 493.88, 523.25]
        mono = sum(np.sin(2 * np.pi * f * t) for f in notes) / len(notes)
        env = np.minimum(1.0, t / 0.8) * np.exp(-t * 0.7)
        return np.column_stack([mono * env * 0.55, mono * env * 0.52])

    if kind == "typing_burst":
        n = int(0.75 * SR)
        mono = np.zeros(n, dtype=np.float32)
        for k in range(9):
            idx = int((k * 0.072 + rng.uniform(0, 0.02)) * SR)
            ln = int(0.014 * SR)
            if idx + ln < n:
                click = rng.normal(0, 0.6, ln) * np.exp(-np.linspace(0, 8, ln))
                mono[idx : idx + ln] += click
        return np.column_stack([mono * 0.45, mono * 0.45])

    if kind == "phone_ring":
        n = int(2.7 * SR)
        t = np.arange(n) / SR
        mono = np.zeros(n, dtype=np.float32)
        for start in (0.0, 1.35):
            m = (t >= start) & (t < start + 0.88)
            dt = t - start
            ring = (np.sin(2 * np.pi * 440 * dt) + np.sin(2 * np.pi * 480 * dt)) * (0.5 + 0.5 * np.sign(np.sin(2 * np.pi * 20 * dt)))
            mono += m * ring * 0.34
        return np.column_stack([mono, mono])

    if kind == "phone_click":
        n = int(0.12 * SR)
        t = np.arange(n) / SR
        mono = (rng.normal(0, 0.5, n) * np.exp(-t * 90) + 0.5 * np.sin(2 * np.pi * 1200 * t) * np.exp(-t * 60)) * 0.55
        return np.column_stack([mono, mono])

    if kind == "phone_static":
        n = int(2.4 * SR)
        raw = rng.normal(0, 0.14, n)
        # Rough bandpass feel via diff
        static = np.convolve(raw, np.array([1, -0.5, 0.25]), mode="same")
        return np.column_stack([static * 0.35, static * 0.35])

    if kind == "call_disconnect":
        n = int(1.6 * SR)
        t = np.arange(n) / SR
        mono = np.zeros(n, dtype=np.float32)
        for i in range(3):
            s = i * 0.44
            m = (t >= s) & (t < s + 0.25)
            mono += m * (np.sin(2 * np.pi * 480 * t) + np.sin(2 * np.pi * 620 * t)) * 0.28
        return np.column_stack([mono, mono])

    if kind == "door_slam":
        n = int(3.0 * SR)
        t = np.arange(n) / SR
        thud = np.sin(2 * np.pi * np.cumsum(140 * np.exp(-t * 14) + 28) / SR) * np.exp(-t * 3.5) * 1.15
        clang = (
            np.sin(2 * np.pi * 238 * t) * 0.55
            + np.sin(2 * np.pi * 412 * t) * 0.42
            + np.sin(2 * np.pi * 689 * t) * 0.30
            + np.sin(2 * np.pi * 1094 * t) * 0.22
        ) * np.exp(-t * 2.2)
        burst = rng.normal(0, 0.48, n) * np.exp(-t * 7.5)
        tail = rng.normal(0, 0.18, n) * np.exp(-t * 1.4)
        mono = np.tanh((thud + clang * 0.8 + burst + tail) * 1.45) * 0.92
        return np.column_stack([mono, np.roll(mono, 320)])

    if kind == "elevator_clunk":
        n = int(1.4 * SR)
        t = np.arange(n) / SR
        mono = np.tanh((np.sin(2 * np.pi * 110 * t) * np.exp(-t * 9) + rng.normal(0, 0.35, n) * np.exp(-t * 12) + 0.4 * np.sin(2 * np.pi * 340 * t) * np.exp(-t * 5)) * 1.3) * 0.72
        return np.column_stack([mono, mono])

    if kind == "elevator_descend":
        n = int(3.2 * SR)
        t = np.arange(n) / SR
        env = np.sin(np.pi * np.clip(t / 3.2, 0, 1))
        rumble = np.sin(2 * np.pi * (52 - 10 * t / 3.2) * t) + 0.5 * rng.normal(0, 0.22, n)
        # Low-pass via moving average
        rumble = np.convolve(rumble, np.ones(40) / 40, mode="same")
        mono = rumble * env * 0.75
        return np.column_stack([mono, mono])

    if kind == "alarm_beep":
        n = int(0.85 * SR)
        t = np.arange(n) / SR
        mono = np.zeros(n, dtype=np.float32)
        for s in (0.0, 0.32):
            m = (t >= s) & (t < s + 0.2)
            mono += m * np.sign(np.sin(2 * np.pi * 740 * t)) * 0.16
        return np.column_stack([mono, mono])

    if kind == "riser":
        n = int(3.2 * SR)
        t = np.arange(n) / SR
        p = t / 3.2
        f = 110.0 * (2 ** (p * 2.8))
        sig = np.sin(2 * np.pi * np.cumsum(f) / SR) * 0.5 + np.sin(2 * np.pi * np.cumsum(f * 1.06) / SR) * 0.35
        noise = rng.normal(0, 0.16, n) * (p ** 2)
        mono = (sig * (p ** 1.8) + noise) * 0.65
        return np.column_stack([mono, np.roll(mono, 200)])

    if kind in ("glitch_short", "glitch_long"):
        dur = 0.55 if kind == "glitch_short" else 2.2
        n = int(dur * SR)
        mono = np.zeros(n, dtype=np.float32)
        pos = 0
        while pos < n:
            seg = int(rng.integers(int(0.015 * SR), int(0.075 * SR)))
            end = min(n, pos + seg)
            if rng.random() < 0.72:
                f = float(rng.choice([95, 180, 320, 610, 1240, 2400]))
                tt = np.arange(end - pos) / SR
                w = np.sign(np.sin(2 * np.pi * f * tt)) * 0.4 + rng.normal(0, 0.42, end - pos)
                # Bitcrush feel
                w = np.round(w * 5.0) / 5.0
                mono[pos:end] = w * float(rng.uniform(0.35, 0.85))
            pos = end
        left = mono
        right = np.roll(mono, int(0.008 * SR)) * 0.9
        return np.column_stack([left * 0.65, right * 0.65])

    if kind == "wind_gust":
        n = int(3.8 * SR)
        t = np.arange(n) / SR
        raw = rng.normal(0, 0.25, n)
        low = np.convolve(raw, np.ones(180) / 180, mode="same")
        env = np.sin(np.pi * np.clip(t / 3.8, 0, 1)) ** 1.5
        mono = low * env * 2.2
        return np.column_stack([mono, np.roll(mono, 1800)])

    if kind == "fluorescent_buzz":
        n = int(4.5 * SR)
        t = np.arange(n) / SR
        buzz = 0.35 * np.sin(2 * np.pi * 120 * t) + 0.2 * np.sin(2 * np.pi * 240 * t) + 0.12 * np.sin(2 * np.pi * 360 * t)
        env = np.minimum(1.0, t / 0.4) * np.minimum(1.0, (4.5 - t) / 0.4)
        return np.column_stack([buzz * env * 0.24, buzz * env * 0.24])

    if kind == "server_hum":
        n = int(4.8 * SR)
        t = np.arange(n) / SR
        hum = 0.4 * np.sin(2 * np.pi * 60 * t) + 0.25 * np.sin(2 * np.pi * 120 * t) + 0.08 * np.sin(2 * np.pi * 185 * t)
        env = np.minimum(1.0, t / 0.5) * np.minimum(1.0, (4.8 - t) / 0.5)
        return np.column_stack([hum * env * 0.28, hum * env * 0.26])

    if kind == "footstep_wet" or kind == "footstep_tile":
        n = int(0.28 * SR)
        t = np.arange(n) / SR
        thud = np.sin(2 * np.pi * (95 if kind == "footstep_wet" else 145) * t) * np.exp(-t * 28)
        splash = rng.normal(0, 0.32, n) * np.exp(-t * (18 if kind == "footstep_wet" else 34))
        mono = (thud * 0.5 + splash * 0.5) * 0.52
        return np.column_stack([mono, mono])

    if kind == "metal_creak":
        n = int(1.6 * SR)
        t = np.arange(n) / SR
        f = 420 + 260 * np.sin(2 * np.pi * 1.1 * t)
        mono = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * t / 1.6) * 0.14
        return np.column_stack([mono, np.roll(mono, 450)])

    if kind == "car_door":
        n = int(0.55 * SR)
        t = np.arange(n) / SR
        mono = np.tanh((np.sin(2 * np.pi * 92 * t) * np.exp(-t * 14) + rng.normal(0, 0.4, n) * np.exp(-t * 24)) * 1.4) * 0.65
        return np.column_stack([mono, mono])

    if kind == "drone_swell":
        n = int(4.5 * SR)
        t = np.arange(n) / SR
        env = np.sin(np.pi * np.clip(t / 4.5, 0, 1)) ** 1.3
        # Eerie minor-9th swell
        sig = (
            np.sin(2 * np.pi * 55.0 * t)
            + 0.7 * np.sin(2 * np.pi * 82.41 * t)
            + 0.45 * np.sin(2 * np.pi * 116.54 * t)
            + 0.35 * np.sin(2 * np.pi * 164.81 * t)
        ) * 0.22 * env
        return np.column_stack([sig, np.roll(sig, 800)])

    if kind == "tick":
        n = int(0.14 * SR)
        t = np.arange(n) / SR
        mono = (np.sin(2 * np.pi * 1650 * t) * np.exp(-t * 85) + 0.4 * rng.normal(0, 0.4, n) * np.exp(-t * 100)) * 0.45
        return np.column_stack([mono, mono])

    return np.zeros((int(0.2 * SR), 2), dtype=np.float32)


def build_horror_bgm(total_s: float, scene_spans: dict[int, tuple[float, float]]) -> np.ndarray:
    """Create a continuous evolving dark ambient horror score."""
    n = int(math.ceil(total_s * SR))
    t = np.arange(n, dtype=np.float32) / SR

    # Base detuned dark sub-bass drones (D1 / A1 / Eb2 eerie tension)
    lfo = 0.5 + 0.5 * np.sin(2 * np.pi * 0.08 * t)
    d_low = (
        0.48 * np.sin(2 * np.pi * 36.71 * t)
        + 0.26 * np.sin(2 * np.pi * 36.92 * t)
        + 0.22 * np.sin(2 * np.pi * 55.0 * t) * (0.6 + 0.4 * lfo)
    )
    # Cold high eerie shimmer pad
    shimmer = (
        0.10 * np.sin(2 * np.pi * 233.08 * t + 0.5 * np.sin(2 * np.pi * 0.14 * t))
        + 0.08 * np.sin(2 * np.pi * 246.94 * t)  # dissonant minor second!
    ) * (0.4 + 0.6 * np.sin(2 * np.pi * 0.055 * t) ** 2)

    # Warm deceptive major pad for Scene 5 morning spawn start
    warm = (
        0.22 * np.sin(2 * np.pi * 130.81 * t)
        + 0.16 * np.sin(2 * np.pi * 164.81 * t)
        + 0.14 * np.sin(2 * np.pi * 196.00 * t)
    )

    gain_dark = np.full(n, 0.24, dtype=np.float32)
    gain_shim = np.full(n, 0.16, dtype=np.float32)
    gain_warm = np.zeros(n, dtype=np.float32)

    for sc, (s0, s1) in scene_spans.items():
        i0, i1 = max(0, int(s0 * SR)), min(n, int(s1 * SR))
        if sc == 0:
            gain_dark[i0:i1] = 0.28
            gain_shim[i0:i1] = 0.14
        elif sc == 1:
            gain_dark[i0:i1] = 0.24
            gain_shim[i0:i1] = 0.18
        elif sc == 2:
            gain_dark[i0:i1] = 0.30
            gain_shim[i0:i1] = 0.28
        elif sc == 3:
            gain_dark[i0:i1] = 0.34
            gain_shim[i0:i1] = 0.36
        elif sc == 4:
            gain_dark[i0:i1] = 0.38
            gain_shim[i0:i1] = 0.44
        elif sc == 5:
            # First ~11s warm fake-safe morning, then drop back into horror dread!
            split = min(i1, i0 + int(11.5 * SR))
            gain_dark[i0:split] = 0.04
            gain_shim[i0:split] = 0.02
            gain_warm[i0:split] = 0.32
            gain_dark[split:i1] = 0.40
            gain_shim[split:i1] = 0.45
            gain_warm[split:i1] = 0.0
        elif sc == 6:
            gain_dark[i0:i1] = 0.16
            gain_shim[i0:i1] = 0.08

    # Smooth transitions with fast O(N) 0.6s moving average
    def _fast_ma(arr: np.ndarray, w: int) -> np.ndarray:
        c = np.cumsum(np.insert(arr.astype(np.float64), 0, 0.0))
        res = np.empty_like(arr, dtype=np.float32)
        half = w // 2
        idx = np.arange(len(arr))
        lo = np.maximum(0, idx - half)
        hi = np.minimum(len(arr), idx + half)
        res[:] = ((c[hi] - c[lo]) / np.maximum(1, hi - lo)).astype(np.float32)
        return res

    win = int(0.6 * SR)
    gain_dark = _fast_ma(gain_dark, win)
    gain_shim = _fast_ma(gain_shim, win)
    gain_warm = _fast_ma(gain_warm, win)

    left = d_low * gain_dark + shimmer * gain_shim + warm * gain_warm
    right = np.roll(d_low, 90) * gain_dark + np.roll(shimmer, 2200) * gain_shim + warm * gain_warm

    # Soft fade in & out
    fi = min(n, int(1.5 * SR))
    fo = min(n, int(2.2 * SR))
    left[:fi] *= np.linspace(0, 1, fi)
    right[:fi] *= np.linspace(0, 1, fi)
    left[-fo:] *= np.linspace(1, 0, fo)
    right[-fo:] *= np.linspace(1, 0, fo)

    return np.column_stack([left, right]) * 0.52


async def main() -> None:
    print("1/4 Synthesizing Edge TTS dialogue clips...")
    clip_durations: dict[str, float] = {}
    for b in BEATS:
        speaker = b.get("speaker")
        text = b.get("text", "").strip()
        if not speaker or not text:
            clip_durations[b["id"]] = 0.0
            continue
        cfg = VOICES[speaker]
        mp3_path = CLIPS_DIR / f"{b['id']}.mp3"
        wav_path = CLIPS_DIR / f"{b['id']}.wav"
        if not wav_path.exists():
            await synth_tts(text, cfg["voice"], cfg["rate"], cfg["pitch"], mp3_path)
            dur = convert_with_fx(mp3_path, wav_path, cfg["fx"])
        else:
            dur = ffprobe_duration(wav_path)
        clip_durations[b["id"]] = round(dur, 3)
        print(f"  {b['id']:8s} [{speaker:12s}] {dur:5.2f}s  {text[:55]}")

    print("2/4 Building locked timing manifest...")
    cursor = 0.0
    timeline_beats: list[dict[str, Any]] = []
    scene_spans: dict[int, tuple[float, float]] = {}

    for b in BEATS:
        pb = float(b.get("pause_before", 0.0))
        pa = float(b.get("pause_after", 0.0))
        vd = clip_durations[b["id"]]

        start = round(cursor, 3)
        voice_start = round(start + pb, 3)
        voice_end = round(voice_start + vd, 3)
        end = round(voice_end + pa, 3)
        cursor = end

        sc = int(b["scene"])
        if sc not in scene_spans:
            scene_spans[sc] = (start, end)
        else:
            scene_spans[sc] = (scene_spans[sc][0], end)

        entry = dict(b)
        entry["start"] = start
        entry["voice_start"] = voice_start
        entry["voice_end"] = voice_end
        entry["voice_dur"] = vd
        entry["end"] = end
        entry["dur"] = round(end - start, 3)
        timeline_beats.append(entry)

    total_duration = round(cursor, 3)
    print(f"Total video duration: {total_duration:.2f}s ({total_duration/60:.2f} min)")

    # Save timeline.json
    manifest = {
        "title": "THE LAST PLAYER ONLINE",
        "width": 1280,
        "height": 720,
        "fps": 24,
        "duration": total_duration,
        "scene_spans": {str(k): [round(v[0], 3), round(v[1], 3)] for k, v in scene_spans.items()},
        "beats": timeline_beats,
    }
    (ROOT / "timeline.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("3/4 Mixing voiceover, evolving horror score, and SFX...")
    total_samples = int(math.ceil(total_duration * SR))
    vo_bus = np.zeros((total_samples, 2), dtype=np.float32)
    sfx_bus = np.zeros((total_samples, 2), dtype=np.float32)
    rng = np.random.default_rng(1337)
    sfx_cache: dict[str, np.ndarray] = {}

    for b in timeline_beats:
        if b["voice_dur"] > 0:
            wav = load_wav(CLIPS_DIR / f"{b['id']}.wav")
            i0 = int(b["voice_start"] * SR)
            i1 = min(total_samples, i0 + len(wav))
            vo_bus[i0:i1] += wav[: i1 - i0] * 1.05

        for kind, offset, gain in b.get("sfx", []):
            if kind not in sfx_cache:
                sfx_cache[kind] = make_sfx(kind, rng)
            clip = sfx_cache[kind] * float(gain)
            pos = int((b["start"] + float(offset)) * SR)
            if 0 <= pos < total_samples:
                end = min(total_samples, pos + len(clip))
                sfx_bus[pos:end] += clip[: end - pos]

    bgm_bus = build_horror_bgm(total_duration, scene_spans)

    # Gentle voiceover ducking on BGM so every dialogue word pops cleanly
    vo_env = np.sqrt(np.mean(vo_bus ** 2, axis=1))
    duck_win = int(0.28 * SR)
    _cs = np.cumsum(np.insert(vo_env.astype(np.float64), 0, 0.0))
    _idx = np.arange(len(vo_env))
    _lo = np.maximum(0, _idx - duck_win // 2)
    _hi = np.minimum(len(vo_env), _idx + duck_win // 2)
    vo_smooth = ((_cs[_hi] - _cs[_lo]) / np.maximum(1, _hi - _lo)).astype(np.float32)
    duck_gain = np.clip(1.0 - 5.2 * vo_smooth, 0.36, 1.0)[:, None]

    mix = vo_bus + sfx_bus * 0.68 + bgm_bus * duck_gain
    peak = float(np.max(np.abs(mix))) or 1.0
    if peak > 0.96:
        mix = mix * (0.94 / peak)

    raw_wav = AUDIO_DIR / "_master_raw.wav"
    master_wav = AUDIO_DIR / "master_audio.wav"
    wavfile.write(str(raw_wav), SR, np.clip(mix * 32767, -32768, 32767).astype(np.int16))

    print("4/4 Normalizing master audio to -14 LUFS...")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(raw_wav),
            "-af",
            "loudnorm=I=-14:TP=-1.5:LRA=11",
            "-ar",
            str(SR),
            "-ac",
            "2",
            str(master_wav),
        ],
        check=True,
    )
    raw_wav.unlink(missing_ok=True)
    final_dur = ffprobe_duration(master_wav)
    print(f"Master audio saved: {master_wav} ({final_dur:.2f}s)")


if __name__ == "__main__":
    asyncio.run(main())
