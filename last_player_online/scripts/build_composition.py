"""Build a lint-clean, deterministic 1280x720@24fps HyperFrames composition
for THE LAST PLAYER ONLINE from timeline.json and master_audio.wav.
"""

from __future__ import annotations

import html
import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path("/home/antigravity/badaura67/Aadhil/last_player_online")
COMP_DIR = ROOT / "composition"
ASSETS_DIR = COMP_DIR / "assets"


def _esc(s: str) -> str:
    return html.escape(s, quote=True)


def compute_matrix3d(w: float, h: float, dst_pts: list[tuple[float, float]]) -> str:
    """Solve exact CSS matrix3d homography mapping rectangle (0,0)-(w,h) to dst_pts [TL, TR, BR, BL]."""
    src = [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)]
    A = []
    b = []
    for (x, y), (u, v) in zip(src, dst_pts):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        b.append(v)
    H = np.linalg.solve(np.array(A, dtype=np.float64), np.array(b, dtype=np.float64))
    h11, h12, h13, h21, h22, h23, h31, h32 = H
    # CSS matrix3d is column-major 4x4 embedding the 3x3 homography on x, y, w
    vals = [
        h11, h21, 0.0, h31,
        h12, h22, 0.0, h32,
        0.0, 0.0, 1.0, 0.0,
        h13, h23, 0.0, 1.0,
    ]
    return "matrix3d(" + ",".join(f"{v:.8f}" for v in vals) + ")"


def build_crt_transform() -> str:
    """Map a 320x280 terminal panel directly onto the CRT glass in s3_monitor_closeup.jpg (1280x720)."""
    scale = 1280.0 / 1344.0  # 0.95238
    # Measured from _debug_monitor_grid.jpg (TL, TR, BR, BL)
    dst_pts = [
        (438 * scale, 182 * scale),
        (742 * scale, 214 * scale),
        (742 * scale, 470 * scale),
        (438 * scale, 478 * scale),
    ]
    return compute_matrix3d(320.0, 280.0, dst_pts)


def format_srt_ts(sec: float) -> str:
    ms = int(round(max(0.0, sec) * 1000))
    hh = ms // 3_600_000
    ms %= 3_600_000
    mm = ms // 60_000
    ms %= 60_000
    ss = ms // 1000
    ms %= 1000
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"


def write_srt(beats: list[dict[str, Any]], out_path: Path) -> None:
    lines = []
    idx = 1
    for b in beats:
        txt = (b.get("text") or "").strip()
        spk = b.get("speaker")
        if not txt or not spk or b.get("voice_dur", 0) <= 0:
            continue
        prefix = ""
        if spk in ("alex", "alex_whisper"):
            prefix = "ALEX: "
        elif spk == "caller":
            prefix = "UNKNOWN CALLER: "
        elif spk == "clone":
            prefix = "CLONE: "
        elif spk == "chat_entity":
            prefix = "???: "
        lines.append(f"{idx}\n{format_srt_ts(b['voice_start'])} --> {format_srt_ts(b['voice_end'] + 0.35)}\n{prefix}{txt}\n")
        idx += 1
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    manifest = json.loads((ROOT / "timeline.json").read_text(encoding="utf-8"))
    duration = float(manifest["duration"])
    beats = manifest["beats"]

    # Clean & prepare composition dir
    if COMP_DIR.exists():
        shutil.rmtree(COMP_DIR)
    (ASSETS_DIR / "scenes").mkdir(parents=True, exist_ok=True)

    # Copy required assets
    shutil.copy2(ROOT / "assets" / "gsap.min.js", ASSETS_DIR / "gsap.min.js")
    shutil.copy2(ROOT / "assets" / "Anton-Regular.ttf", ASSETS_DIR / "Anton-Regular.ttf")
    shutil.copy2(ROOT / "assets" / "audio" / "master_audio.wav", ASSETS_DIR / "master_audio.wav")

    used_shots = sorted({b["shot"] for b in beats if b["shot"] != "BLACK"})
    for s in used_shots:
        src = ROOT / "assets" / "scenes" / s
        if not src.exists():
            raise FileNotFoundError(f"Missing scene asset: {src}")
        shutil.copy2(src, ASSETS_DIR / "scenes" / s)

    # Write SRT captions file alongside output
    write_srt(beats, Path("/home/antigravity/badaura67/Aadhil/output/the_last_player_online.srt"))

    # Write hyperframes.json inside composition dir
    hf_cfg = {
        "$schema": "https://hyperframes.heygen.com/schema/hyperframes.json",
        "registry": "https://raw.githubusercontent.com/heygen-com/hyperframes/main/registry",
        "paths": {"blocks": "compositions", "components": "compositions/components", "assets": "assets"},
        "media": {"autoProxy": False},
    }
    (COMP_DIR / "hyperframes.json").write_text(json.dumps(hf_cfg, indent=2), encoding="utf-8")

    crt_matrix = build_crt_transform()

    # Build shot layer DOM nodes (one <img> wrapper per beat with unique id so GSAP seeks cleanly)
    shot_nodes = []
    for i, b in enumerate(beats):
        shot = b["shot"]
        if shot == "BLACK":
            shot_nodes.append(f'<div id="shot_{i}" class="shot-layer shot-black"></div>')
        else:
            extra_cls = " shot-morning" if b.get("morning_mode") else ""
            shot_nodes.append(
                f'<div id="shot_{i}" class="shot-layer{extra_cls}">'
                f'<img src="assets/scenes/{_esc(shot)}" alt="" class="shot-img" id="img_{i}" />'
                f'</div>'
            )

    # Build subtitle DOM nodes
    sub_nodes = []
    for i, b in enumerate(beats):
        txt = (b.get("text") or "").strip()
        spk = b.get("speaker")
        if not txt or not spk or b.get("id") == "s5_06":
            continue
        label = ""
        cls = "spk-narrator"
        if spk in ("alex", "alex_whisper"):
            label = "ALEX"
            cls = "spk-alex"
        elif spk == "caller":
            label = "UNKNOWN CALLER"
            cls = "spk-caller"
        elif spk == "clone":
            label = "CLONE"
            cls = "spk-clone"
        elif spk == "chat_entity":
            label = "???"
            cls = "spk-entity"
        tag_html = f'<span class="sub-tag {cls}">{_esc(label)}</span>' if label else ""
        sub_nodes.append(
            f'<div id="sub_{i}" class="sub-box">{tag_html}<span class="sub-text {cls}-text">{_esc(txt)}</span></div>'
        )

    # Build chapter title DOM nodes
    chapter_nodes = []
    for i, b in enumerate(beats):
        ch = b.get("chapter")
        if not ch:
            continue
        chapter_nodes.append(
            f'<div id="chap_{i}" class="chapter-card">'
            f'<div class="chap-kicker">{_esc(ch[0])}</div>'
            f'<div class="chap-title">{_esc(ch[1])}</div>'
            f'<div class="chap-line"></div>'
            f'</div>'
        )

    # Build safe serialized beats JSON for deterministic inline GSAP timeline
    js_beats = json.dumps(beats, ensure_ascii=False).replace("</", "<\\/")

    index_html = f"""<!doctype html>
<html lang="en" data-resolution="landscape">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=1280, height=720" />
    <title>THE LAST PLAYER ONLINE — Roblox Horror Story</title>
    <script src="assets/gsap.min.js"></script>
    <style>
      @font-face {{
        font-family: "AntonLocal";
        src: url("assets/Anton-Regular.ttf") format("truetype");
        font-weight: 400;
        font-style: normal;
        font-display: block;
      }}
      * {{ box-sizing: border-box; margin: 0; padding: 0; }}
      html, body {{
        width: 1280px;
        height: 720px;
        overflow: hidden;
        background: #020306;
        font-family: "Liberation Sans", "DejaVu Sans", system-ui, sans-serif;
        color: #f4f6fb;
      }}
      #root {{
        position: relative;
        width: 1280px;
        height: 720px;
        overflow: hidden;
        background: #020306;
      }}

      /* ── Base camera & shot stack ─────────────────────────────────── */
      #stage {{
        position: absolute;
        inset: 0;
        overflow: hidden;
        background: #020306;
      }}
      .shot-layer {{
        position: absolute;
        inset: 0;
        opacity: 0;
        overflow: hidden;
        will-change: opacity, transform;
      }}
      .shot-black {{
        background: #000000;
      }}
      .shot-img {{
        width: 100%;
        height: 100%;
        object-fit: cover;
        display: block;
        transform-origin: center center;
        will-change: transform, filter;
      }}
      .shot-morning .shot-img {{
        filter: saturate(1.06) brightness(1.03);
      }}

      /* ── Atmospheric overlays ─────────────────────────────────────── */
      #fog-layer {{
        position: absolute;
        inset: -40px;
        pointer-events: none;
        opacity: 0.28;
        background:
          radial-gradient(ellipse 65% 42% at 22% 76%, rgba(165, 200, 225, 0.30), transparent 72%),
          radial-gradient(ellipse 58% 36% at 78% 68%, rgba(130, 175, 205, 0.24), transparent 70%);
      }}
      #scanlines {{
        position: absolute;
        inset: 0;
        pointer-events: none;
        opacity: 0.14;
        background: repeating-linear-gradient(
          0deg,
          rgba(0, 0, 0, 0.32) 0px,
          rgba(0, 0, 0, 0.32) 1px,
          transparent 1px,
          transparent 3px
        );
      }}
      #flicker-layer {{
        position: absolute;
        inset: 0;
        background: #020508;
        opacity: 0;
        pointer-events: none;
      }}
      #flash-red {{
        position: absolute;
        inset: 0;
        background: radial-gradient(circle at center, rgba(255, 35, 50, 0.55), rgba(140, 0, 15, 0.85));
        opacity: 0;
        pointer-events: none;
      }}
      #flash-white {{
        position: absolute;
        inset: 0;
        background: #ffffff;
        opacity: 0;
        pointer-events: none;
      }}
      #glitch-bars {{
        position: absolute;
        inset: 0;
        pointer-events: none;
        opacity: 0;
        overflow: hidden;
      }}
      .gbar {{
        position: absolute;
        left: 0;
        width: 100%;
        mix-blend-mode: screen;
      }}
      #vignette-dark {{
        position: absolute;
        inset: 0;
        pointer-events: none;
        background: radial-gradient(ellipse at center, transparent 48%, rgba(0, 0, 0, 0.72) 100%);
      }}
      #vignette-red {{
        position: absolute;
        inset: 0;
        pointer-events: none;
        opacity: 0;
        background: radial-gradient(ellipse at center, transparent 42%, rgba(190, 12, 24, 0.68) 100%);
      }}
      /* Cinematic subtle letterbox bars */
      .letterbox {{
        position: absolute;
        left: 0;
        width: 100%;
        height: 36px;
        background: #000000;
        z-index: 40;
      }}
      #lb-top {{ top: 0; }}
      #lb-bot {{ bottom: 0; }}

      /* ── Top-left timestamp HUD ───────────────────────────────────── */
      #hud-time {{
        position: absolute;
        top: 50px;
        left: 26px;
        display: flex;
        align-items: center;
        gap: 9px;
        padding: 6px 14px;
        background: rgba(8, 12, 20, 0.72);
        border: 1px solid rgba(160, 200, 235, 0.25);
        border-radius: 6px;
        font-family: "Liberation Mono", "DejaVu Sans Mono", monospace;
        font-size: 13px;
        letter-spacing: 0.08em;
        color: #cfe6ff;
        opacity: 0;
        z-index: 25;
      }}
      #hud-dot {{
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #ff3b47;
        box-shadow: 0 0 10px rgba(255, 59, 71, 0.9);
      }}

      /* ── Roblox-style Chat UI (top-left below timestamp) ──────────── */
      #roblox-chat {{
        position: absolute;
        top: 94px;
        left: 26px;
        width: 390px;
        background: rgba(15, 18, 24, 0.76);
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 8px;
        overflow: hidden;
        opacity: 0;
        z-index: 28;
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.55);
      }}
      .rchat-head {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 6px 12px;
        background: rgba(255, 255, 255, 0.08);
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.05em;
        color: #d6dde8;
        border-bottom: 1px solid rgba(255, 255, 255, 0.08);
      }}
      .rchat-body {{
        padding: 10px 12px;
        display: flex;
        flex-direction: column;
        gap: 8px;
      }}
      .chat-line {{
        font-size: 15px;
        line-height: 1.35;
        opacity: 0;
        transform: translateX(-10px);
        text-shadow: 0 1px 4px rgba(0, 0, 0, 0.9);
      }}
      .chat-sender-creep {{ color: #ff6e7a; font-weight: 700; }}
      .chat-sender-alex {{ color: #67c4ff; font-weight: 700; }}
      .chat-sender-danger {{ color: #ff2e43; font-weight: 800; }}
      .chat-msg-danger {{
        color: #ff4558;
        font-weight: 800;
        letter-spacing: 0.04em;
        text-shadow: 0 0 10px rgba(255, 40, 60, 0.7);
      }}

      /* ── Final center-lower twist chat popup ──────────────────────── */
      #final-chat-banner {{
        position: absolute;
        left: 50%;
        bottom: 162px;
        transform: translateX(-50%) scale(0.92);
        background: rgba(14, 4, 8, 0.88);
        border: 2px solid #ff2e43;
        border-radius: 10px;
        padding: 14px 28px;
        font-size: 26px;
        font-weight: 800;
        letter-spacing: 0.03em;
        color: #ffffff;
        box-shadow: 0 0 36px rgba(255, 30, 50, 0.55);
        opacity: 0;
        z-index: 32;
        white-space: nowrap;
      }}
      #final-chat-banner .fc-user {{
        color: #ff3e52;
        margin-right: 10px;
      }}

      /* ── Incoming / Active Phone Call UI (right side) ─────────────── */
      #phone-ui {{
        position: absolute;
        top: 120px;
        right: 48px;
        width: 268px;
        padding: 20px 18px 22px;
        background: linear-gradient(180deg, rgba(16, 22, 32, 0.94), rgba(8, 10, 16, 0.96));
        border: 2px solid rgba(110, 220, 185, 0.38);
        border-radius: 26px;
        box-shadow: 0 18px 48px rgba(0, 0, 0, 0.72), 0 0 28px rgba(0, 200, 150, 0.22);
        text-align: center;
        opacity: 0;
        z-index: 29;
      }}
      .phone-notch {{
        width: 72px;
        height: 6px;
        border-radius: 99px;
        background: rgba(255, 255, 255, 0.2);
        margin: 0 auto 18px;
      }}
      .phone-avatar {{
        width: 68px;
        height: 68px;
        border-radius: 50%;
        margin: 0 auto 12px;
        background: radial-gradient(circle, #381822, #12060a);
        border: 2px solid #ff3e52;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 30px;
        font-weight: 900;
        color: #ff4e60;
        box-shadow: 0 0 22px rgba(255, 45, 65, 0.45);
      }}
      .phone-status {{
        font-size: 11px;
        letter-spacing: 0.16em;
        color: #8ee8ca;
        font-weight: 700;
        text-transform: uppercase;
        margin-bottom: 5px;
      }}
      .phone-name {{
        font-size: 20px;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 4px;
      }}
      .phone-num {{
        font-family: "Liberation Mono", monospace;
        font-size: 12px;
        color: #93a3b8;
        margin-bottom: 18px;
      }}
      .phone-wave {{
        display: flex;
        justify-content: center;
        align-items: center;
        gap: 5px;
        height: 28px;
        margin-bottom: 16px;
      }}
      .pbar {{
        width: 4px;
        height: 10px;
        border-radius: 4px;
        background: #ff4458;
      }}
      .phone-btns {{
        display: flex;
        justify-content: space-around;
        padding: 0 18px;
      }}
      .pbtn {{
        width: 46px;
        height: 46px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 18px;
        font-weight: 900;
        color: #fff;
      }}
      .pbtn-red {{ background: #e62e42; }}
      .pbtn-green {{ background: #1cb869; }}

      /* ── CRT Perspective Terminal Screen Overlay (Scene 3) ────────── */
      #crt-screen {{
        position: absolute;
        left: 0;
        top: 0;
        width: 320px;
        height: 280px;
        transform-origin: 0 0;
        transform: {crt_matrix};
        padding: 28px 22px;
        font-family: "Liberation Mono", "DejaVu Sans Mono", monospace;
        color: #5effa8;
        text-shadow: 0 0 10px rgba(70, 255, 160, 0.78);
        opacity: 0;
        z-index: 24;
        background: radial-gradient(ellipse at center, rgba(16, 48, 36, 0.36), rgba(4, 16, 12, 0.62));
        border-radius: 16px;
      }}
      .crt-hdr {{
        font-size: 13px;
        letter-spacing: 0.12em;
        color: #8fffc8;
        opacity: 0.85;
        margin-bottom: 8px;
      }}
      .crt-sep {{
        height: 1px;
        background: rgba(94, 255, 168, 0.45);
        margin-bottom: 20px;
      }}
      .crt-line {{
        font-size: 19px;
        font-weight: 700;
        line-height: 1.75;
        opacity: 0;
      }}
      .crt-danger {{
        color: #ff3b4f;
        font-size: 24px;
        margin-top: 12px;
        text-shadow: 0 0 14px rgba(255, 45, 70, 0.92);
      }}
      .crt-cursor {{
        display: inline-block;
        width: 10px;
        height: 18px;
        background: #5effa8;
        vertical-align: middle;
        margin-left: 6px;
      }}

      /* ── Roblox Player List UI (Scene 5 Twist, top-right) ─────────── */
      #player-list {{
        position: absolute;
        top: 52px;
        right: 32px;
        width: 266px;
        background: rgba(16, 19, 25, 0.86);
        border: 1px solid rgba(255, 255, 255, 0.18);
        border-radius: 8px;
        overflow: hidden;
        opacity: 0;
        z-index: 30;
        box-shadow: 0 16px 42px rgba(0, 0, 0, 0.65);
      }}
      .pl-header {{
        display: flex;
        justify-content: space-between;
        padding: 9px 14px;
        background: rgba(255, 255, 255, 0.09);
        font-size: 13px;
        font-weight: 700;
        letter-spacing: 0.05em;
        color: #e6ecf5;
        border-bottom: 1px solid rgba(255, 255, 255, 0.12);
      }}
      .pl-row {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 12px 14px;
        font-size: 17px;
        font-weight: 700;
        color: #f4f7fb;
        border-bottom: 1px solid rgba(255, 255, 255, 0.06);
      }}
      .pl-left {{
        display: flex;
        align-items: center;
        gap: 10px;
      }}
      .pl-dot {{
        width: 10px;
        height: 10px;
        border-radius: 50%;
        background: #2bd965;
        box-shadow: 0 0 8px rgba(43, 217, 101, 0.8);
      }}
      #pl-row-2 {{
        opacity: 0;
        background: rgba(180, 16, 32, 0.25);
        color: #ffccd2;
      }}
      #pl-row-2 .pl-dot {{
        background: #ff2e43;
        box-shadow: 0 0 12px rgba(255, 46, 67, 1);
      }}
      .pl-badge {{
        font-family: "Liberation Mono", monospace;
        font-size: 11px;
        padding: 2px 7px;
        border-radius: 4px;
        background: rgba(255, 255, 255, 0.1);
        color: #c2d0e2;
      }}
      .pl-badge-red {{
        background: rgba(255, 38, 58, 0.35);
        color: #ff99a4;
      }}

      /* ── Cold Open Title Card ─────────────────────────────────────── */
      #title-card {{
        position: absolute;
        inset: 0;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        opacity: 0;
        z-index: 33;
        background: radial-gradient(ellipse at center, rgba(2, 6, 12, 0.36), rgba(0, 0, 0, 0.65));
      }}
      .tc-kicker {{
        font-family: "Liberation Mono", monospace;
        font-size: 15px;
        letter-spacing: 0.38em;
        color: #88b8d8;
        margin-bottom: 14px;
        text-transform: uppercase;
      }}
      .tc-main {{
        font-family: "AntonLocal", "Liberation Sans", sans-serif;
        font-size: 76px;
        letter-spacing: 0.06em;
        line-height: 1.02;
        color: #ffffff;
        text-shadow:
          -3px 0 0 rgba(0, 220, 255, 0.55),
          3px 0 0 rgba(255, 38, 65, 0.55),
          0 12px 40px rgba(0, 0, 0, 0.9);
      }}
      .tc-sub {{
        margin-top: 16px;
        font-size: 16px;
        letter-spacing: 0.30em;
        color: #d6e2ef;
        text-transform: uppercase;
        opacity: 0.85;
      }}

      /* ── Chapter Title Cards (Scene 1–5) ──────────────────────────── */
      .chapter-card {{
        position: absolute;
        inset: 0;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        background: rgba(0, 0, 0, 0.48);
        opacity: 0;
        z-index: 31;
      }}
      .chap-kicker {{
        font-family: "Liberation Mono", monospace;
        font-size: 15px;
        letter-spacing: 0.36em;
        color: #ff4e60;
        margin-bottom: 10px;
      }}
      .chap-title {{
        font-family: "AntonLocal", "Liberation Sans", sans-serif;
        font-size: 56px;
        letter-spacing: 0.08em;
        color: #ffffff;
        text-shadow: 0 8px 32px rgba(0, 0, 0, 0.95);
      }}
      .chap-line {{
        width: 140px;
        height: 2px;
        margin-top: 14px;
        background: linear-gradient(90deg, transparent, #ff3e52, transparent);
      }}

      /* ── Subtitles Bar (bottom safe zone above letterbox) ─────────── */
      #sub-layer {{
        position: absolute;
        left: 0;
        right: 0;
        bottom: 52px;
        display: flex;
        justify-content: center;
        pointer-events: none;
        z-index: 35;
      }}
      .sub-box {{
        position: absolute;
        bottom: 0;
        max-width: 1020px;
        padding: 10px 22px;
        background: rgba(6, 9, 14, 0.78);
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 8px;
        text-align: center;
        font-size: 23px;
        line-height: 1.35;
        opacity: 0;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.65);
      }}
      .sub-tag {{
        display: inline-block;
        font-family: "Liberation Mono", monospace;
        font-size: 14px;
        font-weight: 700;
        letter-spacing: 0.1em;
        padding: 2px 9px;
        border-radius: 4px;
        margin-right: 11px;
        vertical-align: middle;
      }}
      .spk-alex {{ background: rgba(60, 165, 255, 0.25); color: #7ed0ff; border: 1px solid rgba(100, 190, 255, 0.45); }}
      .spk-caller {{ background: rgba(255, 160, 50, 0.24); color: #ffc16b; border: 1px solid rgba(255, 175, 70, 0.45); }}
      .spk-clone {{ background: rgba(0, 220, 235, 0.22); color: #7ff8ff; border: 1px solid rgba(70, 240, 250, 0.45); }}
      .spk-entity {{ background: rgba(255, 42, 65, 0.30); color: #ff7e8b; border: 1px solid rgba(255, 55, 78, 0.6); }}
      .sub-text {{ color: #f4f7fb; font-weight: 600; }}
      .spk-entity-text {{ color: #ff4a5c; font-weight: 800; letter-spacing: 0.04em; }}
      .spk-clone-text {{ color: #b8f9ff; font-weight: 700; }}
      .spk-caller-text {{ color: #ffe2b3; font-weight: 700; }}

      /* ── End Card (TO BE CONTINUED...) ────────────────────────────── */
      #end-card {{
        position: absolute;
        inset: 0;
        background: #000000;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        opacity: 0;
        z-index: 38;
      }}
      .ec-title {{
        font-family: "AntonLocal", "Liberation Sans", sans-serif;
        font-size: 68px;
        letter-spacing: 0.14em;
        color: #f8f9fc;
        text-shadow:
          -2px 0 0 rgba(0, 220, 255, 0.45),
          2px 0 0 rgba(255, 38, 65, 0.55);
      }}
      .ec-sub {{
        margin-top: 22px;
        font-family: "Liberation Mono", monospace;
        font-size: 16px;
        letter-spacing: 0.34em;
        color: #ff4b5e;
        text-transform: uppercase;
      }}
      .ec-line {{
        width: 220px;
        height: 2px;
        background: linear-gradient(90deg, transparent, #ff2e43, transparent);
        margin-top: 20px;
      }}
    </style>
  </head>
  <body>
    <div
      id="root"
      data-composition-id="main"
      data-start="0"
      data-duration="{duration:.3f}"
      data-width="1280"
      data-height="720"
    >
      <audio
        id="master-audio"
        src="assets/master_audio.wav"
        data-start="0"
        data-duration="{duration:.3f}"
        data-track-index="0"
      ></audio>

      <div id="stage">
        {"".join(shot_nodes)}
      </div>

      <!-- Atmospheric VFX layers -->
      <div id="fog-layer"></div>
      <div id="flicker-layer"></div>
      <div id="scanlines"></div>
      <div id="glitch-bars">
        <div class="gbar" style="top:14%;height:18px;background:rgba(0,245,255,0.45);"></div>
        <div class="gbar" style="top:38%;height:12px;background:rgba(255,30,55,0.58);"></div>
        <div class="gbar" style="top:61%;height:26px;background:rgba(0,220,255,0.42);"></div>
        <div class="gbar" style="top:82%;height:14px;background:rgba(255,40,65,0.52);"></div>
      </div>
      <div id="vignette-dark"></div>
      <div id="vignette-red"></div>
      <div id="flash-red"></div>
      <div id="flash-white"></div>

      <!-- CRT perspective terminal text mapped onto s3_monitor_closeup.jpg -->
      <div id="crt-screen">
        <div class="crt-hdr">SYS.MONITOR // B3-LAB</div>
        <div class="crt-sep"></div>
        <div id="crt-l1" class="crt-line">&gt; PLAYER JOINED: Alex</div>
        <div id="crt-l2" class="crt-line">&gt; LOCATION: Basement</div>
        <div id="crt-l3" class="crt-line crt-danger">&gt; STATUS: TRAPPED<span class="crt-cursor"></span></div>
      </div>

      <!-- Top-left Timestamp HUD -->
      <div id="hud-time">
        <div id="hud-dot"></div>
        <span id="hud-time-text">11:47 PM • SERVER: BLOXTOWN_04</span>
      </div>

      <!-- Roblox Chat Box -->
      <div id="roblox-chat">
        <div class="rchat-head">
          <span>Roblox Chat</span>
          <span style="opacity:0.6;">/</span>
        </div>
        <div class="rchat-body">
          <div id="chat-c1" class="chat-line"><span class="chat-sender-creep">???</span> : Don't go near the hospital.</div>
          <div id="chat-c2" class="chat-line"><span class="chat-sender-alex">Alex</span> : Who's even online?</div>
          <div id="chat-c3" class="chat-line"><span class="chat-sender-danger">???</span> : <span class="chat-msg-danger">I'M NOT A PLAYER.</span></div>
        </div>
      </div>

      <!-- Incoming Phone Call UI (Scene 2) -->
      <div id="phone-ui">
        <div class="phone-notch"></div>
        <div class="phone-avatar">?</div>
        <div id="phone-status" class="phone-status">INCOMING CALL</div>
        <div class="phone-name">Unknown Caller</div>
        <div class="phone-num">NO CALLER ID</div>
        <div class="phone-wave">
          <div class="pbar" id="pb1"></div>
          <div class="pbar" id="pb2"></div>
          <div class="pbar" id="pb3"></div>
          <div class="pbar" id="pb4"></div>
          <div class="pbar" id="pb5"></div>
          <div class="pbar" id="pb6"></div>
        </div>
        <div class="phone-btns">
          <div class="pbtn pbtn-red">✕</div>
          <div class="pbtn pbtn-green">✆</div>
        </div>
      </div>

      <!-- Roblox Player List UI (Scene 5 Twist) -->
      <div id="player-list">
        <div class="pl-header">
          <span>Players</span>
          <span id="pl-count">1 / 12</span>
        </div>
        <div class="pl-row" id="pl-row-1">
          <div class="pl-left"><div class="pl-dot"></div><span>Alex</span></div>
          <span class="pl-badge">ONLINE</span>
        </div>
        <div class="pl-row" id="pl-row-2">
          <div class="pl-left"><div class="pl-dot"></div><span>Alex</span></div>
          <span class="pl-badge pl-badge-red">ONLINE?</span>
        </div>
      </div>

      <!-- Final Twist Banner -->
      <div id="final-chat-banner">
        <span class="fc-user">Alex:</span>Now it's your turn to stay.
      </div>

      <!-- Cold Open Title Card -->
      <div id="title-card">
        <div class="tc-kicker">11:47 PM • SERVER BLOXTOWN_04</div>
        <div class="tc-main">THE LAST PLAYER<br />ONLINE</div>
        <div class="tc-sub">A Roblox Horror Story</div>
      </div>

      <!-- Chapter Cards -->
      {"".join(chapter_nodes)}

      <!-- Subtitles -->
      <div id="sub-layer">
        {"".join(sub_nodes)}
      </div>

      <!-- End Card -->
      <div id="end-card">
        <div class="ec-title">TO BE CONTINUED...</div>
        <div class="ec-line"></div>
        <div class="ec-sub">EPISODE 2 — COMING SOON</div>
      </div>

      <!-- Letterbox -->
      <div id="lb-top" class="letterbox"></div>
      <div id="lb-bot" class="letterbox"></div>
    </div>

    <script>
      const BEATS = {js_beats};
      const D = {duration:.3f};
      const tl = gsap.timeline({{ paused: true }});

      // Ambient drifting fog across entire video
      tl.fromTo("#fog-layer", {{ x: -26, y: 0 }}, {{ x: 26, y: -12, duration: D * 0.5, ease: "sine.inOut" }}, 0);
      tl.to("#fog-layer", {{ x: -18, y: 6, duration: D * 0.5, ease: "sine.inOut" }}, D * 0.5);

      // Subtle blinking HUD recording dot
      for (let t = 0; t < D; t += 1.4) {{
        tl.to("#hud-dot", {{ opacity: 0.25, duration: 0.5, ease: "sine.inOut" }}, t);
        tl.to("#hud-dot", {{ opacity: 1.0, duration: 0.5, ease: "sine.inOut" }}, t + 0.7);
      }}

      // Track HUD text updates via deterministic visibility swaps (100% seek-safe)
      // HUD states mapped cleanly by scene transitions
      const hudText = document.getElementById("hud-time-text");
      const phoneStatus = document.getElementById("phone-status");
      const plCount = document.getElementById("pl-count");

      // Note: HyperFrames scrubs sequentially; also attach onUpdate sync for arbitrary random seeks
      const HUD_MARKS = BEATS.filter(b => b.timestamp_hud).map(b => [b.start, b.timestamp_hud]);
      const PHONE_MARKS = [];
      const PL_MARKS = [];
      BEATS.forEach(b => {{
        if (b.phone_ring) PHONE_MARKS.push([b.start, "INCOMING CALL"]);
        if (b.phone_active) PHONE_MARKS.push([b.start, "CONNECTED • REC"]);
        if (b.player_list_stage === 1) PL_MARKS.push([b.start, "1 / 12"]);
        if (b.player_list_stage === 2) PL_MARKS.push([b.start + 0.1, "2 / 12"]);
      }});
      function syncLabels(t) {{
        let ht = HUD_MARKS.length ? HUD_MARKS[0][1] : "";
        for (const [mt, val] of HUD_MARKS) if (t >= mt) ht = val;
        if (hudText.textContent !== ht) hudText.textContent = ht;
        let ps = "INCOMING CALL";
        for (const [mt, val] of PHONE_MARKS) if (t >= mt) ps = val;
        if (phoneStatus.textContent !== ps) phoneStatus.textContent = ps;
        let pc = "1 / 12";
        for (const [mt, val] of PL_MARKS) if (t >= mt) pc = val;
        if (plCount.textContent !== pc) plCount.textContent = pc;
      }}
      tl.eventCallback("onUpdate", () => syncLabels(tl.time()));

      BEATS.forEach((b, i) => {{
        const shotEl = "#shot_" + i;
        const imgEl = "#img_" + i;
        const t0 = b.start;
        const t1 = b.end;
        const dur = Math.max(0.4, b.dur);
        const fade = b.scene === 6 ? 0.12 : 0.45;

        // 1. Show shot with smooth crossfade
        if (i === 0) {{
          tl.set(shotEl, {{ opacity: 1 }}, 0);
        }} else {{
          tl.fromTo(shotEl, {{ opacity: 0 }}, {{ opacity: 1, duration: fade, ease: "power1.inOut", immediateRender: false }}, t0);
        }}
        // Keep previous shot underneath during fade, hide right after
        if (i < BEATS.length - 1) {{
          tl.set(shotEl, {{ opacity: 0 }}, t1 + 0.5);
        }}

        // 2. Smooth cinematic camera motion
        if (b.shot !== "BLACK") {{
          const cam = b.camera || "slow_push";
          if (cam === "slow_push") {{
            tl.fromTo(imgEl, {{ scale: 1.00, x: 0, y: 0, rotation: 0 }}, {{ scale: 1.08, x: -6, y: -4, duration: dur + 0.5, ease: "sine.inOut", immediateRender: false }}, t0);
          }} else if (cam === "slow_pull_out") {{
            tl.fromTo(imgEl, {{ scale: 1.11, x: 8, y: 0 }}, {{ scale: 1.01, x: -4, y: 2, duration: dur + 0.5, ease: "sine.inOut", immediateRender: false }}, t0);
          }} else if (cam === "mystery_pan_right") {{
            tl.fromTo(imgEl, {{ scale: 1.08, x: -24, y: 0 }}, {{ scale: 1.08, x: 24, y: 0, duration: dur + 0.5, ease: "sine.inOut", immediateRender: false }}, t0);
          }} else if (cam === "mystery_pan_left") {{
            tl.fromTo(imgEl, {{ scale: 1.09, x: 26, y: -4 }}, {{ scale: 1.09, x: -26, y: 4, duration: dur + 0.5, ease: "sine.inOut", immediateRender: false }}, t0);
          }} else if (cam === "track_push") {{
            tl.fromTo(imgEl, {{ scale: 1.02, y: 8 }}, {{ scale: 1.12, y: -8, duration: dur + 0.5, ease: "power1.inOut", immediateRender: false }}, t0);
          }} else if (cam === "corridor_creep") {{
            tl.fromTo(imgEl, {{ scale: 1.01, y: 0 }}, {{ scale: 1.15, y: -6, duration: dur + 0.5, ease: "sine.in", immediateRender: false }}, t0);
          }} else if (cam === "zoom_in_tense") {{
            tl.fromTo(imgEl, {{ scale: 1.03, x: 0 }}, {{ scale: 1.16, x: 0, duration: dur + 0.4, ease: "power1.in", immediateRender: false }}, t0);
          }} else if (cam === "dramatic_zoom") {{
            tl.fromTo(imgEl, {{ scale: 1.02, rotation: 0 }}, {{ scale: 1.24, rotation: -0.6, duration: Math.min(2.2, dur), ease: "power3.out", immediateRender: false }}, t0);
          }} else if (cam === "impact_shake") {{
            tl.set(imgEl, {{ scale: 1.12 }}, t0);
            for (let k = 0; k < 14; k++) {{
              const mag = (14 - k) * 1.4;
              const dx = (k % 2 === 0 ? 1 : -1) * mag;
              const dy = (k % 3 === 0 ? -1 : 1) * mag * 0.65;
              tl.to(imgEl, {{ x: dx, y: dy, duration: 0.045, ease: "none" }}, t0 + k * 0.045);
            }}
            tl.to(imgEl, {{ x: 0, y: 0, scale: 1.05, duration: 0.6, ease: "power2.out" }}, t0 + 0.68);
          }} else if (cam === "shake_subtle") {{
            tl.set(imgEl, {{ scale: 1.06 }}, t0);
            for (let k = 0; k < 12; k++) {{
              tl.to(imgEl, {{ x: (k % 2 ? 4 : -4), y: (k % 3 ? 2 : -2), duration: 0.08, ease: "none" }}, t0 + 0.2 + k * 0.08);
            }}
            tl.to(imgEl, {{ x: 0, y: 0, duration: 0.3 }}, t0 + 1.2);
          }} else if (cam === "dutch_shake") {{
            tl.fromTo(imgEl, {{ scale: 1.08, rotation: -2.2 }}, {{ scale: 1.15, rotation: 1.8, duration: dur, ease: "power2.inOut", immediateRender: false }}, t0);
          }} else if (cam === "glitch_violent") {{
            tl.set(imgEl, {{ scale: 1.08 }}, t0);
            const steps = Math.min(28, Math.floor(dur / 0.14));
            for (let k = 0; k < steps; k++) {{
              const sx = (Math.sin(k * 7.3) * 16);
              const sy = (Math.cos(k * 5.1) * 7);
              const rt = (Math.sin(k * 3.7) * 1.4);
              tl.to(imgEl, {{ x: sx, y: sy, rotation: rt, scale: 1.08 + (k % 4 === 0 ? 0.08 : 0.0), duration: 0.08, ease: "none" }}, t0 + k * 0.14);
            }}
          }} else if (cam === "static_hold") {{
            tl.set(imgEl, {{ scale: 1.0, x: 0, y: 0, rotation: 0 }}, t0);
          }}
        }}

        // 3. Cold open title card
        if (b.title_card && i === 0) {{
          tl.fromTo("#title-card", {{ opacity: 0, scale: 0.94 }}, {{ opacity: 1, scale: 1.0, duration: 1.1, ease: "power2.out" }}, t0 + 0.3);
        }}
        if (b.title_card && i === 1) {{
          tl.to("#title-card", {{ opacity: 0, scale: 1.06, duration: 0.9, ease: "power2.in" }}, t1 - 1.1);
        }}

        // 4. Chapter card (brief crisp fade)
        if (b.chapter) {{
          const cEl = "#chap_" + i;
          tl.fromTo(cEl, {{ opacity: 0, scale: 0.96 }}, {{ opacity: 1, scale: 1, duration: 0.55, ease: "power2.out", immediateRender: false }}, t0);
          tl.to(cEl, {{ opacity: 0, duration: 0.55, ease: "power2.in" }}, t0 + 2.35);
        }}

        // 5. Timestamp HUD
        if (b.timestamp_hud) {{
          tl.set("#hud-time", {{ opacity: 1 }}, t0);
        }}
        if (b.scene === 6) {{
          tl.set("#hud-time", {{ opacity: 0 }}, t0);
        }}

        // 6. Flickering fluorescent lights (Scene 2 corridor)
        if (b.flicker) {{
          const marks = [0.6, 1.4, 2.7, 3.6, 4.9];
          marks.forEach((m) => {{
            if (m < dur - 0.3) {{
              tl.to("#flicker-layer", {{ opacity: 0.42, duration: 0.05 }}, t0 + m);
              tl.to("#flicker-layer", {{ opacity: 0.0, duration: 0.08 }}, t0 + m + 0.07);
              tl.to("#flicker-layer", {{ opacity: 0.28, duration: 0.04 }}, t0 + m + 0.16);
              tl.to("#flicker-layer", {{ opacity: 0.0, duration: 0.10 }}, t0 + m + 0.22);
            }}
          }});
        }}

        // 7. Red horror edge pulse & flash
        if (b.red_edge) {{
          tl.fromTo("#vignette-red", {{ opacity: 0 }}, {{ opacity: 0.85, duration: 0.5, ease: "power2.out", immediateRender: false }}, t0);
          tl.to("#vignette-red", {{ opacity: 0.35, duration: 0.8, ease: "sine.inOut" }}, t0 + Math.min(1.4, dur * 0.5));
          tl.to("#vignette-red", {{ opacity: 0, duration: 0.4 }}, t1);
        }}
        if (b.flash_red) {{
          tl.fromTo("#flash-red", {{ opacity: 0.9 }}, {{ opacity: 0, duration: 0.65, ease: "power2.out", immediateRender: false }}, t0 + 0.04);
        }}

        // 8. Glitch pulse / heavy tearing bars
        if (b.glitch_pulse) {{
          tl.set("#glitch-bars", {{ opacity: 0.85 }}, t0);
          tl.to("#glitch-bars", {{ x: -20, duration: 0.06 }}, t0 + 0.04);
          tl.to("#glitch-bars", {{ x: 24, duration: 0.06 }}, t0 + 0.10);
          tl.to("#glitch-bars", {{ x: -12, duration: 0.06 }}, t0 + 0.16);
          tl.set("#glitch-bars", {{ opacity: 0, x: 0 }}, t0 + 0.28);
        }}
        if (b.glitch_heavy) {{
          const count = Math.min(16, Math.floor(dur / 0.22));
          for (let g = 0; g < count; g++) {{
            const gt = t0 + g * 0.22;
            tl.set("#glitch-bars", {{ opacity: (g % 2 === 0 ? 0.9 : 0.35), x: (g % 3 === 0 ? 22 : -18) }}, gt);
          }}
          tl.set("#glitch-bars", {{ opacity: 0, x: 0 }}, t1 - 0.1);
        }}

        // 9. Roblox Chat Box events (Scene 1)
        if (b.chat_event && b.chat_event.id !== "c_final") {{
          const cid = "#chat-" + b.chat_event.id;
          const delay = b.chat_event.id === "c1" ? 4.55 : 0.05;
          tl.set("#roblox-chat", {{ opacity: 1 }}, t0 + delay);
          tl.fromTo(cid, {{ opacity: 0, x: -14 }}, {{ opacity: 1, x: 0, duration: 0.28, ease: "power2.out", immediateRender: false }}, t0 + delay);
        }}
        if (b.id === "s1_07") {{
          tl.to("#roblox-chat", {{ opacity: 0, duration: 0.45 }}, t1 - 0.1);
        }}

        // 10. Incoming Phone Call UI (Scene 2)
        if (b.phone_ring) {{
          tl.fromTo("#phone-ui", {{ opacity: 0, y: 24, scale: 0.92 }}, {{ opacity: 1, y: 0, scale: 1, duration: 0.38, ease: "back.out(1.4)", immediateRender: false }}, t0 + 0.1);
          for (let k = 0; k < 12; k++) {{
            tl.to("#phone-ui", {{ rotation: (k % 2 ? 3.5 : -3.5), duration: 0.09 }}, t0 + 0.45 + k * 0.09);
          }}
          tl.to("#phone-ui", {{ rotation: 0, duration: 0.2 }}, t0 + 1.6);
        }}
        if (b.phone_active) {{
          tl.set("#phone-ui", {{ opacity: 1, rotation: 0 }}, t0);
          ["#pb1","#pb2","#pb3","#pb4","#pb5","#pb6"].forEach((pb, bi) => {{
            const h1 = 10 + (bi % 3) * 8;
            tl.to(pb, {{ height: h1 + 8, duration: 0.22, ease: "sine.inOut", repeat: Math.max(1, Math.floor(dur / 0.44)), yoyo: true }}, t0 + bi * 0.06);
          }});
        }}
        if (b.id === "s2_09") {{
          tl.to("#phone-ui", {{ opacity: 0, y: 20, duration: 0.4 }}, t1 - 0.2);
        }}

        // 11. CRT Perspective Terminal (Scene 3)
        if (b.crt_terminal) {{
          tl.set("#crt-screen", {{ opacity: 1 }}, t0 + 0.2);
          tl.fromTo("#crt-l1", {{ opacity: 0 }}, {{ opacity: 1, duration: 0.18, immediateRender: false }}, t0 + 2.65);
          tl.fromTo("#crt-l2", {{ opacity: 0 }}, {{ opacity: 1, duration: 0.18, immediateRender: false }}, t0 + 3.75);
          tl.fromTo("#crt-l3", {{ opacity: 0, scale: 0.94 }}, {{ opacity: 1, scale: 1.0, duration: 0.16, immediateRender: false }}, t0 + 4.92);
        }}
        if (b.crt_terminal_hold) {{
          tl.set(["#crt-screen", "#crt-l1", "#crt-l2", "#crt-l3"], {{ opacity: 1 }}, t0);
          tl.to("#crt-screen", {{ opacity: 0, duration: 0.2 }}, t1);
        }}

        // 12. Roblox Player List Twist (Scene 5)
        if (b.player_list_stage === 1) {{
          tl.fromTo("#player-list", {{ opacity: 0, x: 30 }}, {{ opacity: 1, x: 0, duration: 0.45, ease: "power2.out", immediateRender: false }}, t0 + 1.8);
        }}
        if (b.player_list_stage === 2) {{
          tl.set("#player-list", {{ opacity: 1, x: 0 }}, t0);
          tl.fromTo("#pl-row-2", {{ opacity: 0, x: 20 }}, {{ opacity: 1, x: 0, duration: 0.22, ease: "power3.out", immediateRender: false }}, t0 + 0.1);
        }}

        // 13. Final twist chat banner
        if (b.chat_event && b.chat_event.id === "c_final") {{
          tl.fromTo("#final-chat-banner", {{ opacity: 0, scale: 0.85 }}, {{ opacity: 1, scale: 1.0, duration: 0.22, ease: "back.out(1.6)", immediateRender: false }}, t0 + 0.05);
          tl.to("#final-chat-banner", {{ opacity: 0, duration: 0.18 }}, t1 - 0.15);
          tl.to("#player-list", {{ opacity: 0, duration: 0.15 }}, t1 - 0.15);
        }}

        // 14. Subtitles synced to exact Edge TTS voice timestamps
        if (b.text && b.speaker && b.voice_dur > 0 && b.id !== "s5_06") {{
          const sEl = "#sub_" + i;
          tl.fromTo(sEl, {{ opacity: 0, y: 10 }}, {{ opacity: 1, y: 0, duration: 0.18, ease: "power2.out", immediateRender: false }}, b.voice_start);
          tl.to(sEl, {{ opacity: 0, y: -4, duration: 0.20, ease: "power1.in" }}, Math.min(t1 - 0.05, b.voice_end + 0.35));
        }}

        // 15. End card: TO BE CONTINUED...
        if (b.end_card) {{
          tl.fromTo("#end-card", {{ opacity: 0 }}, {{ opacity: 1, duration: 0.25, immediateRender: false }}, t0);
          tl.fromTo(".ec-title", {{ opacity: 0, scale: 1.08 }}, {{ opacity: 1, scale: 1.0, duration: 1.4, ease: "power2.out", immediateRender: false }}, t0 + 0.55);
          tl.fromTo([".ec-line", ".ec-sub"], {{ opacity: 0, y: 10 }}, {{ opacity: 1, y: 0, duration: 1.0, ease: "power2.out", immediateRender: false }}, t0 + 1.8);
          tl.to("#end-card", {{ opacity: 0, duration: 1.1, ease: "power1.in" }}, t1 - 1.2);
        }}
      }});

      window.__timelines = window.__timelines || {{}};
      window.__timelines["main"] = tl;
    </script>
  </body>
</html>
"""
    (COMP_DIR / "index.html").write_text(index_html, encoding="utf-8")
    print(f"HyperFrames composition written to {COMP_DIR} ({duration:.2f}s, {len(beats)} beats, {len(used_shots)} shots)")


if __name__ == "__main__":
    main()
