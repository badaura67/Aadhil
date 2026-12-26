"""HyperFrames programmatic HTML/CSS/GSAP composition generator.

Produces a valid, lint-clean, deterministic 1080×1920 HyperFrames project
driven by a seekable paused GSAP timeline registered on `window.__timelines["main"]`.
"""

from __future__ import annotations

import html
import json
import shutil
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def generate_hyperframes_project(
    source_video: str | Path,
    mixed_audio: str | Path,
    edit_plan: dict[str, Any],
    project_dir: str | Path,
    endscreen_override: bool | None = None,
) -> Path:
    """Write a complete self-contained HyperFrames composition project."""
    source_video = Path(source_video)
    mixed_audio = Path(mixed_audio)
    project_dir = Path(project_dir)
    assets_dir = project_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    # Copy media + offline vendor assets inside composition dir so HyperFrames serves cleanly
    shutil.copy2(source_video, assets_dir / "source.mp4")
    shutil.copy2(mixed_audio, assets_dir / "mixed_audio.wav")

    font_src = REPO_ROOT / "assets" / "fonts" / "Anton-Regular.ttf"
    if font_src.exists():
        shutil.copy2(font_src, assets_dir / "Anton-Regular.ttf")

    gsap_src = REPO_ROOT / "assets" / "vendor" / "gsap.min.js"
    if not gsap_src.exists():
        gsap_src = REPO_ROOT / "node_modules" / "gsap" / "dist" / "gsap.min.js"
    if not gsap_src.exists():
        raise RuntimeError("GSAP runtime not found. Run `npm install gsap` in the project root.")
    shutil.copy2(gsap_src, assets_dir / "gsap.min.js")

    duration = float(edit_plan["duration"])
    endscreen = dict(edit_plan.get("endscreen", {}))
    if endscreen_override is not None:
        endscreen["enabled"] = endscreen_override
    show_endscreen = bool(endscreen.get("enabled", False))
    es_start = float(endscreen.get("start", max(0.0, duration - 2.5)))

    # Write hyperframes.json inside project dir
    hf_cfg = {
        "$schema": "https://hyperframes.heygen.com/schema/hyperframes.json",
        "registry": "https://raw.githubusercontent.com/heygen-com/hyperframes/main/registry",
        "paths": {"blocks": "compositions", "components": "compositions/components", "assets": "assets"},
        "media": {"autoProxy": False},
    }
    (project_dir / "hyperframes.json").write_text(json.dumps(hf_cfg, indent=2), encoding="utf-8")

    # Build speed lines SVG polygons deterministically
    import math, random
    rng = random.Random(42)
    speed_polys = []
    cx, cy = 540, 860
    for _ in range(44):
        ang = rng.uniform(0, 2 * math.pi)
        r_in = rng.uniform(360, 560)
        r_out = 1350
        w_ang = rng.uniform(0.012, 0.032)
        p1 = f"{cx + math.cos(ang - w_ang) * r_out:.1f},{cy + math.sin(ang - w_ang) * r_out:.1f}"
        p2 = f"{cx + math.cos(ang + w_ang) * r_out:.1f},{cy + math.sin(ang + w_ang) * r_out:.1f}"
        p3 = f"{cx + math.cos(ang) * r_in:.1f},{cy + math.sin(ang) * r_in:.1f}"
        op = rng.uniform(0.28, 0.62)
        speed_polys.append(f'<polygon points="{p1} {p2} {p3}" fill="rgba(255,255,255,{op:.2f})" />')
    speed_svg = f'<svg viewBox="0 0 1080 1920" width="1080" height="1920" xmlns="http://www.w3.org/2000/svg">{"".join(speed_polys)}</svg>'

    # Serialize edit plan safely for inline JS timeline builder
    plan_json = json.dumps(
        {
            "duration": duration,
            "segments": edit_plan.get("segments", []),
            "caption_chunks": edit_plan.get("caption_chunks", []),
            "camera_cues": edit_plan.get("camera_cues", []),
            "flashes": edit_plan.get("flashes", []),
            "speed_lines": edit_plan.get("speed_lines", []),
            "badges": edit_plan.get("badges", []),
            "meme_callouts": edit_plan.get("meme_callouts", []),
            "endscreen": endscreen if show_endscreen else {"enabled": False},
        },
        ensure_ascii=False,
    ).replace("</", "<\\/")

    # Pre-render badge DOM nodes so HyperFrames tracks them cleanly
    badge_html_parts = []
    for i, b in enumerate(edit_plan.get("badges", [])):
        if show_endscreen and b["start"] >= es_start - 0.1:
            continue
        style_cls = f"badge-{b.get('style', 'danger')}"
        top_px = (118 + int(b.get("slot", 0)) * 96) if b.get("is_checklist") else 190
        badge_html_parts.append(
            f'<div id="badge_{i}" class="badge-wrap" style="top:{top_px}px;">'
            f'<div class="badge-pill {style_cls}">{_esc(b["text"])}</div></div>'
        )

    # Pre-render meme callout DOM nodes
    meme_html_parts = []
    for i, m in enumerate(edit_plan.get("meme_callouts", [])):
        meme_html_parts.append(
            f'<div id="meme_{i}" class="meme-callout meme-{m.get("style", "pop")}">{_esc(m["text"])}</div>'
        )

    # Pre-render caption chunks DOM nodes (mobile safe-zone bottom third)
    cap_html_parts = []
    for ci, ch in enumerate(edit_plan.get("caption_chunks", [])):
        if show_endscreen and ch["start"] >= es_start - 0.08:
            continue
        word_spans = []
        for wi, w in enumerate(ch.get("words", [])):
            cls = f"cap-word cap-{w.get('style', 'normal')}"
            word_spans.append(f'<span id="cw_{ci}_{wi}" class="{cls}">{_esc(w["word"].upper())}</span>')
        cap_html_parts.append(
            f'<div id="cap_{ci}" class="cap-chunk">{"".join(word_spans)}</div>'
        )

    # Flash layers DOM
    flash_html_parts = []
    for fi, fl in enumerate(edit_plan.get("flashes", [])):
        flash_html_parts.append(
            f'<div id="flash_{fi}" class="flash-layer" style="background:{_esc(fl["color"])};"></div>'
        )

    endscreen_html = ""
    if show_endscreen:
        endscreen_html = f"""
      <div id="endscreen" class="endscreen-layer">
        <div class="es-backdrop"></div>
        <div id="es-title" class="es-title">{_esc(endscreen.get("title", "PART 2?"))}</div>
        <div id="es-emoji" class="es-emoji">{_esc(endscreen.get("emoji", "👀"))}</div>
        <div id="es-cta" class="es-cta">{_esc(endscreen.get("cta", "COMMENT BELOW!"))}</div>
        <div id="es-sub" class="es-sub">{_esc(endscreen.get("sub", "LIKE FOR PART 2"))}</div>
      </div>"""

    index_html = f"""<!doctype html>
<html lang="en" data-resolution="portrait">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=1080, height=1920" />
    <title>BloxTown HyperFrames Short</title>
    <script src="assets/gsap.min.js"></script>
    <style>
      @font-face {{
        font-family: "AntonLocal";
        src: url("assets/Anton-Regular.ttf") format("truetype");
        font-weight: 400 900;
        font-style: normal;
        font-display: block;
      }}
      * {{
        margin: 0;
        padding: 0;
        box-sizing: border-box;
      }}
      html, body {{
        width: 1080px;
        height: 1920px;
        overflow: hidden;
        background: #08080c;
        font-family: "AntonLocal", sans-serif;
      }}
      #root {{
        position: relative;
        width: 1080px;
        height: 1920px;
        overflow: hidden;
        background: #000;
      }}
      #camera-rig {{
        position: absolute;
        inset: 0;
        width: 1080px;
        height: 1920px;
        transform-origin: 50% 46%;
        will-change: transform, filter;
      }}
      #footage {{
        width: 1080px;
        height: 1920px;
        object-fit: cover;
        display: block;
      }}
      #vignette-dark {{
        position: absolute;
        inset: 0;
        pointer-events: none;
        background: radial-gradient(ellipse at 50% 46%, rgba(0,0,0,0) 46%, rgba(0,0,0,0.68) 100%);
      }}
      #vignette-red {{
        position: absolute;
        inset: 0;
        pointer-events: none;
        opacity: 0;
        background: radial-gradient(ellipse at 50% 45%, rgba(0,0,0,0) 35%, rgba(160,0,18,0.78) 100%);
      }}
      #bottom-grad {{
        position: absolute;
        left: 0;
        right: 0;
        bottom: 0;
        height: 760px;
        pointer-events: none;
        background: linear-gradient(to bottom, rgba(0,0,0,0) 0%, rgba(0,0,0,0.62) 100%);
      }}
      #speed-lines {{
        position: absolute;
        inset: 0;
        pointer-events: none;
        opacity: 0;
      }}
      .flash-layer {{
        position: absolute;
        inset: 0;
        pointer-events: none;
        opacity: 0;
        mix-blend-mode: screen;
      }}
      /* Progress bar */
      #progress-track {{
        position: absolute;
        top: 0;
        left: 0;
        width: 1080px;
        height: 12px;
        background: rgba(0,0,0,0.45);
        z-index: 60;
      }}
      #progress-fill {{
        height: 12px;
        width: 1080px;
        transform-origin: 0% 50%;
        transform: scaleX(0);
        background: linear-gradient(90deg, #ffe600 0%, #ff4d4d 100%);
      }}
      /* Auto-detected top badges & checklist */
      .badge-wrap {{
        position: absolute;
        left: 0;
        right: 0;
        display: flex;
        justify-content: center;
        z-index: 35;
        opacity: 0;
        transform: scale(0.4);
      }}
      .badge-pill {{
        font-family: "AntonLocal", sans-serif;
        font-weight: 800;
        font-size: 40px;
        letter-spacing: 0.03em;
        color: #ffffff;
        padding: 16px 34px;
        border-radius: 999px;
        border: 5px solid #ff3b3b;
        background: rgba(16, 20, 32, 0.90);
        box-shadow: 0 10px 28px rgba(0,0,0,0.55);
      }}
      .badge-danger {{
        background: rgba(196, 22, 34, 0.94);
        border-color: #ffe600;
      }}
      .badge-error {{
        background: rgba(16, 20, 32, 0.92);
        border-color: #ff4242;
      }}
      .badge-success {{
        background: rgba(16, 92, 50, 0.92);
        border-color: #50ff98;
      }}
      .badge-gold {{
        background: rgba(20, 30, 56, 0.92);
        border-color: #ffd700;
        color: #ffe600;
      }}
      .badge-horror {{
        background: rgba(45, 0, 12, 0.92);
        border-color: #ff2638;
        color: #ffe600;
      }}
      /* Meme callouts */
      .meme-callout {{
        position: absolute;
        right: 68px;
        top: 330px;
        z-index: 42;
        font-family: "AntonLocal", sans-serif;
        font-size: 62px;
        letter-spacing: 0.03em;
        color: #ffe600;
        background: rgba(0,0,0,0.78);
        border: 5px solid #ffe600;
        border-radius: 20px;
        padding: 10px 26px;
        transform: rotate(6deg) scale(0.4);
        opacity: 0;
        box-shadow: 0 12px 30px rgba(0,0,0,0.65);
      }}
      /* Word-by-word Shorts captions (mobile safe zone!) */
      .cap-chunk {{
        position: absolute;
        left: 48px;
        right: 48px;
        bottom: 360px;
        display: flex;
        flex-wrap: wrap;
        justify-content: center;
        align-items: center;
        gap: 16px 34px;
        z-index: 40;
        opacity: 0;
      }}
      .cap-word {{
        display: inline-block;
        font-family: "AntonLocal", sans-serif;
        font-size: 94px;
        line-height: 1.06;
        letter-spacing: 0.025em;
        color: #ffffff;
        -webkit-text-stroke: 13px #000000;
        paint-order: stroke fill;
        text-shadow: 0 10px 22px rgba(0,0,0,0.82);
        transform-origin: 50% 60%;
      }}
      .cap-word.is-active-yellow {{
        color: #ffe600;
      }}
      .cap-word.is-active-red {{
        color: #ff3b3b;
      }}
      /* End Screen */
      .endscreen-layer {{
        position: absolute;
        inset: 0;
        z-index: 50;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        gap: 28px;
        opacity: 0;
        pointer-events: none;
      }}
      .es-backdrop {{
        position: absolute;
        inset: 0;
        background: radial-gradient(circle at 50% 45%, rgba(60,0,18,0.62) 0%, rgba(8,0,14,0.86) 100%);
        backdrop-filter: blur(14px);
      }}
      .es-title {{
        position: relative;
        font-size: 190px;
        color: #ffe600;
        letter-spacing: 0.03em;
        -webkit-text-stroke: 22px #000000;
        paint-order: stroke fill;
        text-shadow: 0 14px 34px rgba(0,0,0,0.85);
        transform: scale(0.35);
      }}
      .es-emoji {{
        position: relative;
        font-size: 132px;
        transform: scale(0.35);
      }}
      .es-cta {{
        position: relative;
        font-family: "AntonLocal", sans-serif;
        font-weight: 900;
        font-size: 58px;
        letter-spacing: 0.04em;
        color: #ffffff;
        background: #ff3b3b;
        border: 7px solid #ffffff;
        border-radius: 999px;
        padding: 22px 58px;
        box-shadow: 0 14px 36px rgba(0,0,0,0.65);
        transform: scale(0.35);
      }}
      .es-sub {{
        position: relative;
        font-size: 72px;
        color: #ffffff;
        margin-top: 24px;
        -webkit-text-stroke: 12px #000000;
        paint-order: stroke fill;
        opacity: 0;
      }}
    </style>
  </head>
  <body>
    <div
      id="root"
      data-composition-id="main"
      data-start="0"
      data-duration="{duration:.3f}"
      data-width="1080"
      data-height="1920"
    >
      <div id="camera-rig">
        <video
          id="footage"
          class="clip"
          src="assets/source.mp4"
          data-start="0"
          data-duration="{duration:.3f}"
          data-track-index="0"
          muted
          playsinline
        ></video>
      </div>

      <audio
        id="master-audio"
        src="assets/mixed_audio.wav"
        data-start="0"
        data-duration="{duration:.3f}"
        data-track-index="1"
      ></audio>

      <div id="speed-lines">{speed_svg}</div>
      <div id="vignette-dark"></div>
      <div id="vignette-red"></div>
      <div id="bottom-grad"></div>

      {"".join(badge_html_parts)}
      {"".join(meme_html_parts)}
      {"".join(cap_html_parts)}
      {endscreen_html}
      {"".join(flash_html_parts)}

      <div id="progress-track"><div id="progress-fill"></div></div>
    </div>

    <script>
      const PLAN = {plan_json};
      const tl = gsap.timeline({{ paused: true }});
      const D = PLAN.duration;

      // 1. Progress bar across full duration
      tl.fromTo("#progress-fill", {{ scaleX: 0 }}, {{ scaleX: 1, duration: D, ease: "none" }}, 0);

      // 2. Dynamic camera motion & energy cues
      PLAN.camera_cues.forEach((c) => {{
        const t = c.time;
        const d = Math.max(0.25, c.duration);
        const imm = t === 0;
        if (c.mode === "punch_zoom_in") {{
          tl.fromTo("#camera-rig", {{ scale: c.scale_from, x: 0, y: 0, rotation: 0 }}, {{ scale: c.scale_to, duration: d, ease: "power2.out", immediateRender: imm }}, t);
        }} else if (c.mode === "slow_pull_out") {{
          tl.fromTo("#camera-rig", {{ scale: c.scale_from, x: -16, y: 0, rotation: 0 }}, {{ scale: c.scale_to, x: 14, duration: d, ease: "sine.inOut", immediateRender: imm }}, t);
        }} else if (c.mode === "gentle_push") {{
          tl.fromTo("#camera-rig", {{ scale: c.scale_from, x: -10, y: 8, rotation: 0 }}, {{ scale: c.scale_to, x: 12, y: -12, duration: d, ease: "sine.inOut", immediateRender: imm }}, t);
        }} else if (c.mode === "mystery_drift") {{
          tl.fromTo("#camera-rig", {{ scale: c.scale_from, x: -24, y: 0, rotation: 0 }}, {{ scale: c.scale_to, x: 24, y: -8, duration: d, ease: "sine.inOut", immediateRender: imm }}, t);
        }} else if (c.mode === "eerie_push") {{
          tl.fromTo("#camera-rig", {{ scale: c.scale_from, x: 0, y: 0, rotation: 0 }}, {{ scale: c.scale_to, y: -28, duration: d, ease: "power1.in", immediateRender: imm }}, t);
          tl.to("#vignette-red", {{ opacity: 1, duration: 0.35, ease: "power2.out" }}, t);
          tl.to("#vignette-red", {{ opacity: 0, duration: 0.25 }}, Math.max(t + 0.4, t + d - 0.15));
        }} else if (c.mode === "shake_zoom") {{
          tl.fromTo("#camera-rig", {{ scale: c.scale_from, rotation: 0 }}, {{ scale: c.scale_to, duration: d, ease: "power1.out", immediateRender: imm }}, t);
          const steps = Math.min(18, Math.floor(d / 0.08));
          for (let k = 0; k < steps; k++) {{
            const decay = Math.exp(-k * 0.14);
            const sx = (k % 2 === 0 ? 1 : -1) * (16 * decay + 4);
            const sy = (k % 3 === 0 ? -1 : 1) * (12 * decay + 3);
            const rot = (k % 2 === 0 ? 1 : -1) * (1.2 * decay);
            tl.to("#camera-rig", {{ x: sx, y: sy, rotation: rot, duration: 0.075, ease: "none" }}, t + k * 0.08);
          }}
          tl.to("#camera-rig", {{ x: 0, y: 0, rotation: 0, duration: 0.12 }}, t + steps * 0.08);
        }} else {{
          tl.fromTo("#camera-rig", {{ scale: c.scale_from }}, {{ scale: c.scale_to, duration: d, ease: "sine.inOut", immediateRender: imm }}, t);
        }}
      }});

      // 3. Speed lines windows
      PLAN.speed_lines.forEach((sl) => {{
        tl.to("#speed-lines", {{ opacity: 0.85, duration: 0.12 }}, sl.start);
        tl.to("#speed-lines", {{ opacity: 0, duration: 0.18 }}, Math.max(sl.start + 0.15, sl.end - 0.18));
      }});

      // 4. Flash transitions (immediateRender: false prevents stacking at t=0!)
      PLAN.flashes.forEach((fl, fi) => {{
        const sel = `#flash_${{fi}}`;
        tl.set(sel, {{ opacity: 0 }}, 0);
        tl.fromTo(
          sel,
          {{ opacity: fl.opacity }},
          {{ opacity: 0, duration: fl.duration, ease: "power2.out", immediateRender: false }},
          fl.time
        );
      }});

      // 5. Animated top badges & checklists
      PLAN.badges.forEach((b, i) => {{
        const sel = `#badge_${{i}}`;
        if (!document.querySelector(sel)) return;
        tl.set(sel, {{ opacity: 0 }}, 0);
        tl.fromTo(
          sel,
          {{ opacity: 0, scale: 0.35, y: -24 }},
          {{ opacity: 1, scale: 1, y: 0, duration: 0.24, ease: "back.out(1.8)", immediateRender: false }},
          b.start
        );
        tl.to(sel, {{ opacity: 0, scale: 0.85, duration: 0.14, ease: "power2.in" }}, Math.max(b.start + 0.35, b.end - 0.14));
      }});

      // 6. Meme callouts
      PLAN.meme_callouts.forEach((m, i) => {{
        const sel = `#meme_${{i}}`;
        if (!document.querySelector(sel)) return;
        tl.set(sel, {{ opacity: 0 }}, 0);
        tl.fromTo(
          sel,
          {{ opacity: 0, scale: 0.3, rotation: -8 }},
          {{ opacity: 1, scale: 1, rotation: 6, duration: 0.22, ease: "back.out(2.0)", immediateRender: false }},
          m.start
        );
        tl.to(sel, {{ opacity: 0, scale: 0.7, duration: 0.16 }}, Math.max(m.start + 0.28, m.end - 0.16));
      }});

      // 7. Word-by-word animated captions synced to Whisper timestamps
      PLAN.caption_chunks.forEach((ch, ci) => {{
        const capSel = `#cap_${{ci}}`;
        if (!document.querySelector(capSel)) return;
        const nextStart = ci + 1 < PLAN.caption_chunks.length ? PLAN.caption_chunks[ci + 1].start : D;
        const cStart = Math.max(0, ch.start - 0.06);
        const cEnd = Math.min(nextStart - 0.03, Math.max(ch.end + 0.18, cStart + 0.28));

        tl.set(capSel, {{ opacity: 0 }}, 0);
        tl.set(capSel, {{ opacity: 1 }}, cStart);
        tl.fromTo(
          capSel,
          {{ scale: 0.90, y: 14 }},
          {{ scale: 1, y: 0, duration: 0.14, ease: "back.out(1.6)", immediateRender: false }},
          cStart
        );
        tl.set(capSel, {{ opacity: 0 }}, Math.max(cStart + 0.16, cEnd));

        ch.words.forEach((w, wi) => {{
          const wSel = `#cw_${{ci}}_${{wi}}`;
          if (!document.querySelector(wSel)) return;
          const activeColor = w.style === "red" ? "#ff3b3b" : "#ffe600";
          const wStart = w.start;
          const wEnd = Math.max(w.end + 0.08, wStart + 0.10);
          tl.to(wSel, {{ color: activeColor, scale: 1.16, y: -12, duration: 0.08, ease: "back.out(2.0)" }}, wStart);
          tl.to(wSel, {{ color: "#ffffff", scale: 1.0, y: 0, duration: 0.10, ease: "power2.out" }}, wEnd);
        }});
      }});

      // 8. End Screen CTA
      if (PLAN.endscreen && PLAN.endscreen.enabled) {{
        const es = PLAN.endscreen.start;
        tl.to("#endscreen", {{ opacity: 1, duration: 0.20, ease: "power2.out" }}, es);
        tl.to("#es-title", {{ scale: 1, duration: 0.34, ease: "back.out(1.8)" }}, es + 0.05);
        tl.to("#es-emoji", {{ scale: 1, duration: 0.30, ease: "back.out(1.8)" }}, es + 0.18);
        tl.to("#es-cta", {{ scale: 1, duration: 0.32, ease: "back.out(1.8)" }}, es + 0.32);
        tl.to("#es-sub", {{ opacity: 1, duration: 0.28, ease: "power2.out" }}, es + 0.48);
        // Gentle pulse while waiting on end screen
        tl.to("#es-title", {{ scale: 1.06, duration: 0.45, yoyo: true, repeat: 3, ease: "sine.inOut" }}, es + 0.50);
      }}

      window.__timelines = window.__timelines || {{}};
      window.__timelines["main"] = tl;
      tl.seek(0);
    </script>
  </body>
</html>
"""
    (project_dir / "index.html").write_text(index_html, encoding="utf-8")
    return project_dir
