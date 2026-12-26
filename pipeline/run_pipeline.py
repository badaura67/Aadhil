"""End-to-end automated Roblox BloxTown video production pipeline:

  Video footage
    -> Whisper AI transcription (local openai-whisper OR OpenAI API)
    -> Subtitle generation (JSON, SRT, VTT)
    -> Auto-editing analysis (beats, zoom/shake/flash cues, meme badges, SFX)
    -> Sound effects & ducked music mix (-14 LUFS)
    -> HyperFrames composition generation & lint validation
    -> HyperFrames headless Chromium render -> 1080x1920 MP4 export
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .analyze import build_edit_plan
from .compose_hyperframes import generate_hyperframes_project
from .sfx import mix_audio_with_sfx
from .transcribe import probe_media, require_binary, transcribe_video

REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve_hyperframes_cmd() -> list[str]:
    local_bin = REPO_ROOT / "node_modules" / ".bin" / "hyperframes"
    if local_bin.exists():
        return [str(local_bin)]
    npx = shutil.which("npx")
    if npx:
        return [npx, "--no-install", "hyperframes"]
    raise RuntimeError(
        "HyperFrames CLI not found. Run `npm install` in the repository root first."
    )


def run_pipeline(
    input_video: str | Path,
    output_mp4: str | Path,
    work_dir: str | Path | None = None,
    whisper_backend: str | None = None,
    whisper_model: str | None = None,
    language: str | None = None,
    enable_bgm: bool = True,
    quality: str = "standard",
    workers: int | None = None,
    fps: int = 30,
    skip_render: bool = False,
    endscreen_override: bool | None = None,
) -> dict:
    t0 = time.time()
    input_video = Path(input_video).resolve()
    output_mp4 = Path(output_mp4).resolve()
    work_dir = Path(work_dir).resolve() if work_dir else (REPO_ROOT / "output")
    project_dir = REPO_ROOT / "compositions" / "generated"

    if not input_video.exists():
        raise FileNotFoundError(f"Input video not found: {input_video}")

    require_binary("ffmpeg")
    require_binary("ffprobe")
    work_dir.mkdir(parents=True, exist_ok=True)
    output_mp4.parent.mkdir(parents=True, exist_ok=True)

    print(f"[1/6] Probing input footage: {input_video}")
    info = probe_media(input_video)
    if not info["has_video"]:
        raise RuntimeError(f"Input has no video stream: {input_video}")
    print(f"      {info['width']}x{info['height']} @ {info['fps']} fps, {info['duration']:.2f}s (audio={info['has_audio']})")
    if info["duration"] > 60:
        print("      [WARN] Input exceeds 60s; Shorts/Reels perform best at 30–60s.")

    print("[2/6] Running Whisper AI speech-to-text & subtitle export...")
    transcript = transcribe_video(
        media_path=input_video,
        output_dir=work_dir,
        backend=whisper_backend,
        model_name=whisper_model,
        language=language,
    )
    print(
        f"      Backend={transcript['backend']} model={transcript['model']} "
        f"| {len(transcript['words'])} words | {len(transcript['sentences'])} sentences "
        f"| {len(transcript['caption_chunks'])} caption chunks"
    )
    print(f"      Subtitles saved: {work_dir / 'subtitles.srt'} & {work_dir / 'subtitles.vtt'}")

    print("[3/6] Analyzing voiceover for hooks, punch words, memes & SFX cues...")
    edit_plan = build_edit_plan(transcript, output_dir=work_dir)
    print(
        f"      Segments={len(edit_plan['segments'])} | Badges={len(edit_plan['badges'])} "
        f"| Memes={len(edit_plan['meme_callouts'])} | SFX={len(edit_plan['sfx_cues'])}"
    )

    print("[4/6] Synthesizing sound effects & mixing ducked audio (-14 LUFS)...")
    mixed_wav = work_dir / "mixed_audio.wav"
    mix_audio_with_sfx(input_video, edit_plan, mixed_wav, enable_bgm=enable_bgm)
    print(f"      Mixed audio: {mixed_wav}")

    print("[5/6] Generating HyperFrames composition (HTML/CSS/GSAP) & linting...")
    generate_hyperframes_project(
        source_video=input_video,
        mixed_audio=mixed_wav,
        edit_plan=edit_plan,
        project_dir=project_dir,
        endscreen_override=endscreen_override,
    )
    hf_cmd = _resolve_hyperframes_cmd()
    lint_res = subprocess.run(
        [*hf_cmd, "lint", str(project_dir), "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    if lint_res.stdout.strip():
        try:
            lint_data = json.loads(lint_res.stdout)
            err_count = int(lint_data.get("errorCount", len(lint_data.get("errors", []))))
            warn_count = int(lint_data.get("warningCount", len(lint_data.get("warnings", []))))
            print(f"      Lint result: {err_count} error(s), {warn_count} warning(s)")
            for f in lint_data.get("findings", [])[:5]:
                print(f"      [{f.get('severity', 'info').upper()}] {f.get('code')}: {f.get('message')}")
        except json.JSONDecodeError:
            print(f"      Lint exit={lint_res.returncode}: {lint_res.stdout.strip()[:240]}")
    else:
        print(f"      Lint exit={lint_res.returncode}")

    if lint_res.returncode != 0:
        raise RuntimeError(
            f"HyperFrames lint failed (exit {lint_res.returncode}). "
            f"Check stderr:\n{lint_res.stderr[:600]}\n{lint_res.stdout[:600]}"
        )

    summary = {
        "input": str(input_video),
        "output": str(output_mp4),
        "duration": info["duration"],
        "words": len(transcript["words"]),
        "sentences": len(transcript["sentences"]),
        "sfx_cues": len(edit_plan["sfx_cues"]),
        "badges": len(edit_plan["badges"]),
        "hyperframes_dir": str(project_dir),
    }

    if skip_render:
        print("[6/6] Skipped render (--skip-render). Composition ready for preview/render.")
        return summary

    print(f"[6/6] Rendering 1080x1920 MP4 via HyperFrames (quality={quality}, fps={fps})...")
    render_cmd = [
        *hf_cmd,
        "render",
        str(project_dir),
        "--fps",
        str(fps),
        "--quality",
        quality,
        "--output",
        str(output_mp4),
    ]
    if workers:
        render_cmd.extend(["--workers", str(workers)])

    render_res = subprocess.run(render_cmd, cwd=str(REPO_ROOT), text=True)
    if render_res.returncode != 0:
        raise RuntimeError(f"HyperFrames render exited with code {render_res.returncode}")

    if not output_mp4.exists() or output_mp4.stat().st_size == 0:
        raise RuntimeError(f"Expected rendered MP4 was not created: {output_mp4}")

    out_info = probe_media(output_mp4)
    size_mb = output_mp4.stat().st_size / (1024 * 1024)
    elapsed = time.time() - t0
    print(
        f"\nDONE in {elapsed:.1f}s!\n"
        f"  Output : {output_mp4} ({size_mb:.2f} MB)\n"
        f"  Format : {out_info['width']}x{out_info['height']} @ {out_info['fps']} fps, {out_info['duration']:.2f}s (audio={out_info['has_audio']})"
    )
    summary["size_mb"] = round(size_mb, 2)
    summary["elapsed_sec"] = round(elapsed, 1)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Automated Roblox BloxTown Short generator (Whisper AI + HyperFrames)."
    )
    parser.add_argument(
        "-i", "--input",
        default=str(REPO_ROOT / "assets" / "sample_bloxtown_raw.mp4"),
        help="Input video footage path (MP4/MOV with voiceover audio).",
    )
    parser.add_argument(
        "-o", "--output",
        default=str(REPO_ROOT / "output" / "bloxtown_hyperframes.mp4"),
        help="Output 1080x1920 MP4 path.",
    )
    parser.add_argument("--work-dir", default=str(REPO_ROOT / "output"), help="Directory for transcript, SRT, VTT, edit plan, and mixed audio.")
    parser.add_argument("--whisper-backend", choices=["local", "openai"], default=None, help="Whisper engine (default: WHISPER_BACKEND env or local).")
    parser.add_argument("--whisper-model", default=None, help="Local Whisper model name (default: WHISPER_MODEL env or base.en).")
    parser.add_argument("--language", default=None, help="Language code (e.g. en).")
    parser.add_argument("--no-bgm", action="store_true", help="Disable synthesized background music bed (keep voiceover + SFX).")
    parser.add_argument("--quality", choices=["draft", "standard", "high"], default="standard", help="HyperFrames render quality.")
    parser.add_argument("--fps", type=int, default=30, help="Output frames per second.")
    parser.add_argument("--workers", type=int, default=None, help="Parallel HyperFrames browser workers.")
    parser.add_argument("--skip-render", action="store_true", help="Generate transcript, subtitles, SFX & HyperFrames HTML without rendering MP4.")
    parser.add_argument("--endscreen", action="store_true", help="Force-enable the PART 2? end screen card.")
    parser.add_argument("--no-endscreen", action="store_true", help="Force-disable the end screen card.")
    args = parser.parse_args()

    es_override = True if args.endscreen else (False if args.no_endscreen else None)

    try:
        run_pipeline(
            input_video=args.input,
            output_mp4=args.output,
            work_dir=args.work_dir,
            whisper_backend=args.whisper_backend,
            whisper_model=args.whisper_model,
            language=args.language,
            enable_bgm=not args.no_bgm,
            quality=args.quality,
            workers=args.workers,
            fps=args.fps,
            skip_render=args.skip_render,
            endscreen_override=es_override,
        )
        return 0
    except Exception as exc:
        print(f"\n[ERROR] Pipeline failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
