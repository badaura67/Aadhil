import json
import math
import os
import random
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

WORK_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/16912ffe-efa7-4f67-9ed1-37583c014daa/scratch/bloxtown_video"
ARTIFACT_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/16912ffe-efa7-4f67-9ed1-37583c014daa"
REPO_DIR = "/home/antigravity/badaura67/Aadhil"

W, H = 1080, 1920
FPS = 30

# Exact generated image files
IMAGE_MAP = {
    "bloxtown_hook": "bloxtown_hook_1798277038444.jpg",
    "bloxtown_intro": "bloxtown_intro_1798277027947.jpg",
    "bloxtown_job_walk": "bloxtown_job_walk_1798277067524.jpg",
    "bloxtown_drama": "bloxtown_drama_1798277032398.jpg",
    "bloxtown_stranger": "bloxtown_stranger_1798277064453.jpg",
    "bloxtown_reveal": "bloxtown_reveal_1798277067673.jpg",
    "bloxtown_ending": "bloxtown_ending_1798277061801.jpg",
}

FONT_ANTON = os.path.join(WORK_DIR, "Anton-Regular.ttf")
FONT_LUCKIEST = os.path.join(WORK_DIR, "LuckiestGuy-Regular.ttf")
FONT_BADGE = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
FONT_EMOJI = "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf"

RED_WORDS = {"WRONG", "WRONG!", "DRAMA", "DRAMA!", "NAH", "BRO", "BRO!", "NEVER", "STRANGERS", "AGAIN", "AGAIN!", "FREE", "INSIDE", "INSIDE.", "PART"}
YELLOW_WORDS = {"BLOXTOWN", "NORMAL", "NOTHING", "NOTHING.", "MONEY", "MONEY,", "HOUSE", "HOUSE,", "FRIENDS", "FRIENDS.", "JOB", "LUCKY", "TWO?", "2?"}


def ease_out_back(x):
    x = max(0.0, min(1.0, x))
    c1 = 1.70158
    c3 = c1 + 1.0
    return 1.0 + c3 * ((x - 1.0) ** 3) + c1 * ((x - 1.0) ** 2)


def ease_in_out(x):
    x = max(0.0, min(1.0, x))
    return 3 * x * x - 2 * x * x * x


def load_cover_image(key, overscan=1.28):
    path = os.path.join(ARTIFACT_DIR, IMAGE_MAP[key])
    img = Image.open(path).convert("RGB")
    tw, th = int(W * overscan), int(H * overscan)
    iw, ih = img.size
    scale = max(tw / iw, th / ih)
    nw, nh = int(iw * scale) + 2, int(ih * scale) + 2
    img = img.resize((nw, nh), Image.Resampling.LANCZOS)
    cx, cy = (nw - tw) // 2, (nh - th) // 2
    return img.crop((cx, cy, cx + tw, cy + th))


def crop_camera(src, zoom=1.0, dx=0.0, dy=0.0):
    """Crop a 1080x1920 view from an overscanned source image.
    zoom: 1.0 shows full base width/height relative to overscan center. Higher zooms in.
    dx, dy: normalized offsets (-1..1) inside available pan margin.
    """
    sw, sh = src.size
    cw = max(200, min(sw, W / zoom))
    ch = max(200, min(sh, H / zoom))
    avail_x = max(0.0, sw - cw)
    avail_y = max(0.0, sh - ch)
    left = avail_x * (0.5 + 0.5 * max(-1.0, min(1.0, dx)))
    top = avail_y * (0.5 + 0.5 * max(-1.0, min(1.0, dy)))
    cropped = src.crop((left, top, left + cw, top + ch))
    return cropped.resize((W, H), Image.Resampling.BILINEAR)


def make_vignette(strength=0.55, tint=(0, 0, 0)):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx = (xx - W / 2) / (W / 2)
    ny = (yy - H / 2) / (H / 2)
    r = np.sqrt(nx * nx * 1.15 + ny * ny * 0.72)
    alpha = np.clip((r - 0.52) / 0.85, 0.0, 1.0) ** 1.7 * strength
    arr = np.zeros((H, W, 4), dtype=np.uint8)
    arr[..., 0] = tint[0]
    arr[..., 1] = tint[1]
    arr[..., 2] = tint[2]
    arr[..., 3] = (alpha * 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGBA")


def make_speed_lines(count=48, seed=7):
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    rng = random.Random(seed)
    cx, cy = W // 2, int(H * 0.44)
    for _ in range(count):
        ang = rng.uniform(0, 2 * math.pi)
        r_in = rng.uniform(370, 560)
        r_out = 1350
        w_ang = rng.uniform(0.012, 0.036)
        p1 = (cx + math.cos(ang - w_ang) * r_out, cy + math.sin(ang - w_ang) * r_out)
        p2 = (cx + math.cos(ang + w_ang) * r_out, cy + math.sin(ang + w_ang) * r_out)
        p3 = (cx + math.cos(ang) * r_in, cy + math.sin(ang) * r_in)
        alpha = rng.randint(65, 165)
        draw.polygon([p1, p2, p3], fill=(255, 255, 255, alpha))
    return overlay


def apply_chromatic_split(img, px=10):
    arr = np.asarray(img)
    out = arr.copy()
    if px > 0:
        out[:, px:, 0] = arr[:, :-px, 0]
        out[:, :-px, 2] = arr[:, px:, 2]
    return Image.fromarray(out, mode="RGB")


def load_emoji_png(char, target_size=92):
    """Render a NotoColorEmoji glyph safely (NotoColorEmoji requires strike size 109)."""
    try:
        ef = ImageFont.truetype(FONT_EMOJI, 109)
        canvas = Image.new("RGBA", (160, 160), (0, 0, 0, 0))
        d = ImageDraw.Draw(canvas)
        d.text((80, 80), char, font=ef, anchor="mm", embedded_color=True)
        bbox = canvas.getbbox()
        if bbox:
            cropped = canvas.crop(bbox)
            w, h = cropped.size
            scale = target_size / max(w, h)
            return cropped.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    except Exception as e:
        print(f"Emoji render fallback for {char}: {e}")
    return None


def chunk_words(words, max_words=3, max_chars=18):
    chunks = []
    cur = []
    cur_len = 0
    for w in words:
        wtext = w["word"].strip()
        if not wtext:
            continue
        add_len = len(wtext) + (1 if cur else 0)
        if cur and (len(cur) >= max_words or cur_len + add_len > max_chars):
            chunks.append(cur)
            cur = [w]
            cur_len = len(wtext)
        else:
            cur.append(w)
            cur_len += add_len
        # break cleanly on strong punctuation
        if any(p in wtext for p in (".", "!", "?", ",")) and len(cur) >= 2:
            chunks.append(cur)
            cur = []
            cur_len = 0
    if cur:
        chunks.append(cur)
    return chunks


def draw_badge(base_rgba, text, x, y, scale=1.0, bg=(18, 22, 34, 225), border=(255, 65, 65, 255), text_color=(255, 255, 255, 255), icon="x", font_size=46):
    if scale <= 0.02:
        return
    font = ImageFont.truetype(FONT_BADGE, font_size)
    tmp = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    bbox = tmp.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]

    icon_space = int(font_size * 1.32) if icon else 0
    pad_x = int(font_size * 0.68)
    pad_y = int(font_size * 0.44)
    bw = tw + icon_space + pad_x * 2
    bh = max(int(font_size * 1.72), th + pad_y * 2)

    card = Image.new("RGBA", (bw + 24, bh + 24), (0, 0, 0, 0))
    cd = ImageDraw.Draw(card)
    # Shadow
    cd.rounded_rectangle([14, 16, bw + 14, bh + 16], radius=bh // 3, fill=(0, 0, 0, 140))
    # Pill body
    cd.rounded_rectangle([10, 10, bw + 10, bh + 10], radius=bh // 3, fill=bg, outline=border, width=5)

    tx = 10 + pad_x + icon_space
    if icon == "x":
        r = max(14, int(font_size * 0.45))
        d_in = max(6, int(r * 0.45))
        cx = 10 + pad_x + r
        cy = 10 + bh // 2
        cd.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(235, 50, 50, 255))
        cd.line([cx - d_in, cy - d_in, cx + d_in, cy + d_in], fill=(255, 255, 255, 255), width=6)
        cd.line([cx + d_in, cy - d_in, cx - d_in, cy + d_in], fill=(255, 255, 255, 255), width=6)
    elif icon == "dot":
        r = max(9, int(font_size * 0.26))
        cx = 10 + pad_x + r + 2
        cy = 10 + bh // 2
        cd.ellipse([cx - r, cy - r, cx + r, cy + r], fill=border)

    cd.text((tx, 10 + bh // 2), text, font=font, fill=text_color, anchor="lm")

    if abs(scale - 1.0) > 0.01:
        nw = max(1, int(card.width * scale))
        nh = max(1, int(card.height * scale))
        card = card.resize((nw, nh), Image.Resampling.LANCZOS)

    base_rgba.alpha_composite(card, (int(x - card.width // 2), int(y - card.height // 2)))


def draw_captions(base_rgba, chunk, cur_t, font_main, font_pop, y_center=1450, extra_emoji=None):
    if not chunk:
        return
    draw = ImageDraw.Draw(base_rgba)
    active_idx = -1
    for i, w in enumerate(chunk):
        if w["start"] - 0.05 <= cur_t <= w["end"] + 0.14:
            active_idx = i
            break
    if active_idx == -1:
        # keep last spoken word highlighted slightly while chunk stays visible
        for i, w in enumerate(chunk):
            if cur_t >= w["start"]:
                active_idx = i

    words_upper = [w["word"].upper() for w in chunk]
    gap = 24
    # Measure widths
    widths = []
    fonts = []
    for i, wt in enumerate(words_upper):
        f = font_pop if i == active_idx else font_main
        fonts.append(f)
        bb = draw.textbbox((0, 0), wt, font=f, stroke_width=11)
        widths.append(bb[2] - bb[0])

    emoji_w = (extra_emoji.width + 16) if extra_emoji is not None else 0
    total_w = sum(widths) + gap * (len(widths) - 1) + emoji_w

    # Wrap safeguard: if too wide, slightly shrink drawing onto a temp layer
    max_w = W - 88
    if total_w > max_w:
        scale = max_w / total_w
        layer = Image.new("RGBA", (int(total_w + 80), 220), (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        cx = 40
        for i, wt in enumerate(words_upper):
            f = fonts[i]
            clean = wt.strip(".,!?")
            if i == active_idx:
                color = (255, 58, 58, 255) if (wt in RED_WORDS or clean in RED_WORDS) else (255, 232, 0, 255)
                y_off = -10
            else:
                color = (255, 255, 255, 255)
                y_off = 0
            # Drop shadow
            ld.text((cx + widths[i] // 2 + 5, 110 + y_off + 7), wt, font=f, fill=(0, 0, 0, 210), anchor="mm", stroke_width=12, stroke_fill=(0, 0, 0, 210))
            ld.text((cx + widths[i] // 2, 110 + y_off), wt, font=f, fill=color, anchor="mm", stroke_width=10, stroke_fill=(0, 0, 0, 255))
            cx += widths[i] + gap
        if extra_emoji is not None:
            layer.alpha_composite(extra_emoji, (int(cx - 4), int(110 - extra_emoji.height // 2 - 4)))
        nw = max(1, int(layer.width * scale))
        nh = max(1, int(layer.height * scale))
        layer = layer.resize((nw, nh), Image.Resampling.LANCZOS)
        base_rgba.alpha_composite(layer, (W // 2 - nw // 2, int(y_center - nh // 2)))
        return

    x = (W - total_w) // 2
    for i, wt in enumerate(words_upper):
        f = fonts[i]
        clean = wt.strip(".,!?")
        if i == active_idx:
            # Pop bounce on word start
            dt = max(0.0, cur_t - chunk[i]["start"])
            y_off = -12 * math.exp(-dt * 12.0) - 6
            if wt in RED_WORDS or clean in RED_WORDS:
                color = (255, 58, 58, 255)
            else:
                color = (255, 232, 0, 255)
        else:
            y_off = 0
            color = (255, 255, 255, 255)

        draw.text((x + widths[i] // 2 + 6, y_center + y_off + 8), wt, font=f, fill=(0, 0, 0, 195), anchor="mm", stroke_width=12, stroke_fill=(0, 0, 0, 195))
        draw.text((x + widths[i] // 2, y_center + y_off), wt, font=f, fill=color, anchor="mm", stroke_width=10, stroke_fill=(0, 0, 0, 255))
        x += widths[i] + gap

    if extra_emoji is not None:
        base_rgba.alpha_composite(extra_emoji, (int(x - 6), int(y_center - extra_emoji.height // 2 - 6)))


def draw_progress_bar(base_rgba, progress):
    draw = ImageDraw.Draw(base_rgba)
    bar_h = 12
    draw.rectangle([0, 0, W, bar_h], fill=(0, 0, 0, 120))
    fill_w = max(0, min(W, int(W * progress)))
    if fill_w > 0:
        draw.rectangle([0, 0, fill_w, bar_h], fill=(255, 224, 0, 255))
        # bright tip glow
        tip = max(0, fill_w - 40)
        draw.rectangle([tip, 0, fill_w, bar_h], fill=(255, 80, 60, 255))


def main():
    meta_path = os.path.join(WORK_DIR, "timeline.json")
    audio_path = os.path.join(WORK_DIR, "audio", "master.wav")
    out_video = os.path.join(REPO_DIR, "bloxtown_short.mp4")

    with open(meta_path) as f:
        meta = json.load(f)

    total_dur = meta["total_duration"]
    segments = meta["segments"]
    by_id = {s["id"]: s for s in segments}
    total_frames = int(math.ceil(total_dur * FPS))

    print("Loading images & fonts...")
    images = {k: load_cover_image(k, overscan=1.30) for k in IMAGE_MAP}
    blurred_reveal = images["bloxtown_reveal"].filter(ImageFilter.GaussianBlur(radius=14))

    vig_dark = make_vignette(0.55, (0, 0, 0))
    vig_red = make_vignette(0.76, (95, 0, 12))
    vig_drama = make_vignette(0.45, (30, 8, 0))
    speed_lines = make_speed_lines(54, seed=42)

    font_main = ImageFont.truetype(FONT_ANTON, 96)
    font_pop = ImageFont.truetype(FONT_ANTON, 110)
    font_end_big = ImageFont.truetype(FONT_ANTON, 196)
    font_end_sub = ImageFont.truetype(FONT_ANTON, 74)
    font_top_tag = ImageFont.truetype(FONT_ANTON, 68)

    emoji_skull = load_emoji_png("💀", 96)
    emoji_eyes = load_emoji_png("👀", 128)
    emoji_skull_big = load_emoji_png("💀", 118)

    # Pre-compute caption chunks per segment
    seg_chunks = {}
    for seg in segments:
        if seg["id"] == "endscreen":
            seg_chunks[seg["id"]] = []
        else:
            seg_chunks[seg["id"]] = chunk_words(seg["words"], max_words=3, max_chars=18)

    # Key word times for badges & beats
    hook_wrong_t = next((w["start"] for w in by_id["hook"]["words"] if "wrong" in w["word"].lower()), by_id["hook"]["end"] - 0.8)
    money_t = next((w["start"] for w in by_id["intro"]["words"] if "money" in w["word"].lower()), by_id["intro"]["start"] + 2.6)
    house_t = next((w["start"] for w in by_id["intro"]["words"] if "house" in w["word"].lower()), by_id["intro"]["start"] + 3.6)
    friends_t = next((w["start"] for w in by_id["intro"]["words"] if "friends" in w["word"].lower()), by_id["intro"]["start"] + 4.5)
    free_t = next((w["start"] for w in by_id["stranger"]["words"] if "free" in w["word"].lower()), by_id["stranger"]["start"] + 1.5)

    # Pre-build black gradient bottom backing for legibility
    grad_arr = np.zeros((H, W, 4), dtype=np.uint8)
    y_start = int(H * 0.62)
    yy = np.linspace(0.0, 1.0, H - y_start)
    grad_arr[y_start:, :, 3] = (yy[:, None] ** 1.5 * 145).astype(np.uint8)
    bottom_grad = Image.fromarray(grad_arr, mode="RGBA")

    # Pre-render static End Screen hero elements
    end_title_layer = Image.new("RGBA", (W, 380), (0, 0, 0, 0))
    etd = ImageDraw.Draw(end_title_layer)
    etd.text((W // 2 + 8, 175 + 10), "PART 2?", font=font_end_big, fill=(0, 0, 0, 220), anchor="mm", stroke_width=16, stroke_fill=(0, 0, 0, 220))
    etd.text((W // 2, 175), "PART 2?", font=font_end_big, fill=(255, 232, 0, 255), anchor="mm", stroke_width=14, stroke_fill=(0, 0, 0, 255))

    rng = random.Random(1234)
    # Deterministic shake offsets
    shakes = [(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(total_frames + 10)]

    cmd = [
        "ffmpeg", "-y", "-loglevel", "warning",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{W}x{H}",
        "-pix_fmt", "rgb24",
        "-r", str(FPS),
        "-i", "-",
        "-i", audio_path,
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "19",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        out_video,
    ]
    print(f"Rendering {total_frames} frames ({total_dur:.2f}s) -> {out_video}")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    seg_idx = 0
    for fi in range(total_frames):
        cur_t = fi / FPS
        while seg_idx < len(segments) - 1 and cur_t >= segments[seg_idx]["end"]:
            seg_idx += 1
        seg = segments[seg_idx]
        sid = seg["id"]
        local_t = max(0.0, cur_t - seg["start"])
        u = min(1.0, local_t / max(0.001, seg["duration"]))

        sx, sy = shakes[fi]
        src = images[seg["image"]]

        flash_alpha = 0.0
        flash_color = (255, 255, 255)
        chroma_px = 0
        frame_vig = vig_dark
        show_speed = False

        if sid == "hook":
            # Punchy hook zoom + shake on "WRONG!"
            zoom = 1.0 + 0.16 * (1.0 - ease_in_out(u * 0.85))
            dx, dy = 0.0, -0.08 + 0.12 * u
            if cur_t >= hook_wrong_t - 0.04:
                dt = cur_t - (hook_wrong_t - 0.04)
                decay = math.exp(-dt * 4.5)
                zoom += 0.11 * decay
                dx += sx * 0.18 * decay
                dy += sy * 0.18 * decay
                if dt < 0.14:
                    flash_alpha = 0.52 * (1.0 - dt / 0.14)
                    flash_color = (255, 70, 70)
                if dt < 0.22:
                    chroma_px = int(12 * (1.0 - dt / 0.22))
                show_speed = True
            frame_vig = vig_dark

        elif sid == "intro":
            # Smooth slow pull-back revealing broke avatar on empty street
            zoom = 1.18 - 0.15 * ease_in_out(u)
            dx = -0.06 + 0.12 * u
            dy = -0.06 + 0.10 * u
            if local_t < 0.16:
                flash_alpha = 0.35 * (1.0 - local_t / 0.16)

        elif sid == "job":
            # Upbeat push in to burger shop interview
            zoom = 1.0 + 0.13 * ease_in_out(u)
            dx = -0.08 + 0.14 * u
            dy = 0.08 - 0.12 * u
            if local_t < 0.14:
                flash_alpha = 0.25 * (1.0 - local_t / 0.14)

        elif sid == "drama":
            # Hard record-scratch flash cut + frantic camera shake!
            zoom = 1.02 + 0.18 * ease_in_out(u)
            beat_pulse = abs(math.sin(local_t * math.pi * 2.46))
            zoom += 0.028 * beat_pulse
            shake_amp = 0.12 * math.exp(-local_t * 1.4) + 0.035
            dx = sx * shake_amp
            dy = sy * shake_amp - 0.05
            if local_t < 0.16:
                flash_alpha = 0.72 * (1.0 - local_t / 0.16)
                chroma_px = int(16 * (1.0 - local_t / 0.16))
            frame_vig = vig_drama

        elif sid == "stranger":
            # Smooth mysterious drift toward glowing golden key
            zoom = 1.02 + 0.14 * ease_in_out(u)
            dx = -0.14 + 0.28 * ease_in_out(u)
            dy = -0.04 + 0.06 * u
            if local_t < 0.18:
                flash_alpha = 0.32 * (1.0 - local_t / 0.18)

        elif sid == "reveal":
            # Creepy slow zoom straight into neon-red pedestal & staring mannequins
            zoom = 1.0 + 0.24 * (u ** 1.15)
            dx = 0.04 * math.sin(local_t * 0.9)
            dy = -0.04 - 0.16 * u
            # Heartbeat pulses
            for hb_t in (1.05, 1.29, 1.95, 2.19):
                dt = abs(local_t - hb_t)
                if dt < 0.18:
                    zoom += 0.035 * (1.0 - dt / 0.18)
            if local_t < 0.22:
                flash_alpha = 0.65 * (1.0 - local_t / 0.22)
                flash_color = (255, 20, 30)
            if 0.18 < local_t < 0.38:
                chroma_px = 9
            frame_vig = vig_red

        elif sid == "ending":
            # Explosive panic run + speed lines + shake!
            zoom = 1.03 + 0.17 * ease_in_out(u)
            decay = math.exp(-local_t * 2.4)
            dx = sx * (0.17 * decay + 0.045)
            dy = sy * (0.17 * decay + 0.045) - 0.05
            if local_t < 0.15:
                flash_alpha = 0.62 * (1.0 - local_t / 0.15)
                chroma_px = int(14 * (1.0 - local_t / 0.15))
            show_speed = True
            frame_vig = vig_dark

        else:  # endscreen
            src = blurred_reveal
            zoom = 1.08 + 0.12 * ease_in_out(u)
            dx = 0.0
            dy = -0.08
            if local_t < 0.2:
                flash_alpha = 0.55 * (1.0 - local_t / 0.2)
                flash_color = (255, 45, 55)
            frame_vig = vig_red

        frame = crop_camera(src, zoom=zoom, dx=dx, dy=dy)

        if chroma_px > 0:
            frame = apply_chromatic_split(frame, px=chroma_px)

        rgba = frame.convert("RGBA")

        if show_speed:
            rgba.alpha_composite(speed_lines)

        rgba.alpha_composite(frame_vig)
        rgba.alpha_composite(bottom_grad)

        # Scene-specific UI callouts & overlays
        if sid == "hook" and cur_t >= hook_wrong_t - 0.05:
            pop = ease_out_back((cur_t - (hook_wrong_t - 0.05)) / 0.22)
            # Top punch banner
            draw_badge(rgba, "BLOXTOWN GONE WRONG", W // 2, 230, scale=min(1.08, pop), bg=(200, 20, 32, 240), border=(255, 230, 0, 255), text_color=(255, 255, 255, 255), icon=None)

        elif sid == "intro":
            # Pop-in broke checklist badges synced to narrator words (above avatar's hair)
            if cur_t >= money_t - 0.05:
                s1 = ease_out_back((cur_t - (money_t - 0.05)) / 0.24)
                draw_badge(rgba, "$0 MONEY", W // 2, 150, scale=s1, icon="x", font_size=40)
            if cur_t >= house_t - 0.05:
                s2 = ease_out_back((cur_t - (house_t - 0.05)) / 0.24)
                draw_badge(rgba, "NO HOUSE", W // 2, 244, scale=s2, icon="x", font_size=40)
            if cur_t >= friends_t - 0.05:
                s3 = ease_out_back((cur_t - (friends_t - 0.05)) / 0.24)
                draw_badge(rgba, "NO FRIENDS", W // 2, 338, scale=s3, icon="x", font_size=40)

        elif sid == "job":
            s_job = ease_out_back(local_t / 0.25)
            draw_badge(rgba, "NEW JOB ATTEMPT", W // 2, 235, scale=s_job, bg=(18, 86, 48, 230), border=(80, 255, 145, 255), icon="dot")

        elif sid == "drama":
            s_d = ease_out_back(local_t / 0.20)
            draw_badge(rgba, "SERVER DRAMA", W // 2, 235, scale=s_d, bg=(195, 28, 28, 240), border=(255, 224, 0, 255), icon="dot")

        elif sid == "stranger" and cur_t >= free_t - 0.15:
            s_f = ease_out_back((cur_t - (free_t - 0.15)) / 0.24)
            draw_badge(rgba, "FREE HOUSE?!", W // 2, 240, scale=s_f, bg=(22, 34, 62, 235), border=(255, 215, 0, 255), text_color=(255, 230, 0, 255), icon="dot")

        elif sid == "ending":
            s_e = ease_out_back(local_t / 0.22)
            draw_badge(rgba, "NEVER AGAIN", W // 2, 235, scale=s_e, bg=(200, 18, 30, 240), border=(255, 255, 255, 255), icon=None)

        # Captions (word-by-word animated)
        if sid != "endscreen":
            chunks = seg_chunks[sid]
            active_chunk = None
            for idx_c, ch in enumerate(chunks):
                ch_start = ch[0]["start"] - 0.08
                ch_end = chunks[idx_c + 1][0]["start"] - 0.08 if idx_c + 1 < len(chunks) else seg["end"]
                if ch_start <= cur_t < ch_end:
                    active_chunk = ch
                    break
            if active_chunk is not None:
                extra_em = None
                last_w = active_chunk[-1]["word"].upper().strip(".,!?")
                if sid == "hook" and last_w == "WRONG" and emoji_skull is not None:
                    extra_em = emoji_skull
                elif sid == "ending" and last_w == "BRO" and emoji_skull is not None:
                    extra_em = emoji_skull
                draw_captions(rgba, active_chunk, cur_t, font_main, font_pop, y_center=1440, extra_emoji=extra_em)
        else:
            # Dramatic dark tint overlay + hero PART 2? card
            dark_veil = Image.new("RGBA", (W, H), (10, 0, 14, 130))
            rgba.alpha_composite(dark_veil)

            pop = ease_out_back(min(1.0, local_t / 0.38))
            pulse = 1.0 + 0.045 * math.sin(local_t * 5.0)
            s_title = max(0.05, pop * pulse)

            tw = max(1, int(end_title_layer.width * s_title))
            th = max(1, int(end_title_layer.height * s_title))
            tl = end_title_layer.resize((tw, th), Image.Resampling.LANCZOS)
            rgba.alpha_composite(tl, (W // 2 - tw // 2, int(H * 0.40 - th // 2)))

            if emoji_eyes is not None:
                eye_s = max(0.05, pop * (1.0 + 0.06 * math.sin(local_t * 4.2 + 1.0)))
                ew = max(1, int(emoji_eyes.width * eye_s))
                eh = max(1, int(emoji_eyes.height * eye_s))
                em = emoji_eyes.resize((ew, eh), Image.Resampling.LANCZOS)
                rgba.alpha_composite(em, (W // 2 - ew // 2, int(H * 0.54 - eh // 2)))

            # CTA pill
            cta_scale = ease_out_back(max(0.0, min(1.0, (local_t - 0.30) / 0.30)))
            draw_badge(rgba, "COMMENT BELOW!", W // 2, int(H * 0.66), scale=cta_scale, bg=(255, 58, 58, 255), border=(255, 255, 255, 255), text_color=(255, 255, 255, 255), icon=None, font_size=62)

            # Tiny branding line at bottom
            sd = ImageDraw.Draw(rgba)
            sd.text((W // 2, int(H * 0.80)), "LIKE FOR PART 2", font=font_end_sub, fill=(255, 255, 255, int(235 * min(1.0, max(0.0, (local_t - 0.45) / 0.3)))), anchor="mm", stroke_width=8, stroke_fill=(0, 0, 0, 220))

        # Flash transition layer
        if flash_alpha > 0.01:
            fl = Image.new("RGBA", (W, H), (*flash_color, int(255 * min(1.0, flash_alpha))))
            rgba.alpha_composite(fl)

        # Progress bar on top
        draw_progress_bar(rgba, cur_t / max(0.001, total_dur))

        # Final subtle fade-out on very last 0.28s
        if total_dur - cur_t < 0.28:
            fade = max(0.0, (total_dur - cur_t) / 0.28)
            black = Image.new("RGBA", (W, H), (0, 0, 0, int(255 * (1.0 - fade))))
            rgba.alpha_composite(black)

        proc.stdin.write(rgba.convert("RGB").tobytes())

        if fi % 150 == 0 or fi == total_frames - 1:
            print(f"  Frame {fi+1}/{total_frames} ({cur_t:.1f}s / {total_dur:.1f}s)")

    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg exited with {ret}")

    size_mb = os.path.getsize(out_video) / (1024 * 1024)
    print(f"DONE! Rendered {out_video} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
