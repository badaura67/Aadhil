"""Copy generated master Roblox scenes and derive additional cinematic camera angles."""

from __future__ import annotations

import shutil
from pathlib import Path
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageDraw

ARTIFACT_DIR = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/1d110842-aeec-427a-92ff-8828c457eecb"
)
OUT_DIR = Path("/home/antigravity/badaura67/Aadhil/last_player_online/assets/scenes")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MASTERS = {
    "s0_title_street.jpg": "s0_title_street_1798306927474.jpg",
    "s1_alex_walking.jpg": "s1_alex_walking_1798306938924.jpg",
    "s1_alex_phone.jpg": "s1_alex_phone_1798306979898.jpg",
    "s2_hospital_ext.jpg": "s2_hospital_ext_1798306938251.jpg",
    "s2_corridor.jpg": "s2_corridor_1798306934257.jpg",
    "s2_alex_phone_call.jpg": "s2_alex_phone_call_1798306978173.jpg",
    "s3_elevator.jpg": "s3_elevator_1798306970284.jpg",
    "s3_lab_wide.jpg": "s3_lab_wide_1798306968908.jpg",
    "s3_monitor_closeup.jpg": "s3_monitor_closeup_1798307044788.jpg",
    "s3_door_slam.jpg": "s3_door_slam_1798307023367.jpg",
    "s4_clone_reveal.jpg": "s4_clone_reveal_1798307109167.jpg",
    "s4_face_to_face.jpg": "s4_face_to_face_1798307029780.jpg",
}


def save_hq(img: Image.Image, name: str) -> None:
    if img.size != (1344, 756):
        img = img.resize((1344, 756), Image.Resampling.LANCZOS)
    img.convert("RGB").save(OUT_DIR / name, "JPEG", quality=93, optimize=True)


def add_vignette(arr: np.ndarray, strength: float = 0.45) -> np.ndarray:
    h, w = arr.shape[:2]
    y, x = np.ogrid[:h, :w]
    cx, cy = w / 2.0, h / 2.0
    dist = np.sqrt(((x - cx) / cx) ** 2 + ((y - cy) / cy) ** 2)
    mask = 1.0 - strength * np.clip((dist - 0.55) / 0.85, 0.0, 1.0) ** 1.8
    return np.clip(arr * mask[..., None], 0, 255)


def make_glitch(img: Image.Image, seed: int = 7) -> Image.Image:
    """Create a dramatic RGB-split + horizontal slice + voxel cube glitch image."""
    rng = np.random.default_rng(seed)
    arr = np.array(img.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]

    # Strong RGB horizontal channel shift
    out = arr.copy()
    out[:, :, 0] = np.roll(arr[:, :, 0], 18, axis=1)  # Red right
    out[:, :, 2] = np.roll(arr[:, :, 2], -18, axis=1)  # Blue left

    # Horizontal tear slices
    for _ in range(18):
        y0 = int(rng.integers(0, h - 24))
        sh = int(rng.integers(4, 26))
        shift = int(rng.integers(-65, 65))
        out[y0 : y0 + sh] = np.roll(out[y0 : y0 + sh], shift, axis=1)
        if rng.random() < 0.4:
            # Cyan or crimson corruption band
            if rng.random() < 0.5:
                out[y0 : y0 + sh, :, 0] *= 0.25
                out[y0 : y0 + sh, :, 1] = np.clip(out[y0 : y0 + sh, :, 1] * 1.45 + 35, 0, 255)
                out[y0 : y0 + sh, :, 2] = np.clip(out[y0 : y0 + sh, :, 2] * 1.55 + 50, 0, 255)
            else:
                out[y0 : y0 + sh, :, 0] = np.clip(out[y0 : y0 + sh, :, 0] * 1.6 + 60, 0, 255)
                out[y0 : y0 + sh, :, 1] *= 0.35
                out[y0 : y0 + sh, :, 2] *= 0.4

    # Scanlines
    out[::3, :, :] *= 0.72

    # Voxel blocks floating off Alex
    res = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(res, "RGBA")
    for _ in range(42):
        bx = int(rng.integers(int(w * 0.12), int(w * 0.88)))
        by = int(rng.integers(int(h * 0.08), int(h * 0.92)))
        bw = int(rng.integers(10, 46))
        bh = int(rng.integers(8, 30))
        color = (
            (0, 235, 255, int(rng.integers(90, 200)))
            if rng.random() < 0.58
            else (255, 45, 70, int(rng.integers(80, 190)))
        )
        draw.rectangle([bx, by, bx + bw, by + bh], fill=color)
    return res


def make_morning_spawn(img: Image.Image) -> Image.Image:
    """Transform the empty night street into an eerie calm sunlit morning spawn."""
    arr = np.array(img.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]

    # Gentle warm lift & brightening (simulating dawn/morning reset after nightmare)
    y_norm = np.linspace(0.0, 1.0, h)[:, None, None]
    # Brighter golden-blue sky gradient at top fading into warm daylight below
    sky_tint = np.array([150.0, 195.0, 238.0])[None, None, :]
    ground_warm = np.array([255.0, 232.0, 195.0])[None, None, :]
    tint = sky_tint * (1.0 - y_norm) + ground_warm * y_norm

    # Exposure & gamma lift
    norm = arr / 255.0
    lifted = np.power(np.clip(norm * 1.65 + 0.07, 0.0, 1.0), 0.72) * 255.0

    # Blend atmospheric daylight wash (stronger in upper sky)
    wash_amt = (0.34 * (1.0 - y_norm) + 0.18 * y_norm)
    blended = lifted * (1.0 - wash_amt) + tint * wash_amt

    # Add warm upper-right morning sun glow
    yy, xx = np.ogrid[:h, :w]
    sx, sy = int(w * 0.78), int(h * 0.16)
    sdist = np.sqrt(((xx - sx) / (w * 0.52)) ** 2 + ((yy - sy) / (h * 0.65)) ** 2)
    sun_glow = np.clip(1.0 - sdist, 0.0, 1.0) ** 2.2
    blended[:, :, 0] += sun_glow * 78.0
    blended[:, :, 1] += sun_glow * 62.0
    blended[:, :, 2] += sun_glow * 30.0

    res = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))
    res = ImageEnhance.Contrast(res).enhance(1.06)
    res = ImageEnhance.Color(res).enhance(1.18)
    return res


def make_uneasy_daylight(img: Image.Image) -> Image.Image:
    """Shift Alex phone close-up toward uncanny overcast pale morning lighting."""
    arr = np.array(img.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    norm = arr / 255.0
    lifted = np.power(np.clip(norm * 1.48 + 0.06, 0.0, 1.0), 0.78) * 255.0
    y_norm = np.linspace(0.0, 1.0, h)[:, None, None]
    overcast = np.array([175.0, 198.0, 214.0])[None, None, :]
    blended = lifted * 0.78 + overcast * 0.22 * (1.0 - 0.35 * y_norm)
    res = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))
    res = ImageEnhance.Color(res).enhance(0.82)
    res = ImageEnhance.Contrast(res).enhance(1.10)
    return res


def main() -> None:
    # 1. Copy master scenes
    for dst_name, src_name in MASTERS.items():
        src = ARTIFACT_DIR / src_name
        if not src.exists():
            raise FileNotFoundError(f"Missing generated master: {src}")
        shutil.copy2(src, OUT_DIR / dst_name)
    print(f"Copied {len(MASTERS)} master scenes.")

    # 2. Shot/reverse-shot close-ups from s4_face_to_face
    f2f = Image.open(OUT_DIR / "s4_face_to_face.jpg")
    w, h = f2f.size  # 1344 x 756

    # Alex close-up (left side)
    alex_cu = f2f.crop((int(w * 0.06), int(h * 0.04), int(w * 0.56), int(h * 0.62)))
    alex_arr = np.array(alex_cu, dtype=np.float32)
    alex_arr = add_vignette(alex_arr, 0.38)
    save_hq(Image.fromarray(alex_arr.astype(np.uint8)), "s4_alex_closeup.jpg")

    # Clone close-up (right side, eerier cold cyan push)
    clone_cu = f2f.crop((int(w * 0.48), int(h * 0.04), int(w * 0.96), int(h * 0.58)))
    clone_arr = np.array(clone_cu, dtype=np.float32)
    clone_arr[:, :, 0] *= 0.86
    clone_arr[:, :, 1] = np.clip(clone_arr[:, :, 1] * 1.05, 0, 255)
    clone_arr[:, :, 2] = np.clip(clone_arr[:, :, 2] * 1.16, 0, 255)
    clone_arr = add_vignette(clone_arr, 0.50)
    save_hq(Image.fromarray(clone_arr.astype(np.uint8)), "s4_clone_closeup.jpg")

    # 3. Dramatic glitch frame of Alex
    save_hq(make_glitch(Image.open(OUT_DIR / "s4_alex_closeup.jpg"), seed=19), "s4_alex_glitch.jpg")
    save_hq(make_glitch(f2f, seed=42), "s4_face_glitch.jpg")

    # 4. Hospital 3rd-floor glowing window punch-in crop
    hosp = Image.open(OUT_DIR / "s2_hospital_ext.jpg")
    hosp_win = hosp.crop((int(w * 0.36), int(h * 0.08), int(w * 0.78), int(h * 0.56)))
    save_hq(hosp_win, "s2_hospital_window.jpg")

    # 5. Lab monitors close-up (shows Alex on multiple screens!)
    lab = Image.open(OUT_DIR / "s3_lab_wide.jpg")
    lab_mon = lab.crop((int(w * 0.42), int(h * 0.22), int(w * 0.98), int(h * 0.82)))
    save_hq(lab_mon, "s3_lab_monitors.jpg")

    # 6. Scene 5 morning calm spawn & uneasy daylight reaction
    save_hq(make_morning_spawn(Image.open(OUT_DIR / "s0_title_street.jpg")), "s5_spawn_street.jpg")
    save_hq(make_morning_spawn(Image.open(OUT_DIR / "s1_alex_walking.jpg")), "s5_spawn_alex.jpg")
    save_hq(make_uneasy_daylight(Image.open(OUT_DIR / "s1_alex_phone.jpg")), "s5_alex_uneasy.jpg")

    # 7. Save quick grid overlay on s3_monitor_closeup to measure exact screen quad
    mon = Image.open(OUT_DIR / "s3_monitor_closeup.jpg").copy()
    draw = ImageDraw.Draw(mon)
    for x in range(0, w, 100):
        draw.line([(x, 0), (x, h)], fill=(255, 255, 0), width=1)
        draw.text((x + 4, 6), str(x), fill=(255, 255, 0))
    for y in range(0, h, 100):
        draw.line([(0, y), (w, y)], fill=(255, 255, 0), width=1)
        draw.text((6, y + 4), str(y), fill=(255, 255, 0))
    mon.save(OUT_DIR / "_debug_monitor_grid.jpg", "JPEG", quality=85)

    print("All derived scenes generated successfully.")


if __name__ == "__main__":
    main()
