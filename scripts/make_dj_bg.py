#!/usr/bin/env python3
"""Universal DJ beat-reactive spectrum ring background generator for static album covers.

Produces a 1920x1080 30fps yuv420p MP4 background (`03_video_bg/pv_bg.mp4`) featuring:
- Automatic black-border trimming on source cover art.
- Darkened, beat-pulsing ambient backdrop for high KTV subtitle contrast.
- Centered circular cover disc (or custom crop box) with 25-160Hz bass-driven pulse scaling.
- 72-band radial FFT audio spectrum ring + neon bloom + floating ambient particles.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# Ensure repository root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.env_utils import get_ffmpeg_bin

WIDTH = 1920
HEIGHT = 1080
FPS = 30


def get_audio_duration(audio_path: Path) -> float:
    """Probe audio duration in seconds via FFmpeg stderr output."""
    ffmpeg = str(get_ffmpeg_bin())
    proc = subprocess.run([ffmpeg, "-i", str(audio_path)], capture_output=True, text=True)
    match = re.search(r"Duration: (\d+):(\d+):(\d+\.\d+)", proc.stderr)
    if not match:
        raise RuntimeError(f"Could not determine audio duration for '{audio_path}'.")
    h, m, s = int(match.group(1)), int(match.group(2)), float(match.group(3))
    return h * 3600.0 + m * 60.0 + s


def hex_to_bgr(hex_str: str) -> tuple[int, int, int]:
    """Convert '#RRGGBB' hex color to OpenCV BGR tuple."""
    cleaned = hex_str.strip().lstrip("#")
    if len(cleaned) != 6:
        raise ValueError(f"Invalid hex color: '{hex_str}'")
    r, g, b = int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16)
    return (b, g, r)


def extract_vivid_palette_bgr(cover_img: Image.Image) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Auto-extract two vivid accent colors (BGR) from the cover art."""
    arr = np.array(cover_img.convert("RGB"), dtype=np.int16)
    sat = arr.max(axis=2) - arr.min(axis=2)
    vivid = arr[sat > 55]
    if len(vivid) < 50:
        return (216, 54, 228), (255, 184, 53)

    # Split vivid pixels by dominant warm/purple vs cool/blue channel
    c1_mask = vivid[:, 0] >= vivid[:, 2] * 0.85
    c2_mask = vivid[:, 2] > vivid[:, 0] * 1.15
    rgb1 = np.median(vivid[c1_mask], axis=0).astype(int) if c1_mask.any() else np.array([228, 54, 216])
    rgb2 = np.median(vivid[c2_mask], axis=0).astype(int) if c2_mask.any() else np.array([53, 184, 255])
    return (int(rgb1[2]), int(rgb1[1]), int(rgb1[0])), (int(rgb2[2]), int(rgb2[1]), int(rgb2[0]))


def extract_audio_features(audio_path: Path, duration: float, fps: int = FPS) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-frame 25-160Hz bass envelope and 72-band logarithmic FFT spectrum."""
    ffmpeg = str(get_ffmpeg_bin())
    sr = 44100
    cmd = [
        ffmpeg, "-y", "-i", str(audio_path),
        "-ac", "1", "-ar", str(sr),
        "-f", "f32le", "pipe:1",
    ]
    raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
    samples = np.frombuffer(raw, dtype=np.float32)

    total_frames = int(math.ceil(duration * fps))
    hop = sr // fps
    win_size = 2048
    window = np.hanning(win_size)
    freqs = np.fft.rfftfreq(win_size, 1.0 / sr)

    bass_mask = (freqs >= 25) & (freqs <= 160)
    num_bins = 72
    band_edges = np.geomspace(40, 12000, num_bins + 1)
    band_masks = [(freqs >= band_edges[b]) & (freqs < band_edges[b + 1]) for b in range(num_bins)]

    bass_env = np.zeros(total_frames, dtype=np.float32)
    spec_frames = np.zeros((total_frames, num_bins), dtype=np.float32)

    for i in range(total_frames):
        center = i * hop
        start = max(0, center - win_size // 2)
        chunk = samples[start:start + win_size]
        if len(chunk) < win_size:
            chunk = np.pad(chunk, (0, win_size - len(chunk)))
        mag = np.abs(np.fft.rfft(chunk * window))
        bass_env[i] = float(np.sqrt(np.mean(mag[bass_mask] ** 2)))
        for b in range(num_bins):
            m = band_masks[b]
            if m.any():
                spec_frames[i, b] = float(np.mean(mag[m]))

    bass_max = float(np.percentile(bass_env, 98)) + 1e-6
    bass_env = np.clip(bass_env / bass_max, 0.0, 1.25)
    for i in range(1, total_frames):
        if bass_env[i] < bass_env[i - 1]:
            bass_env[i] = bass_env[i - 1] * 0.78 + bass_env[i] * 0.22

    spec_frames = np.log1p(spec_frames * 0.35)
    spec_max = float(np.percentile(spec_frames, 98)) + 1e-6
    spec_frames = np.clip(spec_frames / spec_max, 0.0, 1.0)
    for i in range(1, total_frames):
        spec_frames[i] = np.where(
            spec_frames[i] < spec_frames[i - 1],
            spec_frames[i - 1] * 0.72 + spec_frames[i] * 0.28,
            spec_frames[i],
        )

    return bass_env, spec_frames


def prepare_layers(
    cover_path: Path,
    disc_crop_box: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[tuple[int, int, int], tuple[int, int, int]]]:
    """Prepare 1080p dark ambient backdrop and circular centerpiece disc."""
    img = Image.open(cover_path).convert("RGB")
    w, h = img.size

    arr = np.array(img)
    col_mean = arr.mean(axis=(0, 2))
    non_black = np.where(col_mean > 15)[0]
    x0, x1 = (int(non_black[0]), int(non_black[-1]) + 1) if len(non_black) > 10 else (0, w)
    clean_cover = img.crop((x0, 0, x1, h))

    bg = clean_cover.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    bg = bg.filter(ImageFilter.GaussianBlur(radius=42))
    bg_arr = np.array(bg, dtype=np.float32) * 0.36

    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    dist = np.sqrt(((xx - WIDTH / 2.0) / (WIDTH * 0.55)) ** 2 + ((yy - HEIGHT * 0.42) / (HEIGHT * 0.6)) ** 2)
    vignette = np.clip(1.15 - 0.55 * dist, 0.35, 1.0)[..., None]
    bg_arr = np.clip(bg_arr * vignette, 0, 255).astype(np.uint8)
    bg_bgr = cv2.cvtColor(bg_arr, cv2.COLOR_RGB2BGR)

    if disc_crop_box is not None:
        center_crop = img.crop(disc_crop_box)
    else:
        cw, ch = clean_cover.size
        side = min(cw, ch)
        cx0 = (cw - side) // 2
        cy0 = (ch - side) // 2
        center_crop = clean_cover.crop((cx0, cy0, cx0 + side, cy0 + side))

    disc_size = 420
    disc_img = center_crop.resize((disc_size, disc_size), Image.Resampling.LANCZOS).convert("RGBA")

    mask = Image.new("L", (disc_size, disc_size), 0)
    draw = ImageDraw.Draw(mask)
    draw.ellipse((4, 4, disc_size - 4, disc_size - 4), fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=1.5))

    disc_bgr = cv2.cvtColor(np.array(disc_img)[:, :, :3], cv2.COLOR_RGB2BGR)
    disc_alpha = np.array(mask, dtype=np.float32) / 255.0
    palette = extract_vivid_palette_bgr(center_crop)
    return bg_bgr, disc_bgr, disc_alpha, palette


def generate_dj_background(project_dir: Path, *, force: bool = False) -> Path:
    """Render full-track DJ beat-reactive background MP4 to 03_video_bg/pv_bg.mp4."""
    bg_dir = project_dir / "03_video_bg"
    out_mp4 = bg_dir / "pv_bg.mp4"
    if out_mp4.is_file() and out_mp4.stat().st_size > 1_000_000 and not force:
        print(f"[make_dj_bg] Reusing cached DJ background: {out_mp4}")
        return out_mp4

    cover_path = next(
        (bg_dir / name for name in ("cover.jpg", "cover.png", "cover.jpeg") if (bg_dir / name).is_file()),
        None,
    )
    if cover_path is None:
        raise FileNotFoundError(f"No cover image found in '{bg_dir}'.")

    audio_dir = project_dir / "01_audio"
    audio_path = next(
        (audio_dir / name for name in ("original.mp3", "original.wav", "original.flac", "instrumental.wav") if (audio_dir / name).is_file()),
        None,
    )
    if audio_path is None:
        raise FileNotFoundError(f"No source audio found in '{audio_dir}'.")

    meta_path = project_dir / "song_meta.json"
    meta: dict[str, object] = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    crop_box_raw = meta.get("dj_disc_crop")
    crop_box: tuple[int, int, int, int] | None = None
    if isinstance(crop_box_raw, list) and len(crop_box_raw) == 4:
        crop_box = (int(crop_box_raw[0]), int(crop_box_raw[1]), int(crop_box_raw[2]), int(crop_box_raw[3]))

    duration = get_audio_duration(audio_path)
    bass_env, spec_frames = extract_audio_features(audio_path, duration, FPS)
    bg_base, disc_bgr, disc_alpha, auto_palette = prepare_layers(cover_path, crop_box)

    raw_grad = meta.get("gradient_colors")
    if isinstance(raw_grad, list) and len(raw_grad) >= 2:
        col_a = hex_to_bgr(str(raw_grad[0]))
        col_b = hex_to_bgr(str(raw_grad[-1]))
    else:
        col_a, col_b = auto_palette

    ffmpeg = str(get_ffmpeg_bin())
    cmd_enc = [
        ffmpeg, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{WIDTH}x{HEIGHT}", "-pix_fmt", "bgr24",
        "-r", str(FPS), "-i", "pipe:0",
        "-c:v", "libx264", "-preset", "medium", "-crf", "17",
        "-pix_fmt", "yuv420p",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd_enc, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None

    cx, cy = WIDTH // 2, 395
    num_bins = spec_frames.shape[1]
    angles = np.linspace(0, 2 * math.pi, num_bins, endpoint=False) - math.pi / 2

    rng = np.random.default_rng(42)
    num_particles = 36
    p_x = rng.uniform(0, WIDTH, num_particles)
    p_y = rng.uniform(0, HEIGHT, num_particles)
    p_vy = rng.uniform(-2.2, -0.8, num_particles)
    p_r = rng.uniform(2.0, 5.5, num_particles)
    p_col_mix = rng.uniform(0.0, 1.0, num_particles)

    total_frames = len(bass_env)
    for f_idx in range(total_frames):
        bass = float(bass_env[f_idx])
        spec = spec_frames[f_idx]

        frame = np.clip(bg_base.astype(np.float32) * (1.0 + 0.28 * bass), 0, 255).astype(np.uint8)

        particle_layer = np.zeros_like(frame)
        for p in range(num_particles):
            p_y[p] = (p_y[p] + p_vy[p] * (1.0 + 1.8 * bass)) % HEIGHT
            t_p = float(p_col_mix[p])
            p_col = tuple(int(col_a[c] + (col_b[c] - col_a[c]) * t_p) for c in range(3))
            cv2.circle(particle_layer, (int(p_x[p]), int(p_y[p])), int(p_r[p]), p_col, -1, cv2.LINE_AA)
        particle_layer = cv2.GaussianBlur(particle_layer, (9, 9), 0)
        frame = cv2.addWeighted(frame, 1.0, particle_layer, 0.55, 0)

        glow_layer = np.zeros_like(frame)
        pulse_scale = 1.0 + 0.075 * bass
        base_r = int(212 * pulse_scale)

        cv2.circle(glow_layer, (cx, cy), base_r + 14, col_a, 10, cv2.LINE_AA)
        cv2.circle(glow_layer, (cx, cy), base_r + 4, col_b, 5, cv2.LINE_AA)

        for b in range(num_bins):
            ang = angles[b]
            val = float(spec[b])
            bar_len = 12 + int(val * (95 + 45 * bass))
            r1 = base_r + 6
            r2 = r1 + bar_len
            x1, y1 = int(cx + r1 * math.cos(ang)), int(cy + r1 * math.sin(ang))
            x2, y2 = int(cx + r2 * math.cos(ang)), int(cy + r2 * math.sin(ang))

            t_ring = 0.5 + 0.5 * math.sin(ang * 2 + f_idx * 0.04)
            bar_col = tuple(int(col_a[c] + (col_b[c] - col_a[c]) * t_ring) for c in range(3))
            cv2.line(glow_layer, (x1, y1), (x2, y2), bar_col, 5, cv2.LINE_AA)

        bloom = cv2.GaussianBlur(glow_layer, (25, 25), 0)
        frame = cv2.addWeighted(frame, 1.0, bloom, 0.9, 0)
        frame = cv2.addWeighted(frame, 1.0, glow_layer, 0.85, 0)

        cur_d = int(round(disc_bgr.shape[0] * pulse_scale))
        if cur_d % 2 == 1:
            cur_d += 1
        d_resized = cv2.resize(disc_bgr, (cur_d, cur_d), interpolation=cv2.INTER_LINEAR)
        a_resized = cv2.resize(disc_alpha, (cur_d, cur_d), interpolation=cv2.INTER_LINEAR)[..., None]

        x_start = cx - cur_d // 2
        y_start = cy - cur_d // 2
        roi = frame[y_start:y_start + cur_d, x_start:x_start + cur_d].astype(np.float32)
        blended = d_resized.astype(np.float32) * a_resized + roi * (1.0 - a_resized)
        frame[y_start:y_start + cur_d, x_start:x_start + cur_d] = np.clip(blended, 0, 255).astype(np.uint8)

        proc.stdin.write(frame.tobytes())

    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg DJ background encoding failed with exit code {ret}.")

    print(f"[make_dj_bg] Generated DJ background: {out_mp4} ({total_frames} frames)")
    return out_mp4


def main() -> int:
    """CLI entry point for make_dj_bg."""
    parser = argparse.ArgumentParser(description="Generate DJ beat-reactive background MP4.")
    parser.add_argument("project_dir", help="Path to song project directory.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing pv_bg.mp4.")
    args = parser.parse_args()

    generate_dj_background(Path(args.project_dir).resolve(), force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
