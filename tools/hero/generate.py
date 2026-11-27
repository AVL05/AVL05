"""Build the animated and reduced-motion GitHub profile hero from a photo."""

import argparse
from io import BytesIO
import os
from pathlib import Path
from urllib.request import urlretrieve

import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from rembg import new_session, remove


SIZE = (1200, 630)
FPS = 15
SECONDS = 8
MAX_BYTES = 5_000_000
ACCENT = (199, 255, 70)
NAME_COLOR = (248, 249, 243)
ROLE_COLOR = (218, 222, 218)
TEXT_X = 532
STEPS = ("Plan", "Implement", "Audit", "Verify")
ROOT = Path(__file__).resolve().parents[2]
FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


def smooth(value):
    value = np.clip(value, 0, 1)
    return value * value * (3 - 2 * value)


def find_face(photo, cache):
    task = cache / "face_landmarker-float16-v1.task"
    if not task.is_file():
        download = task.with_suffix(".download")
        urlretrieve(FACE_MODEL_URL, download)
        download.replace(task)

    vision = mp.tasks.vision
    options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(task)),
        num_faces=2,
    )
    with vision.FaceLandmarker.create_from_options(options) as detector:
        source = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(photo))
        faces = detector.detect(source).face_landmarks
    if len(faces) != 1:
        raise ValueError(f"Expected one visible face in the photo, found {len(faces)}.")

    points = np.array([(p.x * photo.width, p.y * photo.height) for p in faces[0]])
    edges = vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION
    return points, sorted({tuple(sorted((edge.start, edge.end))) for edge in edges})


def place_portrait(photo, points, cache):
    os.environ["U2NET_HOME"] = str(cache)
    mask = remove(photo, session=new_session("isnet-general-use"), only_mask=True)
    if mask.getextrema()[1] < 128:
        raise ValueError("The segmentation model did not return a usable foreground.")

    min_x, min_y = points.min(axis=0)
    max_x, max_y = points.max(axis=0)
    scale = 250 / (max_y - min_y)
    offset = np.array([253 - scale * (min_x + max_x) / 2, 153 - scale * min_y])
    inverse = (1 / scale, 0, -offset[0] / scale, 0, 1 / scale, -offset[1] / scale)
    segment = photo.copy()
    segment.putalpha(mask)
    portrait = segment.transform(SIZE, Image.Transform.AFFINE, inverse, Image.Resampling.BICUBIC)

    # Feather the frame edges while preserving the face and the original photo colors.
    x = np.arange(SIZE[0])[None, :]
    y = np.arange(SIZE[1])[:, None]
    opacity = smooth((x - 6) / 55) * smooth((510 - x) / 84)
    opacity = opacity * smooth((605 - y) / 110) * smooth((y - 16) / 35)
    alpha = np.asarray(portrait.getchannel("A")) * opacity
    portrait.putalpha(Image.fromarray(alpha.astype(np.uint8)))
    return portrait, points * scale + offset


def make_layout(bold_path, regular_path):
    x, y = np.meshgrid(np.arange(SIZE[0]), np.arange(SIZE[1]))
    glow = np.exp(-(((x - 242) / 300) ** 2 + ((y - 287) / 300) ** 2))
    background = np.array([9, 11, 12]) + glow[..., None] * [9, 10, 9]
    canvas = Image.fromarray(background.astype(np.uint8))
    draw = ImageDraw.Draw(canvas)
    bold = ImageFont.truetype(bold_path, 90)
    regular = ImageFont.truetype(regular_path, 44)
    label = ImageFont.truetype(bold_path, 44)
    step_font = ImageFont.truetype(regular_path, 27)
    for text, top, font, color in (
        ("Applied AI", 111, label, ACCENT),
        ("Alex Vicente", 182, bold, NAME_COLOR),
        ("López", 274, bold, NAME_COLOR),
        ("Junior Full-Stack Developer", 398, regular, ROLE_COLOR),
    ):
        if TEXT_X + draw.textlength(text, font=font) > SIZE[0] - 40:
            raise ValueError(f"The chosen fonts leave too little space for {text!r}.")
        draw.text((TEXT_X, top), text, font=font, fill=color, anchor="lt")

    draw.line((TEXT_X, 475, 1145, 475), fill=(65, 70, 69), width=1)
    draw.line((57, 68, 128, 68), fill=ACCENT, width=3)
    draw.line((57, 68, 57, 107), fill=ACCENT, width=3)
    draw.line((449, 555, 478, 555), fill=ACCENT, width=3)
    draw.line((478, 526, 478, 555), fill=ACCENT, width=3)

    positions = []
    x = TEXT_X
    for index, step in enumerate(STEPS):
        width = round(draw.textlength(step, font=step_font))
        positions.append((x, width))
        draw.text((x, 505), step, font=step_font, fill=(171, 180, 177), anchor="lt")
        x += width + 16
        if index < len(STEPS) - 1:
            draw.line((x, 516, x + 13, 516), fill=(124, 133, 131), width=2)
            draw.line((x + 8, 511, x + 13, 516, x + 8, 521), fill=(124, 133, 131), width=2)
            x += 29
    return canvas.convert("RGBA"), step_font, positions


def particle_field(portrait):
    rng = np.random.default_rng(22)
    rgba = np.asarray(portrait)
    particles = []
    for y in range(32, 604, 7):
        for x in range(11, 511, 7):
            sx, sy = x + rng.integers(-2, 3), y + rng.integers(-2, 3)
            r, g, b, alpha = map(int, rgba[sy, sx])
            if alpha < 70:
                continue
            dx = (sx - 245) * 0.53 + rng.uniform(-90, 90)
            dy = (sy - 300) * 0.19 + rng.uniform(-62, 49)
            particles.append((sx, sy, dx, dy, rng.integers(1, 4), rng.random(), (r, g, b, alpha)))
    return particles


def render_particles(canvas, portrait, particles, t):
    spread = min(smooth((t - 0.55) / 1.1), smooth((3.1 - t) / 1.05))
    faded = portrait.copy()
    faded.putalpha(portrait.getchannel("A").point(lambda a: round(a * (1 - spread))))
    canvas.alpha_composite(faded)

    layer = Image.new("RGBA", SIZE)
    draw = ImageDraw.Draw(layer)
    for x, y, dx, dy, radius, delay, color in particles:
        move = smooth((spread - 0.22 * delay) / (1 - 0.22 * delay))
        px, py = round(x + move * dx), round(y + move * dy)
        opacity = round(color[3] * smooth(spread * 3) * 0.92)
        draw.ellipse((px - radius, py - radius, px + radius, py + radius), fill=(*color[:3], opacity))
    canvas.alpha_composite(layer)


def make_mesh(points, edges):
    overlay = Image.new("RGBA", SIZE)
    draw = ImageDraw.Draw(overlay)
    for start, end in edges:
        draw.line([tuple(points[start]), tuple(points[end])], fill=(*ACCENT, 123), width=1)
    for x, y in points:
        draw.ellipse((x - 1.5, y - 1.5, x + 1.5, y + 1.5), fill=(*ACCENT, 235))
    return overlay


def render_scan(canvas, mesh, points, t):
    progress = smooth((t - 3.15) / 1.32)
    y0 = max(0, round(points[:, 1].min()) - 36)
    y1 = min(SIZE[1], round(points[:, 1].max()) + 37)
    row = round(y0 + (y1 - y0) * progress)
    revealed = mesh.crop((0, 0, SIZE[0], row))
    strength = smooth((5.72 - t) / 0.67)
    revealed.putalpha(revealed.getchannel("A").point(lambda a: round(a * strength)))
    canvas.alpha_composite(revealed)

    intensity = min(smooth((t - 3.15) / 0.19), smooth((4.47 - t) / 0.25))
    if intensity > 0:
        beam = Image.new("RGBA", SIZE)
        draw = ImageDraw.Draw(beam)
        left, right = round(points[:, 0].min()) - 55, round(points[:, 0].max()) + 55
        for delta in range(-10, 11):
            alpha = round((125 / (1 + abs(delta))) * intensity)
            draw.line((left, row + delta, right, row + delta), fill=(*ACCENT, alpha))
        draw.line((left + 13, row, right - 13, row), fill=(*ACCENT, round(244 * intensity)), width=2)
        canvas.alpha_composite(beam)


def render_steps(canvas, step_font, positions, t):
    draw = ImageDraw.Draw(canvas)
    for index, (step, (x, width)) in enumerate(zip(STEPS, positions)):
        elapsed = t - (5.72 + index * 0.49)
        glow = min(smooth(elapsed / 0.12), smooth((0.49 - elapsed) / 0.12))
        if glow > 0:
            color = tuple(round(a + (b - a) * glow) for a, b in zip((171, 180, 177), ACCENT))
            draw.text((x, 505), step, font=step_font, fill=color, anchor="lt")
            draw.line((x, 540, x + round(width * smooth(elapsed / 0.27)), 540), fill=color, width=3)


def animate(layout, portrait, points, edges):
    plate, step_font, positions = layout
    resting = Image.alpha_composite(plate, portrait)
    still = resting.convert("RGB")
    particles = particle_field(portrait)
    mesh = make_mesh(points, edges)
    frames = []
    for index in range(FPS * SECONDS):
        t = index / FPS
        if 0.55 < t < 3.1:
            frame = plate.copy()
            render_particles(frame, portrait, particles, t)
        elif 3.15 < t < 5.72:
            frame = resting.copy()
            render_scan(frame, mesh, points, t)
        elif 5.72 <= t < 7.74:
            frame = resting.copy()
            render_steps(frame, step_font, positions, t)
        else:
            frames.append(still)
            continue
        frames.append(frame.convert("RGB"))
    return frames


def export(frames, output):
    boundaries = [round(i * 1000 / FPS) for i in range(len(frames) + 1)]
    durations = [end - start for start, end in zip(boundaries, boundaries[1:])]
    for quality in (84, 76, 68, 60):
        buffer = BytesIO()
        frames[0].save(
            buffer, "WEBP", save_all=True, append_images=frames[1:], duration=durations,
            loop=0, quality=quality, method=4,
        )
        if buffer.tell() < MAX_BYTES:
            break
    else:
        raise ValueError("Could not encode the animation below 5 MB.")
    output.mkdir(parents=True, exist_ok=True)
    (output / "hero.webp").write_bytes(buffer.getvalue())
    frames[0].save(output / "hero-static.webp", quality=92, method=6)
    print(f"Saved both WebPs to {output} ({buffer.tell():,} bytes animated).")


def main():
    system_fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    default_cache = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache")) / "AVL05" / "hero-models"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "assets")
    parser.add_argument("--cache", type=Path, default=default_cache)
    parser.add_argument("--bold-font", default=str(system_fonts / "arialbd.ttf"))
    parser.add_argument("--regular-font", default=str(system_fonts / "arial.ttf"))
    args = parser.parse_args()
    cache = args.cache.resolve()
    if cache.is_relative_to(ROOT):
        parser.error("--cache must be outside this repository.")
    cache.mkdir(parents=True, exist_ok=True)
    with Image.open(args.photo) as original:
        photo = ImageOps.exif_transpose(original).convert("RGB")
    photo.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
    points, edges = find_face(photo, cache)
    portrait, points = place_portrait(photo, points, cache)
    layout = make_layout(args.bold_font, args.regular_font)
    export(animate(layout, portrait, points, edges), args.output)


if __name__ == "__main__":
    main()
