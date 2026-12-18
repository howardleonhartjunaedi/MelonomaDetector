"""Simulate a phone photo of an image shown on a screen (laptop/phone display), for training-time augmentation
and for a simulated stress-test condition. It is a SIMULATION: real screen photos must still be measured.

Effects, each randomised:
  1. display at a random scale on an RGB sub-pixel grid  -> re-sampling by the camera makes moire stripes
  2. screen tone: blue-ish white point, gamma and contrast change, lifted blacks
  3. small perspective tilt (phone not parallel to screen) + a dark bezel/room border at the edges
  4. glare: a soft bright ellipse (window/lamp reflection)
  5. camera: slight blur, sensor noise, JPEG compression
"""
import io
import random

import numpy as np
from PIL import Image, ImageFilter


def screen_photo(im: Image.Image, rng: random.Random) -> Image.Image:
    im = im.convert("RGB")
    W = im.width
    # 1. sub-pixel grid at a random display scale, then re-sampled by the "camera" -> moire
    disp = int(W * rng.uniform(1.3, 2.4))
    a = np.asarray(im.resize((disp, disp), Image.Resampling.BILINEAR), np.float32) / 255
    period = rng.choice([3, 4])
    mask = np.ones((disp, disp, 3), np.float32) * rng.uniform(0.55, 0.75)
    for c in range(3):
        mask[:, c::period, c] = 1.0                     # vertical RGB stripes
    mask[::period, :, :] *= rng.uniform(0.75, 0.95)     # row gaps
    a = a * mask
    shot = Image.fromarray(np.uint8(np.clip(a * 255 * rng.uniform(1.25, 1.5), 0, 255)))
    shot = shot.rotate(rng.uniform(-6, 6), resample=Image.Resampling.BILINEAR, expand=False)
    shot = shot.resize((W, W), Image.Resampling.BILINEAR)
    a = np.asarray(shot, np.float32) / 255
    # 2. screen tone
    a = a ** rng.uniform(0.8, 1.25)
    a = a * rng.uniform(0.75, 1.0) + rng.uniform(0.02, 0.12)                  # lower contrast, lifted blacks
    a = a * np.array([rng.uniform(0.88, 1.0), rng.uniform(0.93, 1.02), rng.uniform(1.0, 1.15)], np.float32)
    # 3. perspective-like falloff + dark border (bezel / room) on random sides
    yy, xx = np.mgrid[0:W, 0:W].astype(np.float32) / W
    a *= (1 - rng.uniform(0.0, 0.35) * (xx if rng.random() < 0.5 else 1 - xx))[..., None]
    b = int(W * rng.uniform(0.0, 0.08))
    if b:
        side = rng.choice(["l", "r", "t", "b"])
        if side == "l": a[:, :b] *= 0.08
        if side == "r": a[:, -b:] *= 0.08
        if side == "t": a[:b] *= 0.08
        if side == "b": a[-b:] *= 0.08
    # 4. glare
    if rng.random() < 0.7:
        cx, cy, r = rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9), rng.uniform(0.15, 0.45)
        g = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r)))
        a = a + rng.uniform(0.15, 0.5) * g[..., None]
    a = np.clip(a + np.float32(rng.gauss(0, 1)) * 0 + np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(0.005, 0.025), a.shape).astype(np.float32), 0, 1)
    out = Image.fromarray(np.uint8(a * 255)).filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2)))
    # 5. phone JPEG
    buf = io.BytesIO(); out.save(buf, "JPEG", quality=rng.randint(55, 88))
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


if __name__ == "__main__":  # write a few examples for visual inspection (outside OneDrive)
    import os, sys
    from pathlib import Path
    W = Path(os.environ.get("NUS_WORK_DIR", Path.home() / "nus_skin_work"))
    out = W / "debug" / "screen_sim_examples"; out.mkdir(parents=True, exist_ok=True)
    files = sorted((W / "data" / "skin4_cls" / "val" / "mel").glob("*.jpg"))[:3]
    rng = random.Random(0)
    tiles = []
    for f in files:
        o = Image.open(f).convert("RGB")
        tiles += [o] + [screen_photo(o, rng) for _ in range(3)]
    sheet = Image.new("RGB", (320 * 4, 320 * len(files)))
    for i, t in enumerate(tiles):
        sheet.paste(t.resize((320, 320)), ((i % 4) * 320, (i // 4) * 320))
    sheet.save(out / "contact_sheet.jpg", quality=90)
    print(out / "contact_sheet.jpg")
