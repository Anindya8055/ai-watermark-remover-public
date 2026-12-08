"""Synthetic watermark dataset generator targeting the user's real styles:

  A. Tiled cursive script text with (c) prefix  — "Christopher Campbell" style
  B. Single large faint wordmark + geometric logo mark, corner-placed — "Zoner" style
  C. Bold tiled caps text, diagonal — "PROOF" style
  D. Single large, mostly-opaque, bold-italic-serif text, centered, non-tiled
     — "Mark Jacob" style. Added after real-world testing showed this shape
     (big solid centered wordmark spanning both light and dark background
     regions in one instance) wasn't covered by A-C, causing partial misses
     on some letters and, combined with a poorly-generalizing checkpoint,
     false-positive bleed into foreground subjects (e.g. a car) near it.
  E. Clean image, empty mask (negative sample — keeps false positives at zero)

Each __getitem__ composites a random style onto a random background photo and
returns (image_tensor 3xHxW float 0-1, mask_tensor 1xHxW float 0/1).
"""
import glob
import math
import random

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import Dataset

SCRIPT_FONTS = [
    r"C:\Windows\Fonts\BRUSHSCI.TTF",
    r"C:\Windows\Fonts\FRSCRIPT.TTF",
    r"C:\Windows\Fonts\Gabriola.ttf",
    r"C:\Windows\Fonts\Inkfree.ttf",
    r"C:\Windows\Fonts\MISTRAL.TTF",
    r"C:\Windows\Fonts\SCRIPTBL.TTF",
]
BOLD_FONTS = [
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\impact.ttf",
    r"C:\Windows\Fonts\verdanab.ttf",
]
# Bold-italic-serif — distinct family from BOLD_FONTS (sans) and SCRIPT_FONTS
# (cursive): the "Mark Jacob" style uses this kind of face.
ITALIC_SERIF_FONTS = [
    r"C:\Windows\Fonts\georgiaz.ttf",   # Georgia Bold Italic
    r"C:\Windows\Fonts\timesbi.ttf",    # Times New Roman Bold Italic
    r"C:\Windows\Fonts\GILSANUB.TTF",   # Gill Sans Ultra Bold (condensed-ish)
    r"C:\Windows\Fonts\CALISTB.TTF",    # Calisto MT Bold
]

NAMES = ["Christopher Campbell", "Sarah Mitchell Photo", "J. Anderson Images",
         "Maria Lopez", "David Chen Photography", "Emma Wilson", "PhotoArt Studio"]
CAPS = ["PROOF", "SAMPLE", "PREVIEW", "DRAFT", "COPY", "SAMPLE TEXT", "DEMO"]
BRANDS = ["Zoner", "Photo Studio X", "PixelPro Editor", "FotoMax", "SnapLab Pro",
          "ImageWorks", "StudioOne"]
LARGE_NAMES = ["Mark Jacob", "Alex Turner", "Sophie Bennett", "James Walker",
               "Olivia Grant", "Daniel Reyes", "Grace Kim", "Ethan Brooks"]


def _rand_font(paths, size):
    for _ in range(4):
        try:
            return ImageFont.truetype(random.choice(paths), size)
        except OSError:
            continue
    return ImageFont.load_default()


def _text_stamp(text, font, fill):
    """Render text onto its own tight RGBA layer, rotated."""
    probe = Image.new("RGBA", (8, 8))
    d = ImageDraw.Draw(probe)
    bbox = d.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0] + 8, bbox[3] - bbox[1] + 8
    stamp = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    ImageDraw.Draw(stamp).text((4 - bbox[0], 4 - bbox[1]), text, font=font, fill=fill)
    return stamp


def _apply_tiled(base, layer_draw_fn, angle_range=(-40, 40)):
    w, h = base.size
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    stamp = layer_draw_fn()
    angle = random.uniform(*angle_range)
    stamp = stamp.rotate(angle, expand=True, resample=Image.BICUBIC)
    sw, sh = stamp.size
    step_x = int(sw * random.uniform(1.05, 1.6))
    step_y = int(sh * random.uniform(1.0, 1.7))
    off = random.randint(-sw // 2, 0)
    y = random.randint(-sh // 2, 0)
    row = 0
    while y < h:
        x = off + (step_x // 2 if row % 2 else 0)
        while x < w:
            layer.alpha_composite(stamp, (x, y))
            x += step_x
        y += step_y
        row += 1
    return layer


def style_script_tiled(base):
    """Style A: cursive photographer credit, tiled."""
    w, h = base.size
    text = ("\N{COPYRIGHT SIGN} " if random.random() < 0.8 else "") + random.choice(NAMES)
    size = random.randint(int(h * 0.05), int(h * 0.10))
    font = _rand_font(SCRIPT_FONTS, size)
    # cyan-ish / white / light gray, semi-transparent (like real credit watermarks)
    color = random.choice([
        (140, 220, 235), (255, 255, 255), (210, 210, 215), (170, 200, 255),
    ])
    alpha = random.randint(80, 170)
    return _apply_tiled(base, lambda: _text_stamp(text, font, color + (alpha,)),
                        angle_range=(-15, 15))


def style_caps_tiled(base):
    """Style C: bold caps, diagonal tiled."""
    w, h = base.size
    text = random.choice(CAPS)
    size = random.randint(int(h * 0.06), int(h * 0.13))
    font = _rand_font(BOLD_FONTS, size)
    color = random.choice([(255, 255, 255), (230, 230, 230), (200, 200, 200)])
    alpha = random.randint(90, 200)
    return _apply_tiled(base, lambda: _text_stamp(text, font, color + (alpha,)),
                        angle_range=(-45, 45))


def style_corner_logo(base):
    """Style B: single large faint wordmark + geometric mark, corner-placed."""
    w, h = base.size
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    alpha = random.randint(60, 150)
    col = random.choice([(255, 255, 255), (240, 240, 240), (215, 215, 220)]) + (alpha,)

    size = random.randint(int(h * 0.06), int(h * 0.11))
    font = _rand_font(BOLD_FONTS, size)
    lines = random.sample(BRANDS, k=random.choice([1, 2]))

    corner = random.choice(["br", "bl", "tr", "center-b"])
    text_w = max(d.textbbox((0, 0), t, font=font)[2] for t in lines)
    block_h = int(len(lines) * size * 1.15)
    margin = int(h * 0.04)
    if corner == "br":
        x0, y0 = w - text_w - margin - int(h * 0.14), h - block_h - margin
    elif corner == "bl":
        x0, y0 = margin + int(h * 0.14), h - block_h - margin
    elif corner == "tr":
        x0, y0 = w - text_w - margin - int(h * 0.14), margin
    else:
        x0, y0 = (w - text_w) // 2, h - block_h - margin

    # geometric logo mark left of the text (rounded square / circle / bracket)
    r = int(size * 0.9)
    mx, my = x0 - r - int(size * 0.25), y0 + block_h // 2
    shape = random.choice(["rsq", "circle", "bracket"])
    width = max(3, size // 8)
    if shape == "rsq":
        d.rounded_rectangle((mx - r // 1, my - r, mx + r, my + r), radius=r // 3,
                            outline=col, width=width)
    elif shape == "circle":
        d.ellipse((mx - r, my - r, mx + r, my + r), outline=col, width=width)
    else:
        d.arc((mx - r, my - r, mx + r, my + r), 40, 320, fill=col, width=width)

    for i, t in enumerate(lines):
        d.text((x0, y0 + int(i * size * 1.15)), t, font=font, fill=col)
    return layer


def style_large_centered(base):
    """Style D: single large, mostly-opaque, bold-italic-serif wordmark,
    non-tiled, positioned with generous jitter around center. Deliberately
    large enough to often span both a light and a dark background region in
    one instance -- the "Mark Jacob" case that styles A-C don't cover."""
    w, h = base.size
    text = ("\N{COPYRIGHT SIGN}" if random.random() < 0.7 else "") + random.choice(LARGE_NAMES)
    size = random.randint(int(h * 0.09), int(h * 0.16))
    font = _rand_font(ITALIC_SERIF_FONTS, size)
    # mostly-opaque white/near-white -- much higher alpha floor than the
    # other styles, matching real "big legible credit" watermarks.
    color = random.choice([(255, 255, 255), (250, 250, 245), (245, 245, 255)])
    alpha = random.randint(170, 230)
    stamp = _text_stamp(text, font, color + (alpha,))

    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    max_x = max(1, w - stamp.width)
    max_y = max(1, h - stamp.height)
    # weighted toward center-ish placement, with enough spread to sometimes
    # cross a light/dark boundary in the background.
    cx, cy = (w - stamp.width) // 2, (h - stamp.height) // 2
    jitter_x, jitter_y = int(w * 0.15), int(h * 0.15)
    x = min(max(0, cx + random.randint(-jitter_x, jitter_x)), max_x)
    y = min(max(0, cy + random.randint(-jitter_y, jitter_y)), max_y)
    layer.alpha_composite(stamp, (x, y))
    return layer


class WatermarkSynthDataset(Dataset):
    def __init__(self, bg_glob, size=384, length=2000, clean_fraction=0.15):
        self.paths = sorted(glob.glob(bg_glob))
        assert self.paths, f"no backgrounds match {bg_glob}"
        self.size = size
        self.length = length
        self.clean_fraction = clean_fraction

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        rng_path = random.choice(self.paths)
        base = Image.open(rng_path).convert("RGB")
        # random crop/resize to square training size
        s = self.size
        scale = random.uniform(1.0, 1.5)
        base = base.resize((int(s * scale), int(s * scale)))
        left = random.randint(0, base.width - s)
        top = random.randint(0, base.height - s)
        base = base.crop((left, top, left + s, top + s)).convert("RGBA")

        if random.random() < self.clean_fraction:
            layer = Image.new("RGBA", (s, s), (0, 0, 0, 0))  # clean, empty mask
        else:
            style = random.choices(
                [style_script_tiled, style_corner_logo, style_caps_tiled, style_large_centered],
                weights=[0.3, 0.25, 0.2, 0.25],
            )[0]
            layer = style(base)

        composed = Image.alpha_composite(base, layer).convert("RGB")
        mask = (np.array(layer)[:, :, 3] > 12).astype(np.float32)

        img = torch.from_numpy(np.array(composed)).permute(2, 0, 1).float() / 255.0
        mask_t = torch.from_numpy(mask).unsqueeze(0)
        return img, mask_t
