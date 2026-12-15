"""The pictures the PP-OCRv6 fixtures are made from, shared by `make_finder.py` and
`make_reader.py`.

A picture is a background made from a formula and layers of one colour each, painted in order
over it where their mask is set. The masks are text rendered here, without anti-aliasing, with
the Noto CJK fonts (SIL Open Font License 1.1), and kept as runs: the lengths of alternating
unset and set stretches, row by row, starting with an unset one. `helicon-eval` builds the same
picture from the same numbers (`crates/helicon-eval/src/pictures.rs`), so the fixtures hold
no image, only how to make one, and every pixel both sides read is the same.
"""

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

MASK = (1 << 64) - 1

# The font files used, from Noto CJK 2.004 (OFL-1.1); the first face of each is Japanese.
FONTS = {
    "sans": "NotoSansCJK-Regular.ttc",
    "sans-bold": "NotoSansCJK-Bold.ttc",
    "serif": "NotoSerifCJK-Regular.ttc",
    "serif-bold": "NotoSerifCJK-Bold.ttc",
}


def splitmix(state):
    """The next state and output of SplitMix64."""
    state = (state + 0x9E3779B97F4A7C15) & MASK
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return state, z ^ (z >> 31)


def background(spec, width, height):
    """The background as an RGB array: `plain` (one colour), `gradient` (from the first
    colour at the top left to the second at the bottom right), `noise` (a colour with grey
    noise of up to `amplitude` either way) or `blocks` (squares of `size` pixels, each a colour
    of the palette picked at random)."""
    kind = spec["kind"]
    out = np.zeros((height, width, 3), dtype=np.int64)
    if kind == "plain":
        out[:, :] = spec["colours"][0]
    elif kind == "gradient":
        a = np.array(spec["colours"][0], dtype=np.int64)
        b = np.array(spec["colours"][1], dtype=np.int64)
        span = width + height - 2
        t = np.add.outer(np.arange(height), np.arange(width))[:, :, None]
        out = (a * (span - t) + b * t) // span
    elif kind == "noise":
        base = np.array(spec["colours"][0], dtype=np.int64)
        amplitude = spec["amplitude"]
        state = spec["seed"]
        noise = np.zeros(width * height, dtype=np.int64)
        for i in range(width * height):
            state, bits = splitmix(state)
            noise[i] = bits % (2 * amplitude + 1) - amplitude
        out = np.clip(base + noise.reshape(height, width, 1), 0, 255)
    elif kind == "blocks":
        palette = spec["colours"]
        size = spec["size"]
        across = (width + size - 1) // size
        for y in range(height):
            for x in range(width):
                _, bits = splitmix(spec["seed"] + (y // size) * across + x // size)
                out[y, x] = palette[bits % len(palette)]
    else:
        raise ValueError(kind)
    return out.astype(np.uint8)


def runs(mask):
    """A boolean mask as the lengths of its alternating unset and set runs, row by row."""
    flat = mask.reshape(-1).astype(np.int8)
    edges = np.flatnonzero(np.diff(flat)) + 1
    bounds = np.concatenate([[0], edges, [flat.size]])
    lengths = np.diff(bounds).tolist()
    if flat[0]:
        lengths = [0] + lengths
    return lengths


def from_runs(lengths, width, height):
    flat = np.zeros(width * height, dtype=bool)
    at, on = 0, False
    for n in lengths:
        if on:
            flat[at : at + n] = True
        at += n
        on = not on
    assert at == width * height
    return flat.reshape(height, width)


def picture(spec):
    """The picture `spec` describes, RGB, `[height, width, 3]` uint8."""
    width, height = spec["width"], spec["height"]
    out = background(spec["background"], width, height)
    for layer in spec["layers"]:
        mask = from_runs(layer["runs"], width, height)
        out[mask] = layer["colour"]
    return out


class Fonts:
    """The fonts, from a folder holding the files in `FONTS`."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.cache = {}

    def get(self, name, size):
        key = (name, size)
        if key not in self.cache:
            self.cache[key] = ImageFont.truetype(str(self.folder / FONTS[name]), size, index=0)
        return self.cache[key]

    def checksums(self):
        return {
            file: hashlib.sha256((self.folder / file).read_bytes()).hexdigest()
            for file in sorted(set(FONTS.values()))
        }


def text_mask(fonts, width, height, item):
    """The mask of one piece of text: horizontal at `at` (its top left), or `vertical`, one
    character under another from `at`, each centred on the column; `angle` turns it about its
    centre, in degrees anticlockwise."""
    font = fonts.get(item["font"], item["size"])
    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    draw.fontmode = "1"
    x, y = item["at"]
    if item.get("vertical"):
        step = round(item["size"] * 1.1)
        for i, ch in enumerate(item["text"]):
            left, _, right, _ = draw.textbbox((0, 0), ch, font=font)
            draw.text((x + (item["size"] - (right - left)) // 2 - left, y + i * step), ch, 255, font=font)
    else:
        draw.text((x, y), item["text"], 255, font=font)
    angle = item.get("angle", 0)
    if angle:
        box = canvas.getbbox()
        centre = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        canvas = canvas.rotate(angle, resample=Image.NEAREST, center=centre)
    return np.asarray(canvas) > 127


def dilate(mask, radius):
    """The mask grown by a disc of `radius` pixels."""
    out = mask.copy()
    height, width = mask.shape
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy > radius * radius:
                continue
            shifted = np.zeros_like(mask)
            ys = slice(max(dy, 0), height + min(dy, 0))
            xs = slice(max(dx, 0), width + min(dx, 0))
            yd = slice(max(-dy, 0), height + min(-dy, 0))
            xd = slice(max(-dx, 0), width + min(-dx, 0))
            shifted[ys, xs] = mask[yd, xd]
            out |= shifted
    return out


def layers(fonts, width, height, texts):
    """The layers for `texts`: an outline under each piece that asks for one, then the text."""
    out = []
    for item in texts:
        mask = text_mask(fonts, width, height, item)
        if item.get("outline"):
            colour, radius = item["outline"]
            out.append({"colour": colour, "runs": runs(dilate(mask, radius))})
        out.append({"colour": item["colour"], "runs": runs(mask)})
    return out


def describe(fonts, name, width, height, back, texts):
    """A picture's description, as the fixtures keep it."""
    return {
        "name": name,
        "width": width,
        "height": height,
        "background": back,
        "layers": layers(fonts, width, height, texts),
        "texts": [item["text"] for item in texts],
    }
