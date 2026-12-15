"""Makes the reference fixtures for Helicon's crops of tilted lines (`text_reader::crop`).

Run once, outside Helicon, with the publisher's own Python code (`paddlex`, with OpenCV);
Helicon reads only the JSON it writes. Each picture is a background from a formula with text
rendered at an angle with the Noto CJK fonts (`pictures.py`), so no image is committed. Each
crop is cut from four corners as the text finder gives them (whole pixels) by the publisher's
`CropByPolys` for quadrilaterals (`get_minarea_rect_crop`: the least-area rectangle round the
corners, straightened by `cv2.warpPerspective`, turned a quarter when tall). The corners are
the least-area rectangles round each piece of text, as the finder's boxes are, then seeded
random ones: tilted, in perspective, thin, tall, square, and partly outside the picture. For
every crop it records the rectangle's corners as the publisher orders them, the crop's size
and the SHA-256 of its pixels.

    python make_crops.py /path/to/fonts

The fonts folder holds the Noto CJK files named in `pictures.py`. Versions used and the
fonts' checksums are written into the file.
"""

import hashlib
import json
import math
import platform
import sys
from importlib import metadata
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import pictures  # noqa: E402

HERE = Path(__file__).parent

BUSY = {
    "kind": "blocks",
    "colours": [[34, 85, 51], [120, 140, 90], [200, 180, 120], [60, 60, 70], [150, 90, 60]],
    "size": 7,
    "seed": 5,
}
NOISE = {"kind": "noise", "colours": [[120, 110, 140]], "amplitude": 60, "seed": 3}

WHITE, BLACK = [250, 250, 250], [10, 10, 10]

# name, width, height, background, texts: tilted horizontal and vertical lines, as signs in
# video frames are.
PICTURES = [
    ("slanted", 420, 260, BUSY, [
        {"text": "夜明けの街", "font": "sans-bold", "size": 34, "at": [40, 30], "angle": 12,
         "colour": WHITE, "outline": [BLACK, 2]},
        {"text": "OPEN 24H", "font": "sans-bold", "size": 26, "at": [210, 170], "angle": -25,
         "colour": [220, 40, 40]},
        {"text": "東京駅", "font": "serif-bold", "size": 30, "at": [340, 40], "angle": 6,
         "vertical": True, "colour": [250, 230, 120], "outline": [BLACK, 2]},
    ]),
    ("steep", 300, 300, NOISE, [
        {"text": "ドカーン", "font": "sans-bold", "size": 40, "at": [40, 120], "angle": 40,
         "colour": [255, 200, 0], "outline": [BLACK, 3]},
        {"text": "第3話", "font": "serif", "size": 22, "at": [170, 230], "angle": -70,
         "colour": WHITE},
    ]),
]

RANDOM = 24
SEED = 0x5EED


def text_corners(fonts, width, height, item):
    """The least-area rectangle round one piece of text and its outline, in whole pixels, as
    the text finder's boxes are."""
    mask = pictures.text_mask(fonts, width, height, item)
    grow = item.get("outline", [None, 0])[1]
    if grow:
        mask = pictures.dilate(mask, grow)
    ys, xs = np.nonzero(mask)
    rect = cv2.minAreaRect(np.stack([xs, ys], axis=1).astype(np.int32))
    return [[int(round(x)), int(round(y))] for x, y in cv2.boxPoints(rect)]


def random_corners(state, width, height):
    """Seeded corners: a rectangle of random length, thickness and angle, its corners moved a
    little for perspective, some of it possibly outside the picture."""
    values = []
    for _ in range(12):
        state, bits = pictures.splitmix(state)
        values.append(bits / 2.0 ** 64)
    cx = -20 + values[0] * (width + 40)
    cy = -20 + values[1] * (height + 40)
    length = 8 + values[2] * 200
    thick = 4 + values[3] * 56
    if values[4] < 0.3:
        length, thick = thick, length
    angle = (values[5] - 0.5) * math.pi
    c, s = math.cos(angle), math.sin(angle)
    out = []
    for i, (u, v) in enumerate([(-1, -1), (1, -1), (1, 1), (-1, 1)]):
        jx = (values[6 + i] - 0.5) * 12 if values[10] < 0.5 else 0
        jy = (values[(7 + i) % 12] - 0.5) * 12 if values[10] < 0.5 else 0
        x = cx + u * length / 2 * c - v * thick / 2 * s + jx
        y = cy + u * length / 2 * s + v * thick / 2 * c + jy
        out.append([int(round(x)), int(round(y))])
    return state, out


def main(fonts_folder):
    from paddlex.inference.pipelines.components.common.crop_image_regions import CropByPolys

    fonts = pictures.Fonts(fonts_folder)
    cropper = CropByPolys(det_box_type="quad")
    state = SEED
    out = []
    for name, width, height, back, texts in PICTURES:
        spec = pictures.describe(fonts, name, width, height, back, texts)
        bgr = np.ascontiguousarray(pictures.picture(spec)[:, :, ::-1])
        quads = [text_corners(fonts, width, height, item) for item in texts]
        # An upright rectangle, a square, a tall column and a thin line.
        quads += [[[20, 20], [120, 20], [120, 50], [20, 50]],
                  [[60, 60], [100, 60], [100, 100], [60, 100]],
                  [[200, 10], [230, 10], [230, 150], [200, 150]],
                  [[30, 200], [180, 188], [180, 191], [30, 203]]]
        for _ in range(RANDOM):
            state, quad = random_corners(state, width, height)
            quads.append(quad)
        crops = []
        for quad, image in zip(quads, cropper(bgr, quads)):
            _, box = cropper.get_minarea_rect(bgr, np.array(quad).astype(np.int32))
            rgb = np.ascontiguousarray(image[:, :, ::-1])
            crops.append({
                "corners": quad,
                "rectangle": [[float(x), float(y)] for x, y in np.asarray(box, dtype=np.float32)],
                "size": [int(rgb.shape[1]), int(rgb.shape[0])],
                "sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
            })
        spec["crops"] = crops
        print(name, len(crops), "crops")
        out.append(spec)
    versions = {"python": platform.python_version()}
    for package in ["paddlex", "opencv-contrib-python", "numpy", "pillow"]:
        versions[package] = metadata.version(package)
    result = {"versions": versions, "fonts": fonts.checksums(), "pictures": out}
    (HERE / "crops.json").write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n",
                                    encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
