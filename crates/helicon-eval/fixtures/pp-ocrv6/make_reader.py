"""Makes the reference fixtures for Helicon's text reader (PP-OCRv6 small recogniser).

Run once, outside Helicon, with the publisher's own Python code (`paddleocr` and `paddlex`
running `paddlepaddle`); Helicon reads only the JSON it writes. Each line is a crop as the
text finder would cut it: a background from a formula and text rendered with the Noto CJK
fonts (`pictures.py`), so no image is committed. Crops at least one and a half times as tall
as they are wide are vertical text: they are turned a quarter anticlockwise first, as the
publisher's `get_rotate_crop_image` turns them (`np.rot90`). For every line it records what
the publisher's pre-processing makes of it (the width it's resized and padded to, and the
SHA-256 of the resized pixels), the three most likely classes at every step with their
probabilities, and the text and score the publisher's decoding reads. The same line through
the publisher's ONNX file, run by ONNX Runtime, is compared too: the largest difference in any
probability, and the text it reads.

    python make_reader.py /path/to/fonts /path/to/PP-OCRv6_small_rec /path/to/PP-OCRv6_small_rec_onnx [folder]

The fonts folder holds the Noto CJK files named in `pictures.py`. Given a folder, every line's
probabilities in full are saved there as `.npy` as well, for checks that aren't committed.
Versions used and the fonts' checksums are written into the file.
"""

import hashlib
import json
import os
import platform
import sys
from importlib import metadata
from pathlib import Path

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import pictures  # noqa: E402

HERE = Path(__file__).parent

SUBTITLE = {"kind": "gradient", "colours": [[20, 30, 70], [90, 40, 110]]}
SIGN = {"kind": "noise", "colours": [[200, 196, 180]], "amplitude": 24, "seed": 7}
BUSY = {
    "kind": "blocks",
    "colours": [[34, 85, 51], [120, 140, 90], [200, 180, 120], [60, 60, 70], [150, 90, 60]],
    "size": 12,
    "seed": 11,
}
FRAME = {"kind": "gradient", "colours": [[230, 225, 210], [120, 150, 190]]}
PAPER = {"kind": "plain", "colours": [[240, 236, 228]]}
DARK = {"kind": "plain", "colours": [[16, 16, 16]]}

WHITE, BLACK = [250, 250, 250], [10, 10, 10]

# name, background, margin, text. Horizontal Japanese, Latin and both mixed; sizes from 12 to
# 64 pixels (read up or down to 48 rows); a line wider than its padding would be at 320; one
# character on its own; and two columns of vertical Japanese, turned before reading.
LINES = [
    ("subtitle", SUBTITLE, 6, {"text": "今日はいい天気ですね。", "font": "sans-bold", "size": 30,
                               "colour": WHITE, "outline": [BLACK, 2]}),
    ("latin", SIGN, 5, {"text": "OPEN 24 HOURS", "font": "sans-bold", "size": 22,
                        "colour": [30, 40, 120]}),
    ("episode", BUSY, 5, {"text": "Episode 12: The Last Train", "font": "sans-bold", "size": 26,
                          "colour": WHITE, "outline": [BLACK, 2]}),
    ("mixed", FRAME, 5, {"text": "第3話「夜明けのOVERDRIVE」", "font": "serif", "size": 28,
                         "colour": BLACK}),
    ("number", PAPER, 3, {"text": "No. 0471-2025", "font": "sans", "size": 16, "colour": BLACK}),
    ("small", PAPER, 2, {"text": "ご注意ください", "font": "sans", "size": 12, "colour": BLACK}),
    ("large", DARK, 8, {"text": "PRESS START", "font": "sans-bold", "size": 64,
                        "colour": [220, 200, 120]}),
    ("wide", FRAME, 5, {"text": "その時、扉が開いた。彼女は振り返らずに、静かに部屋を出ていった。",
                        "font": "serif", "size": 28, "colour": BLACK}),
    ("single", PAPER, 6, {"text": "春", "font": "serif-bold", "size": 72, "colour": [200, 30, 40]}),
    ("sign", SIGN, 6, {"text": "東京駅前", "font": "serif-bold", "size": 40, "vertical": True,
                       "colour": [150, 20, 30]}),
    ("title", DARK, 5, {"text": "第三話", "font": "sans-bold", "size": 30, "vertical": True,
                        "colour": WHITE, "outline": [BLACK, 2]}),
]

TOP = 3


def rounded(values, places):
    return [round(float(v), places) for v in np.asarray(values).reshape(-1)]


def fitted(fonts, item, margin):
    """The crop's width and height and where the text goes, so its ink (and outline) has
    `margin` pixels to every side."""
    item = dict(item, at=[40, 40])
    probe = pictures.text_mask(fonts, 4000, 3000, item)
    grow = item.get("outline", [None, 0])[1]
    ys, xs = np.nonzero(probe)
    left, top = xs.min() - grow - margin, ys.min() - grow - margin
    width = int(xs.max() + grow + margin + 1 - left)
    height = int(ys.max() + grow + margin + 1 - top)
    return width, height, dict(item, at=[int(40 - left), int(40 - top)])


def predictor(folder, engine):
    from paddleocr import TextRecognition

    kw = dict(model_name="PP-OCRv6_small_rec", model_dir=str(folder), device="cpu")
    if engine == "onnxruntime":
        kw.update(engine="onnxruntime", engine_config={"intra_op_num_threads": 8, "inter_op_num_threads": 1})
    else:
        kw.update(cpu_threads=8, enable_mkldnn=False)
    return TextRecognition(**kw).paddlex_predictor


def forward(p, bgr):
    """The publisher's pre-processing and model, as `TextRecPredictor.process` runs them, one
    line to a batch."""
    x = p.pre_tfs["ToBatch"](imgs=p.pre_tfs["ReisizeNorm"](imgs=[bgr]))
    return x[0].shape[3], p.runner(x=x)


def resized(bgr):
    """The resized pixels, as `OCRReisizeNormImg.resize_norm_img` makes them before scaling."""
    import math

    h, w = bgr.shape[:2]
    padded = int(48 * max(320 / 48, w / h))
    if padded > 3200:
        return cv2.resize(bgr, (3200, 48))
    width = min(padded, int(math.ceil(48 * w / h)))
    return cv2.resize(bgr, (width, 48))


def main(fonts_folder, paddle_folder, onnx_folder, folder=None):
    fonts = pictures.Fonts(fonts_folder)
    paddle = predictor(paddle_folder, "paddle")
    onnx = predictor(onnx_folder, "onnxruntime")
    out = []
    for name, back, margin, item in LINES:
        width, height, item = fitted(fonts, item, margin)
        spec = pictures.describe(fonts, name, width, height, back, [item])
        bgr = np.ascontiguousarray(pictures.picture(spec)[:, :, ::-1])
        rotated = height / width >= 1.5
        if rotated:
            bgr = np.ascontiguousarray(np.rot90(bgr))
        small = resized(bgr)
        padded, preds = forward(paddle, bgr)
        _, onnx_preds = forward(onnx, bgr)
        probs = np.asarray(preds[0])[0]
        onnx_probs = np.asarray(onnx_preds[0])[0]
        texts, scores = paddle.post_op(preds)
        onnx_texts, _ = paddle.post_op(onnx_preds)
        if folder:
            np.save(Path(folder) / f"{name}.npy", probs)
        top = np.argsort(-probs, axis=1, kind="stable")[:, :TOP]
        spec["reader"] = {
            "rotated": bool(rotated),
            "input": [int(small.shape[0]), int(small.shape[1])],
            "padded": int(padded),
            "input_sha256": hashlib.sha256(np.ascontiguousarray(small).tobytes()).hexdigest(),
            "classes": top.reshape(-1).tolist(),
            "probabilities": rounded(np.take_along_axis(probs, top, axis=1), 6),
            "text": texts[0],
            "score": round(float(scores[0]), 6),
            "onnx_max_difference": float(np.abs(onnx_probs - probs).max()),
            "onnx_text": onnx_texts[0],
        }
        print(name, f"{width}×{height}", "turned" if rotated else "", spec["reader"]["input"], padded,
              repr(texts[0]), f"{float(scores[0]):.4f}", f"onnx {spec['reader']['onnx_max_difference']:.2e}",
              "same" if onnx_texts[0] == texts[0] else repr(onnx_texts[0]))
        out.append(spec)
    versions = {"python": platform.python_version()}
    for package in ["paddleocr", "paddlex", "paddlepaddle", "onnxruntime", "opencv-contrib-python",
                    "numpy", "pillow"]:
        versions[package] = metadata.version(package)
    result = {"versions": versions, "fonts": fonts.checksums(), "top": TOP, "lines": out}
    (HERE / "reader.json").write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n",
                                     encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
