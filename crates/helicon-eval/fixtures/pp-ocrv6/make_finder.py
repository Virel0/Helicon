"""Makes the reference fixtures for Helicon's text finder (PP-OCRv6 small detector).

Run once, outside Helicon, with the publisher's own Python code (`paddleocr` and `paddlex`
running `paddlepaddle`); Helicon reads only the JSON it writes. Each picture is a background
from a formula and text rendered with the Noto CJK fonts (`pictures.py`), so no image is
committed. For every picture it records what the publisher's pre-processing makes of it (the
size it's resized to and the SHA-256 of the resized pixels), the probability map (every row's
and every column's sum, how many points pass the threshold, and two windows of 16 × 16 points
in full), and the boxes and scores the publisher's post-processing finds. The same map from
the publisher's ONNX file, run by ONNX Runtime, is compared too, and the largest difference
is written down.

    python make_finder.py /path/to/fonts /path/to/PP-OCRv6_small_det /path/to/PP-OCRv6_small_det_onnx [maps folder]

The fonts folder holds the Noto CJK files named in `pictures.py`. Given a maps folder, every
full probability map is saved there as `.npy` as well, for checks that aren't committed.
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

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import pictures  # noqa: E402

HERE = Path(__file__).parent

SUBTITLE = {"kind": "gradient", "colours": [[20, 30, 70], [90, 40, 110]]}
SIGN = {"kind": "noise", "colours": [[200, 196, 180]], "amplitude": 24, "seed": 7}
BUSY = {
    "kind": "blocks",
    "colours": [[34, 85, 51], [120, 140, 90], [200, 180, 120], [60, 60, 70], [150, 90, 60]],
    "size": 24,
    "seed": 11,
}
FRAME = {"kind": "gradient", "colours": [[230, 225, 210], [120, 150, 190]]}
DARK = {"kind": "plain", "colours": [[16, 16, 16]]}

WHITE, BLACK = [250, 250, 250], [10, 10, 10]

# name, width, height, background, texts. Sizes cover a picture read as it is (480 × 320), one
# rounded to multiples of 32 (720 × 405, whose width rounds half to even), and two scaled down
# (1280 × 720, and a 1920 × 1080 frame, the size the model reads most).
PICTURES = [
    (
        "subtitle",
        640,
        360,
        SUBTITLE,
        [
            {"text": "今日はいい天気ですね。", "font": "sans-bold", "size": 30, "at": [155, 262],
             "colour": WHITE, "outline": [BLACK, 2]},
            {"text": "明日また会いましょう", "font": "sans-bold", "size": 30, "at": [170, 304],
             "colour": WHITE, "outline": [BLACK, 2]},
        ],
    ),
    (
        "sign",
        480,
        320,
        SIGN,
        [
            {"text": "東京駅前", "font": "serif-bold", "size": 40, "at": [400, 40],
             "vertical": True, "colour": [150, 20, 30]},
            {"text": "OPEN 24 HOURS", "font": "sans-bold", "size": 22, "at": [40, 60],
             "colour": [30, 40, 120]},
            {"text": "やすらぎの湯", "font": "serif", "size": 34, "at": [40, 200],
             "colour": BLACK},
        ],
    ),
    (
        "busy",
        720,
        405,
        BUSY,
        [
            {"text": "Episode 12: The Last Train", "font": "sans-bold", "size": 26, "at": [30, 24],
             "colour": WHITE, "outline": [BLACK, 2]},
            {"text": "ご注意ください", "font": "sans", "size": 16, "at": [520, 90],
             "colour": BLACK},
            {"text": "春", "font": "serif-bold", "size": 96, "at": [300, 150], "colour": [200, 30, 40]},
            {"text": "Welcome home", "font": "sans", "size": 28, "at": [60, 300], "angle": 12,
             "colour": [250, 240, 120], "outline": [BLACK, 1]},
            {"text": "第三話", "font": "serif-bold", "size": 30, "at": [640, 150], "vertical": True,
             "colour": WHITE, "outline": [BLACK, 2]},
        ],
    ),
    (
        "frame",
        1280,
        720,
        FRAME,
        [
            {"text": "PRESS START", "font": "sans-bold", "size": 48, "at": [480, 80],
             "colour": [180, 30, 30]},
            {"text": "放課後の図書室で待っています", "font": "serif", "size": 36, "at": [300, 560],
             "colour": BLACK},
            {"text": "No. 0471-2025", "font": "sans", "size": 20, "at": [60, 660], "colour": BLACK},
        ],
    ),
    (
        "full-hd",
        1920,
        1080,
        DARK,
        [
            {"text": "その時、扉が開いた", "font": "sans-bold", "size": 54, "at": [700, 900],
             "colour": WHITE, "outline": [BLACK, 3]},
            {"text": "CHAPTER 3", "font": "serif-bold", "size": 72, "at": [120, 120],
             "colour": [220, 200, 120]},
        ],
    ),
]

WINDOW = 16


def rounded(values, places):
    return [round(float(v), places) for v in np.asarray(values).reshape(-1)]


def window(prob, top, left):
    height, width = prob.shape
    top = int(min(max(top, 0), height - WINDOW))
    left = int(min(max(left, 0), width - WINDOW))
    return {"top": top, "left": left, "values": rounded(prob[top : top + WINDOW, left : left + WINDOW], 6)}


def predictor(folder, engine):
    from paddleocr import TextDetection

    kw = dict(model_name="PP-OCRv6_small_det", model_dir=str(folder), device="cpu")
    if engine == "onnxruntime":
        kw.update(engine="onnxruntime", engine_config={"intra_op_num_threads": 8, "inter_op_num_threads": 1})
    else:
        kw.update(cpu_threads=8, enable_mkldnn=False)
    return TextDetection(**kw).paddlex_predictor


def forward(p, bgr):
    """The publisher's pre-processing and model, as `TextDetPredictor.process` runs them."""
    resized, shapes = p.pre_tfs["Resize"](imgs=[bgr], limit_side_len=None, limit_type=None)
    x = p.pre_tfs["ToBatch"](imgs=p.pre_tfs["ToCHW"](imgs=p.pre_tfs["Normalize"](imgs=resized)))
    return resized[0], shapes, p.runner(x=x)


def main(fonts_folder, paddle_folder, onnx_folder, maps=None):
    fonts = pictures.Fonts(fonts_folder)
    paddle = predictor(paddle_folder, "paddle")
    onnx = predictor(onnx_folder, "onnxruntime")
    post = paddle.post_op
    settings = {
        "limit_side_len": paddle.pre_tfs["Resize"].limit_side_len,
        "limit_type": paddle.pre_tfs["Resize"].limit_type,
        "thresh": post.thresh,
        "box_thresh": post.box_thresh,
        "unclip_ratio": post.unclip_ratio,
        "max_candidates": post.max_candidates,
    }
    out = []
    for name, width, height, back, texts in PICTURES:
        spec = pictures.describe(fonts, name, width, height, back, texts)
        bgr = np.ascontiguousarray(pictures.picture(spec)[:, :, ::-1])
        resized, shapes, preds = forward(paddle, bgr)
        _, _, onnx_preds = forward(onnx, bgr)
        prob = np.asarray(preds[0])[0, 0].astype(np.float64)
        onnx_diff = float(np.abs(np.asarray(onnx_preds[0])[0, 0] - np.asarray(preds[0])[0, 0]).max())
        boxes, scores = post(preds, shapes)
        boxes, scores = boxes[0], scores[0]
        if maps:
            np.save(Path(maps) / f"{name}.npy", np.asarray(preds[0])[0, 0])
        peak = np.unravel_index(int(np.argmax(prob)), prob.shape)
        first = np.asarray(boxes[0], dtype=np.float64).mean(axis=0) if len(boxes) else [0, 0]
        ratio_h, ratio_w = float(shapes[0][2]), float(shapes[0][3])
        spec["finder"] = {
            "input": [int(resized.shape[0]), int(resized.shape[1])],
            "input_sha256": hashlib.sha256(np.ascontiguousarray(resized).tobytes()).hexdigest(),
            "row_sums": rounded(prob.sum(axis=1), 4),
            "column_sums": rounded(prob.sum(axis=0), 4),
            "above": int((prob > settings["thresh"]).sum()),
            "windows": [
                window(prob, peak[0] - WINDOW // 2, peak[1] - WINDOW // 2),
                window(prob, first[1] * ratio_h - WINDOW // 2, first[0] * ratio_w - WINDOW // 2),
            ],
            "boxes": [[[int(x), int(y)] for x, y in box] for box in boxes],
            "scores": rounded(scores, 6),
            "onnx_max_difference": onnx_diff,
        }
        print(name, spec["finder"]["input"], len(boxes), "boxes", f"onnx {onnx_diff:.2e}")
        out.append(spec)
    versions = {"python": platform.python_version()}
    for package in ["paddleocr", "paddlex", "paddlepaddle", "onnxruntime", "opencv-contrib-python",
                    "pyclipper", "numpy", "pillow"]:
        versions[package] = metadata.version(package)
    result = {"versions": versions, "fonts": fonts.checksums(), "settings": settings, "pictures": out}
    (HERE / "finder.json").write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n",
                                     encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
