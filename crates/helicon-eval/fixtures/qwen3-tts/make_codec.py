"""Makes the reference fixtures for Helicon's speech codec encoder (Qwen3-TTS 12 Hz's).

Run once, outside Helicon, with the publisher's `qwen_tts` package at full precision on the
CPU; Helicon reads only the JSON it writes. The recording is a sum of tones from a formula, so
no voice is committed. It encodes the recording as the publisher's `Qwen3TTSTokenizer.encode`
does and writes every frame's sixteen codes and some frames of what the quantizers read.

    python make_codec.py /path/to/Qwen3-TTS-12Hz-1.7B-Base/speech_tokenizer

Versions used are written into the file.
"""

import hashlib
import importlib.metadata
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np
import torch
import transformers
from qwen_tts import Qwen3TTSTokenizer

HERE = Path(__file__).parent

RATE = 24_000

# 12.5 seconds and a sample: past the 250 frames of the model's published attention window, and
# not a whole number of frames, so the last frame reads past the end.
SAMPLES = 300_001

# Frames whose latent (what the quantizers read) is kept whole.
KEPT = [0, 1, 78, 156]


def sample(n):
    """The recording at sample `n`: a gliding low tone, a pulsing middle one and a high one,
    swelling and fading."""
    t = n / RATE
    tones = (
        0.3 * math.sin(2 * math.pi * 155 * t + 3 * math.sin(2 * math.pi * 0.9 * t))
        + 0.12 * math.sin(2 * math.pi * 1230 * t) * (0.6 + 0.4 * math.sin(2 * math.pi * 2.3 * t))
        + 0.05 * math.sin(2 * math.pi * 4100 * t + 0.5)
    )
    return tones * (0.55 + 0.45 * math.sin(2 * math.pi * 0.3 * t))


def rounded(values, places=6):
    return [round(float(v), places) for v in values]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(folder):
    folder = Path(folder)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = Qwen3TTSTokenizer.from_pretrained(str(folder), device_map="cpu")
    model = tokenizer.model.float().eval()
    audio = np.array([sample(n) for n in range(SAMPLES)], dtype=np.float32)
    codes = tokenizer.encode([audio], sr=RATE).audio_codes[0]
    # What the quantizers read: the encoder's steps before them, as `MimiModel._encode_frame`
    # takes them.
    mimi = model.encoder
    with torch.no_grad():
        x = torch.from_numpy(audio).view(1, 1, -1)
        x = mimi.encoder(x)
        x = mimi.encoder_transformer(x.transpose(1, 2), return_dict=True).last_hidden_state
        latent = mimi.downsample(x.transpose(1, 2))[0]
    head = {
        "model": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "revision": "fd4b254389122332181a7c3db7f27e918eec64e3",
        "model_sha256": sha256(folder / "model.safetensors"),
        "made_with": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
            "qwen_tts": importlib.metadata.version("qwen-tts"),
        },
        "sample": "(0.3 sin(2π 155 t + 3 sin(2π 0.9 t)) + 0.12 sin(2π 1230 t) (0.6 + 0.4 sin(2π 2.3 t)) + 0.05 sin(2π 4100 t + 0.5)) (0.55 + 0.45 sin(2π 0.3 t)), t = n / 24000",
        "samples": SAMPLES,
        "codes": codes.tolist(),
        "latent": {str(f): rounded(latent[:, f]) for f in KEPT},
    }
    path = HERE / "codec.json"
    path.write_text(json.dumps(head, ensure_ascii=False) + "\n", encoding="utf-8")
    print(path, codes.shape, float(latent.abs().max()))


if __name__ == "__main__":
    main(sys.argv[1])
