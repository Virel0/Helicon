"""Makes the reference fixtures for Helicon's speaker encoder (Qwen3-TTS 12 Hz 1.7B Base's).

Run once, outside Helicon, with the publisher's `qwen_tts` package at full precision on the
CPU; Helicon reads only the JSON it writes. The recording is a sum of tones from a formula, so
no voice is committed. It makes the log-mel spectrogram as the publisher's
`extract_speaker_embedding` does, runs the speaker encoder over it, and writes some of the
spectrogram and all of the speaker's vector.

    python make_speaker.py /path/to/Qwen3-TTS-12Hz-1.7B-Base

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
from safetensors.torch import load_file
from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSConfig
from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSSpeakerEncoder, mel_spectrogram

HERE = Path(__file__).parent

RATE = 24_000

# 2.5 seconds: not a whole number of hops, so the last part of the recording is left out.
SAMPLES = 60_100

# Frames whose spectrogram is kept whole.
KEPT = [0, 1, 117]


def sample(n):
    """The recording at sample `n`: a gliding low tone, a pulsing middle one and a high one."""
    t = n / RATE
    return (
        0.3 * math.sin(2 * math.pi * 155 * t + 3 * math.sin(2 * math.pi * 0.9 * t))
        + 0.12 * math.sin(2 * math.pi * 1230 * t) * (0.6 + 0.4 * math.sin(2 * math.pi * 2.3 * t))
        + 0.05 * math.sin(2 * math.pi * 4100 * t + 0.5)
    )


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
    config = Qwen3TTSConfig.from_pretrained(str(folder))
    encoder = Qwen3TTSSpeakerEncoder(config.speaker_encoder_config)
    weights = load_file(str(folder / "model.safetensors"))
    prefix = "speaker_encoder."
    encoder.load_state_dict({k[len(prefix):]: v.float() for k, v in weights.items() if k.startswith(prefix)})
    encoder = encoder.float().eval()
    audio = np.array([sample(n) for n in range(SAMPLES)], dtype=np.float32)
    with torch.no_grad():
        mels = mel_spectrogram(
            torch.from_numpy(audio).unsqueeze(0),
            n_fft=1024,
            num_mels=128,
            sampling_rate=RATE,
            hop_size=256,
            win_size=1024,
            fmin=0,
            fmax=12000,
        ).transpose(1, 2)
        vector = encoder(mels)[0]
    mel = mels[0]
    head = {
        "model": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "revision": "fd4b254389122332181a7c3db7f27e918eec64e3",
        "model_sha256": sha256(folder / "model.safetensors"),
        "made_with": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "qwen_tts": importlib.metadata.version("qwen-tts"),
        },
        "sample": "0.3 sin(2π 155 t + 3 sin(2π 0.9 t)) + 0.12 sin(2π 1230 t) (0.6 + 0.4 sin(2π 2.3 t)) + 0.05 sin(2π 4100 t + 0.5), t = n / 24000",
        "samples": SAMPLES,
        "frames": mel.shape[0],
        "frame_means": rounded(mel.mean(-1)),
        "mel": {str(f): rounded(mel[f]) for f in KEPT},
        "vector": rounded(vector),
    }
    path = HERE / "speaker.json"
    path.write_text(json.dumps(head, ensure_ascii=False) + "\n", encoding="utf-8")
    print(path, head["frames"], float(vector.norm()))


if __name__ == "__main__":
    main(sys.argv[1])
