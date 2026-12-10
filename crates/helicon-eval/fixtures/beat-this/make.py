"""Makes the reference fixtures for Helicon's beat tracker (Beat This!).

Run once, outside Helicon, with the publisher's own Python code (the `beat_this` package, its
inference and post-processing); Helicon reads only the JSON it writes. Each clip is a drum
pattern made from a formula `helicon-eval` repeats exactly (see `clip` below and
`crates/helicon-eval/src/beats.rs`), so no audio is committed. For every clip it records the
log-mel spectrogram (each frame's sum, and every band of three frames), then, for each
checkpoint given, the beat and downbeat scores of every frame and the beat and downbeat times
the publisher's "minimal" post-processing finds.

    python make.py /path/to/beat_this-src /path/to/final0.ckpt /path/to/small0.ckpt

Versions used are written into the file. Only torchaudio's Python transforms are used
(`MelSpectrogram`), not its compiled extension.
"""

import json
import math
from importlib import metadata
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent

SAMPLE_RATE = 22050

# name, seconds, beats a minute, beats a bar, seed. Lengths cover one chunk shorter than the
# model reads, one just over a chunk, and several chunks, plus silence.
CLIPS = [
    ("four-120", 12.0, 120.0, 4, 1),
    ("three-96", 15.0, 96.0, 3, 2),
    ("four-100-30s", 30.0, 100.0, 4, 3),
    ("four-140-75s", 75.0, 140.0, 4, 4),
    ("short", 2.0, 120.0, 4, 5),
    ("silence", 3.0, 0.0, 4, 6),
]

MASK = (1 << 64) - 1


def splitmix(state):
    """The next state and output of SplitMix64."""
    state = (state + 0x9E3779B97F4A7C15) & MASK
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return state, z ^ (z >> 31)


def clip(seconds, bpm, metre, seed):
    """The clip's samples, as float32: a kick on each bar's first beat, a noise snare on the
    other beats, a noise hi-hat every half beat and a quiet low tone, all in float64."""
    count = round(seconds * SAMPLE_RATE)
    out = np.zeros(count, dtype=np.float64)
    if bpm == 0.0:
        return out.astype(np.float32)
    period = 60.0 / bpm
    half = period / 2.0
    state = seed
    for i in range(count):
        state, bits = splitmix(state)
        noise = (bits >> 11) * 2.0**-53 * 2.0 - 1.0
        t = i / SAMPLE_RATE
        beat = math.floor(t / period)
        since = t - beat * period
        if beat % metre == 0:
            pitch = 50.0 + 100.0 * math.exp(-since * 30.0)
            hit = 0.9 * math.sin(2.0 * math.pi * pitch * since) * math.exp(-since * 12.0)
        else:
            hit = 0.4 * noise * math.exp(-since * 25.0)
        since_half = t - math.floor(t / half) * half
        hat = 0.15 * noise * math.exp(-since_half * 80.0)
        tone = 0.1 * math.sin(2.0 * math.pi * 55.0 * t)
        out[i] = hit + hat + tone
    return out.astype(np.float32)


def rounded(values, places):
    return [round(float(v), places) for v in values]


def main(source, checkpoints):
    sys.path.insert(0, str(Path(source)))
    from beat_this.inference import Audio2Frames
    from beat_this.model.postprocessor import Postprocessor

    torch.manual_seed(0)
    trackers = {Path(c).stem: Audio2Frames(checkpoint_path=c, device="cpu") for c in checkpoints}
    post = Postprocessor(type="minimal")
    clips = []
    for name, seconds, bpm, metre, seed in CLIPS:
        samples = clip(seconds, bpm, metre, seed)
        first = next(iter(trackers.values()))
        spect = first.signal2spect(samples.astype(np.float64), SAMPLE_RATE)
        frames = spect.shape[0]
        entry = {
            "name": name,
            "seconds": seconds,
            "bpm": bpm,
            "metre": metre,
            "seed": seed,
            "samples": len(samples),
            "frames": frames,
            "frame_sums": rounded(spect.sum(dim=1), 4),
            "full_frames": {
                str(f): rounded(spect[f], 5) for f in sorted({0, frames // 2, frames - 1})
            },
            "checkpoints": {},
        }
        for label, tracker in trackers.items():
            beat, downbeat = tracker.spect2frames(spect)
            beats, downbeats = post(beat, downbeat)
            entry["checkpoints"][label] = {
                "beat": rounded(beat, 4),
                "downbeat": rounded(downbeat, 4),
                "beats": rounded(beats, 6),
                "downbeats": rounded(downbeats, 6),
            }
        clips.append(entry)
        print(name, frames, {k: len(v["beats"]) for k, v in entry["checkpoints"].items()})
    versions = {"python": platform.python_version()}
    for package in ["torch", "torchaudio", "einops", "rotary-embedding-torch", "numpy"]:
        versions[package] = metadata.version(package)
    versions["beat_this"] = subprocess.run(
        ["git", "-C", source, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    out = {"sample_rate": SAMPLE_RATE, "versions": versions, "clips": clips}
    (HERE / "clips.json").write_text(json.dumps(out, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
