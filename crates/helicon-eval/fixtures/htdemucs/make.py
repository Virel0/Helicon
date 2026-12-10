"""Makes the reference fixtures for Helicon's stem separator (HT-Demucs).

Run once, outside Helicon, with the publisher's own Python code (the `demucs` package: the
model, `apply_model` and the normalisation of `demucs.api.Separator`); Helicon reads only the
JSON it writes. Each clip is a stereo song made from a formula `helicon-eval` repeats exactly
(see `clip` below and `crates/helicon-eval/src/stems.rs`), so no audio is committed. For each
clip it records the model's output summarised: every source's and channel's loudness (RMS) in
each block of 1,024 samples, and every sample of four short windows. "segments" are single
runs of the model, as `apply_model` makes them; "songs" go through the whole separation, in
overlapping segments, as `Separator.separate_tensor` does it without random shifts.

    python make.py /path/to/demucs-src /path/to/955717e8-8726e21a.th

The checkpoint is read with torch's safe loader, allowing only the classes it names. Versions
used are written into the file.
"""

import codecs
import fractions
import json
import math
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent

SAMPLE_RATE = 44100

# name, seconds, seed. The first segment is exactly the model's 7.8 seconds; the second is
# shorter, so the model pads it.
SEGMENTS = [("segment", 7.8, 1), ("short-segment", 5.0, 2)]

# Songs long enough for several overlapping segments, and one shorter than a segment.
SONGS = [("song", 20.0, 3), ("short-song", 3.0, 4)]

BLOCK = 1024
WINDOW = 32

BPM = 110.0
BASS = [55.0, 55.0, 73.42, 82.41]
VOICE = [220.0, 246.94, 261.63, 293.66]

MASK = (1 << 64) - 1


def splitmix(state):
    """The next state and output of SplitMix64."""
    state = (state + 0x9E3779B97F4A7C15) & MASK
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return state, z ^ (z >> 31)


def clip(seconds, seed):
    """The clip's samples, `[2, count]` as float32: drums (a kick on each bar's first beat, a
    noise snare on the others, a noise hi-hat every half beat), a bass note on each beat and a
    sung-like note with four harmonics every two beats, panned differently left and right, all
    in float64."""
    count = round(seconds * SAMPLE_RATE)
    out = np.zeros((2, count), dtype=np.float64)
    period = 60.0 / BPM
    half = period / 2.0
    state = seed
    for i in range(count):
        state, bits = splitmix(state)
        noise = (bits >> 11) * 2.0**-53 * 2.0 - 1.0
        t = i / SAMPLE_RATE
        beat = math.floor(t / period)
        since = t - beat * period
        if beat % 4 == 0:
            pitch = 50.0 + 100.0 * math.exp(-since * 30.0)
            hit = 0.8 * math.sin(2.0 * math.pi * pitch * since) * math.exp(-since * 12.0)
        else:
            hit = 0.3 * noise * math.exp(-since * 25.0)
        since_half = t - math.floor(t / half) * half
        drums = hit + 0.1 * noise * math.exp(-since_half * 80.0)
        bass_hz = BASS[beat % 4]
        bass = 0.3 * math.sin(2.0 * math.pi * bass_hz * since) * min(1.0, since * 50.0)
        bass *= math.exp(-since * 2.0)
        note = math.floor(t / (2.0 * period))
        since_note = t - note * 2.0 * period
        voice_hz = VOICE[note % 4]
        voice = 0.0
        for h in range(1, 5):
            voice += math.sin(2.0 * math.pi * h * voice_hz * since_note) / h
        voice *= 0.15 * min(1.0, since_note * 20.0)
        out[0, i] = drums + 0.8 * bass + 0.6 * voice
        out[1, i] = 0.9 * drums + 0.8 * bass + voice
    return out.astype(np.float32)


def rounded(values, places):
    return [round(float(v), places) for v in values]


def summary(sources):
    """`sources` is `[4, 2, length]`: each source's and channel's RMS in blocks, and windows."""
    length = sources.shape[-1]
    starts = [0, length // 3, 2 * length // 3, length - WINDOW]
    out = []
    for source in sources:
        for channel in source:
            blocks = []
            for start in range(0, length, BLOCK):
                part = channel[start : start + BLOCK].double()
                blocks.append(math.sqrt(float((part * part).mean())))
            out.append(
                {
                    "rms": rounded(blocks, 6),
                    "windows": {str(s): rounded(channel[s : s + WINDOW], 6) for s in starts},
                }
            )
    return out


def main(source, checkpoint):
    sys.path.insert(0, str(Path(source)))
    from demucs.apply import apply_model
    from demucs.htdemucs import HTDemucs
    from demucs.states import set_state

    torch.serialization.add_safe_globals(
        [
            HTDemucs,
            fractions.Fraction,
            (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
            np.dtype,
            type(np.dtype("float64")),
            codecs.encode,
        ]
    )
    package = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = package["klass"](*package["args"], **package["kwargs"])
    set_state(model, package["state"])
    model.eval()
    torch.manual_seed(0)

    segments = []
    for name, seconds, seed in SEGMENTS:
        mix = torch.from_numpy(clip(seconds, seed))
        with torch.no_grad():
            out = model(mix[None])[0]
        segments.append({"name": name, "seconds": seconds, "seed": seed, "samples": mix.shape[-1], "sources": summary(out)})
        print(name, tuple(out.shape))

    songs = []
    for name, seconds, seed in SONGS:
        wav = torch.from_numpy(clip(seconds, seed))
        # As `demucs.api.Separator.separate_tensor` does it.
        ref = wav.mean(0)
        mean, std = ref.mean(), ref.std()
        wav = (wav - mean) / (std + 1e-8)
        with torch.no_grad():
            out = apply_model(model, wav[None], shifts=0, split=True, overlap=0.25, progress=False)[0]
        out = out * (std + 1e-8) + mean
        songs.append({"name": name, "seconds": seconds, "seed": seed, "samples": wav.shape[-1], "sources": summary(out)})
        print(name, tuple(out.shape))

    versions = {"python": platform.python_version()}
    for package_name in ["torch", "numpy", "einops", "julius", "openunmix"]:
        versions[package_name] = metadata.version(package_name)
    versions["demucs"] = subprocess.run(
        ["git", "-C", source, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    out = {
        "sample_rate": SAMPLE_RATE,
        "sources": list(model.sources),
        "block": BLOCK,
        "window": WINDOW,
        "versions": versions,
        "segments": segments,
        "songs": songs,
    }
    (HERE / "clips.json").write_text(json.dumps(out, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
