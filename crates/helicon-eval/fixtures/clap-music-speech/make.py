"""Makes the reference fixtures for Helicon's music and sound embedder (LAION CLAP,
`larger_clap_music_and_speech`).

Run once, outside Helicon, with the reference implementation in Hugging Face `transformers`
(`ClapFeatureExtractor` and `ClapModel`); Helicon reads only the JSON it writes. Each clip is a
drum pattern made from a formula `helicon-eval` repeats exactly (see `clip` below and
`crates/helicon-eval/src/sound.rs` and `beats.rs`), so no audio is committed. Clips are ten seconds at most,
since the feature extractor cuts longer ones at a random place. For every clip it records the
log-mel spectrogram the model reads (each frame's sum, and every band of three frames), the
audio encoder's pooled output and the normalised embedding. For every description in `TEXTS`
it records the token ids the reference tokenizer gives, the text encoder's pooled output and
the normalised embedding, in `texts.json`.

    python make.py /path/to/larger_clap_music_and_speech

Versions used are written into the file. The weights are read with `torch.load`'s safe loader
(`transformers` asks for it), so no code in the download runs.
"""

import json
import math
from importlib import metadata
import platform
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent

SAMPLE_RATE = 48000

# name, seconds, beats a minute, beats a bar, seed. Lengths cover exactly the ten seconds the
# model reads, lengths that are repeated to fill them (evenly and not), and silence.
CLIPS = [
    ("four-120", 10.0, 120.0, 4, 1),
    ("three-96", 6.0, 96.0, 3, 2),
    ("four-140-short", 2.0, 140.0, 4, 3),
    ("four-100-odd", 7.3, 100.0, 4, 4),
    ("silence", 3.0, 0.0, 4, 5),
]

# Descriptions of music, and texts that try the tokenizer: none, accents, digits and
# punctuation, spaces, other scripts.
TEXTS = [
    "calm solo piano",
    "fast drums and distorted electric guitars",
    "a choir singing in a large church",
    "electronic dance music with a heavy bass line, 128 bpm",
    "",
    "musique de piano douce et mélancolique",
    "  jazz   trio   with  upright bass  ",
    "J-pop ballad: 女性ボーカル, strings & synth!",
    "lo-fi hip hop beats to study to... (rainy night)",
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


def texts(model, source):
    """The reference's ids, pooled output and embedding for each of `TEXTS`."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(source)
    out = []
    for text in TEXTS:
        ids = tokenizer(text, return_tensors="pt")["input_ids"]
        with torch.no_grad():
            pooled = model.text_model(input_ids=ids).pooler_output[0]
            embedding = model.get_text_features(input_ids=ids).pooler_output[0]
        out.append(
            {
                "text": text,
                "ids": ids[0].tolist(),
                "pooled": rounded(pooled, 6),
                "embedding": rounded(embedding, 6),
            }
        )
        print(repr(text), len(ids[0]))
    return out


def main(source):
    from transformers import ClapFeatureExtractor, ClapModel

    torch.manual_seed(0)
    extractor = ClapFeatureExtractor.from_pretrained(source)
    model = ClapModel.from_pretrained(source, use_safetensors=False).eval()
    clips = []
    for name, seconds, bpm, metre, seed in CLIPS:
        samples = clip(seconds, bpm, metre, seed)
        features = extractor(samples, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        mel = features["input_features"][0, 0]
        frames = mel.shape[0]
        with torch.no_grad():
            audio = model.audio_model(input_features=features["input_features"])
            pooled = audio.pooler_output[0]
            embedding = model.get_audio_features(
                input_features=features["input_features"]
            ).pooler_output[0]
        clips.append(
            {
                "name": name,
                "seconds": seconds,
                "bpm": bpm,
                "metre": metre,
                "seed": seed,
                "samples": len(samples),
                "frames": frames,
                "frame_sums": rounded(mel.sum(dim=1), 3),
                "full_frames": {
                    str(f): rounded(mel[f], 4) for f in sorted({0, frames // 2, frames - 1})
                },
                "pooled": rounded(pooled, 6),
                "embedding": rounded(embedding, 6),
            }
        )
        print(name, frames, float(embedding.norm()))
    versions = {"python": platform.python_version()}
    for package in ["torch", "transformers", "tokenizers", "numpy"]:
        versions[package] = metadata.version(package)
    versions["larger_clap_music_and_speech"] = (Path(source) / "REVISION").read_text().strip()
    out = {"sample_rate": SAMPLE_RATE, "versions": versions, "clips": clips}
    (HERE / "clips.json").write_text(json.dumps(out, separators=(",", ":")) + "\n", encoding="utf-8")
    out = {"versions": versions, "texts": texts(model, source)}
    (HERE / "texts.json").write_text(
        json.dumps(out, separators=(",", ":"), ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main(sys.argv[1])
