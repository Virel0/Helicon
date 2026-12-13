"""Makes the reference fixtures for Helicon's speech model (Qwen3-TTS 12 Hz 1.7B Base).

Run once, outside Helicon, with the publisher's `qwen_tts` package at full precision on the
CPU; Helicon reads only the JSON it writes. It lays out a batch of two lines as the
publisher's fine-tuning script does (`finetuning/dataset.py`, `collate_fn`): the prompt's
tokens in the text channel, the codec's control tokens and the speaker's vector in the codec
channel, and each frame's 16 codes. The codes and the speaker's vector come from formulas, so
no recording is committed. It runs the talker over the batch, with the text passed through
`text_projection` as at inference, and the code predictor over every frame with the talker's
state before it, and writes the scores and the two losses a corrected fine-tuning step
computes: the talker's next-code loss with the labels shifted once, and the residual
codebooks' loss with no shift between codebooks.

    python make.py /path/to/Qwen3-TTS-12Hz-1.7B-Base

Versions used are written into the file.
"""

import hashlib
import importlib.metadata
import json
import math
import platform
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel

HERE = Path(__file__).parent

# Two lines of different lengths, so the shorter is padded as in training.
LINES = [
    {"text": "The lamp was lit, and the long room filled with a soft yellow light.", "frames": 41},
    {"text": "« Partons demain », dit-elle.", "frames": 23},
]

# Positions of the talker whose scores are kept whole, counted from the codec's start token.
KEPT = [0, 5]

# Frames whose residual scores are kept whole for codebooks 1, 8 and 15.
KEPT_GROUPS = [1, 8, 15]


def code(line, frame, group):
    """A frame's code in one codebook: spread over the 2,048 codes, different per line."""
    return (frame * 131 + group * 577 + line * 997 + (frame * group) % 17) % 2048


def speaker(width):
    """A speaker's vector: smooth, of about a real one's length."""
    return [0.04 * math.sin(0.37 * i + 1.3) + 0.01 * math.cos(0.11 * i) for i in range(width)]


def rounded(values, places=5):
    return [round(float(v), places) for v in values]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def layout(lines, config):
    """The batch as the publisher's `collate_fn` lays it out (`lag_num == -1`)."""
    talker = config.talker_config
    lengths = [len(l["ids"]) + len(l["codes"]) for l in lines]
    t = max(lengths) + 8
    b = len(lines)
    input_ids = torch.zeros((b, t, 2), dtype=torch.long)
    codec_ids = torch.zeros((b, t, 16), dtype=torch.long)
    text_mask = torch.zeros((b, t), dtype=torch.bool)
    codec_mask = torch.zeros((b, t), dtype=torch.bool)
    frame_mask = torch.zeros((b, t), dtype=torch.bool)
    attention = torch.zeros((b, t), dtype=torch.long)
    labels = torch.full((b, t), -100, dtype=torch.long)
    for i, line in enumerate(lines):
        ids = torch.tensor(line["ids"])
        codes = torch.tensor(line["codes"])
        n_text, n = len(ids), len(codes)
        input_ids[i, :3, 0] = ids[:3]
        input_ids[i, 3:7, 0] = config.tts_pad_token_id
        input_ids[i, 7, 0] = config.tts_bos_token_id
        input_ids[i, 8 : 8 + n_text - 3, 0] = ids[3:]
        input_ids[i, 8 + n_text - 3, 0] = config.tts_eos_token_id
        input_ids[i, 8 + n_text - 2 : 8 + n_text + n, 0] = config.tts_pad_token_id
        text_mask[i, : 8 + n_text + n] = True
        input_ids[i, 3:8, 1] = torch.tensor(
            [talker.codec_nothink_id, talker.codec_think_bos_id, talker.codec_think_eos_id, 0, talker.codec_pad_id]
        )
        input_ids[i, 8 : 8 + n_text - 2, 1] = talker.codec_pad_id
        input_ids[i, 8 + n_text - 2, 1] = talker.codec_bos_id
        input_ids[i, 8 + n_text - 1 : 8 + n_text - 1 + n, 1] = codes[:, 0]
        input_ids[i, 8 + n_text - 1 + n, 1] = talker.codec_eos_token_id
        labels[i, 8 + n_text - 1 : 8 + n_text - 1 + n] = codes[:, 0]
        labels[i, 8 + n_text - 1 + n] = talker.codec_eos_token_id
        codec_ids[i, 8 + n_text - 1 : 8 + n_text - 1 + n, :] = codes
        codec_mask[i, 3 : 8 + n_text + n] = True
        codec_mask[i, 6] = False
        frame_mask[i, 8 + n_text - 1 : 8 + n_text - 1 + n] = True
        attention[i, : 8 + n_text + n] = 1
    return input_ids, codec_ids, text_mask, codec_mask, frame_mask, attention, labels


def main(folder):
    folder = Path(folder)
    torch.manual_seed(0)
    wrapper = Qwen3TTSModel.from_pretrained(str(folder), dtype=torch.float32, attn_implementation="eager")
    model = wrapper.model.eval()
    config = model.config
    width = config.talker_config.hidden_size
    lines = []
    for i, line in enumerate(LINES):
        prompt = f"<|im_start|>assistant\n{line['text']}<|im_end|>\n<|im_start|>assistant\n"
        ids = wrapper.processor(text=prompt, return_tensors="pt")["input_ids"][0].tolist()[:-5]
        codes = [[code(i, f, g) for g in range(16)] for f in range(line["frames"])]
        lines.append({"text": line["text"], "ids": ids, "codes": codes})
    vector = torch.tensor(speaker(width), dtype=torch.float32)
    input_ids, codec_ids, text_mask, codec_mask, frame_mask, attention, labels = layout(lines, config)
    talker = model.talker
    with torch.no_grad():
        text = talker.text_projection(talker.model.text_embedding(input_ids[:, :, 0])) * text_mask.unsqueeze(-1)
        codec = talker.model.codec_embedding(input_ids[:, :, 1]) * codec_mask.unsqueeze(-1)
        codec[:, 6, :] = vector
        embeds = text + codec
        for g in range(1, 16):
            embeds = embeds + talker.code_predictor.get_input_embeddings()[g - 1](codec_ids[:, :, g]) * frame_mask.unsqueeze(-1)
        out = talker(inputs_embeds=embeds, attention_mask=attention, labels=labels, output_hidden_states=True)
        hidden = out.hidden_states[0][-1]
        before = hidden[:, :-1][frame_mask[:, 1:]]
        frames = codec_ids[frame_mask]
        cp = talker.code_predictor
        parts = [before.unsqueeze(1), talker.get_input_embeddings()(frames[:, :1])]
        for g in range(1, 15):
            parts.append(cp.get_input_embeddings()[g - 1](frames[:, g : g + 1]))
        h = cp.model(inputs_embeds=cp.small_to_mtp_projection(torch.cat(parts, dim=1))).last_hidden_state
        residual = torch.stack([cp.lm_head[g - 1](h[:, g]) for g in range(1, 16)], dim=1)
        residual_loss = F.cross_entropy(residual.reshape(-1, residual.shape[-1]), frames[:, 1:].reshape(-1))
    cases = []
    first_frame = 0
    for i, line in enumerate(lines):
        n_text, n = len(line["ids"]), len(line["codes"])
        start = 8 + n_text - 2
        length = 8 + n_text + n
        scores = out.logits[i, :length]
        kept = {str(start + k): rounded(scores[start + k]) for k in KEPT}
        kept[str(length - 2)] = rounded(scores[length - 2])
        res = residual[first_frame : first_frame + n]
        cases.append(
            {
                "text": line["text"],
                "ids": line["ids"],
                "frames": n,
                "argmax": scores.argmax(-1).tolist(),
                "logsumexp": rounded(torch.logsumexp(scores, -1)),
                "scores": kept,
                "residual_argmax": res.argmax(-1).tolist(),
                "residual_logsumexp": [rounded(r) for r in torch.logsumexp(res, -1)],
                "residual_scores": {str(g): rounded(res[0, g - 1]) for g in KEPT_GROUPS},
            }
        )
        first_frame += n
    head = {
        "model": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "revision": "fd4b254389122332181a7c3db7f27e918eec64e3",
        "model_sha256": sha256(folder / "model.safetensors"),
        "made_with": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "qwen_tts": importlib.metadata.version("qwen-tts"),
        },
        "code": "(frame * 131 + group * 577 + line * 997 + (frame * group) % 17) % 2048",
        "speaker": "0.04 sin(0.37 i + 1.3) + 0.01 cos(0.11 i)",
        "talker_loss": round(out.loss.item(), 6),
        "residual_loss": round(residual_loss.item(), 6),
    }
    text = json.dumps(head, ensure_ascii=False, indent=1)[:-2]
    body = ",\n".join(json.dumps(c, ensure_ascii=False) for c in cases)
    path = HERE / "batch.json"
    path.write_text(f'{text},\n "cases": [\n{body}\n ]\n}}\n', encoding="utf-8")
    print(path, head["talker_loss"], head["residual_loss"])


if __name__ == "__main__":
    main(sys.argv[1])
