"""Makes the reference fixtures for Helicon's many-language translation model (m2m100 418M).

Run once, outside Helicon, with the reference implementation in Hugging Face `transformers`
(`M2M100Tokenizer`, which uses the `sentencepiece` package, and
`M2M100ForConditionalGeneration`); Helicon reads only the JSON it writes. It translates the
opus-mt fixtures' texts (`../opus-mt/texts.json`) from each of their languages into English and
into French, greedily and by beam search as the model's generation config asks, and writes
`translations.json`. It also writes `tokens.json`: the ids the tokenizer gives for texts that
try it (rare characters, emoji, digits, spaces, many scripts) in every source language. None
holds a special token's name, which the reference reads as that token and Helicon as text.

    python make.py /path/to/m2m100_418M

Versions used are written into each file.
"""

import json
import platform
import sys
from pathlib import Path

import sentencepiece
import torch
import transformers
from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer

HERE = Path(__file__).parent

TEXTS = json.loads((HERE.parent / "opus-mt" / "texts.json").read_text(encoding="utf-8"))

TARGETS = ["en", "fr"]

# Texts that try the tokenizer, each read as every source language.
TRICKY = [
    "",
    " ",
    "Ünïcødé ﬁ ½ ①",
    "é vs é",
    "😀 👍🏽 🇫🇷",
    "S02E07 — 1987 – 3.14159",
    "  leading and trailing  ",
    "tab\there\nnew line",
    "中文电影 日本語 한국어 русский ελληνικά العربية עברית हिन्दी",
    "𠀋𡈽𡌛 rare CJK",
    "Ａｂｃ　ｄｅｆ",
]


def write(path, head, cases):
    """`head` and one line for each case, so a change to one shows as one line."""
    text = json.dumps(head, ensure_ascii=False, indent=1)[:-2]
    lines = ",\n".join(json.dumps(case, ensure_ascii=False) for case in cases)
    path.write_text(f'{text},\n "cases": [\n{lines}\n ]\n}}\n', encoding="utf-8")
    print(path, len(cases))


def main(folder):
    folder = Path(folder)
    torch.manual_seed(0)
    tokenizer = M2M100Tokenizer.from_pretrained(folder)
    model = M2M100ForConditionalGeneration.from_pretrained(folder, use_safetensors=False).eval()
    beams = model.generation_config.num_beams
    head = {
        "model": "facebook/m2m100_418M",
        "revision": (folder / "REVISION").read_text().strip(),
        "made_with": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "sentencepiece": sentencepiece.__version__,
        },
    }
    tokens = []
    for source in TEXTS:
        tokenizer.src_lang = source
        for text in TRICKY + TEXTS[source]:
            tokens.append({"language": source, "text": text, "ids": tokenizer(text).input_ids})
    write(HERE / "tokens.json", head, tokens)
    cases = []
    for source, texts in TEXTS.items():
        tokenizer.src_lang = source
        for target in TARGETS:
            if target == source:
                continue
            forced = tokenizer.get_lang_id(target)
            for text in texts:
                ids = tokenizer(text).input_ids
                with torch.no_grad():
                    inputs = torch.tensor([ids])
                    greedy = model.generate(
                        inputs, forced_bos_token_id=forced, num_beams=1, do_sample=False
                    )[0].tolist()
                    beam = model.generate(
                        inputs, forced_bos_token_id=forced, num_beams=beams, do_sample=False
                    )[0].tolist()
                cases.append(
                    {
                        "source": source,
                        "target": target,
                        "text": text,
                        "source_ids": ids,
                        "greedy_ids": greedy,
                        "greedy_text": tokenizer.decode(greedy, skip_special_tokens=True),
                        "beam_ids": beam,
                        "beam_text": tokenizer.decode(beam, skip_special_tokens=True),
                    }
                )
            print(source, target)
    write(HERE / "translations.json", {**head, "beams": beams}, cases)


if __name__ == "__main__":
    main(sys.argv[1])
