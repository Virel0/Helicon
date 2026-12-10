"""Makes the reference fixtures for Helicon's translation models (opus-mt, Marian).

Run once, outside Helicon, with the publisher's own Python code; Helicon reads only the JSON it
writes. For each model folder given (as its publisher released it, with a REVISION file holding
the Hugging Face commit), it tokenizes every test text with MarianTokenizer and translates it
with MarianMTModel, greedily and by beam search as the model's generation config asks, and
writes <pair>.json beside this script. A model published only as `pytorch_model.bin` (an older
PyTorch file the reference, candle, can't read) is also saved into its folder as
`reference.safetensors`, the same weights unchanged, for `helicon-eval check opus-mt`;
Helicon's converter still reads the publisher's file.

    python make.py /path/to/opus-mt-fr-en /path/to/opus-mt-ja-en ...

Versions used are written into each file.
"""

import json
import platform
import sys
from pathlib import Path

import safetensors
import safetensors.torch
import sentencepiece
import torch
import transformers
from transformers import MarianMTModel, MarianTokenizer

HERE = Path(__file__).parent

TEXTS = json.loads((HERE / "texts.json").read_text(encoding="utf-8"))


def main(folders):
    torch.manual_seed(0)
    for folder in map(Path, folders):
        pair = folder.name.removeprefix("opus-mt-")
        source = pair.split("-")[0]
        tokenizer = MarianTokenizer.from_pretrained(folder)
        model = MarianMTModel.from_pretrained(folder).eval()
        if not (folder / "model.safetensors").exists():
            weights = torch.load(folder / "pytorch_model.bin", map_location="cpu", weights_only=True)
            weights = {name: tensor.contiguous().clone() for name, tensor in weights.items()}
            safetensors.torch.save_file(weights, folder / "reference.safetensors")
        beams = model.generation_config.num_beams
        cases = []
        for text in TEXTS[source]:
            ids = tokenizer(text).input_ids
            with torch.no_grad():
                inputs = torch.tensor([ids])
                greedy = model.generate(inputs, num_beams=1, do_sample=False, max_new_tokens=256)
                beam = model.generate(inputs, num_beams=beams, do_sample=False, max_new_tokens=256)
            greedy = greedy[0].tolist()
            beam = beam[0].tolist()
            cases.append(
                {
                    "text": text,
                    "source_ids": ids,
                    "greedy_ids": greedy,
                    "greedy_text": tokenizer.decode(greedy, skip_special_tokens=True),
                    "beam_ids": beam,
                    "beam_text": tokenizer.decode(beam, skip_special_tokens=True),
                }
            )
        out = {
            "model": f"Helsinki-NLP/opus-mt-{pair}",
            "revision": (folder / "REVISION").read_text().strip(),
            "beams": beams,
            "made_with": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "sentencepiece": sentencepiece.__version__,
                "safetensors": safetensors.__version__,
            },
            "cases": cases,
        }
        path = HERE / f"{pair}.json"
        # One line for each case, so a change to one shows as one line.
        cases = out.pop("cases")
        head = json.dumps(out, ensure_ascii=False, indent=1)[:-2]
        lines = ",\n".join(json.dumps(case, ensure_ascii=False) for case in cases)
        path.write_text(f'{head},\n "cases": [\n{lines}\n ]\n}}\n', encoding="utf-8")
        print(path, len(cases))


if __name__ == "__main__":
    main(sys.argv[1:])
