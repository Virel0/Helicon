# Helicon

The models [Melete](https://github.com/Virel0/Melete) runs, written, trained and run in Rust.
Every model Melete uses is published here, with its licence and checksum, so a server downloads
models from the project it already runs and from no one else.

The latest release is [0.1.0](https://github.com/Virel0/Helicon/releases/tag/v0.1.0)
([Releases](#releases) says how they're made). The plan, the features
each model serves and the hardware tiers are in Melete's
[`docs/LOCAL-AI.md`](https://github.com/Virel0/Melete/blob/main/docs/LOCAL-AI.md).

- **Rust only, with [Burn](https://burn.dev).** Models run on the CPU, or on any GPU with Vulkan
  or Metal, the integrated graphics in a NAS included. No Python, no C++ runtime.
- **Permissive weights only:** Apache-2.0, MIT, BSD, ISC, CC0 or CC-BY. A model made from
  published weights keeps their licence and ships their attribution.
- **Small and single-purpose.** Most of Melete's features share a few encoders, each with a
  small part on top. Models that need a GPU are kept apart from those that run on any CPU.
- **No network code, no household data.** Melete fetches the files; Helicon's code is given
  bytes and gives numbers back. Nothing published here is trained on anyone's library or
  history.

The rules and the reasons for them are in [`docs/decisions/`](docs/decisions).

## Layout

| Path | What |
|---|---|
| `models.toml` | Every published model: its file, size, tier, checksum, licence and source |
| `crates/helicon-manifest` | Reads `models.toml` and checks it against the rules; its command prints the checksums a release is checked against |
| `crates/helicon-checks` | Checks on this repository: decision records and the manifest |
| `crates/helicon-models` | The models, in Burn, with a compact SentencePiece tokenizer and a byte-level BPE one: given bytes, text, audio or pictures, they give numbers back |
| `crates/helicon-answers` | What Melete and the apps answer from a reading, the same on a server and on a device: a phrase's years, song lengths and genres, a mix's rules and music search's filters |
| `crates/helicon-device` | Mixes from a mood and music by a sentence answered on a device, from the files its server lists, each checked by size and SHA-256 before every load; as Rust values or JSON |
| `crates/helicon-device-ffi` | A small C interface to `helicon-device` for an app written in Swift, JSON in and out (`include/helicon_device.h`); the only crate with unsafe code |
| `crates/helicon-convert` | Turns a publisher's weights into the file Helicon publishes |
| `crates/helicon-eval` | Checks a converted model and the tokenizer against the publishers' reference implementations, scores and times encoders on the test set in its `data` folder, and measures the taste ranking on synthetic people |
| `crates/helicon-teach` | Asks an open teacher model for invented training data, through files, and screens its answers against the test set |
| `crates/helicon-train` | Fine-tunes a text encoder on that data, and a narrator's voice into the speech model, on the CPU or a GPU through Vulkan; makes the made-up signs the text finder trains on |
| `crates/helicon-signs` | Draws made-up pictures of text for training the text finder: invented words in freely licensed fonts on frames of permissively licensed animation, with exact boxes |
| `scripts/xcframework.sh` | Builds that interface for iPhone and its simulator, as the XCFramework a release carries; `scripts/xcframework-check.sh` links a Swift program against it |
| `weights` | The weights Helicon trained itself, published from here by the release workflow; the text encoder's in Git LFS |

## Converting a published model

```sh
cargo run --release -p helicon-convert -- granite-107m-multilingual /path/to/source /path/to/out.bpk
cargo run --release -p helicon-eval -- check granite-107m-multilingual /path/to/source /path/to/out.bpk
```

The source folder holds the publisher's `config.json`, `model.safetensors` and
`tokenizer.json`. The converter checks the config against the preset, refuses weights that are
missing or that it doesn't know, and prints the checksums and size for `models.toml`. The check
encodes texts in several languages both ways and fails unless the vectors agree.

Voice activity (Silero VAD v5) is converted from the publisher's `silero_vad_16k.safetensors`
and checked against its `silero_vad_16k_op15.onnx`, run by `tract`, on generated recordings and
any 16 kHz mono WAV files given:

```sh
cargo run --release -p helicon-convert -- silero-vad-16k /path/to/source /path/to/out.bpk
cargo run --release -p helicon-eval -- check silero-vad-16k /path/to/source /path/to/out.bpk [speech.wav ...]
```

Spoken language identification (Whisper tiny) and speech to text (Whisper large-v3 turbo) are
converted from the publisher's `config.json`, `generation_config.json` and `model.safetensors`,
and checked against candle's Whisper (the check also reads `tokenizer.json`) and OpenAI's mel
filters (`mel_80.npy` for tiny, `mel_128.npy` for turbo, unzipped from OpenAI's
`mel_filters.npz`, in the same folder):

```sh
cargo run --release -p helicon-convert -- whisper-tiny /path/to/source /path/to/out.bpk
cargo run --release -p helicon-eval -- check whisper-tiny /path/to/source /path/to/out.bpk [speech.wav ...]
cargo run --release -p helicon-convert -- whisper-large-v3-turbo /path/to/source /path/to/out.bpk
```

To print a recording's timestamped segments (16 kHz mono WAV, any length):

```sh
cargo run --release -p helicon-eval --features vulkan -- segments whisper-large-v3-turbo /path/to/source /path/to/out.bpk vulkan speech.wav
```

The image encoder (MobileNetV4 conv small) is converted from timm's `model.safetensors` and
checked against candle's MobileNetV4 on generated pictures and any binary PPM files given
(`ffmpeg -i video -frames:v 1 frame.ppm` writes one):

```sh
cargo run --release -p helicon-convert -- mobilenetv4-small /path/to/source /path/to/out.bpk
cargo run --release -p helicon-eval -- check mobilenetv4-small /path/to/source /path/to/out.bpk [frame.ppm ...]
```

Translation (OPUS-MT, one Marian model per pair of languages) is converted from the
publisher's `config.json`, `source.spm`, `vocab.json` and `model.safetensors` or
`pytorch_model.bin`. It's checked against candle's Marian and against fixtures made once with
the publisher's Python code: the same source tokens, the same greedy and beam-search
translations token for token, and the same text. Fixtures cover fr-en, ja-en, de-en, es-en,
it-en, en-fr, ja-fr, de-fr, es-fr and it-fr. `crates/helicon-eval/fixtures/opus-mt/make.py` makes them, outside
Helicon; for a model published only as `pytorch_model.bin` it also saves the same weights as
`reference.safetensors` for candle to read:

```sh
cargo run --release -p helicon-convert -- opus-mt /path/to/opus-mt-fr-en /path/to/out.bpk
cargo run --release -p helicon-eval -- check opus-mt /path/to/opus-mt-fr-en /path/to/out.bpk crates/helicon-eval/fixtures/opus-mt/fr-en.json
```

m2m100 (one model for 100 languages) reads text through its own tokenizer, SentencePiece BPE
with a token for each language. It's checked against fixtures made once with the reference in
`transformers` (`crates/helicon-eval/fixtures/m2m100/make.py`): the ids of texts that try it
and of every test text in six languages, and the text of each reference translation:

```sh
cargo run --release -p helicon-eval -- check m2m100-tokens /path/to/m2m100_418M crates/helicon-eval/fixtures/m2m100/tokens.json crates/helicon-eval/fixtures/m2m100/translations.json
```

The model itself is converted from the publisher's `config.json`, `sentencepiece.bpe.model`,
`vocab.json` and `pytorch_model.bin`, and checked against the same translations: the tokens it
writes for each, greedily and by beam search:

```sh
cargo run --release -p helicon-convert -- m2m100-418m /path/to/m2m100_418M /path/to/out.bpk
cargo run --release -p helicon-eval -- check m2m100 /path/to/m2m100_418M /path/to/out.bpk crates/helicon-eval/fixtures/m2m100/translations.json
```

The small language model (Qwen3 0.6B) is converted from the publisher's `config.json`,
`tokenizer.json` and `model.safetensors`, and kept in bfloat16 as published. It's checked
against candle's Qwen3 on chat-formatted prompts in several languages: every position's output,
the last position's scores and the tokens each writes greedily:

```sh
cargo run --release -p helicon-convert -- qwen3-0.6b /path/to/qwen3-0.6b /path/to/out.bpk
cargo run --release -p helicon-eval -- check qwen3-0.6b /path/to/qwen3-0.6b /path/to/out.bpk
```

`helicon-eval filters` scores it on what Melete would ask of it first, turning phrases into
music search filters, against filters written for 30 phrases
([`docs/decisions/language-model-filters.md`](docs/decisions/language-model-filters.md)):

```sh
cargo run --release -p helicon-eval --features vulkan -- filters /path/to/qwen3-0.6b /path/to/out.bpk crates/helicon-eval/fixtures/music-filters/phrases.json vulkan
```

The speech model (Qwen3-TTS 12 Hz 1.7B Base) writes a line of text as the codes of a speech
codec, for reading aloud in a narrator's voice. Its talker and code predictor are converted
from the publisher's `config.json` and `model.safetensors` and kept in bfloat16 as published;
the speaker encoder is left out. With no Rust implementation to compare with, it's checked
against fixtures made once with the publisher's `qwen_tts` code
(`crates/helicon-eval/fixtures/qwen3-tts/make.py`): two lines laid out as fine-tuning lays
them out, with codes and a speaker's vector from formulas both sides follow, every position's
scores and the two losses fine-tuning lowers:

```sh
cargo run --release -p helicon-convert -- qwen3-tts-12hz-1.7b-base /path/to/Qwen3-TTS-12Hz-1.7B-Base /path/to/out.bpk
cargo run --release -p helicon-eval -- check qwen3-tts-12hz-1.7b-base /path/to/out.bpk crates/helicon-eval/fixtures/qwen3-tts/batch.json
```

Its speaker encoder, which makes a speaker's vector from a recording of a voice, is converted
on its own from the same folder and checked against fixtures made with the same code
(`crates/helicon-eval/fixtures/qwen3-tts/make_speaker.py`): a recording of tones from a
formula, its spectrogram and the speaker's vector
([`docs/decisions/speaker-encoder.md`](docs/decisions/speaker-encoder.md)):

```sh
cargo run --release -p helicon-convert -- qwen3-tts-12hz-1.7b-speaker-encoder /path/to/Qwen3-TTS-12Hz-1.7B-Base /path/to/speaker.bpk
cargo run --release -p helicon-eval -- check qwen3-tts-12hz-1.7b-speaker-encoder /path/to/speaker.bpk crates/helicon-eval/fixtures/qwen3-tts/speaker.json
```

The speech codec's encoder, which turns a recording into the codes the speech model reads, is
converted from the same model's `speech_tokenizer` folder and checked against fixtures made
with the same code (`crates/helicon-eval/fixtures/qwen3-tts/make_codec.py`): a recording of
tones from a formula, what its quantizers read and every frame's codes, which are checked
against candle's Mimi reading the publisher's file as well
([`docs/decisions/speech-codec-encoder.md`](docs/decisions/speech-codec-encoder.md)):

```sh
cargo run --release -p helicon-convert -- qwen3-tts-12hz-codec-encoder /path/to/Qwen3-TTS-12Hz-1.7B-Base/speech_tokenizer /path/to/codec.bpk
cargo run --release -p helicon-eval -- check qwen3-tts-12hz-codec-encoder /path/to/Qwen3-TTS-12Hz-1.7B-Base/speech_tokenizer /path/to/codec.bpk crates/helicon-eval/fixtures/qwen3-tts/codec.json
```

Beat tracking (Beat This!) is converted from the publisher's Lightning checkpoint
(`final0.ckpt` for `beat-this`, `small0.ckpt` for `beat-this-small`, in the source folder).
With no Rust implementation to compare with, it's checked against fixtures made once with the
publisher's Python code (`crates/helicon-eval/fixtures/beat-this/make.py`): drum clips made
from a formula both sides follow, their spectrograms, every frame's scores and the beats found:

```sh
cargo run --release -p helicon-convert -- beat-this /path/to/beat-this /path/to/out.bpk
cargo run --release -p helicon-eval -- check beat-this /path/to/out.bpk crates/helicon-eval/fixtures/beat-this/clips.json
```

Stem separation (HT-Demucs) is converted from the publisher's checkpoint
(`955717e8-8726e21a.th`, in the source folder). It's checked against fixtures made once with the
publisher's Python code (`crates/helicon-eval/fixtures/htdemucs/make.py`): songs made from a
formula both sides follow, through the model once and through the whole separation:

```sh
cargo run --release -p helicon-convert -- htdemucs /path/to/htdemucs /path/to/out.bpk
cargo run --release -p helicon-eval -- check htdemucs /path/to/out.bpk crates/helicon-eval/fixtures/htdemucs/clips.json
```

The sound encoder (the audio half of LAION CLAP's `larger_clap_music_and_speech`) is
converted from `pytorch_model.bin` as `transformers` publishes it. It's checked against
fixtures made once with the reference in `transformers`
(`crates/helicon-eval/fixtures/clap-music-speech/make.py`): drum clips of up to ten seconds at
48 kHz, their spectrograms, the encoder's pooled numbers and the embeddings:

```sh
cargo run --release -p helicon-convert -- clap-music-speech /path/to/larger_clap_music_and_speech /path/to/out.bpk
cargo run --release -p helicon-eval -- check clap-music-speech /path/to/out.bpk crates/helicon-eval/fixtures/clap-music-speech/clips.json
```

Its text half, for descriptions, is converted from the same folder (which also holds
`tokenizer.json`) and checked against the descriptions in the same fixtures: the ids, RoBERTa's
pooled vector and the embedding of each:

```sh
cargo run --release -p helicon-convert -- clap-music-speech-text /path/to/larger_clap_music_and_speech /path/to/out.bpk
cargo run --release -p helicon-eval -- check clap-music-speech-text /path/to/out.bpk /path/to/larger_clap_music_and_speech/tokenizer.json crates/helicon-eval/fixtures/clap-music-speech/texts.json
```

The text finder (PP-OCRv6 small's text detector) is converted from the publisher's
`inference.json` and `inference.pdiparams`. It's checked against fixtures made once with the
publisher's Python code (`crates/helicon-eval/fixtures/pp-ocrv6/make_finder.py`): pictures of
text rendered from fonts on backgrounds from a formula, the pixels as resized, the probability
map and the boxes found in it
([`docs/decisions/text-finder.md`](docs/decisions/text-finder.md)):

```sh
cargo run --release -p helicon-convert -- pp-ocrv6-small-det /path/to/PP-OCRv6_small_det /path/to/out.bpk
cargo run --release -p helicon-eval -- check pp-ocrv6-small-det /path/to/out.bpk crates/helicon-eval/fixtures/pp-ocrv6/finder.json
```

The text reader (PP-OCRv6 small's text recogniser) is converted from its own `inference.json`,
`inference.pdiparams` and `inference.yml`, whose dictionary the converter writes beside the
model as `<name>-characters.txt`. It's checked against fixtures made the same way
(`crates/helicon-eval/fixtures/pp-ocrv6/make_reader.py`): crops of one line each, vertical
text among them, the pixels as resized, every step's most likely classes, and the text read
([`docs/decisions/text-reader.md`](docs/decisions/text-reader.md)):

```sh
cargo run --release -p helicon-convert -- pp-ocrv6-small-rec /path/to/PP-OCRv6_small_rec /path/to/text-reader.bpk
cargo run --release -p helicon-eval -- check pp-ocrv6-small-rec /path/to/text-reader.bpk /path/to/text-reader-characters.txt crates/helicon-eval/fixtures/pp-ocrv6/reader.json
```

A line is cut from the picture by the finder's four corners as the publisher cuts it, tilted
lines straightened (`helicon_models::text_reader::crop`). The crops are checked against
fixtures made the same way (`crates/helicon-eval/fixtures/pp-ocrv6/make_crops.py`), to the
last bit; no model file is needed:

```sh
cargo run --release -p helicon-eval -- check pp-ocrv6-crops crates/helicon-eval/fixtures/pp-ocrv6/crops.json
```

To score a text finder on frames people marked, kept outside Helicon (`frames/<name>.png` and
`labels/<name>.json` in one folder), on every frame or on one part a split file names
([`docs/decisions/text-finder-scoring.md`](docs/decisions/text-finder-scoring.md)):

```sh
cargo run --release -p helicon-eval -- finder-score /path/to/out.bpk /path/to/folder /path/to/split.json dev
```

To score and time an encoder on the test set (`flex` is the CPU; `vulkan` needs the build's
`vulkan` feature), put `model.bpk` and `tokenizer.json` in a folder:

```sh
cargo run --release -p helicon-eval --features vulkan -- score granite-107m-multilingual /path/to/folder vulkan
```

## Making training data

Training data is invented by an open-weights teacher model running on the same machine
([`docs/decisions/open-teacher.md`](docs/decisions/open-teacher.md)): any server with an
OpenAI-style chat completions endpoint and JSON-schema output, such as
[mistral.rs](https://github.com/EricLBuehler/mistral.rs), listening on `127.0.0.1` only.
Helicon's code doesn't talk to it: `helicon-teach` writes each round's requests as files, a
one-line `curl` posts them, and the next round reads the answers.

```sh
helicon-teach topics /path/to/work      # then post topics/requests
helicon-teach titles /path/to/work      # then post titles/requests
helicon-teach searches /path/to/work    # then post searches/requests
helicon-teach moods /path/to/work       # then post moods/requests
helicon-teach judge /path/to/work       # then post judge/requests
helicon-teach across /path/to/work      # then post across/requests
helicon-teach facts /path/to/work       # then post facts/requests
helicon-teach collect /path/to/work crates/helicon-eval/data/text-search.toml /path/to/encoder /path/to/train.json
```

To post a round (here `titles`), 16 requests at a time, skipping those already answered:

```sh
cd /path/to/work/titles && ls requests | xargs -P 16 -I{} sh -c 'test -s answers/{} || curl -sf --max-time 600 -o answers/{} -H "content-type: application/json" --data @requests/{} http://127.0.0.1:8787/v1/chat/completions'
```

`collect` drops every invented title named as a test title is or described like one, and every
search typed or phrased like a test search, so the test set still measures search after
training. It reports what it dropped and how close what it kept comes.

`moods` shows the teacher twelve invented titles at a time and asks for moods (a feeling, an
occasion or an audience) that each suit a few of them; `judge` asks again, without the first
answer, which titles each mood suits. `collect` keeps a mood when both answers agree on at least
two titles, and also drops one that repeats a word of a title's description that few titles
use.

`across` asks, for each title, for a paraphrase and a detail typed in a language other than
the title's own; `collect` keeps them as searches of their own kind, `across`, screened like
every other search.

`facts` asks, for each title, for one to three genres from TMDB's list for its kind and four to
eight keywords; `collect` keeps only listed genres and keywords that don't name the title, and
the encoder reads them between a title's name and its description.

### Made-up signs for the text finder

The text finder trains on pictures of invented text drawn on frames of permissively licensed
animation ([`docs/decisions/made-up-signs.md`](docs/decisions/made-up-signs.md) lists the fonts
and films and their licences). Frames are taken from the films with `ffmpeg`, those where the
published text finder finds anything are dropped, and the pictures are drawn from a seed, each
with a label file of its lines' corners, boxes and text:

```sh
ffmpeg -i film.webm -vf "fps=1,scale=1280:-2:flags=area" /path/to/frames/film-%04d.png
helicon-train text-free /path/to/text-finder.bpk /path/to/frames      # writes frames/text-free.txt
helicon-train signs /path/to/fonts /path/to/frames/text-free.txt /path/to/set 20000 1
```

The finder is fine-tuned on such a set with the publisher's objective
([`docs/decisions/finder-training.md`](docs/decisions/finder-training.md)), writing the finder
after every pass, and each is scored with `helicon-eval finder-score`:

```sh
helicon-train text-finder /path/to/set /path/to/text-finder.bpk /path/to/out 4 vulkan
```

## Fine-tuning

```sh
helicon-train /path/to/train.json /path/to/encoder /path/to/out.bpk vulkan   # needs --features vulkan
```

The encoder folder holds `model.bpk` and `tokenizer.json`. One title in twenty is held back,
and how well its searches find it is printed before training and after each round; the test
set isn't read. To score the result, put `out.bpk` as `model.bpk` in a folder with the same
`tokenizer.json` and run `helicon-eval score`.

## A narrator's voice

`helicon-train speech` fine-tunes a voice into the speech model from lines read in that voice
([`docs/decisions/narrator-training.md`](docs/decisions/narrator-training.md)). It reads a JSON
Lines file with each line's `text` and its frames' `audio_codes` (the speech codec's 16 codes a
frame), the voice's speaker vector as a JSON list of 2,048 numbers, Qwen3's `tokenizer.json`
(the speech model's text uses its vocabulary and merges) and the converted model.
`helicon-train speaker` makes the speaker vector from a recording of the voice (24 kHz mono),
and `helicon-train codes` adds each line's `audio_codes` to lines that name their recordings
(`audio`, 24 kHz mono WAV) with the speech codec's encoder:

```sh
cargo run --release -p helicon-train -- speaker /path/to/voice.wav /path/to/speaker.bpk /path/to/speaker.json
cargo run --release -p helicon-train -- codes /path/to/recorded.jsonl /path/to/codec.bpk /path/to/lines.jsonl
cargo run --release -p helicon-train --features vulkan -- speech /path/to/lines.jsonl /path/to/speaker.json /path/to/qwen3-0.6b/tokenizer.json /path/to/speech.bpk /path/to/out vulkan
```

Each pass's voice is written as `epoch-<n>.bpk`, with the speaker vector as codec token 3000,
and each step's losses and gradient length go to `metrics.jsonl`. On a GPU the model, its
activations and the AdamW moments take about 26 GB; on the CPU the moments take 13 GB of the
computer's memory.

## Taste

`helicon_models::taste` ranks titles for one person from the text encoder's vectors of what
they finished or liked, against how crowded each title's part of the library is
([`docs/decisions/taste-model.md`](docs/decisions/taste-model.md)). `helicon-eval taste`
measures it, and simpler ways, on synthetic people made from the training set's invented
titles; settings are chosen on the `dev` people, and the `test` people are for reporting. The
titles' vectors are kept in the last file given and read from it on later runs:

```sh
cargo run --release -p helicon-eval -- taste granite-107m-multilingual /path/to/encoder /path/to/train.json dev /path/to/vectors.bin
```

## Mix rules

`helicon_models::mix_rules` reads a description of a mix ("rainy Sunday jazz", "musique pour
courir", "late-night 80s synth, nothing over 5 minutes") from the text encoder's vector and
says what a smart playlist's rules should ask: which of a library's genres fit, a range of
years, a limit on song length, and which part of the listening history (favourites, rarely
played, not heard lately, never played). Genres are scored from the genre names' own vectors,
so it works with whatever genres a library has. `mix_rules::rules` turns a reading into rules
with the fields Melete's mixes use. Names of artists and albums are left to the app
([`docs/decisions/mix-rules.md`](docs/decisions/mix-rules.md)).

Its data is invented by the teacher in three rounds, then gathered with every vector worked
out once; one genre name in six and one description in seven are held back for scoring and
never trained on:

```sh
helicon-teach mix-genres /path/to/work         # then post genres/requests
helicon-teach mix-descriptions /path/to/work   # then post descriptions/requests
helicon-teach mix-labels /path/to/work         # then post labels/requests
helicon-teach mix-collect /path/to/work /path/to/encoder /path/to/mix-set.json
cargo run --release -p helicon-train -- mix-rules /path/to/mix-set.json /path/to/mix-rules.bpk
cargo run --release -p helicon-eval -- mix-rules /path/to/mix-set.json /path/to/mix-rules.bpk
```

Training runs on the CPU in seconds and gives the same file every run. The score compares the
head with a way that needs no training (genres by the plain likeness of the vectors, years,
length and history by keyword rules) on the held-back descriptions, for genre names seen in
training and never seen apart, and by language. On genres seen in training it reaches F1 0.51
where plain likeness gets 0.06; on genre names never seen, 0.20 against 0.05.

## Releases

A release is made by pushing a version tag (`v1.2.3`) on `main` by hand, after renaming
`CHANGELOG.md`'s `Unreleased` section to that version
([`docs/decisions/release-workflow.md`](docs/decisions/release-workflow.md)). The release
workflow converts every model made from published weights from its publisher's files at the
pinned revision, takes the weights Helicon trained (`text-encoder-1.bpk`, `mix-rules-1.bpk`)
from `weights/` in the tagged commit, checks every file's checksum against `models.toml`,
attests each file and makes a draft release, which an admin publishes. A converted file's
attestation says where it was built; a trained one's says only that it was published from that
commit, since training needs a GPU and can't be repeated there.

`weights/text-encoder-1.bpk` is over GitHub's 100 MB limit, so it's stored with
[Git LFS](https://git-lfs.com). A clone without Git LFS has a small pointer file in its place,
which `cargo test` checks against `models.toml` all the same; to get the weights themselves,
install Git LFS and run `git lfs pull`.

Each release holds every model's files, `SHA256SUMS` and `models.toml`. To check a download:

```sh
sha256sum --check --ignore-missing SHA256SUMS
gh attestation verify translation-fr-en-1.bpk --repo Virel0/Helicon
```

## Licence

The code is GPL-3.0-or-later ([`LICENSE`](LICENSE)). Models Helicon trains itself are published
under Apache-2.0; models made from published weights keep those weights' licence, listed with
each model in `models.toml`.
