# Helicon

The models [Melete](https://github.com/Virel0/Melete) runs, written, trained and run in Rust.
Every model Melete uses is published here, with its licence and checksum, so a server downloads
models from the project it already runs and from no one else.

Nothing is published yet: this is the groundwork. The plan, the features each model serves and
the hardware tiers are in Melete's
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
| `crates/helicon-manifest` | Reads `models.toml` and checks it against the rules |
| `crates/helicon-checks` | Checks on this repository: decision records and the manifest |
| `crates/helicon-models` | The models, in Burn, and a compact SentencePiece tokenizer: given bytes and text, they give vectors back |
| `crates/helicon-convert` | Turns a publisher's weights into the file Helicon publishes |
| `crates/helicon-eval` | Checks a converted model and the tokenizer against the publishers' reference implementations, and scores and times encoders on the test set in its `data` folder |

Crates for training come later.

## Converting a published model

```sh
cargo run --release -p helicon-convert -- granite-107m-multilingual /path/to/source /path/to/out.bpk
cargo run --release -p helicon-eval -- check granite-107m-multilingual /path/to/source /path/to/out.bpk
```

The source folder holds the publisher's `config.json`, `model.safetensors` and
`tokenizer.json`. The converter checks the config against the preset, refuses weights that are
missing or that it doesn't know, and prints the checksums and size for `models.toml`. The check
encodes texts in several languages both ways and fails unless the vectors agree.

To score and time an encoder on the test set (`flex` is the CPU; `vulkan` needs the build's
`vulkan` feature), put `model.bpk` and `tokenizer.json` in a folder:

```sh
cargo run --release -p helicon-eval --features vulkan -- score granite-107m-multilingual /path/to/folder vulkan
```

## Licence

The code is GPL-3.0-or-later ([`LICENSE`](LICENSE)). Models Helicon trains itself are published
under Apache-2.0; models made from published weights keep those weights' licence, listed with
each model in `models.toml`.
