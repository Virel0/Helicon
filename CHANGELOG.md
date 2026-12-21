# Changelog

What each release publishes. A release is a tag `vX.Y.Z`; its section here becomes the
release's notes (`docs/decisions/release-workflow.md`).

## Unreleased

- `text-finder-1`: where the lines of text are in a picture, as boxes, for reading signs and
  captions in video frames. PP-OCRv6 small's text detector. Tier 1.
- `text-reader-1`: the text of each line the text finder found, horizontal or vertical, with
  its dictionary beside it. PP-OCRv6 small's text recogniser. Tier 1.
- `HeliconDevice.xcframework.zip`: mixes from a mood and music by a sentence for an iPhone app,
  answered on the device by the server's own code, from `text-encoder-1` and `mix-rules-1`. For
  Swift Package Manager; its checksum is in `SHA256SUMS`.

## 0.1.0

The first release: every model Melete runs, each with its licence beside it, its checksum in
`models.toml` and `SHA256SUMS`, and, when made from published weights, their source, revision
and attribution. Every file is attested: converted models where they were built from their
publisher's files, and the two Helicon trained (`text-encoder-1`, `mix-rules-1`) as published
from the release's commit, where their weights are stored (`docs/decisions/trained-weights.md`).

- `text-encoder-1`: text into vectors, for search by description, titles like one and picks.
  Granite Embedding 107M Multilingual, fine-tuned here on searches for titles. Tier 1.
- `mix-rules-1`: a mix's description into the genres, years, song length and listening history
  it asks for. Trained here; runs beside `text-encoder-1`. Tier 1.
- `speech-to-text-1`: speech into timestamped text, for subtitles. Whisper large-v3 turbo.
  Tier 2.
- `speech-to-text-tiny-1`: the same, quicker and less accurate. Whisper tiny. Tier 1.
- `voice-activity-1`: where people speak, every 32 ms. Silero VAD. Tier 1.
- `sound-encoder-1`: ten seconds of sound into a vector, for finding music by its sound. The
  audio half of LAION CLAP `larger_clap_music_and_speech`. Tier 1.
- `description-encoder-1`: a description of music into a vector beside the sound encoder's.
  The text half of the same CLAP. Tier 1.
- `translation-<pair>-1`: subtitles from one language into another, for fr-en, ja-en, de-en,
  es-en, it-en, en-fr, ja-fr, de-fr, es-fr and it-fr. OPUS-MT. Tier 1.
