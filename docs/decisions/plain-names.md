Decision: Models get plain names that say what they do, such as `text-encoder`, with a version number, never a brand. A model made from published weights doesn't take the source model's name: `models.toml` credits the source by name with its attribution, and the release notes say how Helicon changed it (converted, trimmed, fine-tuned).

Why: Helicon will publish around ten models, and a plain name tells an admin what each one is for. The licences Helicon accepts allow changing and renaming weights but give no right to the source's names or trademarks, so a source is credited for where a model came from without its name being used as Helicon's.

Date: 2026-12-07
