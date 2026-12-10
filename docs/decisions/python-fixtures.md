Decision: A model or tokenizer with no independent implementation outside Python is checked against fixtures: inputs and outputs made once with the publisher's own Python code, committed as numbers beside the script that made them, with the versions of Python and every library it used written into each file. Helicon reads only the numbers; Python stays outside it, run once by hand and never by a build, test or check. Where a Rust reference exists (candle), the check uses it as well.

Why: `reference-check.md` asks for an independent implementation running the publisher's file, and for several models (beat tracking, stem separation, audio and text embeddings, a translation tokenizer) the only one is the publisher's Python code. A second Rust implementation written here wouldn't be independent. Numbers from the publisher's own code are the strongest reference there is, and committing them with their script and versions lets anyone remake and compare them.

Date: 2026-12-10
