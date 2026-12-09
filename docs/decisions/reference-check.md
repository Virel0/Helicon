Decision: A model made from published weights is published only after `helicon-eval check` shows its vectors agree with the publisher's reference implementation, Hugging Face's Rust code (candle) running the published file as it is, to a cosine of at least 0.999 for every test text. The test texts span several scripts and lengths and are encoded as one padded batch. A model of another kind is checked the same way against its publisher's own file run by an independent implementation, as `voice-activity.md` records.

Why: A model with a wrong weight name, a transposed matrix, the wrong positions or the wrong pooling still gives vectors of the right shape, and search with them is only quietly worse. Comparing with an independent implementation catches all of these at once, and 16-bit storage moves a vector far less than any of them.

Date: 2026-12-07
