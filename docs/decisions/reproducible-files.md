Decision: A file made from published weights is converted reproducibly: the same source always gives the same bytes. Weights are stored at 16-bit precision and without Burn's random parameter ids, which only training uses. `models.toml` records the source's checksum beside the file's.

Why: Anyone can then rebuild a published file from the publisher's weights and compare checksums, so what a server downloads from here can be checked against its source rather than taken on trust.

Date: 2026-12-07
