Decision: Every model Melete runs is published here, from Helicon's releases, with the checksum of each file in `models.toml`. A server never downloads a model from anyone else: a model made from published weights records where those came from, their licence, their checksum and their attribution, and the file Helicon makes from them is the one published.

Why: A server then trusts no one new for its models, only the project it already runs, and the file it loads is the one the project converted and tested. Checksums let Melete refuse anything else, and let an admin with no internet on the server place the files by hand.

Date: 2026-12-07
