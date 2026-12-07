Decision: Helicon's code makes no network requests. Downloading a model is the app's job; Helicon's crates are given bytes and give numbers back. `cargo deny` keeps HTTP, TLS and similar crates out of the build.

Why: The code that runs inside Melete and the apps can then send nothing anywhere, whatever a model file contains, and what a server fetches stays in the one place that already handles outside services.

Date: 2026-12-07
