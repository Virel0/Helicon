Decision: BSL-1.0 is on the licence list. MPL-2.0 is allowed only for the crates `colored` and `buildid`, which Burn depends on, named one by one in `deny.toml`; any other MPL-2.0 crate fails the check until it is looked at and added.

Why: BSL-1.0 is permissive, like MIT. MPL-2.0 is copyleft per file: changes to those crates' own files must be shared, while using them unchanged in Helicon's GPL-3.0 code is allowed. Burn can't be built without these two, so they are accepted by name rather than the licence for every crate.

Date: 2026-12-07
