Decision: CI checks dependencies with cargo-deny, as Pieria does: known vulnerabilities from RustSec's advisory database, the licence list, the banned network crates and crates.io as the only source. CI installs a version out for at least seven days.

Why: One tool covers all four checks, and the same tool and settings as Pieria's are one less thing to vet.

Date: 2026-12-07
