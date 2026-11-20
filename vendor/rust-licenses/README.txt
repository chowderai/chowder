Rust license and notice delivery

Generation uses pinned cargo-about 0.9.3 to resolve the locked dependency graph,
SPDX license expressions and license texts for Linux x86-64 and macOS arm64,
with pyo3-extension-module enabled. Development-only dependencies are excluded;
build dependencies are retained. about.toml selects an accepted branch of OR
expressions and retains AND obligations. We do not promise to distribute every
unused alternative license.

Install the pinned tool, then regenerate after changing Cargo.lock, features,
targets, policy or reviewed upstream notices:

    cargo install --locked --version 0.9.3 --features cli cargo-about
    python scripts/generate_rust_licenses.py
    python scripts/generate_rust_licenses.py --check

--cargo-about accepts an explicit binary path. --offline prevents Cargo and
cargo-about from fetching sources/licenses; it requires the locked Cargo source
cache to be populated. Tool installation is separate. CI installs a pinned
prebuilt tool and compares regenerated outputs before release builds begin.

cargo-about can fall back to canonical license templates with missing upstream
copyright notices. Our driver rejects any unreviewed canonical fallback.
about.toml's reviewed clarifications provide exact, hashed license text for
problematic crates. reviewed.json pins their package versions and original
license declarations so upgrades cannot silently reuse stale clarifications.
It also retains missing upstream texts at immutable revision URLs, plus the
explicit NOTICE/copyright and bundled C-library files that a Rust license
expression alone does not deliver. These supplemental bytes are verified by
SHA-256 and included verbatim; no recursive filename-based license collector is
used. @UPSTREAM@ paths are materialized locally by the driver, without downloads.

The few standard Apache/WTFPL texts in reviewed.json supply the declared license
where upstream supplies only a declaration, not the full text. Original upstream
copyright/declaration notices and LMDB's bundled OpenLDAP notices remain in the
supplemental payload. Review clarifications and supplements as legal material;
only select an allowed OR branch, never remove a required AND obligation.

Package builds do not run cargo-about or perform extra license downloads.
check_package_licenses.py --check-source checks committed input/bundle hashes
offline; artifact checks require exact license/notice bytes and License-File
metadata in wheels and source archives. The manifest records tool version,
targets, features, source input hashes, selected license hashes and packages.

Native reader source/notice payloads remain in chowder/reader-sources. Separately
installed Python packages and downloaded managed runtimes/models retain their
own license delivery. Never replace third-party copyrights with Chowder's.

Native dependency review is required for every crate with a Cargo links field,
a custom build target, or a -sys name. native-reviewed.json records the links
value, build-script hashes, classification and notice-delivery rationale.
Bundled and externally supplied native components require version-specific
reviews. Ordinary rust-build approvals can be reused across versions only when
their evidence matches: source/repository identity, license declaration and
selected text hashes, build scripts, reviewed local helper inputs, feature
definitions and build-dependency configuration. reviewed_at_version records
where an approval was made, not a version constraint. Multiple versions may
share one unchanged approval, or have separate evidence profiles when needed.
Changes or new candidates fail generation until reviewed, including libraries
such as LMDB and usearch that do not declare links. Review the full bundled
source and enabled features, not just the Rust license expression. This is a
human-review gate, not automatic detection of all third-party code; dependencies
without these signals and changes to our own native build still need review.

helper_inputs are reviewed crate-relative glob patterns. They cover root Rust
files, the build helper directory, and explicitly reviewed helpers/probes/data
under src where needed. Matched file contents and paths are compared, so edits,
additions and removals within that scope require review. Review helper coverage
when approving changed build machinery; this does not parse arbitrary Rust or
prove the behavior of external tools or every transitive build dependency.
Diagnostics identify changes to scripts, helpers, configuration or licensing.
Native component version changes still require review even with identical
build scripts, because bundled code or notices can change independently.

This reuse concerns only native-build classification. Existing version-specific
license clarifications and supplemental notice reviews remain independent and
may still need updating. Full root Cargo.toml/Cargo.lock/pyproject.toml hashing
is unchanged: regenerate notices after updates even when approval is reused.

MPL-2.0 selections require exact source bundles recorded in reviewed.json.
The unmodified option-ext crate archive is checked against Cargo.lock's registry
checksum and ships in both wheels and source archives. The reviewed text in
source-notices.txt is included verbatim in the generated THIRD_PARTY_NOTICES.txt,
which tells recipients where to find and extract the source archive. The generated manifest records source
provenance and package repository URLs; artifact checks verify source bytes as
well as license payloads. Full-file hashing remains intentional, including
Cargo.toml comments/profiles, packaging configuration and the source notice.
