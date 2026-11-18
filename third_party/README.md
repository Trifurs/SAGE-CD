# Pinned third-party runtime sources

This directory contains only source files required by the eleven published comparison architectures, their pinned provenance records, and supplied copyright/license or license-status notices. The actual distribution whitelist and SHA256 values are in `RELEASE_MANIFEST.json`; method papers and adaptation scope are documented in `compare/METHOD_REFERENCES.md`.

Original `SOURCE.json` and license/status notices are preserved byte-for-byte. Some reference complete upstream README files, raw source snapshots, patches or verification records. Those provenance-only files are intentionally not duplicated in this runtime distribution. Their recorded upstream URLs and hashes remain valid archival identifiers. BIT and CDMamba license declarations are separately retained as verbatim README excerpts in `UPSTREAM_TERMS.md`.

SOURCE records describe pinned source provenance and adaptations; `configs/` supplies the final training protocol. In particular, the final common objective is masked BCE. Provenance comments about a source integration's original training context do not override that configuration.

No missing license grant is invented, and no project license changes third-party rights. See each package's supplied notices before reuse.

DMLCDNet and CDMamba use the genuine compiled Mamba/selective-scan CUDA backend. There is no CPU surrogate. Core SAGE-CD use and the other nine comparison architectures do not require this optional backend.
