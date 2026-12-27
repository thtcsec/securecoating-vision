# Changelog

## 2.2.0 — unreleased

Post-competition maintenance release. This version improves repository documentation and maintainability. It does not retrain models, change benchmarks, migrate the database, change dependencies, change industrial safety behavior, or expand the product.

- Simplified `README.md` and `README_CN.md`, and updated the short citation, contribution, security, and data notes.
- Preserved a reconstructed, redacted competition archive locally. The archive is not a byte-identical original submission.
- Extracted API helpers while keeping `src.api.main:app` and the public OpenAPI contract.
- Split production console views without changing dashboard behavior.
- Fixed dataset gallery pagination so a class-filter change returns the gallery to the first page.
- Improved repository maintainability without rewriting the remaining industrial, inference, or fail-safe modules.

Local validation for this preparation: 287 passed, 0 skipped, 0 failed, after the dataset pagination regression test was added.

Published GitHub CI for this branch has not completed. The previous published `origin/main` result remains 279 passed, 7 expected skips, 0 failed.

## Snapshot notes

- Original submission commit recorded by the local ZIP: `a32efd48dc8339f0158b02d62092bfdd7b117b97` (2026-09-18). This object is no longer in rewritten public history.
- Reconstructed and redacted archive commit: `7f9a5b0b8538bb97f79424d29f76a2adc9eefadf`. Local branch `archive/competition-2026` and tag `competition-2026-reconstructed` point here. This is not a byte-identical original submission.
- Tracked test manifest snapshot: `7073fa4efbd7cdce4bc1cf8d4bd5cbb432a56d70` (2026-09-08). Historical metrics and this manifest were left unchanged.
- Current development base: `b55512bd2eb9fb7fe1c4e8375a65dd3b2ac7e68c`.

## 2.0.0 — 2026-09-08

Competition software snapshot recorded in `reports/test_manifest.json`.
