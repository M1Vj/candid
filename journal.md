# CANDID project journal

A short restart point for code maintenance. Keep the research record in its existing
source files; record material changes here without copying experiment logs.

## Current checkpoint: 2026-11-28

- Main at review: [`868b37b`](https://github.com/M1Vj/candid/commit/868b37bab0167ca36626f72276bd224b0d479945).
  The conformal, AUROC, and fixture validation patches below have merged
  ([#5](https://github.com/M1Vj/candid/pull/5),
  [#6](https://github.com/M1Vj/candid/pull/6),
  [#7](https://github.com/M1Vj/candid/pull/7)).
  [#11](https://github.com/M1Vj/candid/pull/11) also merged to preserve
  autograd through the set loss.
- The [explicit abstention fix (#9)](https://github.com/M1Vj/candid/pull/9)
  and [calibration bin fix (#10)](https://github.com/M1Vj/candid/pull/10)
  were open at this checkpoint. Check their latest status and test receipts
  before picking up related work.

## November 5 checkpoint

- Inspected main: [`42f1c2c0e44caefc2087e53f46942fc797a88d7b`](https://github.com/M1Vj/candid/commit/42f1c2c0e44caefc2087e53f46942fc797a88d7b).
  Recheck the current head and open PRs before continuing; this is a dated snapshot.
- CANDID remains a research artifact, not a production model release. Start with
  the [research overview](README.md), [paper](docs/paper.md),
  [reproduction guide](REPRODUCE.md) and [benchmark provenance](bench/SOURCES.md).
  Code maintenance does not reproduce or improve the frozen scientific results.
- Main includes the merged [selective-risk boundary fix (#2)](https://github.com/M1Vj/candid/pull/2),
  [tied-score average-precision fix (#3)](https://github.com/M1Vj/candid/pull/3)
  and [exact numeric answer matching fix (#4)](https://github.com/M1Vj/candid/pull/4).
  Their PRs retain the original validation evidence and limitations.
- The README and reproduction guide's October 5 test counts describe that earlier
  release. Do not use those counts as the expected result for a newer revision.

### Open work at this checkpoint

These are existing, unmerged review branches, not changes included by this journal.

- [#5: small-calibration conformal rank overflow](https://github.com/M1Vj/candid/pull/5),
  head `bc9de3beda6ae0c08f6b9c12a3a76e8959eb09e8`.
  Bounded to valid finite probability scores; experimental copies of the helper
  remain outside the patch.
- [#6: linear-memory AUROC](https://github.com/M1Vj/candid/pull/6),
  head `912775c10cb76f9ae8515819aa0b502ab077b0fd`.
  Preserves the existing one-dimensional estimator and nonfinite semantics;
  broader input validation is not part of the change.
- [#7: benchmark fixture schema validation](https://github.com/M1Vj/candid/pull/7),
  head `83ffa0730a3da44cd12397a0cb821922316c79fc`.
  Rejects malformed text fields before normalization; shipped fixtures and
  frozen results remain unchanged.

The November 4 integration-review sections on these PRs report 231 synthetic CPU
tests through ordinary package imports and 3,448 independent checks for their
combined patch, on Python 3.12.14 / NumPy 2.5.4 / Torch 2.9.0+cpu. Those are
historical, exact-head review results, not fresh checks performed for this journal.
They do not establish the full supported-version/platform matrix, hosted CI,
trained-model performance or scientific-result reproduction.

### Resume safely

1. Compare the checkout and live PR heads with the checkpoint above. Preserve
   unrelated edits. Read each relevant PR's latest discussion and validation
   limits before choosing work; do not duplicate or silently combine its patch.
2. For code changes, inspect [package/test configuration](pyproject.toml) and run
   `python3 -m pytest tests bench/tests -q` in an appropriate isolated environment.
   Record the exact revision, versions, command, result and skipped/failed stages.
   A historical test count or empty hosted-check list is not a pass.
3. Keep verification separate from research regeneration. The commands in
   [REPRODUCE.md](REPRODUCE.md) can write under `results/`; use a separate disposable
   checkout for an intentional reproduction. Do not rerun GPU jobs or fetch
   datasets just to validate a documentation change.
4. Before any publication or integration, check the applicable workflow,
   deployment and review side effects. No tracked workflow/deployment configuration
   was found in the inspected tree; that does not establish that external
   integrations are absent.
5. After a material outcome, append a dated entry and refresh this checkpoint
   from verified evidence. Link exact commits and PRs; preserve earlier entries
   and distinguish proposed, tested, published, merged and reproduced.

## History

### 2026-11-05: establish a maintenance entrypoint

Added this journal and its README link to separate the current code-review state
from the October research snapshot. Existing research documents, code, tests and
result files are unchanged. Checked the current main tree, all listed branches
and PRs #2–#7; no competing journal branch was present. Documentation validation
checks paths and the two-file scope only. No application tests, model runs,
dataset downloads or research regeneration were performed for this entry.
