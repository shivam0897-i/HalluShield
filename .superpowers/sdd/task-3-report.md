# Task 3 Report: Evaluation Report And Docs Links

## Outcome

Completed. I added a tracked evaluation page, linked it from the README and roadmap, and kept the roadmap honest about what was actually verified in this worktree.

## Files Changed

- Added `docs/evaluation.md`
- Updated `README.md`
- Updated `ROADMAP.md`

## Verified Evidence Recorded

The new evaluation page records the commands and the fresh outputs from this worktree:

- RAGTruth lexical full test split:
  - `n=2675`
  - `precision=0.3768`
  - `recall=0.9809`
  - `f1=0.5444`
  - `tp=925`
  - `fp=1530`
  - `fn=18`
  - `tn=202`
- HalluShield-Med seed example-level rows:
  - lexical: `n=10`, `P=0.5`, `R=1.0`, `F1=0.6667`
  - grounding: `n=10`, `P=1.0`, `R=0.4`, `F1=0.5714`
  - grounding + logic: `n=10`, `P=1.0`, `R=1.0`, `F1=1.0`
- HalluShield-Med seed span row with default lexical signals:
  - `n=10`
  - `precision=0.5027`
  - `recall=1.0`
  - `f1=0.6691`
  - `tp_chars=277`
  - `fp_chars=274`
  - `fn_chars=0`

## Reproducibility Notes

The report page includes the benchmark commands used in this worktree, including the HalluShield-Med demo and span evaluation commands. It also notes the still-missing full grounding-only RAGTruth run.

Generated `results*.json` files were used as evidence only. They remain ignored and were not staged or committed.

## Medical Framing

HalluShield-Med is documented as a methodology smoke set for safety evaluation, not as clinical validation, diagnosis support, treatment advice, or a clinically representative benchmark.

## Validation

Ran successfully:

- `..\..\.venv\Scripts\python.exe -m pytest -q`
- `git diff --check`

`pytest` passed with `158 passed, 2 skipped`.
`git diff --check` produced only the repository's existing LF/CRLF warnings, not whitespace errors.

## Commit

- `124e827` `docs: add evaluation report and links`

## Remaining Evidence Gap

The roadmap and evaluation page both call out that the full grounding-only RAGTruth test-split run is still unverified in this worktree.

## Follow-up Fix

I removed the stale historical benchmark table and claim text from `ROADMAP.md` so the roadmap no longer presents `0.734`, `0.765`, or their related span F1 rows as freshly verified evidence from this worktree. The roadmap now points to `docs/evaluation.md` as the source of truth and keeps only next evidence goals and next commands to run, explicitly framed as unverified.

## Validation

Ran successfully after the roadmap edit:

- `..\..\.venv\Scripts\python.exe -m pytest -q`
- `git diff --check`

`pytest` passed with `158 passed, 2 skipped in 0.48s`.
`git diff --check` returned only the repository's existing LF/CRLF warning for `ROADMAP.md`; it did not report whitespace errors.
