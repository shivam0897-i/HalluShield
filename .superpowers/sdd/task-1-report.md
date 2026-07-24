# Task 1 Report: Configurable Ablation Rows

## What changed
- Added `parse_signal_configs(raw)` to `benchmarks/ablation.py`.
- Wired `--config` CLI support into `main()` using `action="append"` so repeated rows can be passed from the command line.
- Routed parsed configs into `run_ablation(examples, configs=configs)`.
- Expanded the JSON output payload to include `split`, `limit`, and `configs`.
- Added parser tests in `tests/test_ablation.py` for repeated rows and empty-row rejection.

## Tests run
- `..\\..\\.venv\\Scripts\\python.exe -m pytest tests/test_ablation.py -q`

## RED / GREEN evidence
### RED
- Initial focused test run failed as expected because `benchmarks.ablation.parse_signal_configs` did not exist.
- Failure summary:
  - `AttributeError: module 'benchmarks.ablation' has no attribute 'parse_signal_configs'`
  - 2 tests failed, 3 passed

### GREEN
- After implementation, the same focused test run passed.
- Result:
  - `5 passed in 0.10s`

## Files changed
- `benchmarks/ablation.py`
- `tests/test_ablation.py`
- `.superpowers/sdd/task-1-report.md`

## Self-review
- The parser behavior matches the brief: repeated `--config` rows are accepted, `+`-separated signal names are split and trimmed, and empty rows raise a user-facing `ValueError`.
- The CLI now fails fast through `parser.error(...)` when a row is empty, which keeps invalid input from reaching the evaluator.
- The JSON payload now records the exact config rows used for the run, which makes the output reproducible.

## Concerns
- There is no separate CLI integration test yet; the current coverage proves the parser behavior directly and the existing ablation tests still pass.
- `parse_signal_configs(None)` returns `DEFAULT_CONFIGS`, which preserves current behavior when no explicit configs are passed.

## Fix report for review findings

### What I changed
- Added a focused CLI integration test that calls `benchmarks.ablation.main()` with `--demo`, repeated `--config lexical`, and `--out`, then asserts the JSON payload contains `split`, `limit`, `configs`, and only the requested rows.
- Added a regression test for `parse_signal_configs(None)` returning a copy instead of the shared `DEFAULT_CONFIGS` list object.
- Updated `parse_signal_configs(None)` in `benchmarks/ablation.py` to return a shallow copy of each default row.

### RED evidence
Command:
`..\..\.venv\Scripts\python.exe -m pytest tests/test_ablation.py -q`

Observed output:
```text
......F                                                                  [100%]
================================== FAILURES ===================================
__________ test_parse_signal_configs_returns_a_copy_for_default_rows __________

    def test_parse_signal_configs_returns_a_copy_for_default_rows():
        rows = ablation.parse_signal_configs(None)
        assert rows == ablation.DEFAULT_CONFIGS
>       assert rows is not ablation.DEFAULT_CONFIGS
E       AssertionError: assert [['lexical'], ['grounding'], ['grounding', 'logic']] is not [['lexical'], ['grounding'], ['grounding', 'logic']]
E        +  where [['lexical'], ['grounding'], ['grounding', 'logic']] = ablation.DEFAULT_CONFIGS

tests\test_ablation.py:97: AssertionError
=========================== short test summary info ============================
FAILED tests/test_ablation.py::test_parse_signal_configs_returns_a_copy_for_default_rows
1 failed, 6 passed in 0.26s
```

### GREEN evidence
Command:
`..\..\.venv\Scripts\python.exe -m pytest tests/test_ablation.py -q`

Observed output:
```text
.......                                                                  [100%]
7 passed in 0.12s
```
