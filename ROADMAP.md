# Roadmap

The library, FastAPI middleware, evaluation harness, and demo are complete and tested. The remaining work is primarily data acquisition and tuning on real data rather than new code.

Current verified benchmark evidence is tracked in [docs/evaluation.md](docs/evaluation.md). That page is the source of truth for the lexical RAGTruth baseline and the HalluShield-Med seed smoke runs that were actually rerun in this worktree.

## Next evidence

- Run the full RAGTruth grounding-only test-split command and record the output in `docs/evaluation.md`.
- Expand HalluShield-Med beyond the built-in seed set by converting public medical Q&A into the `--pairs` JSONL shape and rerun the benchmark commands.
- Measure end-to-end latency for grounding and logic signals under load before treating the combined signal set as production-ready.
- Calibrate fusion weights, grounding thresholds, and the grounding model only after a labelled dev split is available.

## Next commands to run

These are not current evidence; they are the next commands to execute when the corresponding dataset or environment is ready.

```powershell
..\..\.venv\Scripts\python.exe -m benchmarks.ablation --responses ..\..\datasets\ragtruth_response.jsonl --source-info ..\..\datasets\ragtruth_source_info.jsonl --split test --config grounding --out results-ragtruth-grounding.json
..\..\.venv\Scripts\python.exe -m benchmarks.hallushield_med --demo --out datasets/hallushield_med.jsonl
..\..\.venv\Scripts\python.exe -m benchmarks.ablation --jsonl datasets/hallushield_med.jsonl --out results-med.json
..\..\.venv\Scripts\python.exe -m benchmarks.span_eval --jsonl datasets/hallushield_med.jsonl --out results-med-span.json
```

## Future scope

- Omission detection for facts present in the context but absent from the answer.
- Wire the Upstream Shield's injectable NLI seam to a cross-encoder NLI model.
- Optional consistency-sampling uncertainty signal as an ablation.
