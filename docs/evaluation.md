# Evaluation

HalluShield reports benchmark numbers only when they come from reproducible commands. Generated datasets and `results*.json` files are ignored by git; this page records the commands, the verified outputs in this worktree, and what still needs evidence.

## Current Verified Runs

| Run | Dataset | Signals | n | Precision | Recall | F1 | Notes |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| RAGTruth lexical | RAGTruth test split | lexical | 2675 | 0.3768 | 0.9809 | 0.5444 | Full local lexical baseline. |
| HalluShield-Med seed | injected seed set | lexical | 10 | 0.5000 | 1.0000 | 0.6667 | Methodology smoke set, not a clinical benchmark. |
| HalluShield-Med seed | injected seed set | grounding | 10 | 1.0000 | 0.4000 | 0.5714 | Methodology smoke set, not a clinical benchmark. |
| HalluShield-Med seed | injected seed set | grounding + logic | 10 | 1.0000 | 1.0000 | 1.0000 | Methodology smoke set, not a clinical benchmark. |
| HalluShield-Med seed span | injected seed set | lexical span | 10 | 0.5027 | 1.0000 | 0.6691 | Span-level smoke check with default lexical signals. |

## Reproduce

Run these from `C:\Users\shiva\OneDrive\Desktop\RAGFIREWALL\.worktrees\real-evaluation-report`:

```powershell
..\..\.venv\Scripts\python.exe -m benchmarks.ablation --responses ..\..\datasets\ragtruth_response.jsonl --source-info ..\..\datasets\ragtruth_source_info.jsonl --split test --config lexical --out results-ragtruth-lexical.json
..\..\.venv\Scripts\python.exe -m benchmarks.hallushield_med --demo --out datasets/hallushield_med.jsonl
..\..\.venv\Scripts\python.exe -m benchmarks.ablation --jsonl datasets/hallushield_med.jsonl --out results-med.json
..\..\.venv\Scripts\python.exe -m benchmarks.span_eval --jsonl datasets/hallushield_med.jsonl --out results-med-span.json
```

If a full grounding-only RAGTruth run is practical in this environment, add:

```powershell
..\..\.venv\Scripts\python.exe -m benchmarks.ablation --responses ..\..\datasets\ragtruth_response.jsonl --source-info ..\..\datasets\ragtruth_source_info.jsonl --split test --config grounding --out results-ragtruth-grounding.json
```

## Interpretation

- RAGTruth is the external benchmark for real hallucination evaluation.
- HalluShield-Med seed data is a controlled-injection methodology smoke set. It validates the evaluation path, but it is not clinically representative and should not be used as clinical validation, diagnosis evidence, or treatment guidance.
- The medical-mode outputs are safety checks that fail closed when unsupported claims are detected; they are not medical advice.

## Limitations

- Only the RAGTruth lexical baseline and the HalluShield-Med seed runs were freshly verified in this worktree.
- The grounding-only full-split RAGTruth run is still missing from the verified evidence set.
- The HalluShield-Med dataset here is small, synthetic, and intended for smoke testing the methodology rather than reporting stable benchmark quality.
- Span-level results are only a smoke check until they are repeated on a larger, representative medical set.

## Ethics And Safety

- Do not treat HalluShield-Med numbers as evidence of clinical performance.
- Keep a human in the loop for high-stakes medical use.
- Do not present groundedness as factual correctness; a supported claim can still be wrong.
- Do not use these outputs to diagnose, prescribe, or replace clinician judgment.

## Next Evidence Needed

- Full RAGTruth grounding-only run on the test split.
- Larger HalluShield-Med dataset derived from public medical Q&A pairs.
- Latency profile for grounding and logic signals under API load.
