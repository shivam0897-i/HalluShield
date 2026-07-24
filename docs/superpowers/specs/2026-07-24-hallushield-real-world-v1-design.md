# HalluShield Real-World v1 - design spec

**Date:** 2026-07-24
**Audience:** project team, evaluators, future contributors
**Status:** user review

## Goal

HalluShield v1 must be a real RAG safety firewall, not a medical chatbot and not a scripted demo. It should sit between any RAG application and the final user, inspect an answer against the retrieved evidence, and return a conservative delivery decision with citations, unsupported spans, and an audit record.

Medical RAG is the flagship validation domain because unsupported medical claims carry high risk. The core engine remains domain-agnostic so the same firewall can later support legal, finance, and enterprise document QA.

## Research Basis

RAG does not eliminate hallucination. RAGTruth exists because RAG answers still contain unsupported and contradictory claims even when external passages are provided. It offers manually annotated response-level and word-level labels for evaluation: https://arxiv.org/abs/2401.00396.

Span-level grounding is the correct primary signal for this project. LettuceDetect accepts source evidence and localizes unsupported, contradictory, or fabricated spans, which matches HalluShield's per-claim firewall model: https://arxiv.org/html/2502.17125v1 and https://github.com/KRLabsOrg/LettuceDetect.

Medical RAG needs domain-specific proof. MIRAGE/MedRAG shows that medical RAG performance depends on corpus, retriever, and model choices, so HalluShield must evaluate safety separately from answer-generation accuracy: https://aclanthology.org/2024.findings-acl.372/.

Medical hallucination detection remains difficult. MedHallu reports that even strong LLMs struggle on hard medical hallucinations, and that adding a "not sure" option improves precision. This supports HalluShield's conservative `HEAL` and `BLOCK` behavior: https://arxiv.org/abs/2502.14302 and https://medhallu.github.io/.

Healthcare AI must preserve human oversight and accountability. The system design should follow the risk-management posture reflected in WHO AI-for-health guidance, WHO large multimodal model guidance, NIST's Generative AI RMF profile, and FDA clinical decision support guidance:

- https://www.who.int/publications/i/item/9789240029200
- https://www.who.int/publications/i/item/9789240084759
- https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-generative-artificial-intelligence
- https://www.fda.gov/regulatory-information/search-fda-guidance-documents/clinical-decision-support-software

## Ethical Boundary

HalluShield v1 verifies grounding. It does not diagnose, prescribe, recommend independent treatment, or replace a licensed clinician. The public language must say "grounded in the provided sources," not "medically correct."

The system must fail closed. A detector error, model timeout, missing evidence chunk, malformed payload, or source-policy failure cannot produce a silent `PASS`.

The system must disclose uncertainty. Weakly supported, unsupported, contradictory, or unevidenced medical claims must become `WARN`, `HEAL`, or `BLOCK`.

The system must avoid storing protected health information by default. Logs should contain request ids, verdicts, timings, model names, and redacted snippets only. Raw queries, answers, and chunks should be stored only when an explicit local debug flag is enabled.

The system must separate real proof from synthetic proof. Documentation and reports must label synthetic fixtures, sampled benchmark runs, full benchmark runs, model-backed integration runs, and no-dependency unit tests.

## Product Scope

### In Scope

- Drop-in validation for an already generated RAG answer.
- Full firewall orchestration for retrieve, shield, generate, validate, and heal.
- Medical-risk policy layered on top of the domain-agnostic verdict.
- Source credibility checks for medical evidence.
- Inter-chunk contradiction reporting.
- Evidence-cited output with per-sentence claim scores.
- Unsupported-span reporting when the selected signal provides spans.
- Repeatable benchmark commands and machine-readable result artifacts.
- Fast unit tests and explicit slow/model integration tests.

### Out Of Scope

- Autonomous medical diagnosis.
- Prescription generation or dosage recommendation without source text.
- HIPAA-certified deployment.
- FDA-regulated clinical decision support product claims.
- Token-entropy confidence claims unless logprob support is implemented and evaluated.
- Omission detection as a production claim. HalluShield can note omitted evidence in future work, but v1 detects unsupported statements.

## Design Choice

Use a two-layer decision model:

1. `Verdict` measures grounding: `PASS`, `WARN`, or `HEAL`.
2. `SafetyAction` decides delivery: `DELIVER`, `REVIEW`, `RETRY`, or `BLOCK`.

This preserves the existing API semantics while adding real medical safety behavior. For example, a general-domain `WARN` may be deliverable with warnings, while a medical medication claim with no supporting chunk should block or retry.

## Architecture

```text
Client RAG app
  -> POST /validate
       input: query, answer, chunks, domain, options
       output: claim scores, unsupported spans, citations, verdict, safety action

Client full-firewall app
  -> POST /answer
       input: query, corpus or retriever config, domain, options
       flow: retrieve -> upstream shield -> generate -> validate -> policy -> heal/block
       output: final answer, citations, verdict, safety action, audit id
```

The current `validate()` pipeline remains the core. New production behavior should wrap it rather than hardcode medical logic inside each signal.

Proposed modules:

- `hallushield.runtime.config`: parse environment-backed runtime settings.
- `hallushield.policy.medical`: classify claim risk and map verdicts to safety actions.
- `hallushield.policy.actions`: define `SafetyAction` and policy result dataclasses.
- `hallushield.evidence`: normalize source ids, source labels, evidence snippets, and unsupported spans.
- `hallushield.middleware.app`: expose `/validate` and `/answer` with fail-closed behavior.
- `benchmarks.medhallu_eval`: evaluate medical hallucination detection on MedHallu-style records when data is present.
- `tests/integration`: explicit model-backed tests gated by environment variables.

## Medical Policy

Medical policy should classify each claim into one risk category:

- `medication`: dosage, route, frequency, contraindication, interaction, adverse effect.
- `diagnosis`: disease identification, symptom interpretation, test interpretation.
- `treatment`: procedure, management plan, therapy recommendation.
- `guideline`: answer tied to a guideline or clinical reference.
- `patient_education`: general explanation of a condition or medicine.
- `administrative`: scheduling, document lookup, non-clinical policy text.
- `unknown_medical`: medical content that does not fit the categories above.

Initial classification should be deterministic and testable: keyword and pattern rules for dose units, route terms, interaction words, diagnosis phrases, procedure terms, and guideline references. A model-based classifier can come later, but deterministic rules give predictable safety behavior and a clean test surface.

Policy mapping:

- High-risk medical claims (`medication`, `diagnosis`, `treatment`) require a supporting chunk and a `PASS` grounding verdict to deliver.
- A high-risk `WARN` should become `REVIEW` or `RETRY`, not direct delivery.
- A high-risk `HEAL` should become `RETRY`; if healing fails, `BLOCK`.
- A claim with no supporting chunk should not deliver in medical mode.
- Source contradictions should prevent direct delivery for high-risk claims.
- Low-credibility sources should down-rank evidence. If all support comes from low-credibility sources, return `REVIEW` or `BLOCK` depending on risk.

## Evidence Contract

Each output claim should include:

- claim id
- sentence text
- grounding verdict
- fused score
- safety action
- risk category
- supporting chunk id
- source label
- evidence snippet
- unsupported spans, if available
- signal scores
- policy reasons

The API should remain useful even when a signal cannot provide spans. In that case, it must set `unsupported_spans=[]` and include a policy reason such as `span_unavailable`.

## Runtime Configuration

Production behavior should come from environment variables, with explicit defaults:

- `HALLUSHIELD_SIGNALS=grounding,logic`
- `HALLUSHIELD_DEFAULT_DOMAIN=general`
- `HALLUSHIELD_MEDICAL_MODE=strict`
- `HALLUSHIELD_SHIELD_DROP_BELOW=0.4`
- `HALLUSHIELD_ENABLE_HEALING=true`
- `HALLUSHIELD_MAX_HEAL_ATTEMPTS=2`
- `HALLUSHIELD_STORE_RAW_REQUESTS=false`
- `HALLUSHIELD_REQUEST_TIMEOUT_MS=15000`
- `HALLUSHIELD_MODEL_LOAD_ON_STARTUP=false`

The dependency-free development default may stay lexical, but the README must distinguish development mode from production mode.

## API Behavior

`POST /validate` validates a caller-provided answer and chunks. It should not generate text. It should return `healed=false` unless it actually runs healing.

`POST /answer` runs the full firewall. It accepts a query and either an in-memory corpus payload or a configured retriever name. It may generate an answer, validate it, and heal or block it.

Both endpoints must:

- reject empty chunk ids
- reject duplicate chunk ids
- bound payload size
- apply request timeout
- fail closed on internal errors
- return structured error codes
- include a request id
- avoid raw-data logging by default

## Evaluation Plan

The project should report three evaluation layers.

Layer 1: no-dependency correctness tests.

- Unit tests for decision thresholds, fusion, medical policy, source credibility, API validation, and self-healing control flow.
- These tests must never load Hugging Face models or call external APIs.

Layer 2: model-backed integration tests.

- LettuceDetect grounding test on a small fixture.
- LiteLLM judge test only when an API key is present.
- Tests must be gated by `RUN_HALLUSHIELD_INTEGRATION=1`.

Layer 3: benchmark runs.

- RAGTruth: generic RAG hallucination detection, example F1 and span F1.
- MedHallu or a compatible converted subset: medical hallucination detection.
- HalluShield-Med: project-owned controlled medical hallucination dataset.
- Optional MIRAGE/MedRAG integration: show how HalluShield changes delivery safety over a medical RAG answer pipeline, not just answer accuracy.

No result should appear in the README or final report unless it is reproducible by a checked-in command and saved to a result artifact.

## Code Quality Rules

Keep policy separate from scoring. Signals decide whether text is grounded in evidence. Policy decides whether the system may deliver that text in a domain.

Keep dependencies injectable. Detectors, judges, retrievers, generators, and clocks should be replaceable in tests.

Keep unit tests fast. The default `pytest -q` path must complete without model downloads, API calls, or benchmark data.

Keep errors typed. Use explicit exception types or structured error codes for detector load failure, detector inference failure, timeout, invalid input, no evidence, and generation failure.

Keep data contracts stable. Add fields in a backward-compatible way where possible. Do not remove existing response fields without a versioned API change.

Keep reports honest. If a run uses a random sample, record the seed, sample size, date, model ids, signal config, and dataset path.

## Current Repo Gaps To Close

- `config.ENABLED_SIGNALS` defaults to `["lexical"]`; production mode needs an explicit real-signal path.
- The ablation unit test can load Hugging Face weights when `lettucedetect` is installed; slow tests need explicit integration gating.
- `Chunk.weight` is set by the upstream shield, but scoring does not yet use it in a meaningful way unless chunks are dropped.
- `POST /validate` reserves `max_heal_attempts` but always returns `healed=false`; full healing belongs in a real `/answer` endpoint or must be removed from that contract.
- Existing docs still include vision items such as token entropy and AI-content detection; final docs must mark those as future scope unless implemented.

## Acceptance Criteria

- Default unit test suite completes without model loading or network calls.
- A production config path can run `grounding` and `logic` when dependencies and keys are present.
- `/validate` returns per-claim evidence, risk category, safety action, and policy reasons.
- `/answer` runs retrieve, shield, generate, validate, policy, and heal/block behavior.
- Unsupported high-risk medical claims cannot return direct delivery.
- Every delivered high-risk medical claim has a supporting chunk id and source label.
- Benchmark commands write JSON artifacts with dataset, signal config, model ids, sample size, seed, metrics, and timestamp.
- README and final report distinguish groundedness from medical correctness.

## Implementation Phases

Phase 1: safety contract and test hygiene.

- Add medical policy dataclasses and deterministic risk classifier.
- Add `SafetyAction`.
- Gate slow/model tests behind integration markers.
- Update docs to remove overclaims.

Phase 2: API and evidence.

- Extend `/validate` response with policy and evidence fields.
- Add `/answer` for full firewall orchestration.
- Add request ids, typed error responses, and redacted logging.

Phase 3: real signal path.

- Add environment-backed production config.
- Support `grounding` and `logic` as production signals.
- Warm or lazily load models with clear readiness behavior.

Phase 4: evaluation proof.

- Add reproducible benchmark commands.
- Add MedHallu-compatible loader or converter.
- Record results in JSON and summarize them honestly in docs.

## Final Positioning

HalluShield is a domain-adaptive hallucination firewall for RAG systems. It verifies whether generated claims are grounded in retrieved evidence and applies stricter policies for high-risk domains. Medical RAG is the first proof case because unsupported medical claims can cause real harm.

The v1 promise is narrow and defensible: HalluShield does not make medical decisions. It prevents unevidenced RAG claims from being delivered as if they were supported.
