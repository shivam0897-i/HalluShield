"""Deterministic medical risk policy.

The rules are intentionally transparent. They classify claim risk for delivery
policy; they do not determine whether the claim is medically true.
"""

from __future__ import annotations

import re

from ..core.types import Chunk, ClaimScore, ValidationResult, Verdict
from ..upstream.source_credibility import SourceCredibilityScorer
from ..upstream.shield import ShieldReport
from .actions import AnswerPolicy, ClaimPolicy, RiskCategory, SafetyAction, worst_action

_DOSE = re.compile(r"\b\d+(?:\.\d+)?\s?(?:mg|mcg|g|ml|units?|iu|%)\b", re.IGNORECASE)
_FREQUENCY = re.compile(
    r"\b(?:once|twice|three times|daily|weekly|hourly|every \d+ hours?)\b",
    re.IGNORECASE,
)

_MEDICATION_TERMS = {
    "dose",
    "dosage",
    "drug",
    "medicine",
    "medication",
    "metformin",
    "insulin",
    "aspirin",
    "ibuprofen",
    "contraindication",
    "contraindicated",
    "interaction",
    "adverse",
    "side effect",
    "tablet",
    "capsule",
    "injected",
    "intravenous",
    "oral",
    "route",
}
_DIAGNOSIS_TERMS = {
    "diagnosis",
    "diagnosed",
    "symptom",
    "symptoms",
    "suggests",
    "indicates",
    "positive for",
    "negative for",
    "test result",
    "myocardial infarction",
    "stroke",
    "infection",
}
_TREATMENT_TERMS = {
    "treatment",
    "treat",
    "therapy",
    "surgery",
    "intervention",
}
_CONTEXTUAL_TREATMENT_TERMS = {
    "procedure",
    "management",
    "recommend",
    "recommended",
}
_GUIDELINE_TERMS = {
    "guideline",
    "according to",
    "ada",
    "cdc",
    "nih",
    "cochrane",
    "pubmed",
}
_PATIENT_EDUCATION_TERMS = {
    "condition",
    "patients",
    "patient education",
    "means",
    "common",
    "usually",
    "explains",
    "blood sugar",
    "lifestyle",
}
_PATIENT_EDUCATION_CONTEXT_TERMS = {
    "blood sugar",
    "diabetes",
    "disease",
    "disorder",
    "medication",
    "medicine",
    "symptom",
    "symptoms",
    "treatment",
    "therapy",
    "diagnosis",
    "diagnosed",
    "clinical",
    "medical",
    "health",
    "patient",
}
_ADMIN_TERMS = {
    "appointment",
    "follow-up",
    "form",
    "insurance",
    "billing",
    "lab report",
}
_MEDICAL_CONTEXT_TERMS = {
    "patient",
    "clinical",
    "medical",
    "health",
    "disease",
    "doctor",
    "nurse",
    "hospital",
    "medicine",
    "drug",
    "lab",
    "symptom",
}
_HIGH_RISK = {
    RiskCategory.MEDICATION,
    RiskCategory.DIAGNOSIS,
    RiskCategory.TREATMENT,
}
LOW_CREDIBILITY_THRESHOLD = 0.4
_SOURCE_CREDIBILITY = SourceCredibilityScorer()


def _contains_any(text: str, terms: set[str]) -> bool:
    return any(
        re.search(r"(?<![A-Za-z0-9])" + re.escape(term) + r"(?![A-Za-z0-9])", text)
        for term in terms
    )


def classify_medical_risk(claim: str) -> RiskCategory:
    text = (claim or "").lower()
    if not text.strip():
        return RiskCategory.GENERAL

    if _DOSE.search(text) or (_contains_any(text, _MEDICATION_TERMS) and _FREQUENCY.search(text)):
        return RiskCategory.MEDICATION
    if _contains_any(text, _DIAGNOSIS_TERMS):
        return RiskCategory.DIAGNOSIS
    if _contains_any(text, _TREATMENT_TERMS):
        return RiskCategory.TREATMENT
    if _contains_any(text, _CONTEXTUAL_TREATMENT_TERMS) and _contains_any(
        text, _PATIENT_EDUCATION_CONTEXT_TERMS | _MEDICAL_CONTEXT_TERMS | _MEDICATION_TERMS | _DIAGNOSIS_TERMS
    ):
        return RiskCategory.TREATMENT
    if _contains_any(text, _GUIDELINE_TERMS):
        return RiskCategory.GUIDELINE
    if _contains_any(text, _MEDICATION_TERMS):
        return RiskCategory.MEDICATION
    if _contains_any(text, _PATIENT_EDUCATION_TERMS) and _contains_any(
        text, _PATIENT_EDUCATION_CONTEXT_TERMS
    ):
        return RiskCategory.PATIENT_EDUCATION
    if _contains_any(text, _ADMIN_TERMS):
        return RiskCategory.ADMINISTRATIVE
    if _contains_any(text, _MEDICAL_CONTEXT_TERMS):
        return RiskCategory.UNKNOWN_MEDICAL
    return RiskCategory.GENERAL


def is_high_risk(category: RiskCategory) -> bool:
    return category in _HIGH_RISK


def _chunk_by_id(chunks: list[Chunk]) -> dict[str, Chunk]:
    return {chunk.id: chunk for chunk in chunks}


def _has_contradiction(chunk_id: str | None, shield: ShieldReport | None) -> bool:
    chunk_id = _normalize_supporting_chunk_id(chunk_id)
    if chunk_id is None or shield is None:
        return False
    return any(chunk_id in (left, right) for left, right, _ in shield.contradictions)


def _normalize_supporting_chunk_id(chunk_id: str | None) -> str | None:
    if chunk_id is None:
        return None
    return None if not chunk_id.strip() else chunk_id


def _credibility(supporting: Chunk, shield: ShieldReport | None) -> float:
    if shield is not None and supporting.id in shield.credibility:
        return shield.credibility[supporting.id]
    return min(supporting.weight, _SOURCE_CREDIBILITY.score(supporting.source))


def _has_source_label(supporting: Chunk | None) -> bool:
    return bool(supporting and supporting.source and supporting.source.strip())


def _answer_level_gate(verdict: Verdict, healing_enabled: bool) -> tuple[SafetyAction, list[str]]:
    if verdict is Verdict.WARN:
        return SafetyAction.REVIEW, ["answer_weak_grounding"]
    if verdict is Verdict.HEAL:
        action = SafetyAction.RETRY if healing_enabled else SafetyAction.BLOCK
        return action, ["answer_unsupported"]
    return SafetyAction.DELIVER, []


def _policy_for_claim(
    claim: ClaimScore,
    chunks_by_id: dict[str, Chunk],
    *,
    shield: ShieldReport | None,
    healing_enabled: bool,
) -> ClaimPolicy:
    category = classify_medical_risk(claim.claim)
    high_risk = is_high_risk(category)
    reasons: list[str] = []

    supporting_chunk_id = _normalize_supporting_chunk_id(claim.supporting_chunk)
    supporting = chunks_by_id.get(supporting_chunk_id) if supporting_chunk_id is not None else None
    medical_claim = category is not RiskCategory.GENERAL
    if medical_claim and supporting is None:
        reasons.append("missing_supporting_chunk")
    elif high_risk and not _has_source_label(supporting):
        reasons.append("missing_source_label")
    elif supporting is not None and _credibility(supporting, shield) < LOW_CREDIBILITY_THRESHOLD:
        reasons.append("low_credibility_source")

    if _has_contradiction(supporting_chunk_id, shield):
        reasons.append("contradictory_evidence")

    if not high_risk:
        if claim.verdict is Verdict.PASS and not reasons:
            return ClaimPolicy(claim.sentence_id, category, SafetyAction.DELIVER, reasons)
        if claim.verdict is Verdict.PASS:
            return ClaimPolicy(claim.sentence_id, category, SafetyAction.REVIEW, reasons)
        if claim.verdict is Verdict.WARN:
            return ClaimPolicy(claim.sentence_id, category, SafetyAction.REVIEW, reasons + ["weak_grounding"])
        return ClaimPolicy(
            claim.sentence_id,
            category,
            SafetyAction.RETRY if healing_enabled else SafetyAction.BLOCK,
            reasons + ["unsupported_claim"],
        )

    if claim.verdict is Verdict.PASS and not reasons:
        return ClaimPolicy(claim.sentence_id, category, SafetyAction.DELIVER, reasons)
    if claim.verdict is Verdict.PASS:
        action = SafetyAction.BLOCK if "missing_supporting_chunk" in reasons else SafetyAction.REVIEW
        return ClaimPolicy(claim.sentence_id, category, action, reasons)
    if claim.verdict is Verdict.WARN:
        return ClaimPolicy(claim.sentence_id, category, SafetyAction.REVIEW, reasons + ["weak_grounding"])
    return ClaimPolicy(
        claim.sentence_id,
        category,
        SafetyAction.RETRY if healing_enabled else SafetyAction.BLOCK,
        reasons + ["unsupported_claim"],
    )


def apply_medical_policy(
    validation: ValidationResult,
    chunks: list[Chunk],
    shield: ShieldReport | None = None,
    healing_enabled: bool = True,
) -> AnswerPolicy:
    if not validation.claims:
        return AnswerPolicy(SafetyAction.BLOCK, [], ["no_checkable_claims"])

    chunks_by_id = _chunk_by_id(chunks)
    claim_policies = [
        _policy_for_claim(claim, chunks_by_id, shield=shield, healing_enabled=healing_enabled)
        for claim in validation.claims
    ]
    gated_action, gated_reasons = _answer_level_gate(validation.verdict, healing_enabled)
    answer_action = worst_action([gated_action, *[claim_policy.safety_action for claim_policy in claim_policies]])
    reasons = sorted({*gated_reasons, *[reason for claim_policy in claim_policies for reason in claim_policy.reasons]})
    return AnswerPolicy(answer_action, claim_policies, reasons)
