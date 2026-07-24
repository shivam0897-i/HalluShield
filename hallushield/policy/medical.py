"""Deterministic medical risk policy.

The rules are intentionally transparent. They classify claim risk for delivery
policy; they do not determine whether the claim is medically true.
"""

from __future__ import annotations

import re

from .actions import RiskCategory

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
    "procedure",
    "management",
    "recommend",
    "recommended",
    "intervention",
}
_GUIDELINE_TERMS = {
    "guideline",
    "according to",
    "ada",
    "who",
    "nice",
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
_ADMIN_TERMS = {
    "appointment",
    "schedule",
    "follow-up",
    "form",
    "insurance",
    "billing",
    "policy",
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
    if _contains_any(text, _GUIDELINE_TERMS):
        return RiskCategory.GUIDELINE
    if _contains_any(text, _MEDICATION_TERMS):
        return RiskCategory.MEDICATION
    if _contains_any(text, _PATIENT_EDUCATION_TERMS):
        return RiskCategory.PATIENT_EDUCATION
    if _contains_any(text, _ADMIN_TERMS):
        return RiskCategory.ADMINISTRATIVE
    if _contains_any(text, _MEDICAL_CONTEXT_TERMS):
        return RiskCategory.UNKNOWN_MEDICAL
    return RiskCategory.GENERAL


def is_high_risk(category: RiskCategory) -> bool:
    return category in _HIGH_RISK
