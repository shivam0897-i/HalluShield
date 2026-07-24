"""Delivery policy types.

Grounding verdicts answer "is this supported by the retrieved evidence?".
Safety actions answer "may this system deliver the answer in this domain?".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class SafetyAction(str, Enum):
    DELIVER = "DELIVER"
    REVIEW = "REVIEW"
    RETRY = "RETRY"
    BLOCK = "BLOCK"


class RiskCategory(str, Enum):
    MEDICATION = "medication"
    DIAGNOSIS = "diagnosis"
    TREATMENT = "treatment"
    GUIDELINE = "guideline"
    PATIENT_EDUCATION = "patient_education"
    ADMINISTRATIVE = "administrative"
    UNKNOWN_MEDICAL = "unknown_medical"
    GENERAL = "general"


_ACTION_SEVERITY = {
    SafetyAction.DELIVER: 0,
    SafetyAction.REVIEW: 1,
    SafetyAction.RETRY: 2,
    SafetyAction.BLOCK: 3,
}


def worst_action(actions: list[SafetyAction]) -> SafetyAction:
    return max(actions, key=lambda action: _ACTION_SEVERITY[action], default=SafetyAction.DELIVER)


@dataclass(frozen=True)
class ClaimPolicy:
    sentence_id: int
    risk_category: RiskCategory
    safety_action: SafetyAction
    reasons: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class AnswerPolicy:
    safety_action: SafetyAction
    claims: list[ClaimPolicy] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
