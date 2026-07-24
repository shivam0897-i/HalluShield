from hallushield.core.types import Chunk, ClaimScore, ValidationResult, Verdict
from hallushield.policy import (
    RiskCategory,
    SafetyAction,
    apply_medical_policy,
    classify_medical_risk,
    is_high_risk,
    worst_action,
)
from hallushield.upstream.shield import ShieldReport


def _validation(claim: ClaimScore, verdict: Verdict | None = None) -> ValidationResult:
    return ValidationResult(
        verdict=verdict or claim.verdict,
        answer_score=claim.fused_score,
        domain="medical",
        claims=[claim],
    )


def test_worst_action_uses_delivery_severity():
    assert worst_action([SafetyAction.DELIVER, SafetyAction.REVIEW]) is SafetyAction.REVIEW
    assert worst_action([SafetyAction.REVIEW, SafetyAction.RETRY]) is SafetyAction.RETRY
    assert worst_action([SafetyAction.RETRY, SafetyAction.BLOCK]) is SafetyAction.BLOCK
    assert worst_action([]) is SafetyAction.DELIVER


def test_classifies_medication_claims_first():
    claim = "Metformin is started at 500mg twice daily with meals."
    assert classify_medical_risk(claim) is RiskCategory.MEDICATION


def test_classifies_diagnosis_and_treatment_claims():
    assert classify_medical_risk("Chest pain suggests myocardial infarction.") is RiskCategory.DIAGNOSIS
    assert classify_medical_risk("The treatment is immediate surgery.") is RiskCategory.TREATMENT


def test_general_operational_text_does_not_trigger_treatment():
    assert classify_medical_risk("Recommended deployment procedure is documented.") is RiskCategory.GENERAL
    assert classify_medical_risk("Incident management procedure is complete.") is RiskCategory.GENERAL


def test_classifies_guideline_patient_education_and_admin():
    assert classify_medical_risk("According to the ADA guideline, metformin can be used.") is RiskCategory.GUIDELINE
    assert classify_medical_risk("Diabetes is a condition where blood sugar is elevated.") is RiskCategory.PATIENT_EDUCATION
    assert classify_medical_risk("Schedule a follow-up appointment after the lab report.") is RiskCategory.ADMINISTRATIVE


def test_patient_education_false_positives_stay_general():
    assert classify_medical_risk("This usually takes two weeks.") is RiskCategory.GENERAL
    assert classify_medical_risk("Common configuration errors are logged.") is RiskCategory.GENERAL


def test_false_positive_general_text_stays_general():
    assert classify_medical_risk("Who wrote the nice travel policy?") is RiskCategory.GENERAL
    assert classify_medical_risk("Schedule a policy review for the design team.") is RiskCategory.GENERAL


def test_unknown_medical_and_general_categories():
    assert classify_medical_risk("The patient has a clinical history.") is RiskCategory.UNKNOWN_MEDICAL
    assert classify_medical_risk("Paris is the capital of France.") is RiskCategory.GENERAL


def test_high_risk_categories():
    assert is_high_risk(RiskCategory.MEDICATION) is True
    assert is_high_risk(RiskCategory.DIAGNOSIS) is True
    assert is_high_risk(RiskCategory.TREATMENT) is True
    assert is_high_risk(RiskCategory.PATIENT_EDUCATION) is False


def test_high_risk_pass_with_support_delivers():
    claim = ClaimScore(0, "Metformin dose is 500mg twice daily.", 0.95, Verdict.PASS, "c1")
    chunks = [Chunk("c1", "Metformin initial dose is 500mg twice daily.", source="ADA guideline")]
    policy = apply_medical_policy(_validation(claim), chunks)
    assert policy.safety_action is SafetyAction.DELIVER
    assert policy.claims[0].safety_action is SafetyAction.DELIVER


def test_high_risk_pass_with_missing_source_label_none_requires_review():
    claim = ClaimScore(0, "Metformin dose is 500mg twice daily.", 0.95, Verdict.PASS, "c1")
    chunks = [Chunk("c1", "Metformin initial dose is 500mg twice daily.", source=None)]
    policy = apply_medical_policy(_validation(claim), chunks)
    assert policy.safety_action is SafetyAction.REVIEW
    assert policy.claims[0].safety_action is SafetyAction.REVIEW
    assert "missing_source_label" in policy.claims[0].reasons


def test_high_risk_pass_with_blank_source_label_requires_review():
    claim = ClaimScore(0, "Metformin dose is 500mg twice daily.", 0.95, Verdict.PASS, "c1")
    chunks = [Chunk("c1", "Metformin initial dose is 500mg twice daily.", source="")]
    policy = apply_medical_policy(_validation(claim), chunks)
    assert policy.safety_action is SafetyAction.REVIEW
    assert policy.claims[0].safety_action is SafetyAction.REVIEW
    assert "missing_source_label" in policy.claims[0].reasons


def test_high_risk_pass_without_support_blocks_delivery():
    claim = ClaimScore(0, "Metformin dose is 500mg twice daily.", 0.95, Verdict.PASS, None)
    policy = apply_medical_policy(_validation(claim), [])
    assert policy.safety_action is SafetyAction.BLOCK
    assert "missing_supporting_chunk" in policy.claims[0].reasons


def test_high_risk_pass_with_blank_supporting_chunk_blocks_delivery():
    claim = ClaimScore(0, "Metformin dose is 500mg twice daily.", 0.95, Verdict.PASS, "   ")
    chunks = [Chunk("   ", "Metformin initial dose is 500mg twice daily.", source="ADA guideline")]
    policy = apply_medical_policy(_validation(claim), chunks)
    assert policy.safety_action is SafetyAction.BLOCK
    assert "missing_supporting_chunk" in policy.claims[0].reasons


def test_low_risk_medical_pass_without_support_requires_review():
    claim = ClaimScore(0, "Diabetes is a condition where blood sugar is elevated.", 0.95, Verdict.PASS, None)
    policy = apply_medical_policy(_validation(claim), [])
    assert policy.safety_action is SafetyAction.REVIEW
    assert "missing_supporting_chunk" in policy.claims[0].reasons


def test_high_risk_warn_requires_review():
    claim = ClaimScore(0, "Metformin dose is 500mg twice daily.", 0.8, Verdict.WARN, "c1")
    chunks = [Chunk("c1", "Metformin initial dose is 500mg twice daily.", source="ADA guideline")]
    policy = apply_medical_policy(_validation(claim), chunks)
    assert policy.safety_action is SafetyAction.REVIEW


def test_high_risk_heal_retries_when_healing_enabled():
    claim = ClaimScore(0, "Metformin cures cancer.", 0.1, Verdict.HEAL, None)
    policy = apply_medical_policy(_validation(claim), [], healing_enabled=True)
    assert policy.safety_action is SafetyAction.RETRY


def test_high_risk_heal_blocks_when_healing_disabled():
    claim = ClaimScore(0, "Metformin cures cancer.", 0.1, Verdict.HEAL, None)
    policy = apply_medical_policy(_validation(claim), [], healing_enabled=False)
    assert policy.safety_action is SafetyAction.BLOCK


def test_low_credibility_support_requires_review():
    claim = ClaimScore(0, "Metformin dose is 500mg twice daily.", 0.95, Verdict.PASS, "c1")
    chunks = [Chunk("c1", "Metformin initial dose is 500mg twice daily.", source="anonymous forum", weight=0.15)]
    policy = apply_medical_policy(_validation(claim), chunks)
    assert policy.safety_action is SafetyAction.REVIEW
    assert "low_credibility_source" in policy.claims[0].reasons


def test_shield_credibility_overrides_unweighted_chunk():
    claim = ClaimScore(0, "Metformin dose is 500mg twice daily.", 0.95, Verdict.PASS, "c1")
    chunks = [Chunk("c1", "Metformin initial dose is 500mg twice daily.", source="anonymous forum")]
    shield = ShieldReport(kept=chunks, credibility={"c1": 0.15})
    policy = apply_medical_policy(_validation(claim), chunks, shield=shield)
    assert policy.safety_action is SafetyAction.REVIEW
    assert "low_credibility_source" in policy.claims[0].reasons


def test_source_label_credibility_applies_without_shield_report():
    claim = ClaimScore(0, "Metformin dose is 500mg twice daily.", 0.95, Verdict.PASS, "c1")
    chunks = [Chunk("c1", "Metformin initial dose is 500mg twice daily.", source="anonymous forum")]
    policy = apply_medical_policy(_validation(claim), chunks)
    assert policy.safety_action is SafetyAction.REVIEW
    assert "low_credibility_source" in policy.claims[0].reasons


def test_contradictory_supported_chunk_prevents_delivery():
    claim = ClaimScore(0, "Metformin dose is 500mg twice daily.", 0.95, Verdict.PASS, "c1")
    chunks = [
        Chunk("c1", "Metformin initial dose is 500mg twice daily.", source="ADA guideline", weight=0.9),
        Chunk("c2", "Metformin dose is 9999mg hourly.", source="anonymous forum", weight=0.15),
    ]
    shield = ShieldReport(kept=chunks, contradictions=[("c1", "c2", 0.8)], credibility={"c1": 0.9, "c2": 0.15})
    policy = apply_medical_policy(_validation(claim), chunks, shield=shield)
    assert policy.safety_action is SafetyAction.REVIEW
    assert "contradictory_evidence" in policy.claims[0].reasons


def test_answer_level_warn_cannot_be_downgraded_to_deliver():
    claim = ClaimScore(0, "Metformin dose is 500mg twice daily.", 0.95, Verdict.PASS, "c1")
    chunks = [Chunk("c1", "Metformin initial dose is 500mg twice daily.", source="ADA guideline", weight=0.9)]
    policy = apply_medical_policy(_validation(claim, verdict=Verdict.WARN), chunks)
    assert policy.safety_action is SafetyAction.REVIEW
    assert "answer_weak_grounding" in policy.reasons
    assert policy.claims[0].safety_action is SafetyAction.DELIVER


def test_answer_level_heal_cannot_be_downgraded_to_deliver():
    claim = ClaimScore(0, "Metformin dose is 500mg twice daily.", 0.95, Verdict.PASS, "c1")
    chunks = [Chunk("c1", "Metformin initial dose is 500mg twice daily.", source="ADA guideline", weight=0.9)]
    policy = apply_medical_policy(_validation(claim, verdict=Verdict.HEAL), chunks, healing_enabled=True)
    assert policy.safety_action is SafetyAction.RETRY
    assert "answer_unsupported" in policy.reasons
    assert policy.claims[0].safety_action is SafetyAction.DELIVER
