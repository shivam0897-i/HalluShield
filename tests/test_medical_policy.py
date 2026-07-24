from hallushield.policy import RiskCategory, SafetyAction, classify_medical_risk, is_high_risk, worst_action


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


def test_classifies_guideline_patient_education_and_admin():
    assert classify_medical_risk("According to the ADA guideline, metformin can be used.") is RiskCategory.GUIDELINE
    assert classify_medical_risk("Diabetes is a condition where blood sugar is elevated.") is RiskCategory.PATIENT_EDUCATION
    assert classify_medical_risk("Schedule a follow-up appointment after the lab report.") is RiskCategory.ADMINISTRATIVE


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
