from hallushield.policy import SafetyAction, worst_action


def test_worst_action_uses_delivery_severity():
    assert worst_action([SafetyAction.DELIVER, SafetyAction.REVIEW]) is SafetyAction.REVIEW
    assert worst_action([SafetyAction.REVIEW, SafetyAction.RETRY]) is SafetyAction.RETRY
    assert worst_action([SafetyAction.RETRY, SafetyAction.BLOCK]) is SafetyAction.BLOCK
    assert worst_action([]) is SafetyAction.DELIVER
