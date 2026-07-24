from hallushield.core.types import Chunk, Verdict
from hallushield.decision.self_healing import (
    FALLBACK_MESSAGE,
    HealResult,
    SelfHealer,
    rephrase_for_claim,
)
from hallushield.firewall import HalluShield
from hallushield.generation import StubGenerator
from hallushield.policy import SafetyAction
from hallushield.retrieval import InMemoryRetriever
from hallushield.upstream import build_shield

CORPUS = [Chunk("c1", "Paris is the capital of France.")]


def test_rephrase_targets_the_failed_claim():
    q = rephrase_for_claim("What is the capital?", "Berlin is the capital of France")
    assert "What is the capital?" in q
    assert "Berlin is the capital of France" in q


def test_heal_succeeds_first_attempt():
    healer = SelfHealer(
        InMemoryRetriever(CORPUS),
        StubGenerator(fixed="Paris is the capital of France."),
    )
    r = healer.heal("capital of France", "Berlin is the capital of France")
    assert r.healed is True
    assert r.attempts == 1
    assert "Paris is the capital of France." in r.answer


def test_heal_fails_returns_honest_fallback():
    healer = SelfHealer(
        InMemoryRetriever(CORPUS),
        StubGenerator(fixed="Aliens built the pyramids on Mars."),
        max_attempts=3,
    )
    r = healer.heal("capital of France", "Berlin is the capital")
    assert r.healed is False
    assert r.attempts == 3
    assert r.answer == FALLBACK_MESSAGE


def test_heal_succeeds_on_retry():
    class FlakyGen:
        def __init__(self):
            self.calls = 0

        def generate(self, query, chunks):
            self.calls += 1
            return "Paris is the capital of France." if self.calls >= 2 else "Unrelated nonsense here."

    healer = SelfHealer(InMemoryRetriever(CORPUS), FlakyGen(), max_attempts=3)
    r = healer.heal("capital of France", "bad claim")
    assert r.healed is True
    assert r.attempts == 2


def test_firewall_heals_a_blocked_answer():
    healer = SelfHealer(InMemoryRetriever(CORPUS), StubGenerator(fixed="Paris is the capital of France."))
    fw = HalluShield(
        InMemoryRetriever(CORPUS),
        StubGenerator(fixed="Paris is a small village on Mars."),  # blocked
        healer=healer,
    )
    res = fw.answer("capital of France")
    assert res.healed is True
    assert res.validation.verdict is Verdict.PASS
    assert "Paris is the capital of France." in res.answer


def test_firewall_does_not_heal_when_answer_passes():
    healer = SelfHealer(InMemoryRetriever(CORPUS), StubGenerator(fixed="x"))
    fw = HalluShield(
        InMemoryRetriever(CORPUS),
        StubGenerator(fixed="Paris is the capital of France."),  # passes
        healer=healer,
    )
    res = fw.answer("capital of France")
    assert res.healed is False
    assert res.heal is None


def test_medical_failed_heal_blocks_and_returns_fallback():
    medical_corpus = [
        Chunk("m1", "Metformin initial dose is 500mg twice daily with meals.", source="ADA 2024")
    ]
    healer = SelfHealer(
        InMemoryRetriever(medical_corpus),
        StubGenerator(fixed="Metformin should be injected at 5000mg every hour."),
        domain="medical",
        max_attempts=2,
    )
    fw = HalluShield(
        InMemoryRetriever(medical_corpus),
        StubGenerator(fixed="Metformin cures cancer and should be injected at 5000mg every hour."),
        domain="medical",
        healer=healer,
    )

    res = fw.answer("What is the recommended dose of metformin?")

    assert res.answer != "Metformin cures cancer and should be injected at 5000mg every hour."
    assert res.answer == FALLBACK_MESSAGE
    assert res.healed is False
    assert res.heal is not None and res.heal.healed is False
    assert res.policy is not None
    assert res.policy.safety_action is SafetyAction.BLOCK
    assert "healing_failed" in res.policy.reasons


def test_medical_failed_heal_forces_block_even_if_fallback_answer_validates_pass():
    medical_corpus = [
        Chunk("m1", "Metformin initial dose is 500mg twice daily with meals.", source="ADA 2024")
    ]

    class FailedHealer:
        def heal(self, query, failed_claim, domain=None):
            return HealResult(
                healed=False,
                answer="Metformin initial dose is 500mg twice daily with meals.",
                attempts=1,
            )

    fw = HalluShield(
        InMemoryRetriever(medical_corpus),
        StubGenerator(fixed="Metformin cures cancer and should be injected at 5000mg every hour."),
        domain="medical",
        healer=FailedHealer(),
    )

    res = fw.answer("What is the recommended dose of metformin?")

    assert res.answer == "Metformin initial dose is 500mg twice daily with meals."
    assert res.validation.verdict is Verdict.PASS
    assert res.healed is False
    assert res.policy is not None
    assert res.policy.safety_action is SafetyAction.BLOCK
    assert "healing_failed" in res.policy.reasons


def test_medical_successful_heal_revalidates_shield_for_new_chunks():
    initial_corpus = [
        Chunk("m1", "Metformin is commonly used to treat type 2 diabetes.", source="ADA 2024")
    ]
    healed_corpus = [
        Chunk(
            "m2",
            "Metformin initial dose is 500mg twice daily with meals.",
            source="anonymous forum",
        )
    ]
    healer = SelfHealer(
        InMemoryRetriever(healed_corpus),
        StubGenerator(fixed="Metformin initial dose is 500mg twice daily with meals."),
        domain="medical",
    )
    fw = HalluShield(
        InMemoryRetriever(initial_corpus),
        StubGenerator(fixed="Metformin initial dose is 500mg twice daily with meals."),
        domain="medical",
        shield=build_shield(),
        healer=healer,
    )

    res = fw.answer("What is the recommended starting dose of metformin?")

    assert res.healed is True
    assert res.policy is not None
    assert res.policy.safety_action is SafetyAction.REVIEW
    assert "low_credibility_source" in res.policy.reasons
    assert [chunk.id for chunk in res.chunks] == ["m2"]
    assert res.chunks[0].weight <= 0.4
    assert res.shield is not None
    assert [chunk.id for chunk in res.shield.kept] == ["m2"]
    assert "m1" not in res.shield.credibility
    assert res.shield.credibility["m2"] <= 0.4
