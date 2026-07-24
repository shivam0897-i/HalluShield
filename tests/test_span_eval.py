import json
import sys

from benchmarks import span_eval
from benchmarks import ablation
from benchmarks.ragtruth_eval import Example
from benchmarks.span_eval import SpanMetrics, char_span_prf1, evaluate_spans, predicted_spans, span_result_payload
from hallushield.core.sentences import split_sentences_with_offsets
from hallushield.core.types import Chunk
from hallushield.pipeline import validate

ANSWER = "Paris is the capital of France. Berlin invented gravity in 1822."
CHUNKS = [Chunk("c1", "Paris is the capital of France.")]


def test_offsets_are_exact_for_unmerged_sentences():
    offs = split_sentences_with_offsets("First one. Second two.")
    assert [(t, s, e) for t, s, e in offs] == [("First one.", 0, 10), ("Second two.", 11, 22)]


def test_offsets_index_back_into_original_text():
    offs = split_sentences_with_offsets(ANSWER)
    for text, start, end in offs:
        assert ANSWER[start:end] == text


def test_char_span_prf1_perfect_partial_disjoint():
    assert char_span_prf1([(0, 10)], [(0, 10)], 20).f1 == 1.0
    assert char_span_prf1([(0, 5)], [(10, 15)], 20).f1 == 0.0
    m = char_span_prf1([(0, 10)], [(5, 15)], 20)  # tp=5 fp=5 fn=5
    assert (m.tp, m.fp, m.fn) == (5, 5, 5)
    assert abs(m.f1 - 0.5) < 1e-9


def test_overlapping_pred_spans_do_not_double_count():
    # two overlapping predicted spans cover chars 0..10 once
    m = char_span_prf1([(0, 8), (4, 10)], [(0, 10)], 10)
    assert m.tp == 10 and m.fp == 0


def test_predicted_spans_flag_only_the_fabricated_sentence():
    res = validate(ANSWER, CHUNKS, "general")
    pred = predicted_spans(ANSWER, res)
    assert len(pred) == 1
    start, end = pred[0]
    assert ANSWER[start:end].startswith("Berlin")


def test_evaluate_spans_rewards_overlap_with_gold():
    gold = [(ANSWER.index("Berlin"), len(ANSWER))]
    ex = Example("x", ANSWER, CHUNKS, hallucinated=True, gold_spans=gold)
    m = evaluate_spans([ex])
    assert m.f1 > 0.9


def test_evaluate_spans_handles_no_gold_spans():
    ex = Example("x", ANSWER, CHUNKS, hallucinated=True)  # gold_spans=[]
    m = evaluate_spans([ex])
    assert m.f1 == 0.0  # no gold -> no true positives, but must not crash


def test_span_result_payload_is_json_ready():
    payload = span_result_payload(
        source="fixture.jsonl",
        n=3,
        metrics=SpanMetrics(precision=0.5, recall=0.25, f1=0.333333, tp=2, fp=2, fn=6),
        signals=["grounding"],
        split="test",
        limit=150,
    )
    assert payload == {
        "dataset": "fixture.jsonl",
        "n": 3,
        "split": "test",
        "limit": 150,
        "signals": ["grounding"],
        "precision": 0.5,
        "recall": 0.25,
        "f1": 0.3333,
        "tp_chars": 2,
        "fp_chars": 2,
        "fn_chars": 6,
    }


def test_main_writes_requested_span_payload(tmp_path, monkeypatch, capsys):
    out_path = tmp_path / "span.json"

    monkeypatch.setattr(
        span_eval,
        "load_examples",
        lambda **kwargs: ([Example("x", ANSWER, CHUNKS, hallucinated=True)], "fixture.jsonl"),
    )
    monkeypatch.setattr(span_eval, "sample_examples", lambda examples, limit: examples)
    monkeypatch.setattr(
        span_eval,
        "evaluate_spans",
        lambda examples, fusion=None, flag_warn=True: SpanMetrics(
            precision=0.5, recall=0.25, f1=0.333333, tp=2, fp=2, fn=6
        ),
    )
    monkeypatch.setattr(span_eval.config, "ENABLED_SIGNALS", ["lexical"])
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "span_eval",
            "--jsonl",
            "fixture.jsonl",
            "--limit",
            "1",
            "--out",
            str(out_path),
        ],
    )

    span_eval.main()

    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data == {
        "dataset": "fixture.jsonl",
        "n": 1,
        "split": None,
        "limit": 1,
        "signals": ["lexical"],
        "precision": 0.5,
        "recall": 0.25,
        "f1": 0.3333,
        "tp_chars": 2,
        "fp_chars": 2,
        "fn_chars": 6,
    }

    captured = capsys.readouterr()
    assert "wrote" in captured.out


def test_main_with_signals_builds_and_uses_requested_fusion(tmp_path, monkeypatch, capsys):
    out_path = tmp_path / "span.json"
    fusion_marker = object()
    observed = {}

    def fake_build_fusion_for(signal_names):
        observed["build_args"] = signal_names
        return fusion_marker

    def fake_evaluate_spans(examples, fusion=None, flag_warn=True):
        observed["evaluate_fusion"] = fusion
        return SpanMetrics(precision=0.5, recall=0.25, f1=0.333333, tp=2, fp=2, fn=6)

    monkeypatch.setattr(span_eval, "load_examples", lambda **kwargs: ([Example("x", ANSWER, CHUNKS, hallucinated=True)], "fixture.jsonl"))
    monkeypatch.setattr(span_eval, "sample_examples", lambda examples, limit: examples)
    monkeypatch.setattr(ablation, "build_fusion_for", fake_build_fusion_for)
    monkeypatch.setattr(span_eval, "evaluate_spans", fake_evaluate_spans)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "span_eval",
            "--jsonl",
            "fixture.jsonl",
            "--signals",
            "lexical",
            "--out",
            str(out_path),
        ],
    )

    span_eval.main()

    assert observed["build_args"] == ["lexical"]
    assert observed["evaluate_fusion"] is fusion_marker

    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["signals"] == ["lexical"]

    captured = capsys.readouterr()
    assert "wrote" in captured.out


def test_main_rejects_whitespace_only_signals(tmp_path, monkeypatch, capsys):
    out_path = tmp_path / "span.json"
    monkeypatch.setattr(
        span_eval,
        "load_examples",
        lambda **kwargs: ([Example("x", ANSWER, CHUNKS, hallucinated=True)], "fixture.jsonl"),
    )
    monkeypatch.setattr(span_eval, "sample_examples", lambda examples, limit: examples)
    monkeypatch.setattr(span_eval, "evaluate_spans", lambda *args, **kwargs: SpanMetrics(0, 0, 0))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "span_eval",
            "--jsonl",
            "fixture.jsonl",
            "--signals",
            "   ",
            "--out",
            str(out_path),
        ],
    )

    try:
        span_eval.main()
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("expected parser.error to reject whitespace-only signals")

    captured = capsys.readouterr()
    assert "signals" in captured.err
