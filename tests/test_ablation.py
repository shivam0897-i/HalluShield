import json
import sys

import pytest

from benchmarks import ablation
from benchmarks.ablation import build_fusion_for, run_ablation
from benchmarks.ragtruth_eval import demo_examples
from hallushield.core.fusion import FusionScorer
from hallushield.signals.lexical import LexicalOverlapSignal


def test_lexical_row_runs_without_optional_models():
    rows = run_ablation(demo_examples(), configs=[["lexical"]])
    assert rows == [
        {
            "signals": ["lexical"],
            "status": "ok",
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0,
            "n": 4,
            "tp": 2,
            "fp": 0,
            "fn": 0,
            "tn": 2,
        }
    ]


def test_every_requested_config_is_reported_with_fake_builder(monkeypatch):
    def fake_builder(names):
        if names == ["missing"]:
            raise ImportError("missing optional dependency")
        return FusionScorer([LexicalOverlapSignal()])

    monkeypatch.setattr(ablation, "build_fusion_for", fake_builder)
    rows = ablation.run_ablation(demo_examples(), configs=[["lexical"], ["missing"]])
    assert [r["signals"] for r in rows] == [["lexical"], ["missing"]]
    assert rows[0]["status"] == "ok"
    assert rows[1]["status"] == "skipped"
    assert rows[1]["reason"] == "missing optional dependency"


def test_build_fusion_for_lexical_is_usable():
    fusion = build_fusion_for(["lexical"])
    score, results, _ = fusion.score_claim("Paris is the capital", [])
    assert score == 0.0
    assert "lexical" in results


def test_parse_signal_configs_accepts_repeated_cli_rows():
    rows = ablation.parse_signal_configs(["lexical", "grounding+logic", " grounding "])
    assert rows == [["lexical"], ["grounding", "logic"], ["grounding"]]


def test_parse_signal_configs_rejects_empty_rows():
    with pytest.raises(ValueError, match="empty signal config"):
        ablation.parse_signal_configs(["lexical", "  "])


def test_main_writes_requested_demo_rows_and_metadata(tmp_path, monkeypatch, capsys):
    out_path = tmp_path / "ablation.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ablation",
            "--demo",
            "--limit",
            "2",
            "--config",
            "lexical",
            "--config",
            "lexical",
            "--out",
            str(out_path),
        ],
    )

    ablation.main()

    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["split"] is None
    assert data["limit"] == 2
    assert data["configs"] == [["lexical"], ["lexical"]]
    assert [row["signals"] for row in data["rows"]] == [["lexical"], ["lexical"]]
    assert len(data["rows"]) == 2

    captured = capsys.readouterr()
    assert "wrote" in captured.out


def test_parse_signal_configs_returns_a_copy_for_default_rows():
    rows = ablation.parse_signal_configs(None)
    assert rows == ablation.DEFAULT_CONFIGS
    assert rows is not ablation.DEFAULT_CONFIGS
