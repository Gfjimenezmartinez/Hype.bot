"""LLM advisor shadow mode in 30_live_executor (2026-10-23): the verdict is
logged, the size is not touched."""
import importlib

le = importlib.import_module("30_live_executor")


def test_shadow_logs_would_be_mult_but_applies_1(monkeypatch, capsys):
    monkeypatch.setattr(le, "LLM_ADVISOR_SHADOW", True)
    row = {}
    mult = le._llm_size_mult({"active": True, "conviction_mult": 0.6, "reasoning": "thin book"}, "SOL", "SOL", row)
    assert mult == 1.0
    assert row == {"lt_llm_mult": 0.6, "lt_llm_applied": False}
    out = capsys.readouterr().out
    assert "[shadow-llm] WOULD apply x0.60" in out and "size unchanged" in out


def test_live_mode_applies_mult(monkeypatch):
    monkeypatch.setattr(le, "LLM_ADVISOR_SHADOW", False)
    row = {}
    assert le._llm_size_mult({"active": True, "conviction_mult": 1.2, "reasoning": "x"}, "SOL", "SOL", row) == 1.2
    assert row["lt_llm_applied"] is True


def test_shadow_is_the_shipped_default():
    assert le.LLM_ADVISOR_SHADOW is True
