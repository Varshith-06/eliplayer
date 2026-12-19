import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from matcher import llm  # noqa: E402


@pytest.fixture(autouse=True)
def no_live_llm(monkeypatch):
    """No test may reach the real `claude` CLI: uncached calls fail loudly."""
    def refuse(*a, **k):
        raise AssertionError("test tried to make a live LLM call")
    monkeypatch.setattr(llm.subprocess, "run", refuse)
