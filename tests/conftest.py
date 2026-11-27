"""Tests never write into the project's own trace folder."""
import pytest

from src.agent import trace


@pytest.fixture(autouse=True)
def _traces(tmp_path_factory, monkeypatch):
    monkeypatch.setattr(trace, "OUT", tmp_path_factory.mktemp("traces"))
