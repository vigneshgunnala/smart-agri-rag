"""Forecast explanations: no API key or downloads needed."""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.forecast import ForecastStore, explain  # noqa: E402
from src.rag import RAGPipeline                    # noqa: E402


@pytest.fixture(scope="module")
def store() -> ForecastStore:
    return ForecastStore()


def test_all_counties_and_test_years_present(store):
    assert store.counties == ["Cork", "Dublin", "Galway", "Kerry", "Limerick", "Mayo", "Waterford"]
    first, last = store.date_range
    assert first.year == 2022 and last.year == 2024


def test_reasons_add_up_to_the_forecast(store):
    fc = store.get("Dublin", date(2022, 7, 18))
    total = fc.baseline_mm + sum(r.mm for r in fc.reasons)
    assert max(total, 0.0) == pytest.approx(fc.predicted_mm, abs=0.02)


def test_decision_follows_threshold(store):
    fc = store.get("Kerry", date(2023, 12, 5))
    assert (fc.predicted_mm >= 1.0) == (fc.decision == "IRRIGATE")


def test_unknown_day_returns_none(store):
    assert store.get("Dublin", date(2019, 1, 1)) is None


def test_explanation_cites_sources(store):
    fc = store.get("Cork", date(2023, 6, 15))
    result = explain(fc, RAGPipeline())
    assert fc.county in result["summary"]
    assert result["evidence"]
    assert all(e["source"].endswith(".md") for e in result["evidence"])
