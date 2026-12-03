"""Explain a real forecast from the smart-irrigation-ireland model.

The forecasts in data/forecasts/ are the thesis model's (Ridge regression)
predictions for every county-day in the 2022-2024 test years. Each row also
holds the model's input contributions, summed into plain-language reasons, so a
forecast can be explained as "this much came from recent dry weather, this
much from the season", and so on. The reasons add up exactly to the forecast:
average forecast + sum of reasons = predicted mm (before clipping at zero).

The explanation then asks the RAG pipeline for the agronomy behind the biggest
reasons, so every forecast comes back with cited sources.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from .config import ROOT

FORECAST_PATH = ROOT / "data" / "forecasts" / "forecasts_2022_2024.csv"
THRESHOLD_MM = 1.0

# reason -> (plain-language label, CSV contribution columns it sums, query for the agronomy).
# Temperature, sunshine, humidity and wind are the inputs ET0 is computed from, so
# they are explained together: shown separately they partly cancel each other out.
REASONS: Dict[str, tuple] = {
    "recent_irrigation_need": ("Recent irrigation need",
                               ["c_recent_irrigation_need"],
                               "net irrigation requirement NIR crop demand minus effective rainfall"),
    "evaporation": ("Weather driving evaporation (ET0, temperature, sun, humidity, wind)",
                    ["c_evaporative_demand", "c_temperature", "c_sunshine", "c_humidity_wind"],
                    "reference evapotranspiration ET0 crop water demand ETc"),
    "rainfall": ("Recent rainfall",
                 ["c_rainfall"],
                 "effective rainfall Pe and why it is less than measured rainfall"),
    "season": ("Time of year",
               ["c_season"],
               "How does Kc change across the growing season stages"),
    "site": ("Location",
             ["c_site"],
             "Irish regional climate differences east west rainfall"),
}


@dataclass
class Reason:
    key: str
    label: str
    mm: float

    @property
    def direction(self) -> str:
        return "raises" if self.mm > 0 else "lowers"


@dataclass
class Forecast:
    county: str
    issued_on: date
    forecast_for: date
    predicted_mm: float
    actual_mm: float
    decision: str
    actual_decision: str
    baseline_mm: float
    rain_today_mm: float
    rain_7d_mm: float
    et0_7d_mm: float
    days_since_rain: int
    reasons: List[Reason] = field(default_factory=list)

    @property
    def correct(self) -> bool:
        return self.decision == self.actual_decision

    def top_reasons(self, n: int = 3) -> List[Reason]:
        return sorted(self.reasons, key=lambda r: abs(r.mm), reverse=True)[:n]

    def summary(self) -> str:
        action = "irrigate" if self.decision == "IRRIGATE" else "skip irrigation"
        lines = [
            f"Forecast for {self.county} on {self.forecast_for:%d %B %Y}: "
            f"{self.predicted_mm:.1f} mm of irrigation needed, so {action} "
            f"(threshold {THRESHOLD_MM:.0f} mm).",
            f"Conditions on {self.issued_on:%d %B}: {self.rain_today_mm:.1f} mm rain today, "
            f"{self.rain_7d_mm:.1f} mm over the past 7 days, {self.days_since_rain} days since "
            f"measurable rain, and {self.et0_7d_mm:.1f} mm of evaporative demand (ET0) over 7 days.",
            f"Starting from the average forecast of {self.baseline_mm:.1f} mm:",
        ]
        for r in self.top_reasons():
            lines.append(f"- {r.label} {r.direction} it by {abs(r.mm):.1f} mm")
        outcome = "correct" if self.correct else "wrong"
        lines.append(f"What actually happened: {self.actual_mm:.1f} mm was needed, so the "
                     f"call was {outcome}.")
        return "\n".join(lines)


class ForecastStore:
    def __init__(self, path: Path | None = None):
        df = pd.read_csv(path or FORECAST_PATH, parse_dates=["issued_on", "forecast_for"])
        self.df = df.set_index(["county", "forecast_for"]).sort_index()

    @property
    def counties(self) -> List[str]:
        return sorted(self.df.index.get_level_values("county").unique())

    @property
    def date_range(self) -> tuple:
        days = self.df.index.get_level_values("forecast_for")
        return days.min().date(), days.max().date()

    def get(self, county: str, day: date) -> Optional[Forecast]:
        key = (county, pd.Timestamp(day))
        if key not in self.df.index:
            return None
        r = self.df.loc[key]
        reasons = [Reason(k, label, float(sum(r[c] for c in cols)))
                   for k, (label, cols, _) in REASONS.items()]
        return Forecast(
            county=county, issued_on=r["issued_on"].date(), forecast_for=pd.Timestamp(day).date(),
            predicted_mm=float(r["predicted_nir_mm"]), actual_mm=float(r["actual_nir_mm"]),
            decision=r["decision"], actual_decision=r["actual_decision"],
            baseline_mm=float(r["baseline_mm"]), rain_today_mm=float(r["rain_today_mm"]),
            rain_7d_mm=float(r["rain_7d_mm"]), et0_7d_mm=float(r["et0_7d_mm"]),
            days_since_rain=int(r["days_since_rain"]), reasons=reasons,
        )


def explain(forecast: Forecast, pipeline, per_reason: int = 1) -> dict:
    """Pair a forecast with cited agronomy for each of its top reasons."""
    evidence = []
    seen = set()
    for reason in forecast.top_reasons():
        query = REASONS[reason.key][2]
        for p in pipeline.retrieve(query, top_k=per_reason):
            if p.chunk.id in seen:
                continue
            seen.add(p.chunk.id)
            evidence.append({"reason": reason.label, "source": p.chunk.source,
                             "heading": p.chunk.heading, "score": p.score,
                             "text": p.chunk.text})
    return {"summary": forecast.summary(), "evidence": evidence}
