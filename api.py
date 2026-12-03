"""FastAPI service. Run with: uvicorn api:app --reload"""
from __future__ import annotations

from datetime import date
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import SETTINGS
from src.forecast import ForecastStore, explain
from src.rag import RAGPipeline

app = FastAPI(
    title="Smart Agri RAG",
    version="1.0.0",
    description="Retrieval-augmented irrigation Q&A grounded in FAO-56 agronomy "
                "and Irish climate context.",
)

pipeline: Optional[RAGPipeline] = None
forecasts: Optional[ForecastStore] = None


@app.on_event("startup")
def _startup() -> None:
    global pipeline, forecasts
    pipeline = RAGPipeline()
    forecasts = ForecastStore()


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, examples=["What does ET0 measure?"])
    top_k: Optional[int] = Field(None, ge=1, le=10)


class SourceOut(BaseModel):
    rank: int
    score: float
    source: str
    heading: str
    text: str


class AskResponse(BaseModel):
    question: str
    answer: str
    grounded: bool
    provider: str
    sources: List[SourceOut]


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "chunks": len(pipeline.store.chunks),
        "embedder": pipeline.embedder.name,
        "index_backend": pipeline.store.backend,
        "llm_provider": pipeline.provider,
    }


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    answer = pipeline.ask(req.question, top_k=req.top_k or SETTINGS.top_k)
    return AskResponse(
        question=answer.question,
        answer=answer.text,
        grounded=answer.grounded,
        provider=answer.provider,
        sources=[SourceOut(rank=p.rank, score=round(p.score, 4),
                           source=p.chunk.source, heading=p.chunk.heading,
                           text=p.chunk.text) for p in answer.passages],
    )


class ReasonOut(BaseModel):
    reason: str
    mm: float


class EvidenceOut(BaseModel):
    reason: str
    source: str
    heading: str
    text: str


class ForecastResponse(BaseModel):
    county: str
    forecast_for: date
    predicted_mm: float
    decision: str
    actual_mm: float
    correct: bool
    reasons: List[ReasonOut]
    summary: str
    evidence: List[EvidenceOut]


@app.get("/forecast", response_model=ForecastResponse)
def forecast(county: str, day: date) -> ForecastResponse:
    """Explain the model's forecast for one county and day (2022-2024)."""
    fc = forecasts.get(county, day)
    if fc is None:
        raise HTTPException(404, f"No forecast for {county} on {day}. "
                                 f"Counties: {', '.join(forecasts.counties)}; "
                                 f"days: {forecasts.date_range[0]} to {forecasts.date_range[1]}.")
    result = explain(fc, pipeline)
    return ForecastResponse(
        county=fc.county, forecast_for=fc.forecast_for, predicted_mm=fc.predicted_mm,
        decision=fc.decision, actual_mm=fc.actual_mm, correct=fc.correct,
        reasons=[ReasonOut(reason=r.label, mm=round(r.mm, 3)) for r in fc.top_reasons(5)],
        summary=result["summary"],
        evidence=[EvidenceOut(**{k: e[k] for k in ("reason", "source", "heading", "text")})
                  for e in result["evidence"]],
    )
