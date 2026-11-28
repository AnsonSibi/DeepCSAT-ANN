"""FastAPI service for real-time CSAT scoring.

Run:  uvicorn app.api:app --reload --port 8000   (Swagger UI on /docs)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from deepcsat.predict import CSATPredictor  # noqa: E402


class Ticket(BaseModel):
    """One support interaction. Only the issue timestamps are really needed; the rest is optional."""
    channel_name: Optional[str] = Field(None, examples=["Inbound"])
    category: Optional[str] = Field(None, examples=["Order Related"])
    sub_category: Optional[str] = Field(None, examples=["Delayed"])
    customer_remarks: Optional[str] = Field(None, examples=["Order not delivered yet, very disappointed"])
    order_date_time: Optional[str] = Field(None, description="dd/mm/YYYY HH:MM", examples=["01/08/2023 12:00"])
    issue_reported_at: str = Field(..., description="dd/mm/YYYY HH:MM", examples=["15/08/2023 09:00"])
    issue_responded: str = Field(..., description="dd/mm/YYYY HH:MM", examples=["15/08/2023 13:30"])
    survey_response_date: Optional[str] = Field(None, description="dd-Mon-yy", examples=["15-Aug-23"])
    customer_city: Optional[str] = None
    product_category: Optional[str] = Field(None, examples=["Mobile"])
    item_price: Optional[float] = Field(None, ge=0, examples=[18999])
    agent_name: Optional[str] = None
    supervisor: Optional[str] = None
    manager: Optional[str] = None
    tenure_bucket: Optional[str] = Field(None, examples=["On Job Training"])
    agent_shift: Optional[str] = Field(None, examples=["Morning"])


class Prediction(BaseModel):
    predicted_csat: int
    expected_csat: float
    dissatisfaction_risk: float
    at_risk: bool
    probabilities: dict


app = FastAPI(title="DeepCSAT API", version="1.0.0",
              description="Predicts Shopzilla CSAT (1-5) and dissatisfaction risk for a support ticket.")
_predictor: CSATPredictor | None = None


def predictor() -> CSATPredictor:
    global _predictor
    if _predictor is None:
        try:
            _predictor = CSATPredictor()
        except Exception as exc:  # model missing / corrupt
            raise HTTPException(status_code=503, detail=f"Model not available: {exc}")
    return _predictor


def _to_response(df: pd.DataFrame) -> List[Prediction]:
    out = []
    for _, r in df.iterrows():
        out.append(Prediction(
            predicted_csat=int(r.predicted_csat), expected_csat=float(r.expected_csat),
            dissatisfaction_risk=float(r.dissatisfaction_risk), at_risk=bool(r.at_risk),
            probabilities={str(k): round(float(r[f"p_csat_{k}"]), 4) for k in range(1, 6)},
        ))
    return out


@app.get("/health")
def health():
    p = predictor()
    return {"status": "ok", "model": p.meta.get("model_name"), "trained_at": p.meta.get("trained_at"),
            "threshold": p.threshold}


@app.post("/predict", response_model=Prediction)
def predict(ticket: Ticket):
    t0 = time.perf_counter()
    res = _to_response(predictor().predict(pd.DataFrame([ticket.model_dump()])))[0]
    app.state.last_latency_ms = (time.perf_counter() - t0) * 1000
    return res


@app.post("/predict/batch", response_model=List[Prediction])
def predict_batch(tickets: List[Ticket]):
    if not tickets:
        raise HTTPException(status_code=422, detail="Empty batch")
    if len(tickets) > 10_000:
        raise HTTPException(status_code=413, detail="Batch limit is 10,000 tickets")
    return _to_response(predictor().predict(pd.DataFrame([t.model_dump() for t in tickets])))
