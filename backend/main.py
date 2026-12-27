"""
FastAPI backend for FraudGuard AI Checkout Guard.
Serves the REST API and the static web dashboard from ../frontend.
"""

from __future__ import annotations

import csv
import io
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.engine import HybridFraudEngine, generate_synthetic_transaction

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

app = FastAPI(title="FraudGuard AI — Checkout Guard API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = HybridFraudEngine(n_samples=2400, seed=42)
recent_events: Deque[Dict[str, Any]] = deque(maxlen=100)


class TransactionRequest(BaseModel):
    transaction_id: str | None = None
    user_id: str | None = "USR-4821"
    merchant: str | None = "Cloud Electronics"
    merchant_category: str = "retail"
    amount: float = Field(gt=0, default=120.0)
    currency: str = "USD"
    user_avg_amount: float = Field(gt=0, default=80.0)
    tx_count_1h: int = Field(ge=0, default=1)
    tx_count_24h: int = Field(ge=0, default=3)
    distance_from_home_km: float = Field(ge=0, default=15.0)
    hour_of_day: int = Field(ge=0, le=23, default=14)
    device_age_days: float = Field(ge=0, default=60.0)
    account_age_days: float = Field(ge=0, default=240.0)
    billing_country: str = "US"
    ip_country: str = "US"
    avs_mismatch: int = Field(ge=0, le=1, default=0)
    cvv_mismatch: int = Field(ge=0, le=1, default=0)
    is_disposable_email: int = Field(ge=0, le=1, default=0)
    failed_attempts_1h: int = Field(ge=0, default=0)


def _summarize(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(results)
    if total == 0:
        return {"total": 0, "approved": 0, "reviewed": 0, "blocked": 0, "avg_risk": 0.0, "total_amount": 0.0}
    approved = sum(1 for r in results if r["decision"] == "APPROVE")
    reviewed = sum(1 for r in results if r["decision"] == "REVIEW")
    blocked = sum(1 for r in results if r["decision"] == "BLOCK")
    avg_risk = round(sum(r["risk_score"] for r in results) / total, 1)
    total_amount = round(sum(r["transaction"]["amount"] for r in results), 2)
    return {
        "total": total,
        "approved": approved,
        "reviewed": reviewed,
        "blocked": blocked,
        "avg_risk": avg_risk,
        "total_amount": total_amount,
    }


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "model": engine.metadata()}


@app.post("/api/score")
def score_single(payload: TransactionRequest) -> Dict[str, Any]:
    result = engine.score(payload.model_dump())
    recent_events.appendleft(result)
    return result


@app.get("/api/stream/next")
def stream_next(bias: str = "normal") -> Dict[str, Any]:
    force_fraud = None
    if bias == "fraud":
        force_fraud = True
    elif bias == "legit":
        force_fraud = False
    tx = generate_synthetic_transaction(force_fraud=force_fraud)
    result = engine.score(tx)
    recent_events.appendleft(result)
    return result


@app.get("/api/events")
def get_events() -> Dict[str, Any]:
    items = list(recent_events)
    return {"summary": _summarize(items), "events": items}


@app.post("/api/batch")
async def score_batch_csv(file: UploadFile = File(...)) -> JSONResponse:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")

    raw_bytes = await file.read()
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw_bytes.decode("latin-1")

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise HTTPException(status_code=400, detail="CSV file appears to be empty or missing a header row.")

    results: List[Dict[str, Any]] = []
    for row in reader:
        if not any(v and str(v).strip() for v in row.values()):
            continue
        results.append(engine.score(row))
        if len(results) >= 1000:
            break

    # Sort highest risk first for fast triage
    results.sort(key=lambda r: r["risk_score"], reverse=True)
    return JSONResponse(
        {
            "filename": file.filename,
            "summary": _summarize(results),
            "results": results,
        }
    )


@app.get("/api/sample-csv")
def download_sample_csv() -> FileResponse:
    sample_path = BASE_DIR / "sample_transactions.csv"
    if not sample_path.exists():
        raise HTTPException(status_code=404, detail="Sample CSV not found.")
    return FileResponse(sample_path, media_type="text/csv", filename="sample_transactions.csv")


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_path)
