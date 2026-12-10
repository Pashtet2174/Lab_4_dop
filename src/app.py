from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import mlflow.sklearn
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from project_utils import sha256_file

MODEL_DIR = Path(os.getenv("MODEL_DIR", "/app/exported_model"))
metadata = json.loads((MODEL_DIR / "metadata.json").read_text(encoding="utf-8"))
expected_hash = metadata.get("model_sha256")
if expected_hash is None and os.getenv("REQUIRE_MODEL_SHA256") == "1":
    raise RuntimeError("model_sha256 is missing from metadata.json")
if expected_hash is not None and sha256_file(MODEL_DIR / "model.pkl") != expected_hash:
    raise RuntimeError("Model SHA-256 verification failed")
model = mlflow.sklearn.load_model(str(MODEL_DIR))
feature_names = metadata["features"]
logger = logging.getLogger("uvicorn.error")
audit_enabled = os.getenv("AUDIT_PREDICTIONS") == "1"

app = FastAPI(
    title="Energy Efficiency - Heating Load API",
    version="1.0.0",
    description="Predicts heating load Y1 from building geometry features X1-X8.",
)


async def audit_prediction(request: Request, call_next):
    if request.url.path != "/predict" or request.method != "POST":
        return await call_next(request)

    request_id = str(uuid4())
    started = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response
    finally:
        event = {
            "event": "prediction",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "request_id": request_id,
            "status": status_code,
            "model_version": metadata["model_version"],
            "latency_ms": round((time.perf_counter() - started) * 1000, 3),
        }
        if status_code == 200:
            event.update(request.state.prediction_audit)
        print(json.dumps(event, allow_nan=False, separators=(",", ":")), flush=True)


if audit_enabled:
    app.middleware("http")(audit_prediction)


class PredictRequest(BaseModel):
    instances: list[dict[str, float]] = Field(min_length=1, max_length=100)


@app.get("/health")
def health():
    return {"status": "ok", "model_version": metadata["model_version"]}


@app.get("/metadata")
def get_metadata():
    return metadata


@app.post("/predict")
def predict(body: PredictRequest, request: Request):
    started = time.perf_counter()
    required = set(feature_names)

    for row_number, row in enumerate(body.instances):
        actual = set(row)
        if actual != required:
            missing = sorted(required - actual)
            extra = sorted(actual - required)
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "Each instance must contain exactly X1-X8",
                    "row": row_number,
                    "missing_features": missing,
                    "extra_features": extra,
                    "required_features": feature_names,
                },
            )
        if not np.isfinite(np.asarray(list(row.values()), dtype=float)).all():
            raise HTTPException(status_code=422, detail="All feature values must be finite")

    X = pd.DataFrame(body.instances, columns=feature_names)
    predictions = [float(value) for value in model.predict(X).tolist()]
    if not np.isfinite(predictions).all():
        raise HTTPException(status_code=500, detail="Model returned a non-finite prediction")
    latency_ms = (time.perf_counter() - started) * 1000
    if audit_enabled:
        request.state.prediction_audit = {
            "instances": body.instances,
            "predictions": predictions,
        }
    else:
        logger.info(
            "prediction model_version=%s rows=%s latency_ms=%.3f",
            metadata["model_version"],
            len(X),
            latency_ms,
        )
    return {
        "predictions": predictions,
        "target_variable": metadata["target_variable"],
        "model_version": metadata["model_version"],
        "latency_ms": round(latency_ms, 3),
    }
