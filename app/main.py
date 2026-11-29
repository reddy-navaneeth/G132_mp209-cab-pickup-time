import json
import logging
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "model.joblib"


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    drivers_nearby: int
    distance_to_driver_km: float = Field(..., le=15)
    hour: int
    rain_mm: float = Field(..., ge=0)
    surge: float
    road_closures: int
    car_type: str
    zone: str


class PredictionJsonFormatter(logging.Formatter):
    def format(self, record):
        return json.dumps(
            {
                "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
                "level": record.levelname,
                "event": record.getMessage(),
                "prediction": record.prediction,
                "latency_ms": record.latency_ms,
            }
        )


prediction_logger = logging.getLogger("mp209.predictions")
prediction_logger.setLevel(logging.INFO)
prediction_logger.propagate = False
if not prediction_logger.handlers:
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(PredictionJsonFormatter())
    prediction_logger.addHandler(stream_handler)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = joblib.load(MODEL_PATH)
    yield


app = FastAPI(title="MP209 Cab Pickup ETA", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(booking: PredictionRequest, request: Request) -> dict[str, float]:
    start = perf_counter()
    features = pd.DataFrame([booking.model_dump()])
    prediction = float(request.app.state.model.predict(features)[0])
    prediction_logger.info(
        "prediction",
        extra={"prediction": prediction, "latency_ms": round((perf_counter() - start) * 1000, 3)},
    )
    return {"prediction": prediction}
