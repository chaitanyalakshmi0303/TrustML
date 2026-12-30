"""REST API. Run: uvicorn api.main:app --reload  (docs at /docs)"""
from functools import lru_cache
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from trustml import core

app = FastAPI(title="TrustML API")

class Sample(BaseModel):
    features: dict[str, float]

class Batch(BaseModel):
    rows: list[dict[str, float]] = Field(min_length=50, max_length=5000)

@lru_cache
def artifacts():
    return core.load()

def safely(fn):
    try:
        return fn()
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
    except ValueError as e:
        raise HTTPException(422, str(e))

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/model")
def model_info():
    return safely(lambda: artifacts()[1])

@app.post("/predict")
def predict(sample: Sample):
    return safely(lambda: core.decide(artifacts()[0], sample.features))

@app.post("/monitor")
def monitor(batch: Batch):
    return safely(lambda: core.drift(artifacts()[0]["reference"], pd.DataFrame(batch.rows)))
