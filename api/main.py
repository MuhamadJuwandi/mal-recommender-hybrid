"""FastAPI inference service for the MAL Hybrid Recommendation Engine."""

import os
from contextlib import asynccontextmanager
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from src.hybrid_model import HybridRecommender

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_DIR = os.path.join(BASE_DIR, "data", "processed")

recommender: Optional[HybridRecommender] = None


def init_recommender(data_dir: str = DEFAULT_DATA_DIR) -> Optional[HybridRecommender]:
    """Load Parquet artifacts and build SVD + TF-IDF models when data is present."""
    if os.path.exists(os.path.join(data_dir, "anime_processed.parquet")):
        rec = HybridRecommender(data_path=data_dir)
        rec.load_data()
        rec.build_cf_model()
        rec.build_cb_model()
        return rec
    return None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global recommender
    data_dir = os.environ.get("MAL_PROCESSED_DATA_DIR", DEFAULT_DATA_DIR)
    recommender = init_recommender(data_dir)
    yield
    recommender = None


app = FastAPI(
    title="MAL Hybrid Recommender API",
    description=(
        "REST inference API combining TruncatedSVD collaborative filtering "
        "and TF-IDF content re-ranking."
    ),
    version="1.1.0",
    lifespan=lifespan,
)


class AnimeRecommendation(BaseModel):
    anime_id: int
    title: str
    genre: Optional[str] = None
    score: Optional[float] = None
    hybrid_score: Optional[float] = None
    image_url: Optional[str] = None


@app.get("/")
def read_root() -> dict[str, str]:
    return {"message": "MAL Hybrid Recommender API is running. Visit /docs for OpenAPI specs."}


@app.get("/health")
def health_check() -> dict[str, object]:
    return {"status": "ok", "model_loaded": recommender is not None}


def _records_json_safe(df: pd.DataFrame) -> list[dict]:
    """Convert DataFrame rows to dicts with NaN/NaT normalized to JSON-compliant None."""
    return df.astype(object).where(pd.notna(df), None).to_dict(orient="records")


@app.get("/recommend/{user_id}", response_model=list[AnimeRecommendation])
def get_recommendations(user_id: str, n: int = Query(default=10, ge=1, le=50)):
    """Return personalized hybrid recommendations (falls back to popular picks on cold start)."""
    if recommender is None:
        raise HTTPException(status_code=503, detail="Recommender model is not loaded.")
    recs = recommender.recommend(user_id, n_recommendations=n)
    return _records_json_safe(recs)


@app.get("/cold-start", response_model=list[AnimeRecommendation])
def get_cold_start(n: int = Query(default=10, ge=1, le=50)):
    """Return top popular anime titles for unauthenticated / new users."""
    if recommender is None:
        raise HTTPException(status_code=503, detail="Recommender model is not loaded.")
    recs = recommender.get_popular_recommendations(n=n)
    return _records_json_safe(recs)
