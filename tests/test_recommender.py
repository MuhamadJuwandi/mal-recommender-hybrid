"""Unit and API integration tests for the MAL Hybrid Recommender System."""

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.hybrid_model import HybridRecommender


@pytest.fixture()
def mini_parquet_dir(tmp_path: Path) -> Path:
    """Build a compact synthetic anime + interaction Parquet fixture for fast deterministic tests."""
    anime_df = pd.DataFrame(
        {
            "anime_id": [1, 2, 3, 4, 5, 6],
            "title": [
                "Fullmetal Alchemist",
                "Steins;Gate",
                "Attack on Titan",
                "Cowboy Bebop",
                "Monster",
                "Hunter x Hunter",
            ],
            "genre": [
                "Action, Adventure, Fantasy",
                "Sci-Fi, Thriller",
                "Action, Drama, Fantasy",
                "Action, Sci-Fi, Space",
                "Drama, Mystery, Thriller",
                "Action, Adventure, Fantasy",
            ],
            "score": [9.1, 9.0, 8.5, 8.8, 8.9, 9.0],
            "scored_by": [150000, 140000, 180000, 110000, 90000, 130000],
            "image_url": [""] * 6,
            "type": ["TV"] * 6,
        }
    )
    train_df = pd.DataFrame(
        {
            "username": [
                "alice",
                "alice",
                "alice",
                "bob",
                "bob",
                "bob",
                "carol",
                "carol",
                "carol",
                "dave",
                "dave",
                "dave",
            ],
            "anime_id": [1, 3, 6, 2, 4, 5, 1, 2, 4, 3, 5, 6],
            "my_score": [10, 9, 9, 10, 8, 9, 8, 9, 9, 9, 8, 10],
        }
    )
    anime_df.to_parquet(tmp_path / "anime_processed.parquet", index=False)
    train_df.to_parquet(tmp_path / "train.parquet", index=False)
    return tmp_path


def test_hybrid_recommender_excludes_watched_and_handles_cold_start(
    mini_parquet_dir: Path,
) -> None:
    rec = HybridRecommender(data_path=str(mini_parquet_dir))
    rec.load_data()
    rec.build_cf_model()
    rec.build_cb_model()

    # Known user 'alice' watched {1, 3, 6} -> recommendations must only come from {2, 4, 5}
    alice_recs = rec.recommend("alice", n_recommendations=3)
    assert len(alice_recs) == 3
    assert set(alice_recs["anime_id"]).isdisjoint({1, 3, 6})
    assert alice_recs["hybrid_score"].notna().all()

    # Unknown user triggers popularity cold-start fallback
    cold_recs = rec.recommend("brand_new_visitor", n_recommendations=4)
    assert len(cold_recs) == 4
    assert "title" in cold_recs.columns


def test_fastapi_endpoints_with_lifespan(
    mini_parquet_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MAL_PROCESSED_DATA_DIR", str(mini_parquet_dir))
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok", "model_loaded": True}

        rec_resp = client.get("/recommend/alice?n=2")
        assert rec_resp.status_code == 200
        payload = rec_resp.json()
        assert len(payload) == 2
        assert payload[0]["anime_id"] not in {1, 3, 6}

        cold_resp = client.get("/cold-start?n=3")
        assert cold_resp.status_code == 200
        assert len(cold_resp.json()) == 3
