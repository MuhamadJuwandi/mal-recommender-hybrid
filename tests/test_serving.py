"""Serving smoke tests for Streamlit UI helpers and Parquet/PyArrow runtime compatibility."""

import pyarrow as pa
import streamlit as st

import generate_insights as gi
from src.hybrid_model import HybridRecommender


def test_editorial_anime_card_escapes_html_and_omits_broken_img_tags() -> None:
    card = gi.build_anime_card_html(
        rank=1,
        anime_id=5114,
        title="Fullmetal Alchemist <Brotherhood>",
        genre="Action, Adventure, Drama",
        score=9.1,
        hybrid_score=7.45,
        max_hybrid=8.0,
    )
    assert "<img" not in card
    assert "&lt;Brotherhood&gt;" in card
    assert "#01" in card
    assert "https://myanimelist.net/anime/5114" in card


def test_serving_runtime_loads_processed_parquet_and_eda_stats() -> None:
    assert pa.__version__
    assert st.__version__

    rec = HybridRecommender()
    rec.load_data()
    rec.build_cf_model()
    rec.build_cb_model()

    sample_user = rec.train_df["username"].iloc[0]
    recs = rec.recommend(sample_user, n_recommendations=4, alpha=0.6)
    assert len(recs) == 4

    stats = gi.compute_eda_stats(rec)
    assert stats["n_anime"] > 0
    assert stats["n_users"] > 0
    assert not stats["rating_counts"].empty
