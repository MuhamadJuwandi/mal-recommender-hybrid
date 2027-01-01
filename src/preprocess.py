"""Data preprocessing pipeline for MyAnimeList hybrid recommendation datasets."""

import logging
import os

import pandas as pd
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_PATH = os.environ.get("MAL_RAW_DATA_DIR", os.path.join(PROJECT_ROOT, "data", "raw"))
PROCESSED_DATA_PATH = os.environ.get(
    "MAL_PROCESSED_DATA_DIR", os.path.join(PROJECT_ROOT, "data", "processed")
)


def load_data(raw_dir: str = RAW_DATA_PATH) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw Kaggle MyAnimeList CSV exports using memory-compact dtypes."""
    anime_path = os.path.join(raw_dir, "AnimeList.csv")
    user_anime_path = os.path.join(raw_dir, "UserAnimeList.csv")

    anime_df = pd.read_csv(anime_path)
    user_anime_df = pd.read_csv(
        user_anime_path,
        usecols=["username", "anime_id", "my_score"],
        dtype={"my_score": "int8", "anime_id": "int32"},
    )
    logger.info("Loaded %d anime titles and %d raw interactions.", len(anime_df), len(user_anime_df))
    return anime_df, user_anime_df


def clean_anime_data(anime_df: pd.DataFrame) -> pd.DataFrame:
    """Retain core metadata columns and drop entries missing title or genre tags."""
    cols = ["anime_id", "title", "genre", "image_url", "type", "score", "scored_by"]
    cleaned = anime_df[cols].copy()
    cleaned = cleaned.dropna(subset=["title", "genre"]).reset_index(drop=True)
    return cleaned


def sample_interactions(
    user_anime_df: pd.DataFrame,
    n_users: int = 10_000,
    min_interactions: int = 20,
) -> pd.DataFrame:
    """Filter explicit ratings (> 0) and sample top active users for dense matrix factorization."""
    rated = user_anime_df[user_anime_df["my_score"] > 0]
    user_counts = rated["username"].value_counts()
    top_users = user_counts[user_counts >= min_interactions].head(n_users).index
    return rated[rated["username"].isin(top_users)].copy()


def preprocess_pipeline(
    raw_dir: str = RAW_DATA_PATH,
    out_dir: str = PROCESSED_DATA_PATH,
) -> None:
    """Execute end-to-end cleaning, active-user sampling, stratified split, and Parquet export."""
    os.makedirs(out_dir, exist_ok=True)
    anime_df, user_anime_df = load_data(raw_dir)
    anime_clean = clean_anime_data(anime_df)

    interactions_sample = sample_interactions(user_anime_df, n_users=10_000)
    valid_ids = anime_clean["anime_id"].unique()
    interactions_sample = interactions_sample[interactions_sample["anime_id"].isin(valid_ids)]

    train_df, test_df = train_test_split(
        interactions_sample,
        test_size=0.2,
        random_state=42,
        stratify=interactions_sample["username"],
    )

    anime_clean.to_parquet(os.path.join(out_dir, "anime_processed.parquet"), index=False)
    train_df.to_parquet(os.path.join(out_dir, "train.parquet"), index=False)
    test_df.to_parquet(os.path.join(out_dir, "test.parquet"), index=False)
    logger.info("Saved processed Parquet artifacts to %s", out_dir)


if __name__ == "__main__":
    preprocess_pipeline()
