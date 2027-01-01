"""Hybrid Recommender Model combining TruncatedSVD (CF) and TF-IDF (CB) re-ranking."""

import logging
import os

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class HybridRecommender:
    """Two-stage anime recommender using TruncatedSVD candidates + TF-IDF re-ranking."""

    def __init__(self, data_path: str | None = None) -> None:
        default_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "data", "processed"
        )
        self.data_path = data_path if data_path else default_dir
        self.anime_df: pd.DataFrame | None = None
        self.train_df: pd.DataFrame | None = None
        self.cf_model: TruncatedSVD | None = None
        self.tfidf_matrix = None
        self.indices: pd.Series | None = None
        self.user_mapper: dict[str, int] | None = None
        self.anime_mapper: dict[int, int] | None = None
        self.user_inv_mapper: dict[int, str] | None = None
        self.anime_inv_mapper: dict[int, int] | None = None
        self.user_item_matrix: csr_matrix | None = None
        self.user_factors: np.ndarray | None = None
        self.item_factors: np.ndarray | None = None

    def load_data(self) -> None:
        """Load processed Parquet metadata and user-item interaction tables."""
        logger.info("Loading data for model...")
        anime_path = os.path.join(self.data_path, "anime_processed.parquet")
        train_path = os.path.join(self.data_path, "train.parquet")

        if not os.path.exists(anime_path):
            raise FileNotFoundError(f"Anime data not found at {anime_path}")
        if not os.path.exists(train_path):
            raise FileNotFoundError(f"Train data not found at {train_path}")

        self.anime_df = pd.read_parquet(anime_path)
        self.train_df = pd.read_parquet(train_path)

        # Deduplicate anime metadata by anime_id so TF-IDF row indexing stays 1-to-1
        self.anime_df = self.anime_df.drop_duplicates(subset=["anime_id"], keep="first").reset_index(
            drop=True
        )
        self.anime_df["genre"] = self.anime_df["genre"].fillna("")
        self.anime_df["title"] = self.anime_df["title"].fillna("Unknown")
        self.anime_df["image_url"] = self.anime_df["image_url"].fillna("")

        raw_indices = pd.Series(self.anime_df.index.to_numpy(), index=self.anime_df["anime_id"])
        self.indices = raw_indices[~raw_indices.index.duplicated(keep="first")]

        logger.info(
            "Data loaded: %d anime, %d interactions", len(self.anime_df), len(self.train_df)
        )

    def build_cf_model(self) -> None:
        """Build and fit Collaborative Filtering latent factors with TruncatedSVD."""
        logger.info("Building Collaborative Filtering model (SVD)...")

        unique_users = self.train_df["username"].unique()
        unique_anime = self.train_df["anime_id"].unique()

        self.user_mapper = {user: i for i, user in enumerate(unique_users)}
        self.anime_mapper = {anime: i for i, anime in enumerate(unique_anime)}
        self.user_inv_mapper = {i: user for user, i in self.user_mapper.items()}
        self.anime_inv_mapper = {i: anime for anime, i in self.anime_mapper.items()}

        user_indices = self.train_df["username"].map(self.user_mapper)
        anime_indices = self.train_df["anime_id"].map(self.anime_mapper)

        self.user_item_matrix = csr_matrix(
            (self.train_df["my_score"], (user_indices, anime_indices)),
            shape=(len(unique_users), len(unique_anime)),
        )

        n_components = min(20, min(self.user_item_matrix.shape) - 1)
        n_components = max(n_components, 2)
        self.cf_model = TruncatedSVD(n_components=n_components, random_state=42)
        self.cf_model.fit(self.user_item_matrix)

        self.user_factors = self.cf_model.transform(self.user_item_matrix)
        self.item_factors = self.cf_model.components_.T
        logger.info("CF model trained with %d components.", n_components)

    def build_cb_model(self) -> None:
        """Build Content-Based TF-IDF matrix over anime genre and title metadata."""
        logger.info("Building Content-Based model...")
        self.anime_df["content"] = (
            self.anime_df["genre"].astype(str) + " " + self.anime_df["title"].astype(str)
        )
        tfidf = TfidfVectorizer(stop_words="english", max_features=5000)
        self.tfidf_matrix = tfidf.fit_transform(self.anime_df["content"])
        logger.info("CB model built (TF-IDF matrix created).")

    def recommend(
        self,
        user_id: str,
        n_recommendations: int = 10,
        alpha: float = 0.6,
    ) -> pd.DataFrame:
        """Generate hybrid recommendations with cold-start popularity fallback."""
        if user_id not in self.user_mapper:
            logger.info("User %s not found. Returning popular recommendations.", user_id)
            popular = self.get_popular_recommendations(n_recommendations)
            if "hybrid_score" not in popular.columns:
                popular["hybrid_score"] = popular["score"]
            return popular

        # 1. Collaborative Filtering candidate generation
        user_idx = self.user_mapper[user_id]
        cf_scores = np.dot(self.user_factors[user_idx], self.item_factors.T)

        watched_indices = set(self.user_item_matrix[user_idx].indices.tolist())
        candidate_indices = [
            i for i in range(len(self.anime_mapper)) if i not in watched_indices
        ]

        if not candidate_indices:
            logger.warning("User %s has watched every anime in the training dataset.", user_id)
            popular = self.get_popular_recommendations(n_recommendations)
            if "hybrid_score" not in popular.columns:
                popular["hybrid_score"] = popular["score"]
            return popular

        candidate_anime_ids = [self.anime_inv_mapper[i] for i in candidate_indices]
        candidate_scores = cf_scores[candidate_indices]

        recs_df = pd.DataFrame(
            {"anime_id": candidate_anime_ids, "cf_score": candidate_scores}
        )
        recs_df = recs_df.sort_values("cf_score", ascending=False).head(100).reset_index(drop=True)
        recs_df["hybrid_score"] = recs_df["cf_score"].astype(float)

        # 2. Content-Based TF-IDF re-ranking for every candidate present in metadata
        watched_anime_ids = [self.anime_inv_mapper[i] for i in watched_indices]
        watched_tfidf_indices = [
            int(self.indices.loc[aid]) for aid in watched_anime_ids if aid in self.indices.index
        ]

        if watched_tfidf_indices:
            user_profile = np.asarray(self.tfidf_matrix[watched_tfidf_indices].mean(axis=0))

            valid_pos: list[int] = []
            valid_tfidf_idx: list[int] = []
            for pos, aid in enumerate(recs_df["anime_id"]):
                if aid in self.indices.index:
                    valid_pos.append(pos)
                    valid_tfidf_idx.append(int(self.indices.loc[aid]))

            if valid_tfidf_idx:
                cb_scores = linear_kernel(
                    user_profile, self.tfidf_matrix[valid_tfidf_idx]
                ).flatten()
                scaled_cb = 1.0 + 9.0 * cb_scores
                recs_df.loc[valid_pos, "cb_score"] = scaled_cb
                recs_df.loc[valid_pos, "hybrid_score"] = (
                    alpha * recs_df.loc[valid_pos, "cf_score"].to_numpy()
                    + (1.0 - alpha) * scaled_cb
                )

        top_recs = recs_df.sort_values("hybrid_score", ascending=False).head(n_recommendations)
        result = top_recs.merge(self.anime_df, on="anime_id", how="left")
        result["title"] = result["title"].fillna("Unknown")

        expected_cols = ["anime_id", "title", "genre", "score", "hybrid_score", "image_url"]
        for col in expected_cols:
            if col not in result.columns:
                result[col] = np.nan

        return result[expected_cols]

    def get_popular_recommendations(self, n: int = 10) -> pd.DataFrame:
        """Return top popular anime based on voter count and rating score."""
        if "scored_by" in self.anime_df.columns:
            popular = (
                self.anime_df.sort_values(["scored_by", "score"], ascending=False)
                .head(n)
                .copy()
            )
        else:
            popular = self.anime_df.sort_values("score", ascending=False).head(n).copy()

        cols = ["anime_id", "title", "genre", "score", "image_url"]
        for col in cols:
            if col not in popular.columns:
                popular[col] = ""
        return popular[cols]


if __name__ == "__main__":
    recommender = HybridRecommender()
    recommender.load_data()
    recommender.build_cf_model()
    recommender.build_cb_model()

    sample_user = recommender.train_df["username"].iloc[0]
    print(f"Recommendations for user: {sample_user}")
    recs = recommender.recommend(sample_user)
    print(recs[["title", "hybrid_score"]])
