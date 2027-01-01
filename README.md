# MAL Hybrid Recommender System (SVD + TF-IDF · FastAPI & Streamlit)

[![CI](https://github.com/MuhamadJuwandi/mal-recommender-hybrid/actions/workflows/ci.yml/badge.svg)](https://github.com/MuhamadJuwandi/mal-recommender-hybrid/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

End-to-end anime recommendation engine trained on the Kaggle **MyAnimeList** dataset, combining sparse matrix factorization (**TruncatedSVD** collaborative filtering) with **TF-IDF** genre/metadata content re-ranking, served through both a **FastAPI** REST microservice and an interactive **Streamlit** dashboard.

- **Interactive Dashboard:** [data-science-mal-recommender-hybrid.streamlit.app](https://data-science-mal-recommender-hybrid.streamlit.app/)

## Architecture & Engineering Decisions

- **Two-Stage Hybrid Candidate Re-Ranking (`src/hybrid_model.py`):**
  1. *Candidate Generation (CF):* Builds a `scipy.sparse.csr_matrix` over active users and computes latent user/item factors via `scikit-learn` `TruncatedSVD` (`n_components=20`, chosen over `scikit-surprise` Cython extensions for deterministic cross-platform builds on Windows and Linux containers).
  2. *Content Re-Ranking (CB):* Computes a user's historical TF-IDF profile over watched titles/genres and re-ranks the top-100 unseen CF candidates using `hybrid_score = alpha * cf_score + (1 - alpha) * cb_score` (`alpha = 0.6`).
  3. *Cold-Start Fallback:* Unseen usernames bypass matrix lookup and receive popularity-weighted high-score recommendations (`scored_by` × `score`).
- **Columnar Storage Efficiency (`src/preprocess.py`):** Downcasts raw CSV ratings (`int8`, `int32`), filters explicit ratings (`my_score > 0`) across active users (`>= 20` rated titles), and persists compressed **Apache Parquet (`pyarrow`)** artifacts (`data/processed/`) so model initialization completes in seconds within free-tier RAM limits.
- **Dual Serving Layer (`api/main.py`, `generate_insights.py`):** Exposes typed OpenAPI endpoints (`/health`, `/recommend/{user_id}`, `/cold-start`) via FastAPI `lifespan` management alongside a multi-tab Plotly/Streamlit analytics frontend.

![Recommendation Dashboard Preview](images/dashboard_preview1.png)

## Local Quick Start

Prerequisites: **Python 3.10–3.12**.

1. Clone the repository and install dependencies:
   ```bash
   git clone https://github.com/MuhamadJuwandi/mal-recommender-hybrid.git
   cd mal-recommender-hybrid
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   pip install -r requirements.txt -r requirements-dev.txt
   ```
2. Run the unit and FastAPI integration test suite:
   ```bash
   pytest -v
   ```
3. Launch the Streamlit insight dashboard:
   ```bash
   streamlit run generate_insights.py
   ```
4. Launch the FastAPI inference server (OpenAPI docs at `http://localhost:8000/docs`):
   ```bash
   uvicorn api.main:app --reload
   ```

## Directory Structure

- `src/` — `HybridRecommender` SVD + TF-IDF engine (`hybrid_model.py`) and Kaggle CSV-to-Parquet ETL (`preprocess.py`).
- `api/` — FastAPI REST service (`main.py`) with Pydantic response schemas and lifespan model caching.
- `generate_insights.py` — Main Streamlit Cloud application (personalized recommendations + 4 EDA tabs).
- `dashboard/` — Lightweight standalone Streamlit runner (`app.py`).
- `data/processed/` — Preprocessed Parquet artifacts (`anime_processed.parquet`, `train.parquet`).
- `tests/` — Pytest suite validating unseen-item filtering, cold-start fallback, and FastAPI endpoints.

## Trade-offs & Known Limitations

- **Zero-Imputation Bias in `TruncatedSVD`:** Operating directly on a sparse `csr_matrix` treats unrated items as implicit zeros rather than centering per-user rating means (unlike alternating least squares or FunkSVD on observed entries only). Mean-centering observed ratings per user before SVD is a straightforward accuracy upgrade.
- **Metadata-Only Content Vectors:** Because the Kaggle export omits full plot synopses, TF-IDF vectors rely on genre tags and title tokens, limiting fine-grained thematic similarity within broad genres like *Action* or *Comedy*.
- **In-Process Model State:** `api/main.py` holds latent factor arrays in worker memory on startup; horizontal scaling across multiple Gunicorn/Uvicorn workers would benefit from pre-indexing item vectors in FAISS or Qdrant.
