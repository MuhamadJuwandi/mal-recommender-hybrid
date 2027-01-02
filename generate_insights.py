"""MAL Hybrid Recommender — Streamlit Cloud Insight Dashboard."""

import html
import os
import sys

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.hybrid_model import HybridRecommender  # noqa: E402

GENRE_ACCENTS: dict[str, tuple[str, str]] = {
    "Action": ("#DC2626", "#F97316"),
    "Adventure": ("#2563EB", "#06B6D4"),
    "Comedy": ("#D97706", "#10B981"),
    "Drama": ("#7C3AED", "#EC4899"),
    "Fantasy": ("#4F46E5", "#8B5CF6"),
    "Mystery": ("#334155", "#6366F1"),
    "Psychological": ("#1E293B", "#7C3AED"),
    "Romance": ("#E11D48", "#FB7185"),
    "Sci-Fi": ("#0284C7", "#4F46E5"),
    "Slice of Life": ("#059669", "#14B8A6"),
    "Sports": ("#EA580C", "#F59E0B"),
    "Supernatural": ("#6D28D9", "#3B82F6"),
    "Thriller": ("#0F172A", "#DC2626"),
}

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #0F172A;
    }

    /* Clean light sidebar with crisp separation */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    section[data-testid="stSidebar"] * {
        color: #0F172A;
    }

    /* Hero header */
    .hero-wrap {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 24px 28px;
        margin-bottom: 20px;
    }
    .hero-kicker {
        font-size: 12px;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #4F46E5;
        margin: 0 0 6px 0;
    }
    .hero-title {
        font-size: 28px;
        font-weight: 700;
        color: #0F172A;
        margin: 0 0 6px 0;
        line-height: 1.25;
    }
    .hero-sub {
        font-size: 14.5px;
        color: #475569;
        margin: 0;
        line-height: 1.55;
    }

    /* Section header */
    .section-header {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        border-left: 4px solid #4F46E5;
        background: #FFFFFF;
        border-top: 1px solid #E2E8F0;
        border-right: 1px solid #E2E8F0;
        border-bottom: 1px solid #E2E8F0;
        padding: 12px 18px;
        border-radius: 0 10px 10px 0;
        margin: 20px 0 16px 0;
    }
    .section-header h2 {
        color: #0F172A;
        margin: 0;
        font-size: 18px;
        font-weight: 700;
    }
    .section-header span {
        color: #64748B;
        font-size: 13px;
        font-weight: 500;
    }

    /* Metric cards */
    .metric-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 18px 20px;
        margin-bottom: 14px;
    }
    .metric-card h3 {
        color: #64748B;
        font-size: 12px;
        font-weight: 600;
        margin: 0 0 6px 0;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .metric-card .value {
        color: #0F172A;
        font-size: 26px;
        font-weight: 700;
        margin: 0;
        line-height: 1.2;
    }

    /* Editorial anime ranking card (replaces broken external poster URLs) */
    .anime-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        overflow: hidden;
        margin-bottom: 16px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        transition: transform 0.16s ease, box-shadow 0.16s ease, border-color 0.16s ease;
    }
    .anime-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 20px rgba(15, 23, 42, 0.08);
        border-color: #C7D2FE;
    }
    .anime-banner {
        padding: 14px 16px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        color: #FFFFFF;
    }
    .anime-rank {
        font-size: 13px;
        font-weight: 700;
        background: rgba(255, 255, 255, 0.22);
        padding: 3px 9px;
        border-radius: 999px;
        letter-spacing: 0.03em;
    }
    .anime-primary-genre {
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        opacity: 0.95;
    }
    .anime-body {
        padding: 14px 16px 16px 16px;
    }
    .anime-title {
        font-size: 15px;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.35;
        min-height: 41px;
        margin: 0 0 10px 0;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
    }
    .anime-scores {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 12.5px;
        color: #334155;
        margin-bottom: 6px;
    }
    .score-pill {
        font-weight: 600;
        color: #0F172A;
    }
    .hybrid-pill {
        font-weight: 700;
        color: #4F46E5;
    }
    .bar-track {
        width: 100%;
        height: 6px;
        background: #E2E8F0;
        border-radius: 999px;
        overflow: hidden;
        margin-bottom: 12px;
    }
    .bar-fill {
        height: 100%;
        border-radius: 999px;
    }
    .genre-row {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        min-height: 24px;
        margin-bottom: 10px;
    }
    .genre-tag {
        background: #F1F5F9;
        color: #334155;
        font-size: 11px;
        font-weight: 500;
        padding: 3px 8px;
        border-radius: 6px;
        border: 1px solid #E2E8F0;
    }
    .mal-link {
        font-size: 12px;
        font-weight: 600;
        color: #4F46E5 !important;
        text-decoration: none;
    }
    .mal-link:hover {
        text-decoration: underline;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
"""


def get_genre_gradient(genre_str: str) -> tuple[str, str, str]:
    """Return deterministic accent gradient colors and primary genre label."""
    genres = [g.strip() for g in str(genre_str).split(",") if g.strip()]
    primary = genres[0] if genres else "Anime"
    c1, c2 = GENRE_ACCENTS.get(primary, ("#4F46E5", "#6366F1"))
    return c1, c2, primary


def build_anime_card_html(
    rank: int,
    anime_id: int | str,
    title: str,
    genre: str,
    score: float | None,
    hybrid_score: float | None,
    max_hybrid: float,
) -> str:
    """Build a high-contrast editorial HTML card without external image dependencies."""
    c1, c2, primary_genre = get_genre_gradient(genre)
    safe_title = html.escape(str(title or "Unknown"))
    safe_primary = html.escape(primary_genre)

    genres = [g.strip() for g in str(genre or "").split(",") if g.strip()][:3]
    if not genres:
        genres = ["Unclassified"]
    tags_html = "".join(f'<span class="genre-tag">{html.escape(g)}</span>' for g in genres)

    score_text = f"{float(score):.2f}" if score is not None and not pd.isna(score) else "N/A"
    if hybrid_score is not None and not pd.isna(hybrid_score):
        h_val = float(hybrid_score)
        hybrid_text = f"{h_val:.2f}"
        bar_pct = int(max(12.0, min(100.0, (h_val / max(max_hybrid, 1e-6)) * 100.0)))
    else:
        hybrid_text = score_text
        bar_pct = 70

    safe_id = html.escape(str(anime_id))
    mal_url = f"https://myanimelist.net/anime/{safe_id}"

    return (
        '<div class="anime-card">'
        f'<div class="anime-banner" style="background: linear-gradient(135deg, {c1} 0%, {c2} 100%);">'
        f'<span class="anime-rank">#{rank:02d}</span>'
        f'<span class="anime-primary-genre">{safe_primary}</span>'
        "</div>"
        '<div class="anime-body">'
        f'<div class="anime-title" title="{safe_title}">{safe_title}</div>'
        '<div class="anime-scores">'
        f'<span class="score-pill">MAL {score_text}</span>'
        f'<span class="hybrid-pill">Hybrid {hybrid_text}</span>'
        "</div>"
        '<div class="bar-track">'
        f'<div class="bar-fill" style="width: {bar_pct}%; '
        f'background: linear-gradient(90deg, {c1}, {c2});"></div>'
        "</div>"
        f'<div class="genre-row">{tags_html}</div>'
        f'<a class="mal-link" href="{mal_url}" target="_blank" '
        'rel="noopener noreferrer">View on MyAnimeList ↗</a>'
        "</div>"
        "</div>"
    )


@st.cache_resource(show_spinner="Loading SVD + TF-IDF recommender model...")
def load_recommender() -> HybridRecommender | None:
    """Load and initialize the hybrid recommender from processed Parquet artifacts."""
    data_path = os.path.join(PROJECT_ROOT, "data", "processed")
    for fname in ("anime_processed.parquet", "train.parquet"):
        if not os.path.exists(os.path.join(data_path, fname)):
            st.error(f"Missing required artifact: `{fname}` in `{data_path}`")
            return None

    recommender = HybridRecommender(data_path=data_path)
    recommender.load_data()
    recommender.build_cf_model()
    recommender.build_cb_model()
    return recommender


@st.cache_data(show_spinner=False)
def compute_eda_stats(_recommender: HybridRecommender) -> dict:
    """Pre-compute EDA statistics once per session."""
    stats: dict = {}
    anime_df = _recommender.anime_df
    train_df = _recommender.train_df

    stats["n_anime"] = len(anime_df)
    stats["n_users"] = int(train_df["username"].nunique())
    stats["n_interactions"] = len(train_df)
    stats["avg_rating"] = float(train_df["my_score"].mean())
    stats["median_rating"] = float(train_df["my_score"].median())
    stats["rating_counts"] = train_df["my_score"].value_counts().sort_index()

    genre_series = anime_df["genre"].dropna().str.split(", ").explode()
    genre_series = genre_series[genre_series.str.strip() != ""]
    stats["genre_counts"] = genre_series.value_counts().head(15)

    if "type" in anime_df.columns:
        stats["type_counts"] = anime_df["type"].value_counts()
    else:
        stats["type_counts"] = pd.Series(dtype=int)

    well_known = (
        anime_df[anime_df["scored_by"] >= 1000].copy()
        if "scored_by" in anime_df.columns
        else anime_df.copy()
    )
    stats["top_rated"] = well_known.sort_values("score", ascending=False).head(10)

    if "scored_by" in anime_df.columns:
        stats["most_popular"] = anime_df.sort_values("scored_by", ascending=False).head(10)
    else:
        stats["most_popular"] = anime_df.head(10)

    user_counts = train_df.groupby("username").size()
    stats["user_activity_mean"] = float(user_counts.mean())
    stats["user_activity_median"] = float(user_counts.median())
    stats["user_activity_hist"] = user_counts
    stats["anime_popularity_hist"] = train_df.groupby("anime_id").size()

    merged = (
        train_df.groupby("anime_id")
        .agg(avg_user_score=("my_score", "mean"), n_ratings=("my_score", "count"))
        .reset_index()
        .merge(anime_df[["anime_id", "score", "title"]], on="anime_id", how="left")
    )
    stats["score_pop_df"] = merged
    return stats


def render_sidebar(recommender: HybridRecommender) -> tuple[str, int, float]:
    """Render sidebar controls with clear high-contrast typography."""
    st.sidebar.markdown("## MAL Recommender")
    st.sidebar.caption("TruncatedSVD Collaborative Filtering + TF-IDF Content Re-Ranking")
    st.sidebar.markdown("---")

    st.sidebar.markdown("### Query Controls")
    example_users = recommender.train_df["username"].value_counts().head(12).index.tolist()
    selected_user = st.sidebar.selectbox(
        "Sample Active User",
        options=example_users + ["Custom username..."],
        index=0,
    )

    if selected_user == "Custom username...":
        user_id = st.sidebar.text_input(
            "Enter MAL Username (try any new name for cold-start)",
            value="new_visitor_2026",
        )
    else:
        user_id = selected_user

    n_recs = st.sidebar.slider("Number of Recommendations", min_value=4, max_value=20, value=8, step=4)
    alpha = st.sidebar.slider(
        "Hybrid Blend Weight (α: CF vs. TF-IDF)",
        min_value=0.0,
        max_value=1.0,
        value=0.60,
        step=0.05,
        help="0.0 = Pure TF-IDF content similarity · 0.6 = Balanced Hybrid · 1.0 = Pure TruncatedSVD CF",
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Architecture")
    st.sidebar.caption(
        "- **Stage 1 (CF):** Sparse `TruncatedSVD` (`k=20`) generates top-100 unseen candidates.\n"
        "- **Stage 2 (CB):** `TfidfVectorizer` genre/title cosine profile re-ranks candidates.\n"
        "- **Fallback:** Unknown usernames receive popularity-weighted recommendations."
    )

    return user_id.strip() or example_users[0], n_recs, alpha


def display_recommendations(
    recommender: HybridRecommender,
    user_id: str,
    n_recs: int,
    alpha: float,
) -> None:
    """Generate and display editorial anime recommendation cards."""
    try:
        recs = recommender.recommend(user_id, n_recommendations=n_recs, alpha=alpha)
    except Exception as exc:
        st.error(f"Error generating recommendations: {exc}")
        return

    if recs is None or recs.empty:
        st.warning("No recommendations found for this user.")
        return

    is_known = user_id in recommender.user_mapper
    safe_user = html.escape(user_id)
    if is_known:
        st.markdown(
            f'<div class="section-header">'
            f"<h2>Top {len(recs)} Recommendations for <em>{safe_user}</em></h2>"
            f"<span>Blend: α = {alpha:.2f} CF / {1.0 - alpha:.2f} TF-IDF</span>"
            f"</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="section-header">'
            f"<h2>Popular Cold-Start Picks for <em>{safe_user}</em></h2>"
            f"<span>Fallback: Popularity × Rating</span>"
            f"</div>",
            unsafe_allow_html=True,
        )
        st.info(
            "Username not found in historical interactions — serving popularity-weighted "
            "cold-start recommendations."
        )

    max_hybrid = float(recs["hybrid_score"].max()) if "hybrid_score" in recs.columns else 10.0
    cols_per_row = 4
    for row_start in range(0, len(recs), cols_per_row):
        cols = st.columns(cols_per_row)
        for j, col in enumerate(cols):
            idx = row_start + j
            if idx >= len(recs):
                break
            row = recs.iloc[idx]
            card_html = build_anime_card_html(
                rank=idx + 1,
                anime_id=row.get("anime_id", ""),
                title=row.get("title", "Unknown"),
                genre=row.get("genre", ""),
                score=row.get("score", None),
                hybrid_score=row.get("hybrid_score", None),
                max_hybrid=max_hybrid,
            )
            with col:
                st.markdown(card_html, unsafe_allow_html=True)


def render_eda(stats: dict) -> None:
    """Render harmonized Clean Editorial Light EDA panels and Plotly charts."""
    st.markdown(
        '<div class="section-header">'
        "<h2>Dataset Overview &amp; Interaction Analytics</h2>"
        "<span>Processed MyAnimeList Parquet Snapshot</span>"
        "</div>",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    metrics = [
        ("Anime Titles", f"{stats['n_anime']:,}"),
        ("Active Users", f"{stats['n_users']:,}"),
        ("Explicit Ratings", f"{stats['n_interactions']:,}"),
        ("Mean Score", f"{stats['avg_rating']:.2f} / 10"),
    ]
    for col, (label, val) in zip((c1, c2, c3, c4), metrics, strict=True):
        with col:
            st.markdown(
                f'<div class="metric-card"><h3>{label}</h3><p class="value">{val}</p></div>',
                unsafe_allow_html=True,
            )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Rating Distribution",
            "Genre & Format Mix",
            "Top Titles & Score vs. Volume",
            "User & Long-Tail Activity",
        ]
    )

    with tab1:
        st.subheader("Distribution of Explicit User Ratings (1–10)")
        rc = stats["rating_counts"]
        fig = px.bar(
            x=rc.index,
            y=rc.values,
            labels={"x": "User Rating (1–10)", "y": "Number of Ratings"},
            color_discrete_sequence=["#4F46E5"],
        )
        fig.update_layout(
            template="plotly_white",
            xaxis={"dtick": 1},
            height=400,
            margin={"t": 24, "b": 40, "l": 40, "r": 20},
        )
        st.plotly_chart(fig, use_container_width=True)

        col_a, col_b = st.columns(2)
        col_a.metric("Mean Rating", f"{stats['avg_rating']:.2f}")
        col_b.metric("Median Rating", f"{stats['median_rating']:.1f}")
        st.caption(
            "Ratings exhibit the classic MAL left-skew (peaking at 7–8), reflecting selection "
            "bias where viewers finish and score shows aligned with their preferences."
        )

    with tab2:
        st.subheader("Top 15 Anime Genres")
        gc = stats["genre_counts"]
        fig = px.bar(
            x=gc.values,
            y=gc.index,
            orientation="h",
            labels={"x": "Number of Titles", "y": "Genre"},
            color_discrete_sequence=["#0284C7"],
        )
        fig.update_layout(
            template="plotly_white",
            yaxis={"autorange": "reversed"},
            height=460,
            margin={"t": 24, "b": 40, "l": 40, "r": 20},
        )
        st.plotly_chart(fig, use_container_width=True)

        if not stats["type_counts"].empty:
            st.subheader("Catalogue Breakdown by Format")
            tc = stats["type_counts"]
            palette = ["#4F46E5", "#0284C7", "#10B981", "#F59E0B", "#EC4899", "#64748B"]
            fig2 = px.pie(
                names=tc.index,
                values=tc.values,
                hole=0.45,
                color_discrete_sequence=palette,
            )
            fig2.update_layout(template="plotly_white", height=380)
            st.plotly_chart(fig2, use_container_width=True)

    with tab3:
        col_left, col_right = st.columns(2)
        with col_left:
            st.subheader("Highest Rated (>= 1,000 Voters)")
            top = stats["top_rated"][["title", "score", "genre"]].reset_index(drop=True)
            top.index += 1
            st.dataframe(top, use_container_width=True, height=380)

        with col_right:
            st.subheader("Most Popular (By Voter Count)")
            if "scored_by" in stats["most_popular"].columns:
                pop = (
                    stats["most_popular"][["title", "scored_by", "score"]]
                    .reset_index(drop=True)
                    .rename(columns={"scored_by": "voters"})
                )
                pop.index += 1
                st.dataframe(pop, use_container_width=True, height=380)

        st.subheader("Average User Score vs. Interaction Volume")
        spdf = stats["score_pop_df"]
        fig = px.scatter(
            spdf,
            x="n_ratings",
            y="avg_user_score",
            hover_data=["title"],
            opacity=0.55,
            color="avg_user_score",
            color_continuous_scale=["#94A3B8", "#6366F1", "#312E81"],
            labels={"n_ratings": "Sampled User Ratings", "avg_user_score": "Average User Score"},
        )
        fig.update_layout(template="plotly_white", height=420)
        st.plotly_chart(fig, use_container_width=True)

    with tab4:
        st.subheader("Ratings per Active User")
        fig = px.histogram(
            stats["user_activity_hist"],
            nbins=50,
            labels={"value": "Ratings per User", "count": "Users"},
            color_discrete_sequence=["#4F46E5"],
        )
        fig.update_layout(template="plotly_white", showlegend=False, height=360)
        st.plotly_chart(fig, use_container_width=True)

        col_x, col_y = st.columns(2)
        col_x.metric("Mean Ratings / User", f"{stats['user_activity_mean']:.1f}")
        col_y.metric("Median Ratings / User", f"{stats['user_activity_median']:.0f}")

        st.subheader("Long-Tail Ratings per Anime")
        fig2 = px.histogram(
            stats["anime_popularity_hist"],
            nbins=50,
            labels={"value": "Ratings per Anime", "count": "Titles"},
            color_discrete_sequence=["#0D9488"],
        )
        fig2.update_layout(template="plotly_white", showlegend=False, height=360)
        st.plotly_chart(fig2, use_container_width=True)


def main() -> None:
    st.set_page_config(
        page_title="MAL Hybrid Recommender — SVD + TF-IDF Dashboard",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    st.markdown(
        '<div class="hero-wrap">'
        '<p class="hero-kicker">Two-Stage Recommender System · FastAPI &amp; Streamlit</p>'
        '<h1 class="hero-title">MyAnimeList Hybrid Recommender</h1>'
        '<p class="hero-sub">'
        "Interactive recommendation engine pairing sparse <strong>TruncatedSVD</strong> "
        "collaborative filtering with <strong>TF-IDF</strong> genre/title re-ranking and "
        "cold-start popularity fallback."
        "</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    recommender = load_recommender()
    if recommender is None:
        st.stop()

    user_id, n_recs, alpha = render_sidebar(recommender)
    display_recommendations(recommender, user_id, n_recs, alpha)

    stats = compute_eda_stats(recommender)
    render_eda(stats)


if __name__ == "__main__":
    main()
