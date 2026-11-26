import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.clustering import calculate_hopkins_statistic, compute_demographic_association
from src.preprocessing import build_user_genre_matrix
from src.rules import export_rules_artifacts

MODELS_DIR = Path("models/v1")
PROCESSED_DIR = Path("data/processed")


def generate_eda_stats() -> None:
    train_df = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    movies_df = pd.read_parquet(MODELS_DIR / "movies_meta.parquet")
    users_df = pd.read_parquet(MODELS_DIR / "users_meta.parquet")
    uc_df = pd.read_parquet(MODELS_DIR / "user_clusters.parquet")

    n_ratings = len(train_df)
    n_users = int(users_df["user_id"].nunique())
    n_movies = int(movies_df["movie_id"].nunique())
    sparsity = round((1.0 - (n_ratings / (n_users * n_movies))) * 100, 2)

    rating_counts = train_df["rating"].value_counts().sort_index()
    rating_distribution = [
        {
            "stars": int(star),
            "count": int(count),
            "percentage": round(float(count / n_ratings * 100), 2),
        }
        for star, count in rating_counts.items()
    ]

    movie_counts = train_df["movie_id"].value_counts()
    movies_dict = movies_df.set_index("movie_id")["title"].to_dict()
    long_tail_top = [
        {
            "movie_id": int(mid),
            "title": str(movies_dict.get(mid, "Unknown")),
            "rating_count": int(cnt),
        }
        for mid, cnt in movie_counts.head(15).items()
    ]

    movie_genres_dict = movies_df.set_index("movie_id")["genres"].to_dict()
    genre_counter: dict[str, int] = {}
    for mid, count in movie_counts.items():
        for g in str(movie_genres_dict.get(mid, "")).split("|"):
            if g:
                genre_counter[g] = genre_counter.get(g, 0) + int(count)

    top_genres = sorted(
        [{"genre": g, "count": int(c)} for g, c in genre_counter.items()],
        key=lambda x: x["count"],
        reverse=True,
    )[:10]

    gender_counts = users_df["gender"].value_counts()
    total_u = len(users_df)
    gender_dist = {
        "M": round(float(gender_counts.get("M", 0) / total_u * 100), 1),
        "F": round(float(gender_counts.get("F", 0) / total_u * 100), 1),
    }

    genre_matrix = build_user_genre_matrix(train_df, movies_df, normalize="l1")
    hopkins = round(
        calculate_hopkins_statistic(genre_matrix.values, random_state=42, sample_space="simplex"),
        4,
    )

    merged_demo = uc_df.merge(
        users_df[["user_id", "gender", "age_desc", "occupation_desc"]],
        on="user_id",
        how="inner",
    )
    chi_square_summary = []
    for label, col in (
        ("Giới tính (Gender)", "gender"),
        ("Độ tuổi (Age)", "age_desc"),
        ("Nghề nghiệp (Occupation)", "occupation_desc"),
    ):
        res = compute_demographic_association(merged_demo["cluster"], merged_demo[col])
        chi_square_summary.append(
            {
                "attribute": label,
                "chi2": round(res["chi2_stat"], 2),
                "p_value": f"{res['p_value']:.2e}",
                "dof": res["dof"],
            }
        )

    eda_stats = {
        "summary": {
            "total_ratings_train": n_ratings,
            "total_users": n_users,
            "total_movies": n_movies,
            "sparsity_pct": sparsity,
        },
        "rating_distribution": rating_distribution,
        "long_tail_top": long_tail_top,
        "top_genres": top_genres,
        "demographics": {
            "gender_pct": gender_dist,
            "hopkins_statistic": hopkins,
            "chi_square_summary": chi_square_summary,
        },
    }

    (MODELS_DIR / "eda_stats.json").write_text(
        json.dumps(eda_stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Exported eda_stats.json")


def generate_cluster_pca_sample() -> None:
    train_df = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    movies_df = pd.read_parquet(MODELS_DIR / "movies_meta.parquet")
    users_df = pd.read_parquet(MODELS_DIR / "users_meta.parquet")
    uc_df = pd.read_parquet(MODELS_DIR / "user_clusters.parquet")

    genre_matrix = build_user_genre_matrix(train_df, movies_df, normalize="l1")
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(genre_matrix.values)

    pca_df = pd.DataFrame(
        {
            "user_id": genre_matrix.index.astype(int),
            "pca_x": np.round(coords[:, 0], 4),
            "pca_y": np.round(coords[:, 1], 4),
        }
    )
    pca_df = pca_df.merge(uc_df, on="user_id", how="inner")
    pca_df = pca_df.merge(
        users_df[["user_id", "gender", "age_desc", "occupation_desc"]],
        on="user_id",
        how="left",
    )

    samples = [
        group.sample(min(len(group), 160), random_state=42)
        for _, group in pca_df.groupby("cluster")
    ]
    sample_df = pd.concat(samples, ignore_index=True)
    sample_df.to_parquet(MODELS_DIR / "cluster_pca_sample.parquet", index=False)
    print(f"Exported cluster_pca_sample.parquet ({len(sample_df)} points)")


def generate_cluster_rules() -> None:
    train_df = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    movies_df = pd.read_parquet(MODELS_DIR / "movies_meta.parquet")
    uc_df = pd.read_parquet(MODELS_DIR / "user_clusters.parquet")
    user_clusters = pd.Series(uc_df["cluster"].values, index=uc_df["user_id"])

    summary = export_rules_artifacts(train_df, movies_df, user_clusters, MODELS_DIR)
    print(
        f"Exported rules artifacts: global={summary['n_global_rules']}, "
        f"cluster_unique={summary['n_unique_cluster_rules']}, genre={summary['n_genre_rules']}"
    )


if __name__ == "__main__":
    generate_eda_stats()
    generate_cluster_pca_sample()
    generate_cluster_rules()
