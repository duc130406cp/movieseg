import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.preprocessing import build_user_genre_matrix
from src.rules import mine_rules_by_cluster

MODELS_DIR = Path("models/v1")
PROCESSED_DIR = Path("data/processed")


def generate_eda_stats():
    train_df = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    movies_df = pd.read_parquet(MODELS_DIR / "movies_meta.parquet")
    users_df = pd.read_parquet(MODELS_DIR / "users_meta.parquet")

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
    genre_counter = {}
    for mid, count in movie_counts.items():
        genres_str = str(movie_genres_dict.get(mid, ""))
        for g in genres_str.split("|"):
            if g:
                genre_counter[g] = genre_counter.get(g, 0) + count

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
            "hopkins_statistic": 0.73,
            "chi_square_summary": [
                {"attribute": "Giới tính (Gender)", "chi2": 401.10, "p_value": "1.61e-85", "dof": 4},
                {"attribute": "Độ tuổi (Age)", "chi2": 235.82, "p_value": "1.05e-36", "dof": 24},
                {"attribute": "Nghề nghiệp (Occupation)", "chi2": 406.72, "p_value": "3.07e-45", "dof": 80},
            ],
        },
    }

    with open(MODELS_DIR / "eda_stats.json", "w", encoding="utf-8") as f:
        json.dump(eda_stats, f, indent=2, ensure_ascii=False)
    print("Exported eda_stats.json")


def generate_cluster_pca_sample():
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

    # Sample evenly across each cluster
    samples = []
    for cid, group in pca_df.groupby("cluster"):
        sample_g = group.sample(min(len(group), 160), random_state=42)
        samples.append(sample_g)
    sample_df = pd.concat(samples, ignore_index=True)

    sample_df.to_parquet(MODELS_DIR / "cluster_pca_sample.parquet", index=False)
    print(f"Exported cluster_pca_sample.parquet with {len(sample_df)} points")


def generate_cluster_rules():
    train_df = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    uc_df = pd.read_parquet(MODELS_DIR / "user_clusters.parquet")
    user_clusters = pd.Series(uc_df["cluster"].values, index=uc_df["user_id"])

    cluster_rules_map = mine_rules_by_cluster(
        ratings=train_df,
        user_clusters=user_clusters,
        min_rating=4.0,
        min_support=0.05,
        min_lift=1.2,
        max_len=2,
    )

    all_dfs = []
    for c_id, rules in cluster_rules_map.items():
        if not rules.empty:
            r = rules.copy()
            r["cluster_id"] = int(c_id)
            r["antecedents"] = r["antecedents"].apply(list)
            r["consequents"] = r["consequents"].apply(list)
            all_dfs.append(r)

    if all_dfs:
        merged = pd.concat(all_dfs, ignore_index=True)
        merged.to_parquet(MODELS_DIR / "cluster_rules.parquet", index=False)
        print(f"Exported cluster_rules.parquet with {len(merged)} rules across {len(all_dfs)} clusters")
    else:
        print("No cluster rules met threshold.")


if __name__ == "__main__":
    generate_eda_stats()
    generate_cluster_pca_sample()
    generate_cluster_rules()
