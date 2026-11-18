from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

AGE_LABELS: Dict[int, str] = {
    1: "Under 18",
    18: "18-24",
    25: "25-34",
    35: "35-44",
    45: "45-49",
    50: "50-55",
    56: "56+",
}

OCCUPATION_LABELS: Dict[int, str] = {
    0: "other/not specified",
    1: "academic/educator",
    2: "artist",
    3: "clerical/admin",
    4: "college/grad student",
    5: "customer service",
    6: "doctor/health care",
    7: "executive/managerial",
    8: "farmer",
    9: "homemaker",
    10: "K-12 student",
    11: "lawyer",
    12: "programmer",
    13: "retired",
    14: "sales/marketing",
    15: "scientist",
    16: "self-employed",
    17: "technician/engineer",
    18: "tradesman/craftsman",
    19: "unemployed",
    20: "writer",
}


def load_raw_movielens_metadata(data_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    data_dir = Path(data_dir)
    users_path = data_dir / "users.dat"
    movies_path = data_dir / "movies.dat"

    if not (users_path.exists() and movies_path.exists()):
        raise FileNotFoundError(f"Missing required MovieLens 1M .dat files in {data_dir}")

    users = pd.read_csv(
        users_path,
        sep="::",
        engine="python",
        names=["user_id", "gender", "age", "occupation", "zip"],
        encoding="latin-1",
        dtype={"user_id": int, "gender": str, "age": int, "occupation": int, "zip": str},
    )
    users["age_desc"] = users["age"].map(AGE_LABELS)
    users["occupation_desc"] = users["occupation"].map(OCCUPATION_LABELS)

    movies = pd.read_csv(
        movies_path,
        sep="::",
        engine="python",
        names=["movie_id", "title", "genres"],
        encoding="latin-1",
        dtype={"movie_id": int, "title": str, "genres": str},
    )

    return users, movies


def load_raw_movielens_1m(data_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data_dir = Path(data_dir)
    users, movies = load_raw_movielens_metadata(data_dir)
    ratings_path = data_dir / "ratings.dat"
    if not ratings_path.exists():
        raise FileNotFoundError(f"Missing required MovieLens 1M .dat files in {data_dir}")

    ratings = pd.read_csv(
        ratings_path,
        sep="::",
        engine="python",
        names=["user_id", "movie_id", "rating", "timestamp"],
        encoding="latin-1",
        dtype={"user_id": int, "movie_id": int, "rating": float, "timestamp": int},
    )

    return users, movies, ratings


def split_train_test(
    ratings: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify_by_user: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if stratify_by_user:
        train_list = []
        test_list = []
        for _, user_group in ratings.groupby("user_id"):
            if len(user_group) < 5:
                train_list.append(user_group)
            else:
                u_train, u_test = train_test_split(
                    user_group, test_size=test_size, random_state=random_state
                )
                train_list.append(u_train)
                test_list.append(u_test)
        train_df = pd.concat(train_list, ignore_index=True)
        test_df = pd.concat(test_list, ignore_index=True)
    else:
        train_df, test_df = train_test_split(
            ratings, test_size=test_size, random_state=random_state
        )

    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def get_unique_genres(movies: pd.DataFrame) -> List[str]:
    genres = set()
    for g_str in movies["genres"].dropna():
        for g in g_str.split("|"):
            genres.add(g)
    return sorted(genres)


def build_user_genre_matrix(
    train_ratings: pd.DataFrame,
    movies: pd.DataFrame,
    min_rating_threshold: float = 3.0,
    normalize: str = "l1",
) -> pd.DataFrame:
    genres = get_unique_genres(movies)
    movie_genre_dummies = movies.set_index("movie_id")["genres"].str.get_dummies(sep="|")

    merged = train_ratings.merge(movie_genre_dummies, left_on="movie_id", right_index=True, how="inner")

    positive_mask = merged["rating"] >= min_rating_threshold
    filtered = merged[positive_mask]

    user_genre_counts = filtered.groupby("user_id")[genres].sum()

    all_users = pd.Index(train_ratings["user_id"].unique(), name="user_id")
    user_genre_counts = user_genre_counts.reindex(all_users, fill_value=0.0)

    if normalize == "l1":
        row_sums = user_genre_counts.sum(axis=1)
        row_sums = row_sums.replace(0, 1.0)
        profile_matrix = user_genre_counts.div(row_sums, axis=0)
    elif normalize == "minmax":
        min_val = user_genre_counts.min(axis=1)
        max_val = user_genre_counts.max(axis=1)
        diff = (max_val - min_val).replace(0, 1.0)
        profile_matrix = user_genre_counts.sub(min_val, axis=0).div(diff, axis=0)
    else:
        profile_matrix = user_genre_counts

    return profile_matrix

