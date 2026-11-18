import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


RATING_COLUMNS = ["user_id", "movie_id", "rating"]


def split_ratings(
    ratings: pd.DataFrame, seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    missing = set(RATING_COLUMNS) - set(ratings.columns)
    if missing:
        raise ValueError(f"Missing rating columns: {sorted(missing)}")

    data = ratings[RATING_COLUMNS].reset_index(drop=True)
    rng = np.random.default_rng(seed)
    split_indices = [[], [], []]

    for _, group in data.groupby("user_id", sort=True):
        indices = rng.permutation(group.index.to_numpy())
        n_ratings = len(indices)
        counts = np.floor(np.array([0.7, 0.1, 0.2]) * n_ratings).astype(int)
        remainder = n_ratings - int(counts.sum())
        fractions = np.array([0.7, 0.1, 0.2]) * n_ratings - counts
        priority = np.lexsort((-np.arange(3), -fractions))
        for split_idx in priority[:remainder]:
            counts[split_idx] += 1
        if counts[0] == 0:
            donor = 2 if counts[2] > 0 else 1
            counts[donor] -= 1
            counts[0] += 1

        train_end = counts[0]
        val_end = train_end + counts[1]
        split_indices[0].extend(indices[:train_end])
        split_indices[1].extend(indices[train_end:val_end])
        split_indices[2].extend(indices[val_end:])

    return tuple(
        data.iloc[indices].reset_index(drop=True) for indices in split_indices
    )


def load_ratings(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path,
        sep="::",
        engine="python",
        names=["user_id", "movie_id", "rating", "timestamp"],
        dtype={"user_id": int, "movie_id": int, "rating": float, "timestamp": int},
    )[RATING_COLUMNS]


def write_split(ratings_path: Path, output_dir: Path, seed: int = 42) -> None:
    train, val, test = split_ratings(load_ratings(ratings_path), seed=seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in (("train", train), ("val", val), ("test", test)):
        frame.to_parquet(output_dir / f"{name}.parquet", index=False)
        print(f"{name}: {len(frame):,} ratings")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create the canonical MovieLens split.")
    parser.add_argument("--ratings", type=Path, default=Path("data/raw/ml-1m/ratings.dat"))
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    write_split(args.ratings, args.out, seed=args.seed)
