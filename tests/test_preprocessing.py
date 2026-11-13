import numpy as np
import pandas as pd
import pytest
from src.preprocessing import (
    build_user_genre_matrix,
    get_unique_genres,
    split_train_test,
)


@pytest.fixture
def sample_data():
    movies = pd.DataFrame(
        {
            "movie_id": [1, 2, 3],
            "title": ["Movie A", "Movie B", "Movie C"],
            "genres": ["Action|Adventure", "Comedy", "Action|Comedy"],
        }
    )
    ratings = pd.DataFrame(
        {
            "user_id": [101, 101, 102, 102, 103],
            "movie_id": [1, 2, 2, 3, 1],
            "rating": [5.0, 2.0, 4.0, 4.0, 4.5],
            "timestamp": [100, 101, 102, 103, 104],
        }
    )
    return movies, ratings


def test_get_unique_genres(sample_data):
    movies, _ = sample_data
    genres = get_unique_genres(movies)
    assert genres == ["Action", "Adventure", "Comedy"]


def test_split_train_test_random(sample_data):
    _, ratings = sample_data
    train_df, test_df = split_train_test(ratings, test_size=0.4, random_state=42)
    assert len(train_df) + len(test_df) == len(ratings)
    assert len(test_df) == 2
    assert len(train_df) == 3


def test_build_user_genre_matrix_l1(sample_data):
    movies, ratings = sample_data
    # Filter threshold rating >= 3.0:
    # User 101: movie 1 (rating 5.0) -> Action=1, Adventure=1. (Movie 2 has rating 2.0, excluded)
    # L1 norm sums to 1.0, so Action=0.5, Adventure=0.5, Comedy=0.0
    matrix = build_user_genre_matrix(ratings, movies, min_rating_threshold=3.0, normalize="l1")
    assert matrix.shape == (3, 3)
    assert matrix.loc[101, "Action"] == pytest.approx(0.5)
    assert matrix.loc[101, "Adventure"] == pytest.approx(0.5)
    assert matrix.loc[101, "Comedy"] == pytest.approx(0.0)
    assert matrix.loc[101].sum() == pytest.approx(1.0)

