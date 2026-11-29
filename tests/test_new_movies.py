import numpy as np
import pandas as pd
import pytest

from src import new_movies as nm
from src.recsys import compute_precision_recall_ndcg_at_k

GENRES = ["Action", "Comedy", "Drama", "Horror", "Romance"]


@pytest.fixture(scope="module")
def data():
    """Fake catalogue with a clear genre signal: each user loves one genre (old and new movies)."""
    rng = np.random.default_rng(1)
    titles, genres = [], []
    for i in range(100):
        year = 2000 if i >= 70 else 1990 + i % 10
        titles.append(f"Movie {i} (2000 edition) ({year})" if i == 3 else f"Movie {i} ({year})")
        genres.append(GENRES[i % 5])
    movies = pd.DataFrame({"movie_id": np.arange(1, 101), "title": titles, "genres": genres})
    rows = []
    for user in range(1, 151):
        taste = GENRES[user % 5]
        for movie in rng.choice(movies.movie_id, size=45, replace=False):
            liked = movies.loc[movies.movie_id == movie, "genres"].iloc[0] == taste
            rows.append((user, int(movie), float(rng.choice([4, 5]) if liked else rng.choice([1, 2]))))
    ratings = pd.DataFrame(rows, columns=["user_id", "movie_id", "rating"])
    order = rng.permutation(len(ratings))
    cut1, cut2 = int(0.7 * len(order)), int(0.8 * len(order))
    return dict(movies=movies, train=ratings.iloc[order[:cut1]], val=ratings.iloc[order[cut1:cut2]],
                test=ratings.iloc[order[cut2:]])


def test_new_movie_ids_use_title_year(data):
    ids = nm.new_movie_ids(data["movies"])
    assert ids == list(range(71, 101))          # "Movie 3 (2000 edition) (1993)" is not new
    real = pd.DataFrame({"movie_id": [1, 2, 3], "title": ["Fantasia 2000 (1999)", "X-Men (2000)", "A (1995)"]})
    assert nm.new_movie_ids(real) == [2]


def test_reduced_train_has_no_new_movie_rating(data):
    new_ids = nm.new_movie_ids(data["movies"])
    reduced = nm.reduced_train(data["train"], new_ids)
    assert not reduced["movie_id"].isin(new_ids).any()
    assert len(reduced) == (~data["train"]["movie_id"].isin(new_ids)).sum()
    prof = nm.Profiles(reduced, data["movies"], seed=0, k=5)
    # profiles are built from the reduced train only: identical to building them from train minus new movies
    pd.testing.assert_frame_equal(
        prof.user, nm.build_user_genre_matrix(data["train"][data["train"].movie_id <= 70], data["movies"], normalize="l1"))


def test_candidates_only_new_and_exclude_train_val(data):
    new_ids = nm.new_movie_ids(data["movies"])
    reduced = nm.reduced_train(data["train"], new_ids)
    profiles = {0: nm.Profiles(reduced, data["movies"], seed=0, k=5)}
    users = sorted(data["test"]["user_id"].unique())[:40]
    for split in ("test", "val"):
        exclude = nm.exclusions(data["train"], data["val"], new_ids, split)
        seen = pd.concat([data["train"], data["val"]] if split == "test" else [data["train"]])
        for seed, method, user, recs in nm.iter_recommendations(profiles, data["movies"], new_ids, users, exclude):
            assert len(recs) == nm.K and set(recs) <= set(new_ids)
            rated = set(seen.loc[seen.user_id == user, "movie_id"]) & set(new_ids)
            assert not set(recs) & rated
            assert exclude.get(user, set()) == rated


def test_cluster_profile_is_mean_of_member_profiles(data):
    prof = nm.Profiles(nm.reduced_train(data["train"], nm.new_movie_ids(data["movies"])), data["movies"], seed=1, k=5)
    for cluster in prof.labels.unique():
        members = prof.labels.index[prof.labels == cluster]
        np.testing.assert_allclose(prof.cluster.loc[cluster].to_numpy(), prof.user.loc[members].mean().to_numpy())
    users = list(prof.labels.index[:5])
    np.testing.assert_allclose(prof.for_users(users, "cluster_profile"), prof.cluster.loc[prof.labels[users]].to_numpy())
    np.testing.assert_allclose(prof.global_, prof.user.mean().to_numpy())


def test_genre_signal_beats_random_and_metrics_match_recsys(data):
    new_ids = nm.new_movie_ids(data["movies"])
    reduced = nm.reduced_train(data["train"], new_ids)
    profiles = {s: nm.Profiles(reduced, data["movies"], seed=s, k=5) for s in (0, 1)}
    truth = nm.rated_sets(data["test"], set(new_ids), nm.LIKE_THRESHOLD)
    exclude = nm.exclusions(data["train"], data["val"], new_ids, "test")
    per_user, coverage = nm.run_split(profiles, data["movies"], new_ids, truth, exclude, "test")
    ndcg = per_user.groupby("method")["NDCG@10"].mean()
    assert ndcg["random"] < 0.5 * ndcg["cluster_profile"] and ndcg["random"] < 0.5 * ndcg["personal_profile"]
    assert set(coverage["coverage"]) <= set(np.arange(0, len(new_ids) + 1) / len(new_ids))
    # per-user metrics = recsys definitions
    recs = {u: r for s, m, u, r in nm.iter_recommendations({0: profiles[0]}, data["movies"], new_ids,
                                                           sorted(truth), exclude) if m == "personal_profile"}
    ref = compute_precision_recall_ndcg_at_k(recs, truth, k=nm.K)
    sub = per_user[(per_user.method == "personal_profile") & (per_user.seed == 0)]
    assert sub["NDCG@10"].mean() == pytest.approx(ref["ndcg@10"])
    assert sub["P@10"].mean() == pytest.approx(ref["precision@10"])


def test_tiebreak_same_across_methods_and_random_is_tiebreak():
    order = nm.tiebreak_order(2, 17, 6)
    items = np.arange(10, 16)
    assert nm.rank_new_movies(np.zeros(6), items, set(), order, k=6) == [int(items[j]) for j in np.argsort(order)]
    np.testing.assert_array_equal(order, nm.tiebreak_order(2, 17, 6))
    assert not np.array_equal(order, nm.tiebreak_order(3, 17, 6))
