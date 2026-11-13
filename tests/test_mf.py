import numpy as np
import pandas as pd
import pytest
from src.mf import ClusterAwareMF, MatrixFactorization
from src.recsys import (
    BaselineModel,
    compute_catalog_coverage,
    compute_mae,
    compute_precision_recall_ndcg_at_k,
    compute_rmse,
)


@pytest.fixture
def synthetic_ratings():
    rng = np.random.default_rng(42)
    users = np.repeat(np.arange(1, 11), 10)
    items = np.tile(np.arange(101, 111), 10)
    ratings = rng.choice([1.0, 2.0, 3.0, 4.0, 5.0], size=len(users))
    return pd.DataFrame({"user_id": users, "movie_id": items, "rating": ratings})


def test_recsys_metrics():
    actual = np.array([3.0, 4.0, 5.0])
    predicted = np.array([3.0, 3.5, 4.0])
    rmse = compute_rmse(actual, predicted)
    mae = compute_mae(actual, predicted)
    assert rmse == pytest.approx(0.645497, abs=1e-3)
    assert mae == pytest.approx(0.5, abs=1e-3)

    recs = {1: [10, 20, 30]}
    truth = {1: {10, 30}}
    metrics = compute_precision_recall_ndcg_at_k(recs, truth, k=2)
    assert metrics["precision@2"] == 0.5
    assert metrics["recall@2"] == 0.5

    cov = compute_catalog_coverage(recs, {10, 20, 30, 40}, k=2)
    assert cov == 0.5


def test_baseline_model(synthetic_ratings):
    model = BaselineModel().fit(synthetic_ratings)
    preds = model.predict(synthetic_ratings.head(5))
    assert len(preds) == 5
    assert all(1.0 <= p <= 5.0 for p in preds)

    recs = model.recommend(user_id=1, k=3)
    assert len(recs) == 3


def test_matrix_factorization(synthetic_ratings):
    mf = MatrixFactorization(n_factors=5, n_epochs=5, lr=0.01, reg=0.02, random_state=42)
    mf.fit(synthetic_ratings)
    preds = mf.predict(synthetic_ratings.head(5))
    assert len(preds) == 5
    assert all(1.0 <= p <= 5.0 for p in preds)

    recs = mf.recommend(user_id=1, k=4)
    assert len(recs) == 4

    embeddings_df = mf.get_user_embeddings_df()
    assert embeddings_df.shape == (10, 5)


def test_cluster_aware_mf(synthetic_ratings):
    user_clusters = pd.Series([0] * 5 + [1] * 5, index=np.arange(1, 11))
    cluster_mf = ClusterAwareMF.train_cluster_models(
        synthetic_ratings,
        user_clusters=user_clusters,
        n_factors=4,
        n_epochs=3,
        random_state=42,
    )
    preds = cluster_mf.predict(synthetic_ratings.head(5))
    assert len(preds) == 5
    assert all(1.0 <= p <= 5.0 for p in preds)

