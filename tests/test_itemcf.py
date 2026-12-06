import numpy as np
import pandas as pd
from src.itemcf import ItemBasedCF
from src.recsys import evaluate
from src.train import fit_and_evaluate_itemcf


def test_item_cf_basic_fit_and_predict():
    data = pd.DataFrame(
        [
            (1, 10, 5.0),
            (1, 20, 4.0),
            (1, 30, 1.0),
            (2, 10, 5.0),
            (2, 20, 5.0),
            (2, 40, 2.0),
            (3, 20, 4.0),
            (3, 30, 2.0),
            (3, 40, 1.0),
            (4, 10, 4.0),
            (4, 30, 2.0),
        ],
        columns=["user_id", "movie_id", "rating"],
    )

    model = ItemBasedCF(k_neighbors=5, min_common_users=1)
    model.fit(data)

    assert len(model.all_items) == 4
    pred = model.predict_one(1, 40)
    assert 1.0 <= pred <= 5.0

    preds = model.predict(pd.DataFrame({"user_id": [1, 2], "movie_id": [40, 30]}))
    assert len(preds) == 2
    assert all(1.0 <= p <= 5.0 for p in preds)


def test_item_cf_recommend_and_exclude():
    data = pd.DataFrame(
        [
            (1, 10, 5.0),
            (1, 20, 5.0),
            (2, 10, 5.0),
            (2, 30, 4.0),
            (3, 20, 4.0),
            (3, 30, 5.0),
            (4, 10, 4.0),
            (4, 40, 5.0),
        ],
        columns=["user_id", "movie_id", "rating"],
    )

    model = ItemBasedCF(k_neighbors=5, min_common_users=1).fit(data)
    recs = model.recommend(user_id=1, k=2, exclude_items={10, 20})

    assert len(recs) <= 2
    assert 10 not in recs
    assert 20 not in recs


def test_item_cf_cold_start():
    data = pd.DataFrame(
        [
            (1, 10, 4.0),
            (2, 20, 5.0),
        ],
        columns=["user_id", "movie_id", "rating"],
    )
    model = ItemBasedCF().fit(data)

    pred_unseen_user = model.predict_one(999, 10)
    assert pred_unseen_user == 4.0

    pred_unseen_movie = model.predict_one(1, 999)
    assert pred_unseen_movie == 4.0

    recs_unseen_user = model.recommend(user_id=999, k=2)
    assert len(recs_unseen_user) == 2


def test_item_cf_evaluation_compatibility():
    train = pd.DataFrame(
        [
            (1, 1, 5.0),
            (1, 2, 4.0),
            (2, 1, 5.0),
            (2, 3, 4.0),
            (3, 2, 4.0),
            (3, 3, 5.0),
        ],
        columns=["user_id", "movie_id", "rating"],
    )
    test = pd.DataFrame(
        [
            (1, 3, 5.0),
            (2, 2, 4.0),
            (3, 1, 4.0),
        ],
        columns=["user_id", "movie_id", "rating"],
    )

    model = ItemBasedCF(k_neighbors=2, min_common_users=1).fit(train)
    metrics = evaluate(
        model=model,
        train=train,
        test=test,
        k=2,
        movie_genres={1: {"Action"}, 2: {"Comedy"}, 3: {"Action"}},
    )

    assert "RMSE" in metrics
    assert "MAE" in metrics
    assert "P@2" in metrics
    assert "R@2" in metrics
    assert "NDCG@2" in metrics


def test_fit_and_evaluate_itemcf_timing_and_per_user():
    train = pd.DataFrame(
        [
            (1, 1, 5.0),
            (1, 2, 4.0),
            (2, 1, 5.0),
            (2, 3, 4.0),
            (3, 2, 4.0),
            (3, 3, 5.0),
        ],
        columns=["user_id", "movie_id", "rating"],
    )
    test = pd.DataFrame(
        [
            (1, 3, 5.0),
            (2, 2, 4.0),
            (3, 1, 4.0),
        ],
        columns=["user_id", "movie_id", "rating"],
    )
    genres = {1: {"Action"}, 2: {"Comedy"}, 3: {"Action"}}

    model, metrics, timing, per_user = fit_and_evaluate_itemcf(
        train=train,
        exclusions=train,
        test=test,
        movie_genres=genres,
        return_per_user=True,
    )

    assert isinstance(model, ItemBasedCF)
    assert "RMSE" in metrics and "NDCG@10" in metrics
    assert timing["deterministic"] is True
    assert timing["fit_count"] == 1
    assert timing["evaluation_count"] == 1
    assert timing["fit_seconds"] >= 0.0
    assert timing["evaluation_seconds"] >= 0.0
    assert timing["model_seeds"] == [0, 1, 2]
    assert len(per_user) == 3
