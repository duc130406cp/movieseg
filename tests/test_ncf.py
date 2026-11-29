import joblib
import numpy as np
import pandas as pd

from src.ncf import NCFRecommender


def _toy_splits():
    train = pd.DataFrame(
        {
            "user_id": [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4],
            "movie_id": [10, 20, 30, 10, 20, 40, 20, 30, 40, 10, 40],
            "rating": [5.0, 4.0, 2.0, 4.0, 5.0, 1.0, 3.0, 5.0, 4.0, 2.0, 5.0],
        }
    )
    val = pd.DataFrame(
        {
            "user_id": [1, 2, 3, 4],
            "movie_id": [40, 30, 10, 20],
            "rating": [4.0, 2.0, 3.0, 5.0],
        }
    )
    return train, val


def test_ncf_fit_predict_recommend_and_save(tmp_path):
    train, val = _toy_splits()
    model = NCFRecommender(
        n_factors=8,
        hidden_layers=(16, 8),
        batch_size=4,
        max_epochs=4,
        patience=2,
        random_state=0,
        device="cpu",
    ).fit(train, val_df=val)

    assert model.epochs_used >= 1
    assert len(model.history) >= 1

    pred_known = model.predict_one(1, 10)
    pred_unknown = model.predict_one(999, 999)
    assert 1.0 <= pred_known <= 5.0
    assert 1.0 <= pred_unknown <= 5.0

    preds = model.predict(val)
    assert preds.shape == (len(val),)
    assert np.all((preds >= 1.0) & (preds <= 5.0))

    recs = model.recommend(1, k=2, exclude_items={10, 20})
    assert len(recs) == 2
    assert 10 not in recs and 20 not in recs

    artifact = tmp_path / "ncf_model.joblib"
    model.save(artifact)
    loaded = NCFRecommender.load(artifact)
    assert loaded.predict_one(1, 10) == pred_known
    assert loaded.recommend(1, k=2, exclude_items={10, 20}) == recs
