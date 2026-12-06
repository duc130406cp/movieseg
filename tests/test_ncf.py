import json

import joblib
import numpy as np
import pandas as pd

from src.ncf import NCFRecommender, run_ncf_pipeline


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


def test_run_ncf_pipeline_updates_metrics_per_user_and_significance(tmp_path):
    train, val = _toy_splits()
    test = pd.DataFrame(
        {
            "user_id": [1, 2, 3, 4],
            "movie_id": [40, 30, 10, 20],
            "rating": [5.0, 4.0, 5.0, 4.0],
        }
    )

    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    train.to_parquet(processed_dir / "train.parquet", index=False)
    val.to_parquet(processed_dir / "val.parquet", index=False)
    test.to_parquet(processed_dir / "test.parquet", index=False)

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "users.dat").write_text(
        "1::F::1::10::48067\n2::M::25::16::70072\n3::M::25::15::55117\n4::M::45::7::02460\n",
        encoding="latin-1",
    )
    (raw_dir / "movies.dat").write_text(
        "10::Movie 10 (1995)::Action\n20::Movie 20 (1995)::Comedy\n30::Movie 30 (1995)::Drama\n40::Movie 40 (1995)::Sci-Fi\n",
        encoding="latin-1",
    )

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    # Seed existing per_user_metrics with global_mf so significance.json compares ncf vs global_mf
    existing_pu = pd.DataFrame(
        [
            {"model": "global_mf", "seed": s, "user_id": u, "P@10": 0.1, "R@10": 0.5, "NDCG@10": 0.4}
            for s in (0, 1, 2)
            for u in (1, 2, 3, 4)
        ]
    )
    existing_pu.to_parquet(out_dir / "per_user_metrics.parquet", index=False)

    res = run_ncf_pipeline(
        data_dir=raw_dir,
        processed_dir=processed_dir,
        output_dir=out_dir,
        n_factors=8,
        hidden_layers=(16, 8),
        batch_size=4,
        max_epochs=2,
        patience=1,
        device="cpu",
    )

    assert "RMSE" in res and "NDCG@10" in res
    assert (out_dir / "ncf_model.joblib").exists()
    assert (out_dir / "ncf_timing.json").exists()

    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert "ncf" in metrics["models"]

    pu = pd.read_parquet(out_dir / "per_user_metrics.parquet")
    assert set(pu["model"].unique()) == {"global_mf", "ncf"}

    sig = json.loads((out_dir / "significance.json").read_text(encoding="utf-8"))
    assert "ncf" in sig["meta"]["models"]
    vs_mf_models = {r["model"] for r in sig["comparisons"]["vs_global_mf"]}
    assert "ncf" in vs_mf_models
