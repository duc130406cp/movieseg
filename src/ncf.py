import argparse
import copy
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.preprocessing import load_raw_movielens_metadata
from src.recsys import evaluate
from src.significance import write_significance

MODEL_SEEDS = (0, 1, 2)


def resolve_device(device: Optional[str] = None) -> torch.device:
    if device is None or device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    selected = torch.device(device)
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; use --device auto or cpu.")
    return selected


class RatingsDataset(Dataset):
    """Map IDs using training vocabulary; index 0 is reserved for unknown IDs."""

    def __init__(
        self,
        ratings: pd.DataFrame,
        user_to_idx: Dict[int, int],
        item_to_idx: Dict[int, int],
    ):
        self.users = torch.tensor(
            ratings["user_id"].map(user_to_idx).fillna(0).to_numpy(dtype="int64"),
            dtype=torch.long,
        )
        self.items = torch.tensor(
            ratings["movie_id"].map(item_to_idx).fillna(0).to_numpy(dtype="int64"),
            dtype=torch.long,
        )
        self.ratings = torch.tensor(ratings["rating"].to_numpy(dtype="float32"))

    def __len__(self) -> int:
        return len(self.ratings)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.users[index], self.items[index], self.ratings[index]


@dataclass
class NCFData:
    train: DataLoader
    val: DataLoader
    test: DataLoader
    user_to_idx: Dict[int, int]
    item_to_idx: Dict[int, int]


def create_dataloaders(
    processed_dir: Path = Path("data/processed"),
    batch_size: int = 1024,
    random_state: int = 42,
    num_workers: int = 0,
    device: Optional[str] = None,
) -> NCFData:
    frames = {
        name: pd.read_parquet(Path(processed_dir) / f"{name}.parquet")
        for name in ("train", "val", "test")
    }
    if frames["train"].empty:
        raise ValueError("NCF requires a nonempty training split.")
    user_to_idx = {
        int(uid): index for index, uid in enumerate(sorted(frames["train"].user_id.unique()), start=1)
    }
    item_to_idx = {
        int(mid): index for index, mid in enumerate(sorted(frames["train"].movie_id.unique()), start=1)
    }
    generator = torch.Generator().manual_seed(random_state)
    pin_memory = resolve_device(device).type == "cuda"
    loaders = {
        name: DataLoader(
            RatingsDataset(frame, user_to_idx, item_to_idx),
            batch_size=batch_size,
            shuffle=name == "train",
            generator=generator if name == "train" else None,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        for name, frame in frames.items()
    }
    return NCFData(loaders["train"], loaders["val"], loaders["test"], user_to_idx, item_to_idx)


class NCF(nn.Module):
    """User/movie embeddings followed by an MLP for explicit rating regression."""

    def __init__(
        self,
        n_users: int,
        n_items: int,
        n_factors: int = 32,
        hidden_layers: Sequence[int] = (128, 64),
        dropout: float = 0.2,
    ):
        super().__init__()
        if n_users < 1 or n_items < 1 or n_factors < 1:
            raise ValueError("Embedding dimensions must be positive.")
        if len(hidden_layers) not in (2, 3) or any(width < 1 for width in hidden_layers):
            raise ValueError("Use two or three positive hidden layer widths.")
        self.user_embedding = nn.Embedding(n_users + 1, n_factors, padding_idx=0)
        self.item_embedding = nn.Embedding(n_items + 1, n_factors, padding_idx=0)
        layers = []
        input_size = 2 * n_factors
        for width in hidden_layers:
            layers.extend([nn.Linear(input_size, width), nn.ReLU(), nn.Dropout(dropout)])
            input_size = width
        layers.append(nn.Linear(input_size, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        features = torch.cat([self.user_embedding(users), self.item_embedding(items)], dim=-1)
        return self.mlp(features).squeeze(-1)


class NCFRecommender:
    def __init__(
        self,
        n_factors: int = 32,
        hidden_layers: Sequence[int] = (128, 64),
        dropout: float = 0.2,
        lr: float = 0.001,
        weight_decay: float = 0.0001,
        batch_size: int = 4096,
        max_epochs: int = 25,
        patience: int = 3,
        random_state: int = 0,
        device: Optional[str] = "auto",
    ):
        self.n_factors = n_factors
        self.hidden_layers = tuple(hidden_layers)
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.random_state = random_state
        self.device_pref = device

        self.user_to_idx: Dict[int, int] = {}
        self.item_to_idx: Dict[int, int] = {}
        self.all_items: List[int] = []
        self.model: Optional[NCF] = None
        self.epochs_used: int = 0
        self.history: List[Dict[str, float]] = []
        self._all_item_indices: Optional[torch.Tensor] = None

    def _eval_rmse_tensors(
        self,
        model: NCF,
        users: torch.Tensor,
        items: torch.Tensor,
        ratings: torch.Tensor,
    ) -> float:
        model.eval()
        sq_err = 0.0
        n_total = len(ratings)
        with torch.no_grad():
            for start in range(0, n_total, self.batch_size):
                end = start + self.batch_size
                preds = torch.clamp(model(users[start:end], items[start:end]), 1.0, 5.0)
                sq_err += float(torch.sum((preds - ratings[start:end]) ** 2).item())
        return float(np.sqrt(sq_err / n_total)) if n_total else 0.0

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: Optional[pd.DataFrame] = None,
    ) -> "NCFRecommender":
        if train_df.empty:
            raise ValueError("NCFRecommender requires a nonempty training split.")

        device = resolve_device(self.device_pref)
        torch.manual_seed(self.random_state)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(self.random_state)

        unique_users = sorted(int(u) for u in train_df["user_id"].unique())
        unique_items = sorted(int(m) for m in train_df["movie_id"].unique())
        self.user_to_idx = {uid: idx for idx, uid in enumerate(unique_users, start=1)}
        self.item_to_idx = {mid: idx for idx, mid in enumerate(unique_items, start=1)}
        self.all_items = unique_items

        train_ds = RatingsDataset(train_df, self.user_to_idx, self.item_to_idx)
        train_u = train_ds.users.to(device)
        train_i = train_ds.items.to(device)
        train_r = train_ds.ratings.to(device)
        n_train = len(train_r)

        has_val = val_df is not None and not val_df.empty
        if has_val:
            val_ds = RatingsDataset(val_df, self.user_to_idx, self.item_to_idx)
            val_u = val_ds.users.to(device)
            val_i = val_ds.items.to(device)
            val_r = val_ds.ratings.to(device)

        model = NCF(
            len(self.user_to_idx),
            len(self.item_to_idx),
            n_factors=self.n_factors,
            hidden_layers=self.hidden_layers,
            dropout=self.dropout,
        ).to(device)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        generator = torch.Generator(device="cpu").manual_seed(self.random_state)

        best_val_rmse = float("inf")
        best_state: Optional[Dict[str, torch.Tensor]] = None
        best_epoch = 0
        bad_epochs = 0
        self.history = []

        for epoch in range(1, self.max_epochs + 1):
            model.train()
            perm = torch.randperm(n_train, generator=generator).to(device)
            sq_err = 0.0
            for start in range(0, n_train, self.batch_size):
                idx = perm[start : start + self.batch_size]
                optimizer.zero_grad()
                preds = model(train_u[idx], train_i[idx])
                loss = nn.functional.mse_loss(preds, train_r[idx])
                loss.backward()
                optimizer.step()
                sq_err += float(loss.item()) * len(idx)

            record: Dict[str, float] = {
                "epoch": float(epoch),
                "train_rmse": float(np.sqrt(sq_err / n_train)),
            }
            self.epochs_used = epoch

            if has_val:
                val_rmse = self._eval_rmse_tensors(model, val_u, val_i, val_r)
                record["val_rmse"] = val_rmse
                if val_rmse < best_val_rmse - 1e-4:
                    best_val_rmse = val_rmse
                    best_epoch = epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    bad_epochs = 0
                else:
                    bad_epochs += 1
            self.history.append(record)

            if has_val and bad_epochs >= self.patience:
                break

        if best_state is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            self.epochs_used = best_epoch

        self.model = model
        self.model.eval()
        self._all_item_indices = torch.arange(
            1, len(self.all_items) + 1, dtype=torch.long, device=device
        )
        return self

    def _model_device(self) -> torch.device:
        if self.model is None:
            return torch.device("cpu")
        return next(self.model.parameters()).device

    def to_cpu(self) -> "NCFRecommender":
        if self.model is not None:
            self.model = self.model.to("cpu")
            self.model.eval()
        if self._all_item_indices is not None:
            self._all_item_indices = self._all_item_indices.to("cpu")
        return self

    def save(self, path: Path) -> Path:
        if self.model is None:
            raise RuntimeError("NCFRecommender must be fitted before saving.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "ncf_v1",
            "config": {
                "n_factors": self.n_factors,
                "hidden_layers": list(self.hidden_layers),
                "dropout": self.dropout,
                "lr": self.lr,
                "weight_decay": self.weight_decay,
                "batch_size": self.batch_size,
                "max_epochs": self.max_epochs,
                "patience": self.patience,
                "random_state": self.random_state,
            },
            "epochs_used": self.epochs_used,
            "user_to_idx": self.user_to_idx,
            "item_to_idx": self.item_to_idx,
            "all_items": self.all_items,
            "state_dict": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
        }
        joblib.dump(payload, path)
        return path

    @classmethod
    def load(cls, path: Path) -> "NCFRecommender":
        payload = joblib.load(Path(path))
        if isinstance(payload, cls):
            return payload.to_cpu()
        cfg = payload["config"]
        rec = cls(
            n_factors=cfg["n_factors"],
            hidden_layers=tuple(cfg["hidden_layers"]),
            dropout=cfg["dropout"],
            lr=cfg["lr"],
            weight_decay=cfg["weight_decay"],
            batch_size=cfg["batch_size"],
            max_epochs=cfg["max_epochs"],
            patience=cfg["patience"],
            random_state=cfg["random_state"],
            device="cpu",
        )
        rec.epochs_used = int(payload.get("epochs_used", 0))
        rec.user_to_idx = payload["user_to_idx"]
        rec.item_to_idx = payload["item_to_idx"]
        rec.all_items = payload["all_items"]
        model = NCF(
            len(rec.user_to_idx),
            len(rec.item_to_idx),
            n_factors=rec.n_factors,
            hidden_layers=rec.hidden_layers,
            dropout=rec.dropout,
        )
        model.load_state_dict(payload["state_dict"])
        model.eval()
        rec.model = model
        rec._all_item_indices = torch.arange(1, len(rec.all_items) + 1, dtype=torch.long)
        return rec

    def predict_one(self, user_id: int, movie_id: int) -> float:
        if self.model is None:
            raise RuntimeError("NCFRecommender must be fitted before prediction.")
        device = self._model_device()
        u_idx = self.user_to_idx.get(int(user_id), 0)
        i_idx = self.item_to_idx.get(int(movie_id), 0)
        with torch.no_grad():
            pred = self.model(
                torch.tensor([u_idx], dtype=torch.long, device=device),
                torch.tensor([i_idx], dtype=torch.long, device=device),
            )
            return float(torch.clamp(pred, 1.0, 5.0).item())

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("NCFRecommender must be fitted before prediction.")
        if df.empty:
            return np.array([], dtype=float)
        device = self._model_device()
        u_arr = df["user_id"].map(self.user_to_idx).fillna(0).to_numpy(dtype="int64")
        i_arr = df["movie_id"].map(self.item_to_idx).fillna(0).to_numpy(dtype="int64")
        preds: List[np.ndarray] = []
        self.model.eval()
        with torch.no_grad():
            for start in range(0, len(df), self.batch_size):
                end = start + self.batch_size
                u_t = torch.tensor(u_arr[start:end], dtype=torch.long, device=device)
                i_t = torch.tensor(i_arr[start:end], dtype=torch.long, device=device)
                batch_pred = torch.clamp(self.model(u_t, i_t), 1.0, 5.0).cpu().numpy()
                preds.append(batch_pred)
        return np.concatenate(preds).astype(float)

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        exclude_items: Optional[Set[int]] = None,
    ) -> List[int]:
        if self.model is None:
            raise RuntimeError("NCFRecommender must be fitted before recommending.")
        if k <= 0 or not self.all_items:
            return []
        device = self._model_device()
        exclude = exclude_items or set()
        u_idx = self.user_to_idx.get(int(user_id), 0)
        if self._all_item_indices is None or self._all_item_indices.device != device:
            self._all_item_indices = torch.arange(
                1, len(self.all_items) + 1, dtype=torch.long, device=device
            )

        self.model.eval()
        with torch.no_grad():
            u_tensor = torch.full_like(self._all_item_indices, u_idx)
            scores = self.model(u_tensor, self._all_item_indices).cpu().numpy()

        if exclude:
            for mid in exclude:
                idx = self.item_to_idx.get(int(mid))
                if idx is not None:
                    scores[idx - 1] = -np.inf

        n_valid = int(np.sum(np.isfinite(scores)))
        top_k = min(k, n_valid)
        if top_k <= 0:
            return []
        top_indices = np.argpartition(scores, -top_k)[-top_k:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]
        return [int(self.all_items[idx]) for idx in top_indices]


def _aggregate_runs(runs: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    out = {}
    for metric in runs[0]:
        vals = np.array([r[metric] for r in runs], dtype=float)
        same = bool(np.all(vals == vals[0]))
        out[metric] = {
            "mean": float(vals[0] if same else np.mean(vals)),
            "std": 0.0 if same else float(np.std(vals, ddof=1)),
        }
    return out


def run_ncf_pipeline(
    data_dir: Path = Path("data/raw/ml-1m"),
    processed_dir: Path = Path("data/processed"),
    output_dir: Path = Path("models/artifacts"),
    n_factors: int = 32,
    hidden_layers: Sequence[int] = (128, 64),
    dropout: float = 0.2,
    lr: float = 0.001,
    weight_decay: float = 0.0001,
    batch_size: int = 4096,
    max_epochs: int = 25,
    patience: int = 3,
    device: str = "auto",
) -> Dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    processed_dir = Path(processed_dir)
    train = pd.read_parquet(processed_dir / "train.parquet")
    val = pd.read_parquet(processed_dir / "val.parquet")
    test = pd.read_parquet(processed_dir / "test.parquet")
    _, movies = load_raw_movielens_metadata(Path(data_dir))
    movie_genres = {
        int(row.movie_id): set(row.genres.split("|")) - {""}
        for row in movies[["movie_id", "genres"]].itertuples(index=False)
    }
    eval_exclusions = pd.concat([train, val], ignore_index=True)
    n_eval_users = int(test.loc[test["rating"] >= 4, "user_id"].nunique())

    runs: List[Dict[str, float]] = []
    per_user_frames: List[pd.DataFrame] = []
    seed_timings: List[Dict[str, Any]] = []
    saved_model: Optional[NCFRecommender] = None

    for seed in MODEL_SEEDS:
        t0 = perf_counter()
        model = NCFRecommender(
            n_factors=n_factors,
            hidden_layers=hidden_layers,
            dropout=dropout,
            lr=lr,
            weight_decay=weight_decay,
            batch_size=batch_size,
            max_epochs=max_epochs,
            patience=patience,
            random_state=seed,
            device=device,
        ).fit(train, val_df=val)
        fit_s = perf_counter() - t0

        t1 = perf_counter()
        res, pu = evaluate(
            model,
            eval_exclusions,
            test,
            k=10,
            popularity_train=train,
            movie_genres=movie_genres,
            return_per_user=True,
        )
        eval_s = perf_counter() - t1
        runs.append(res)
        pu = pu.copy()
        pu["model"] = "ncf"
        pu["seed"] = seed
        per_user_frames.append(pu)
        seed_timings.append(
            {
                "seed": seed,
                "epochs_used": model.epochs_used,
                "fit_seconds": round(fit_s, 2),
                "eval_seconds": round(eval_s, 2),
            }
        )
        if seed == MODEL_SEEDS[0]:
            saved_model = copy.deepcopy(model).to_cpu()

    if saved_model is not None:
        saved_model.save(output_dir / "ncf_model.joblib")

    metrics_path = output_dir / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    else:
        metrics = {
            "meta": {
                "split_seed": 42,
                "model_seeds": list(MODEL_SEEDS),
                "k": 10,
                "n_eval_users": n_eval_users,
            },
            "models": {},
        }
    metrics["models"]["ncf"] = _aggregate_runs(runs)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    pu_path = output_dir / "per_user_metrics.parquet"
    ncf_pu = pd.concat(per_user_frames, ignore_index=True)
    if pu_path.exists():
        existing_pu = pd.read_parquet(pu_path)
        existing_pu = existing_pu[existing_pu["model"] != "ncf"]
        combined_pu = pd.concat([existing_pu, ncf_pu], ignore_index=True)
    else:
        combined_pu = ncf_pu
    combined_pu.to_parquet(pu_path, index=False)

    sig_path = output_dir / "significance.json"
    if sig_path.exists() or any(m in set(combined_pu["model"]) for m in ("most_popular", "global_mf")):
        extra_meta: Dict[str, Any] = {
            "split": "test",
            "exclusion": "train + val",
            "popularity": "train",
            "deterministic_models_repeated_per_seed": ["itemcf", "most_popular"],
        }
        if sig_path.exists():
            prev_meta = json.loads(sig_path.read_text(encoding="utf-8")).get("meta", {})
            for key in ("split", "exclusion", "popularity", "deterministic_models_repeated_per_seed"):
                if key in prev_meta:
                    extra_meta[key] = prev_meta[key]
        write_significance(combined_pu, sig_path, extra_meta=extra_meta)

    timing_payload = {
        "device": str(resolve_device(device)),
        "n_factors": n_factors,
        "hidden_layers": list(hidden_layers),
        "dropout": dropout,
        "lr": lr,
        "weight_decay": weight_decay,
        "batch_size": batch_size,
        "max_epochs": max_epochs,
        "patience": patience,
        "seeds": seed_timings,
    }
    (output_dir / "ncf_timing.json").write_text(
        json.dumps(timing_payload, indent=2), encoding="utf-8"
    )
    return metrics["models"]["ncf"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or smoke-test NCF.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/ml-1m"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("models/artifacts"))
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--n-factors", type=int, choices=(32, 64), default=32)
    parser.add_argument("--max-epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()

    if args.train:
        result = run_ncf_pipeline(
            data_dir=args.data_dir,
            processed_dir=args.processed_dir,
            output_dir=args.out,
            n_factors=args.n_factors,
            batch_size=args.batch_size,
            max_epochs=args.max_epochs,
            patience=args.patience,
            device=args.device,
        )
        print(json.dumps(result, indent=2))
        return

    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    data = create_dataloaders(
        args.processed_dir, args.batch_size, args.seed, device=str(device)
    )
    model = NCF(len(data.user_to_idx), len(data.item_to_idx), args.n_factors).to(device)
    summary = {
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "n_users_train": len(data.user_to_idx),
        "n_items_train": len(data.item_to_idx),
        "split_sizes": {name: len(getattr(data, name).dataset) for name in ("train", "val", "test")},
        "n_factors": args.n_factors,
        "n_parameters": sum(parameter.numel() for parameter in model.parameters()),
    }
    if args.smoke_test:
        users, items, ratings = (tensor.to(device, non_blocking=True) for tensor in next(iter(data.train)))
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)
        optimizer.zero_grad()
        loss = nn.functional.mse_loss(model(users, items), ratings)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite loss in NCF smoke test.")
        loss.backward()
        optimizer.step()
        summary["one_batch_mse"] = loss.item()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
