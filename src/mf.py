import json
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
import pandas as pd

try:
    from numba import njit

    NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on environment
    NUMBA_AVAILABLE = False


def _sgd_epoch_python(
    u_indices: np.ndarray,
    i_indices: np.ndarray,
    ratings: np.ndarray,
    order: np.ndarray,
    mu: float,
    user_bias: np.ndarray,
    item_bias: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    lr: float,
    reg: float,
) -> float:
    """One SGD epoch (original pure-Python loop). Updates arrays in place, returns sum of squared errors."""
    total_loss = 0.0
    for idx in order:
        u = u_indices[idx]
        i = i_indices[idx]
        r = ratings[idx]

        pred = mu + user_bias[u] + item_bias[i] + float(np.dot(P[u], Q[i]))
        err = r - pred
        total_loss += err**2

        user_bias[u] += lr * (err - reg * user_bias[u])
        item_bias[i] += lr * (err - reg * item_bias[i])

        p_u_old = P[u].copy()
        P[u] += lr * (err * Q[i] - reg * P[u])
        Q[i] += lr * (err * p_u_old - reg * Q[i])
    return float(total_loss)


if NUMBA_AVAILABLE:

    @njit(cache=False, nogil=True)
    def _sgd_epoch_numba(u_indices, i_indices, ratings, order, mu, user_bias, item_bias, P, Q, lr, reg):
        """Same update rule and visiting order as _sgd_epoch_python, compiled with numba."""
        n_factors = P.shape[1]
        total_loss = 0.0
        for t in range(order.shape[0]):
            idx = order[t]
            u = u_indices[idx]
            i = i_indices[idx]

            dot = 0.0
            for f in range(n_factors):
                dot += P[u, f] * Q[i, f]
            pred = mu + user_bias[u] + item_bias[i] + dot
            err = ratings[idx] - pred
            total_loss += err * err

            user_bias[u] += lr * (err - reg * user_bias[u])
            item_bias[i] += lr * (err - reg * item_bias[i])

            for f in range(n_factors):
                p_uf = P[u, f]  # old value of p_u, used for the q_i update
                q_if = Q[i, f]
                P[u, f] = p_uf + lr * (err * q_if - reg * p_uf)
                Q[i, f] = q_if + lr * (err * p_uf - reg * q_if)
        return total_loss


class MatrixFactorization:
    def __init__(
        self,
        n_factors: int = 20,
        n_epochs: int = 15,
        lr: float = 0.005,
        reg: float = 0.02,
        random_state: int = 42,
        use_numba: bool = True,
    ):
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr = lr
        self.reg = reg
        self.random_state = random_state
        self.use_numba = use_numba
        self.epochs_used: int = 0
        self.history: List[Dict[str, float]] = []

        self.mu: float = 0.0
        self.user_bias: np.ndarray = np.array([])
        self.item_bias: np.ndarray = np.array([])
        self.P: np.ndarray = np.array([])  # User factors (n_users x n_factors)
        self.Q: np.ndarray = np.array([])  # Item factors (n_items x n_factors)

        self.user_to_idx: Dict[int, int] = {}
        self.idx_to_user: Dict[int, int] = {}
        self.item_to_idx: Dict[int, int] = {}
        self.idx_to_item: Dict[int, int] = {}
        self.all_items: List[int] = []

    def _epoch_fn(self):
        if getattr(self, "use_numba", False):
            if NUMBA_AVAILABLE:
                return _sgd_epoch_numba
            warnings.warn("numba is not installed; falling back to the pure-Python SGD loop.")
        return _sgd_epoch_python

    def _val_rmse(self, u_val: np.ndarray, i_val: np.ndarray, r_val: np.ndarray) -> float:
        """Vectorized RMSE matching predict_one (unknown user/item -> bias-only fallback, clip 1..5)."""
        known_u = u_val >= 0
        known_i = i_val >= 0
        u_safe = np.where(known_u, u_val, 0)
        i_safe = np.where(known_i, i_val, 0)
        bu = np.where(known_u, self.user_bias[u_safe], 0.0)
        bi = np.where(known_i, self.item_bias[i_safe], 0.0)
        dot = np.einsum("ij,ij->i", self.P[u_safe].astype(np.float64), self.Q[i_safe].astype(np.float64))
        pred = self.mu + bu + bi + np.where(known_u & known_i, dot, 0.0)
        pred = np.clip(pred, 1.0, 5.0)
        return float(np.sqrt(np.mean((r_val - pred) ** 2)))

    def fit(
        self,
        train_df: pd.DataFrame,
        verbose: bool = False,
        val_df: Optional[pd.DataFrame] = None,
        patience: int = 3,
        max_epochs: Optional[int] = None,
    ) -> "MatrixFactorization":
        """Fit with SGD.

        Without ``val_df`` it runs exactly ``n_epochs`` epochs (original behaviour).
        With ``val_df`` it runs up to ``max_epochs`` (default ``n_epochs``) epochs, stops after
        ``patience`` epochs without val-RMSE improvement and restores the best epoch's weights;
        ``epochs_used`` is that best epoch (1-based). ``val_df`` is only used for monitoring.
        """
        rng = np.random.default_rng(self.random_state)

        unique_users = sorted(train_df["user_id"].unique())
        unique_items = sorted(train_df["movie_id"].unique())

        self.user_to_idx = {uid: idx for idx, uid in enumerate(unique_users)}
        self.idx_to_user = {idx: uid for idx, uid in enumerate(unique_users)}
        self.item_to_idx = {iid: idx for idx, iid in enumerate(unique_items)}
        self.idx_to_item = {idx: iid for idx, iid in enumerate(unique_items)}
        self.all_items = unique_items

        n_users = len(unique_users)
        n_items = len(unique_items)

        self.mu = float(train_df["rating"].mean())
        self.user_bias = np.zeros(n_users, dtype=np.float32)
        self.item_bias = np.zeros(n_items, dtype=np.float32)

        # Initialize latent vectors with standard normal distribution scaled
        self.P = rng.normal(0, 0.1, (n_users, self.n_factors)).astype(np.float32)
        self.Q = rng.normal(0, 0.1, (n_items, self.n_factors)).astype(np.float32)

        u_indices = np.array([self.user_to_idx[u] for u in train_df["user_id"]], dtype=np.int32)
        i_indices = np.array([self.item_to_idx[i] for i in train_df["movie_id"]], dtype=np.int32)
        ratings = np.array(train_df["rating"], dtype=np.float32)

        n_samples = len(ratings)
        indices = np.arange(n_samples)
        epoch_fn = self._epoch_fn()

        use_val = val_df is not None
        total_epochs = (max_epochs or self.n_epochs) if use_val else self.n_epochs
        if use_val:
            u_val = np.array([self.user_to_idx.get(u, -1) for u in val_df["user_id"]], dtype=np.int64)
            i_val = np.array([self.item_to_idx.get(i, -1) for i in val_df["movie_id"]], dtype=np.int64)
            r_val = np.asarray(val_df["rating"], dtype=np.float64)
            best_rmse = np.inf
            best_epoch = 0
            best_state: Tuple[np.ndarray, ...] = ()
            bad_epochs = 0

        self.history = []
        self.epochs_used = 0
        for epoch in range(total_epochs):
            rng.shuffle(indices)
            total_loss = epoch_fn(
                u_indices, i_indices, ratings, indices, self.mu,
                self.user_bias, self.item_bias, self.P, self.Q, self.lr, self.reg,
            )
            record = {"epoch": epoch + 1, "train_rmse": float(np.sqrt(total_loss / n_samples))}
            self.epochs_used = epoch + 1

            if use_val:
                val_rmse = self._val_rmse(u_val, i_val, r_val)
                record["val_rmse"] = val_rmse
                if val_rmse < best_rmse:
                    best_rmse, best_epoch, bad_epochs = val_rmse, epoch + 1, 0
                    best_state = tuple(a.copy() for a in (self.user_bias, self.item_bias, self.P, self.Q))
                else:
                    bad_epochs += 1
            self.history.append(record)

            if verbose and (use_val or (epoch + 1) % 5 == 0):
                extra = f" - Val RMSE: {record['val_rmse']:.4f}" if use_val else ""
                print(f"Epoch {epoch+1}/{total_epochs} - Train RMSE: {record['train_rmse']:.4f}{extra}")

            if use_val and bad_epochs >= patience:
                break

        if use_val and best_state:
            self.user_bias, self.item_bias, self.P, self.Q = best_state
            self.epochs_used = best_epoch
        return self

    def predict_one(self, user_id: int, movie_id: int) -> float:
        u = self.user_to_idx.get(user_id)
        i = self.item_to_idx.get(movie_id)

        bu = self.user_bias[u] if u is not None else 0.0
        bi = self.item_bias[i] if i is not None else 0.0

        if u is not None and i is not None:
            pred = self.mu + bu + bi + float(np.dot(self.P[u], self.Q[i]))
        else:
            pred = self.mu + bu + bi

        return float(np.clip(pred, 1.0, 5.0))

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.array([self.predict_one(u, m) for u, m in zip(df["user_id"], df["movie_id"])])

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        exclude_items: Optional[Set[int]] = None,
    ) -> List[int]:
        exclude = exclude_items or set()
        u = self.user_to_idx.get(user_id)

        if u is None:
            # Fallback for cold-start user without latent vector
            scores = [(iid, self.mu + self.item_bias[self.item_to_idx[iid]]) for iid in self.all_items if iid not in exclude]
        else:
            # Vectorized dot product across all items
            p_u = self.P[u]
            dot_scores = np.dot(self.Q, p_u)
            total_scores = self.mu + self.user_bias[u] + self.item_bias + dot_scores
            scores = [(self.idx_to_item[idx], float(total_scores[idx])) for idx in range(len(self.all_items)) if self.idx_to_item[idx] not in exclude]

        scores.sort(key=lambda x: x[1], reverse=True)
        return [iid for iid, _ in scores[:k]]

    def get_user_embeddings_df(self) -> pd.DataFrame:
        user_ids = [self.idx_to_user[idx] for idx in range(len(self.user_to_idx))]
        return pd.DataFrame(self.P, index=pd.Index(user_ids, name="user_id"))

    def save_arrays(self, out_dir: Path, extra_config: Optional[Dict[str, Any]] = None) -> Path:
        """Export factors as plain arrays: P/Q/bu/bi .npy, mu.json, user_ids/movie_ids .npy, config.json.

        Row i of P and bu belongs to user_ids[i]; row j of Q and bi belongs to movie_ids[j].
        """
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        user_ids = np.array([self.idx_to_user[i] for i in range(len(self.idx_to_user))], dtype=np.int64)
        movie_ids = np.array([self.idx_to_item[j] for j in range(len(self.idx_to_item))], dtype=np.int64)
        np.save(out_dir / "P.npy", self.P)
        np.save(out_dir / "Q.npy", self.Q)
        np.save(out_dir / "bu.npy", self.user_bias)
        np.save(out_dir / "bi.npy", self.item_bias)
        np.save(out_dir / "user_ids.npy", user_ids)
        np.save(out_dir / "movie_ids.npy", movie_ids)
        (out_dir / "mu.json").write_text(json.dumps({"mu": self.mu}, indent=2), encoding="utf-8")
        config = {
            "model": "MatrixFactorization (biased SGD)",
            "params": {
                "n_factors": self.n_factors,
                "n_epochs": self.n_epochs,
                "lr": self.lr,
                "reg": self.reg,
                "random_state": self.random_state,
            },
            "epochs_used": self.epochs_used,
            "seed": self.random_state,
            "n_users": int(len(user_ids)),
            "n_items": int(len(movie_ids)),
            "prediction": "r_hat = mu + bu[u] + bi[j] + P[u] . Q[j], clipped to [1, 5]",
            "mapping": {
                "P.npy": "float32 (n_users, n_factors); row i <-> user_ids[i]",
                "bu.npy": "float32 (n_users,); entry i <-> user_ids[i]",
                "Q.npy": "float32 (n_items, n_factors); row j <-> movie_ids[j]",
                "bi.npy": "float32 (n_items,); entry j <-> movie_ids[j]",
                "user_ids.npy": "int64 original MovieLens user_id, sorted ascending",
                "movie_ids.npy": "int64 original MovieLens movie_id, sorted ascending",
                "mu.json": "global mean rating of the training set",
            },
            "load_with": "from src.mf import MatrixFactorization; MatrixFactorization.load_arrays(dir)",
        }
        if extra_config:
            config.update(extra_config)
        (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        return out_dir

    @classmethod
    def load_arrays(cls, model_dir: Path) -> "MatrixFactorization":
        """Rebuild a MatrixFactorization from a directory written by save_arrays()."""
        model_dir = Path(model_dir)
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        params = config["params"]
        model = cls(
            n_factors=params["n_factors"],
            n_epochs=params["n_epochs"],
            lr=params["lr"],
            reg=params["reg"],
            random_state=params["random_state"],
        )
        model.P = np.load(model_dir / "P.npy")
        model.Q = np.load(model_dir / "Q.npy")
        model.user_bias = np.load(model_dir / "bu.npy")
        model.item_bias = np.load(model_dir / "bi.npy")
        model.mu = float(json.loads((model_dir / "mu.json").read_text(encoding="utf-8"))["mu"])
        user_ids = [int(u) for u in np.load(model_dir / "user_ids.npy")]
        movie_ids = [int(m) for m in np.load(model_dir / "movie_ids.npy")]
        if model.P.shape[0] != len(user_ids) or model.Q.shape[0] != len(movie_ids):
            raise ValueError("P/Q row counts do not match user_ids/movie_ids.")
        model.user_to_idx = {u: i for i, u in enumerate(user_ids)}
        model.idx_to_user = dict(enumerate(user_ids))
        model.item_to_idx = {m: j for j, m in enumerate(movie_ids)}
        model.idx_to_item = dict(enumerate(movie_ids))
        model.all_items = movie_ids
        model.epochs_used = int(config.get("epochs_used", params["n_epochs"]))
        return model


class ClusterAwareMF:
    def __init__(
        self,
        global_mf: MatrixFactorization,
        cluster_mf_models: Dict[int, MatrixFactorization],
        user_to_cluster: Dict[int, int],
    ):
        self.global_mf = global_mf
        self.cluster_mf_models = cluster_mf_models
        self.user_to_cluster = user_to_cluster

    @classmethod
    def train_cluster_models(
        cls,
        train_df: pd.DataFrame,
        user_clusters: pd.Series,
        n_factors: int = 20,
        n_epochs: int = 15,
        lr: float = 0.005,
        reg: float = 0.02,
        random_state: int = 42,
    ) -> "ClusterAwareMF":
        # 1. Fit Global MF
        global_mf = MatrixFactorization(
            n_factors=n_factors,
            n_epochs=n_epochs,
            lr=lr,
            reg=reg,
            random_state=random_state,
        ).fit(train_df)

        user_to_cluster = user_clusters.to_dict()
        cluster_models = {}

        # 2. Fit Cluster-specific MF for each cluster
        unique_clusters = sorted(user_clusters.unique())
        for c_id in unique_clusters:
            c_users = set(user_clusters[user_clusters == c_id].index)
            c_train_df = train_df[train_df["user_id"].isin(c_users)]

            if len(c_train_df) >= 100:
                c_model = MatrixFactorization(
                    n_factors=n_factors,
                    n_epochs=n_epochs,
                    lr=lr,
                    reg=reg,
                    random_state=random_state,
                ).fit(c_train_df)
                cluster_models[c_id] = c_model

        return cls(
            global_mf=global_mf,
            cluster_mf_models=cluster_models,
            user_to_cluster=user_to_cluster,
        )

    def predict_one(self, user_id: int, movie_id: int) -> float:
        c_id = self.user_to_cluster.get(user_id)
        if c_id in self.cluster_mf_models:
            c_model = self.cluster_mf_models[c_id]
            if movie_id in c_model.item_to_idx and user_id in c_model.user_to_idx:
                return c_model.predict_one(user_id, movie_id)

        # Fallback to global MF
        return self.global_mf.predict_one(user_id, movie_id)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.array([self.predict_one(u, m) for u, m in zip(df["user_id"], df["movie_id"])])

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        exclude_items: Optional[Set[int]] = None,
    ) -> List[int]:
        c_id = self.user_to_cluster.get(user_id)
        if c_id in self.cluster_mf_models and user_id in self.cluster_mf_models[c_id].user_to_idx:
            return self.cluster_mf_models[c_id].recommend(user_id, k=k, exclude_items=exclude_items)
        return self.global_mf.recommend(user_id, k=k, exclude_items=exclude_items)

