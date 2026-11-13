from typing import Dict, List, Optional, Set, Tuple
import numpy as np
import pandas as pd


class MatrixFactorization:
    def __init__(
        self,
        n_factors: int = 20,
        n_epochs: int = 15,
        lr: float = 0.005,
        reg: float = 0.02,
        random_state: int = 42,
    ):
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr = lr
        self.reg = reg
        self.random_state = random_state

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

    def fit(self, train_df: pd.DataFrame, verbose: bool = False) -> "MatrixFactorization":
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

        for epoch in range(self.n_epochs):
            rng.shuffle(indices)
            total_loss = 0.0

            for idx in indices:
                u = u_indices[idx]
                i = i_indices[idx]
                r = ratings[idx]

                pred = self.mu + self.user_bias[u] + self.item_bias[i] + float(np.dot(self.P[u], self.Q[i]))
                err = r - pred
                total_loss += err**2

                # Stochastic gradient descent updates
                self.user_bias[u] += self.lr * (err - self.reg * self.user_bias[u])
                self.item_bias[i] += self.lr * (err - self.reg * self.item_bias[i])

                p_u_old = self.P[u].copy()
                self.P[u] += self.lr * (err * self.Q[i] - self.reg * self.P[u])
                self.Q[i] += self.lr * (err * p_u_old - self.reg * self.Q[i])

            if verbose and (epoch + 1) % 5 == 0:
                rmse = np.sqrt(total_loss / n_samples)
                print(f"Epoch {epoch+1}/{self.n_epochs} - Train RMSE: {rmse:.4f}")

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

