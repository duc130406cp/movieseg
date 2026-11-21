import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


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
        # Counts exclude the reserved unknown-ID row.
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--n-factors", type=int, choices=(32, 64), default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto prefers CUDA, otherwise CPU; or cpu/cuda/cuda:0")
    parser.add_argument("--smoke-test", action="store_true", help="Run one training batch with MSE and Adam.")
    args = parser.parse_args()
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
