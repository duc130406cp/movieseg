"""
Automated dataset downloader for CurvComFy.
Downloads and pre-caches datasets into the data/ directory.

Usage:
    python -m src.download_data --dataset all
    python -m src.download_data --dataset cora
    python -m src.download_data --dataset citeseer
    python -m src.download_data --dataset roman-empire
    python -m src.download_data --dataset elliptic
"""

import argparse
import os
from torch_geometric.datasets import (
    Planetoid,
    HeterophilousGraphDataset,
    EllipticBitcoinDataset,
)


def download_cora(root: str = "./data"):
    print("[*] Downloading Cora dataset...")
    dataset = Planetoid(root=root, name="Cora")
    data = dataset[0]
    print(f"[+] Cora ready: {data.num_nodes} nodes, {data.edge_index.size(1)} edges, {dataset.num_classes} classes.")


def download_citeseer(root: str = "./data"):
    print("[*] Downloading Citeseer dataset...")
    dataset = Planetoid(root=root, name="Citeseer")
    data = dataset[0]
    print(f"[+] Citeseer ready: {data.num_nodes} nodes, {data.edge_index.size(1)} edges, {dataset.num_classes} classes.")


def download_roman_empire(root: str = "./data"):
    print("[*] Downloading Roman-Empire dataset (Heterophilic benchmark)...")
    dataset = HeterophilousGraphDataset(root=root, name="Roman-Empire")
    data = dataset[0]
    print(f"[+] Roman-Empire ready: {data.num_nodes} nodes, {data.edge_index.size(1)} edges, {dataset.num_classes} classes.")


def download_amazon_ratings(root: str = "./data"):
    print("[*] Downloading Amazon-Ratings dataset (Heterophilic benchmark)...")
    dataset = HeterophilousGraphDataset(root=root, name="Amazon-Ratings")
    data = dataset[0]
    print(f"[+] Amazon-Ratings ready: {data.num_nodes} nodes, {data.edge_index.size(1)} edges, {dataset.num_classes} classes.")


def download_elliptic(root: str = "./data"):
    print("[*] Downloading Elliptic Bitcoin Dataset from PyG repository...")
    dataset = EllipticBitcoinDataset(root=os.path.join(root, "Elliptic"))
    data = dataset[0]
    print(f"[+] Elliptic Bitcoin ready: {data.num_nodes} nodes, {data.edge_index.size(1)} edges.")


DOWNLOADERS = {
    "cora": download_cora,
    "citeseer": download_citeseer,
    "roman-empire": download_roman_empire,
    "amazon-ratings": download_amazon_ratings,
    "elliptic": download_elliptic,
}


def main():
    parser = argparse.ArgumentParser(description="Download and pre-cache datasets")
    parser.add_argument(
        "--dataset",
        type=str,
        default="all",
        choices=["all", "cora", "citeseer", "roman-empire", "amazon-ratings", "elliptic"],
        help="Dataset name or 'all' to download everything",
    )
    parser.add_argument("--root", type=str, default="./data", help="Root directory for storing data")
    args = parser.parse_args()

    os.makedirs(args.root, exist_ok=True)

    if args.dataset == "all":
        print("[*] Downloading all 5 benchmark datasets...")
        for name, fn in DOWNLOADERS.items():
            try:
                fn(args.root)
            except Exception as e:
                print(f"[-] Error downloading {name}: {e}")
    else:
        fn = DOWNLOADERS.get(args.dataset.lower())
        if fn:
            fn(args.root)


if __name__ == "__main__":
    main()
