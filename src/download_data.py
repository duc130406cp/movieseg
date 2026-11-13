import argparse
from pathlib import Path
import zipfile
import requests
from tqdm import tqdm

DATASET_URLS = {
    "ml-1m": "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
    "ml-latest-small": "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip",
}


def download_file(url: str, dest_path: Path) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=30) as response:
        response.raise_for_status()
        total_size = int(response.headers.get("content-length", 0))
        chunk_size = 1024 * 64

        with open(dest_path, "wb") as f, tqdm(
            desc=dest_path.name,
            total=total_size,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))


def download_and_extract(dataset: str, output_dir: Path) -> Path:
    if dataset not in DATASET_URLS:
        raise ValueError(f"Unknown dataset '{dataset}'. Choose from: {list(DATASET_URLS.keys())}")

    url = DATASET_URLS[dataset]
    output_dir.mkdir(parents=True, exist_ok=True)
    archive_path = output_dir / f"{dataset}.zip"
    extracted_folder = output_dir / dataset

    if extracted_folder.exists() and any(extracted_folder.iterdir()):
        print(f"Dataset '{dataset}' already exists at {extracted_folder}")
        return extracted_folder

    print(f"Downloading {dataset} from {url}...")
    download_file(url, archive_path)

    print(f"Extracting {archive_path.name} to {output_dir}...")
    with zipfile.ZipFile(archive_path, "r") as zip_ref:
        zip_ref.extractall(output_dir)

    if archive_path.exists():
        archive_path.unlink()

    print(f"Dataset extracted successfully to {extracted_folder}")
    return extracted_folder


def parse_args():
    parser = argparse.ArgumentParser(description="Download and extract MovieLens datasets.")
    parser.add_argument(
        "--dataset",
        type=str,
        default="ml-1m",
        choices=["ml-1m", "ml-latest-small"],
        help="Dataset identifier to download (default: ml-1m)",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path("data/raw"),
        help="Destination directory for raw data (default: data/raw)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    download_and_extract(dataset=args.dataset, output_dir=args.dest)
