"""Modul pengunduhan dan pemuatan dataset mentah AI4I 2020."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import pandas as pd
import yaml

UCI_DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"
)


def load_params(params_path: str | Path = "params.yaml") -> dict:
    """Membaca konfigurasi dari params.yaml."""
    with open(params_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_file_sha256(file_path: str | Path) -> str:
    """Menghitung hash SHA-256 berkas untuk pelacakan versi data."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def download_raw_data(
    output_path: str | Path = "data/raw/ai4i2020.csv",
    url: str = UCI_DATA_URL,
    force: bool = False,
) -> Path:
    """Mengunduh dataset AI4I 2020 dari UCI jika belum tersedia secara lokal."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not force:
        return out

    urllib.request.urlretrieve(url, out)
    return out


def load_raw_dataframe(raw_path: str | Path = "data/raw/ai4i2020.csv") -> pd.DataFrame:
    """Memuat dataset mentah CSV ke dalam pandas DataFrame."""
    path = Path(raw_path)
    if not path.exists():
        raise FileNotFoundError(f"Berkas dataset mentah tidak ditemukan: {path}")
    return pd.read_csv(path)


if __name__ == "__main__":
    params = load_params()
    raw_file = download_raw_data(params["data"]["raw_path"])
    df = load_raw_dataframe(raw_file)
    file_hash = compute_file_sha256(raw_file)
    print(f"Dataset tersimpan di: {raw_file}")
    print(f"Ukuran dataset: {df.shape[0]} baris x {df.shape[1]} kolom")
    print(f"SHA-256: {file_hash}")
