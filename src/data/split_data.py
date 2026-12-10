"""Modul pemisahan new_batch (simulasi drift) dan stratified split train/val/test."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.load_data import compute_file_sha256, load_params, load_raw_dataframe
from src.data.validate_data import save_validation_report, validate_raw_dataframe
from src.features.preprocess import RAW_FEATURE_COLUMNS, TARGET_COLUMN


def select_drifted_new_batch(
    df: pd.DataFrame,
    batch_ratio: float = 0.20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Menyisihkan batch baru dengan pergeseran distribusi operasional tanpa mengubah label.

    Observasi dengan beban operasi tinggi (Tool wear & Torque tinggi) diberi bobot
    sampling lebih besar secara deterministik agar tercipta data drift terukur namun
    tetap mempertahankan proporsi kelas kegagalan yang realistis untuk evaluasi.
    """
    n_total = len(df)
    n_batch = round(n_total * batch_ratio)

    wear_norm = (df["Tool wear [min]"] - df["Tool wear [min]"].min()) / (
        df["Tool wear [min]"].max() - df["Tool wear [min]"].min()
    )
    torque_norm = (df["Torque [Nm]"] - df["Torque [Nm]"].min()) / (
        df["Torque [Nm]"].max() - df["Torque [Nm]"].min()
    )
    # Bobot deterministik untuk mensimulasikan pergeseran kondisi operasi mesin
    drift_score = 0.65 * wear_norm + 0.35 * torque_norm
    weights = np.exp(2.2 * drift_score)
    probabilities = weights / weights.sum()

    rng = np.random.default_rng(random_state)
    batch_indices = rng.choice(
        df.index.to_numpy(), size=n_batch, replace=False, p=probabilities
    )
    batch_mask = df.index.isin(batch_indices)

    new_batch_df = df.loc[batch_mask].copy()
    remaining_df = df.loc[~batch_mask].copy()
    return remaining_df, new_batch_df


def split_dataset(
    df_raw: pd.DataFrame,
    train_ratio: float = 0.60,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    new_batch_ratio: float = 0.20,
    random_state: int = 42,
) -> tuple[dict[str, pd.DataFrame], dict]:
    """Menjalankan pemisahan data non-overlap dan menghapus kolom ID serta leakage."""
    total_ratio = round(train_ratio + val_ratio + test_ratio + new_batch_ratio, 6)
    if total_ratio != 1.0:
        raise ValueError(f"Jumlah proporsi split harus 1.0, ditemukan {total_ratio}")

    remaining_df, new_batch_raw = select_drifted_new_batch(
        df_raw, batch_ratio=new_batch_ratio, random_state=random_state
    )

    # Proporsi relatif di dalam sisa data (80% dari total)
    rem_ratio = train_ratio + val_ratio + test_ratio
    val_test_rel = (val_ratio + test_ratio) / rem_ratio

    train_raw, val_test_raw = train_test_split(
        remaining_df,
        test_size=val_test_rel,
        stratify=remaining_df[TARGET_COLUMN],
        random_state=random_state,
    )

    test_rel = test_ratio / (val_ratio + test_ratio)
    val_raw, test_raw = train_test_split(
        val_test_raw,
        test_size=test_rel,
        stratify=val_test_raw[TARGET_COLUMN],
        random_state=random_state,
    )

    raw_splits = {
        "train": train_raw,
        "validation": val_raw,
        "test": test_raw,
        "new_batch": new_batch_raw,
    }

    # Verifikasi 0 overlap menggunakan UDI sebelum kolom identitas dibuang
    udi_sets = {name: set(part["UDI"].tolist()) for name, part in raw_splits.items()}
    names = list(udi_sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = udi_sets[names[i]].intersection(udi_sets[names[j]])
            if overlap:
                raise AssertionError(
                    f"Terdeteksi overlap UDI antara {names[i]} dan {names[j]}: {len(overlap)}"
                )

    selected_cols = RAW_FEATURE_COLUMNS + [TARGET_COLUMN]
    processed_splits = {
        name: part[selected_cols].reset_index(drop=True)
        for name, part in raw_splits.items()
    }

    manifest = {
        "random_state": random_state,
        "new_batch_method": "weighted_sampling_without_replacement_by_tool_wear_and_torque",
        "overlap_udi_count": 0,
        "columns": selected_cols,
        "splits": {
            name: {
                "rows": len(part),
                "failure_count": int(part[TARGET_COLUMN].sum()),
                "failure_rate": round(float(part[TARGET_COLUMN].mean()), 6),
                "tool_wear_mean": round(float(part["Tool wear [min]"].mean()), 2),
                "torque_mean": round(float(part["Torque [Nm]"].mean()), 2),
                "udi_list": sorted(int(u) for u in raw_splits[name]["UDI"].tolist()),
            }
            for name, part in processed_splits.items()
        },
    }
    return processed_splits, manifest


def run_data_pipeline(
    params_path: str | Path = "params.yaml",
    processed_dir: str | Path = "data/processed",
    reports_dir: str | Path = "reports",
) -> dict:
    """Menjalankan validasi, split, dan penyimpanan artefak K1."""
    params = load_params(params_path)
    raw_path = params["data"]["raw_path"]
    df_raw = load_raw_dataframe(raw_path)

    val_summary = validate_raw_dataframe(df_raw)
    val_summary["raw_sha256"] = compute_file_sha256(raw_path)
    save_validation_report(
        val_summary, Path(reports_dir) / "data_validation_summary.json"
    )

    splits, manifest = split_dataset(
        df_raw=df_raw,
        train_ratio=params["split"]["train"],
        val_ratio=params["split"]["validation"],
        test_ratio=params["split"]["test"],
        new_batch_ratio=params["split"]["new_batch"],
        random_state=params["project"]["random_state"],
    )

    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df_part in splits.items():
        df_part.to_csv(out_dir / f"{name}.csv", index=False)

    manifest["raw_sha256"] = val_summary["raw_sha256"]
    manifest_path = Path(reports_dir) / "split_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


if __name__ == "__main__":
    result = run_data_pipeline()
    print("Split dataset selesai tanpa overlap:")
    for split_name, info in result["splits"].items():
        print(
            f"- {split_name}: {info['rows']} baris | "
            f"failure={info['failure_count']} ({info['failure_rate']:.2%}) | "
            f"mean_tool_wear={info['tool_wear_mean']}"
        )
