"""Idempotent logger for outputs/model_comparison.csv."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_COMPARISON_CSV = PROJECT_DIR / "outputs" / "model_comparison.csv"

COMPARISON_COLUMNS = [
    "task",
    "model",
    "version",
    "MAE",
    "RMSE",
    "R2",
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "ROC_AUC",
    "tn",
    "fp",
    "fn",
    "tp",
]

FLOAT_COLUMNS = ["MAE", "RMSE", "R2", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]
INT_COLUMNS = ["tn", "fp", "fn", "tp"]


def _format_cell(col: str, val: Any) -> str:
    if pd.isna(val) or val == "":
        return ""
    if col in FLOAT_COLUMNS:
        return f"{float(val):.4f}"
    if col in INT_COLUMNS:
        return str(int(round(float(val))))
    return str(val).strip()


def upsert_model_comparison(
    row: Mapping[str, Any],
    csv_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Insert or update a (task, model, version) row in outputs/model_comparison.csv.

    Prevents duplicate or malformed rows when training scripts are re-run.
    """
    path = Path(csv_path) if csv_path is not None else DEFAULT_COMPARISON_CSV
    path.parent.mkdir(parents=True, exist_ok=True)

    for required in ("task", "model", "version"):
        if required not in row or not str(row[required]).strip():
            raise ValueError(f"Missing required key '{required}' for model comparison log.")

    if path.is_file() and path.stat().st_size > 0:
        df = pd.read_csv(path, dtype=str).fillna("")
    else:
        df = pd.DataFrame(columns=COMPARISON_COLUMNS)

    extra_cols = [c for c in df.columns if c not in COMPARISON_COLUMNS]
    ordered_cols = COMPARISON_COLUMNS + extra_cols
    for col in ordered_cols:
        if col not in df.columns:
            df[col] = ""
    df = df[ordered_cols]

    key_cols = ["task", "model", "version"]
    for col in key_cols:
        df[col] = df[col].astype(str).str.strip()
    df = df.drop_duplicates(subset=key_cols, keep="last").reset_index(drop=True)

    new_record = {col: _format_cell(col, row.get(col, "")) for col in ordered_cols}

    mask = (
        (df["task"] == new_record["task"])
        & (df["model"] == new_record["model"])
        & (df["version"] == new_record["version"])
    )
    if mask.any():
        idx = df.index[mask][0]
        for col, val in new_record.items():
            if val != "" or col in key_cols:
                df.at[idx, col] = val
    else:
        df = pd.concat([df, pd.DataFrame([new_record])], ignore_index=True)

    for col in FLOAT_COLUMNS + INT_COLUMNS:
        df[col] = df[col].map(lambda v, c=col: _format_cell(c, v))

    task_order = {"Regression": 0, "Classification": 1, "Clustering": 2}
    version_order = {"Baseline": 0, "Tuned": 1}
    df["_t_ord"] = df["task"].map(lambda t: task_order.get(t, 99))
    df["_v_ord"] = df["version"].map(lambda v: version_order.get(v, 99))

    model_first_idx = df.groupby(["task", "model"], sort=False).cumcount().eq(0)
    model_rank = {}
    rank_counter = 0
    for _, r in df.loc[model_first_idx, ["task", "model"]].iterrows():
        model_rank[(r["task"], r["model"])] = rank_counter
        rank_counter += 1
    df["_m_ord"] = [model_rank[(t, m)] for t, m in zip(df["task"], df["model"])]

    df = (
        df.sort_values(["_t_ord", "_m_ord", "_v_ord"], kind="stable")
        .drop(columns=["_t_ord", "_m_ord", "_v_ord"])
        .reset_index(drop=True)
    )

    df.to_csv(path, index=False)
    return df
