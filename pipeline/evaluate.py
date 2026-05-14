import numpy as np
import pandas as pd


def generate_forward_chain_splits(
    df: pd.DataFrame,
) -> list[tuple[np.ndarray, np.ndarray]]:
    df = df.copy()
    df["_month"] = df["install_date"].str[:7]
    months = sorted(df["_month"].unique())
    n_months = len(months)
    assert n_months >= 4, f"Need at least 4 months of data, got {n_months}"

    splits = []
    # Train on first 2 months, test on 3rd; expanding forward
    for fold_i in range(n_months - 2):
        train_end = fold_i + 2
        if train_end >= n_months:
            break
        train_months = set(months[:train_end])
        test_month = months[train_end]
        train_mask = df["_month"].isin(train_months)
        test_mask = df["_month"] == test_month
        train_idx = df.index[train_mask].values
        test_idx = df.index[test_mask].values
        splits.append((train_idx, test_idx))
    return splits


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    spend: np.ndarray,
) -> dict:
    errors = np.abs(y_true - y_pred)
    mae = float(np.mean(errors))
    rmse = float(np.sqrt(np.mean(errors ** 2)))

    denom = np.abs(y_true) + np.abs(y_pred)
    smape_terms = np.where(denom > 0, 2 * errors / denom, 0.0)
    smape = float(np.mean(smape_terms))

    total_spend = spend.sum()
    if total_spend > 0:
        weighted_mae = float(np.sum(errors * spend) / total_spend)
    else:
        weighted_mae = mae

    # R-squared
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    return {
        "mae": round(mae, 6),
        "rmse": round(rmse, 6),
        "smape": round(smape, 6),
        "weighted_mae": round(weighted_mae, 6),
        "r_squared": round(r_squared, 6),
    }
