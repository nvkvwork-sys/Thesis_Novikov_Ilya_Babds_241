import numpy as np
import pandas as pd
import pytest
from pipeline.evaluate import (
    generate_forward_chain_splits,
    compute_metrics,
)

@pytest.fixture
def cohort_dates():
    dates = pd.date_range("2025-01-01", "2025-06-30", freq="D")
    return pd.DataFrame({
        "install_date": dates.strftime("%Y-%m-%d"),
        "value": range(len(dates)),
    })

def test_forward_chain_produces_4_folds(cohort_dates):
    splits = generate_forward_chain_splits(cohort_dates)
    assert len(splits) == 4

def test_forward_chain_train_before_test(cohort_dates):
    splits = generate_forward_chain_splits(cohort_dates)
    for train_idx, test_idx in splits:
        train_dates = cohort_dates.loc[train_idx, "install_date"]
        test_dates = cohort_dates.loc[test_idx, "install_date"]
        assert train_dates.max() < test_dates.min()

def test_forward_chain_expanding_window(cohort_dates):
    splits = generate_forward_chain_splits(cohort_dates)
    train_sizes = [len(train_idx) for train_idx, _ in splits]
    for i in range(1, len(train_sizes)):
        assert train_sizes[i] > train_sizes[i - 1]

def test_forward_chain_test_months(cohort_dates):
    splits = generate_forward_chain_splits(cohort_dates)
    expected_test_months = ["2025-03", "2025-04", "2025-05", "2025-06"]
    for (_, test_idx), expected_month in zip(splits, expected_test_months):
        test_dates = cohort_dates.loc[test_idx, "install_date"]
        assert all(d.startswith(expected_month) for d in test_dates)

def test_forward_chain_dynamic_with_more_months():
    dates = pd.date_range("2025-01-01", "2025-09-30", freq="D")
    df = pd.DataFrame({"install_date": dates.strftime("%Y-%m-%d"), "value": range(len(dates))})
    splits = generate_forward_chain_splits(df)
    assert len(splits) == 7  # 9 months - 2 = 7 folds

def test_compute_metrics_basic():
    y_true = np.array([0.1, 0.2, 0.3, 0.4])
    y_pred = np.array([0.12, 0.18, 0.33, 0.38])
    spend = np.array([100, 200, 300, 400])
    metrics = compute_metrics(y_true, y_pred, spend)
    assert "mae" in metrics
    assert "rmse" in metrics
    assert "smape" in metrics
    assert "weighted_mae" in metrics
    assert "r_squared" in metrics
    assert metrics["mae"] >= 0
    assert metrics["rmse"] >= metrics["mae"]
    assert metrics["r_squared"] <= 1.0

def test_compute_metrics_perfect_prediction():
    y = np.array([0.1, 0.2, 0.3])
    spend = np.array([100, 200, 300])
    metrics = compute_metrics(y, y, spend)
    assert metrics["mae"] == pytest.approx(0.0)
    assert metrics["rmse"] == pytest.approx(0.0)
    assert metrics["r_squared"] == pytest.approx(1.0)
