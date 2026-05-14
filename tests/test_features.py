import pandas as pd
import pytest
from pipeline.features import (
    get_feature_columns, prepare_features, validate_no_leakage,
    fit_scaler, apply_scaler, get_numeric_columns,
)

@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "install_date": ["2025-01-01", "2025-01-02"],
        "campaign_id": ["camp_1000", "camp_1001"],
        "campaign_name": ["puzzle_blast_google_01", "kingdom_clash_meta_01"],
        "channel": ["google", "meta"],
        "game": ["puzzle_blast", "kingdom_clash"],
        "country": ["US", "BR"],
        "platform": ["ios", "android"],
        "bid_strategy": ["target_cpa", "target_roas"],
        "impressions": [50000, 30000],
        "clicks": [700, 400],
        "installs": [50, 30],
        "spend": [250.0, 100.0],
        "cpm": [5.0, 3.33],
        "cpc": [0.36, 0.25],
        "ctr": [0.014, 0.013],
        "cvr": [0.071, 0.075],
        "cpi": [5.0, 3.33],
        "retention_d1": [0.32, 0.28],
        "retention_d3": [0.21, 0.19],
        "retention_d7": [0.16, 0.14],
        "retention_d14": [0.12, 0.10],
        "retention_d30": [0.08, 0.06],
        "sessions_d1": [130, 75],
        "sessions_d3": [290, 160],
        "tutorial_completions": [35, 20],
        "iap_revenue_d1": [3.5, 1.2],
        "ad_revenue_d1": [1.8, 0.6],
        "iap_revenue_d3": [8.0, 3.0],
        "ad_revenue_d3": [4.0, 1.5],
        "iap_revenue_d7": [15.0, 6.0],
        "ad_revenue_d7": [7.0, 3.0],
        "iap_revenue_d14": [22.0, 9.0],
        "ad_revenue_d14": [10.0, 4.0],
        "iap_revenue_d30": [35.0, 14.0],
        "ad_revenue_d30": [16.0, 6.0],
        "total_revenue_d7": [22.0, 9.0],
        "total_revenue_d30": [51.0, 20.0],
        "roas_d7": [0.088, 0.09],
        "roas_d30": [0.204, 0.20],
        "ltv_d30": [1.02, 0.667],
        "ltv_d30_forecast": [0.95, 0.70],
        "day_of_week": [2, 3],
        "is_weekend": [0, 0],
        "month": [1, 1],
    })

def test_d1_columns_no_future_data():
    cols = get_feature_columns("d1")
    for col in cols:
        if any(f"_d{d}" in col for d in [3, 7, 14, 30]):
            pytest.fail(f"D1 feature set contains future column: {col}")

def test_d3_columns_no_future_data():
    cols = get_feature_columns("d3")
    for col in cols:
        if any(f"_d{d}" in col for d in [7, 14, 30]):
            pytest.fail(f"D3 feature set contains future column: {col}")

def test_d3_has_more_features_than_d1():
    d1 = get_feature_columns("d1")
    d3 = get_feature_columns("d3")
    assert len(d3) > len(d1)
    assert set(d1).issubset(set(d3))

def test_prepare_features_d1(sample_df):
    X, y = prepare_features(sample_df, cutoff="d1", target="roas_d7")
    assert "retention_d3" not in X.columns
    assert "iap_revenue_d3" not in X.columns
    assert X.shape[0] == 2
    assert len(y) == 2

def test_prepare_features_d3(sample_df):
    X, y = prepare_features(sample_df, cutoff="d3", target="roas_d30")
    assert "retention_d3" in X.columns
    assert "retention_d7" not in X.columns
    assert len(y) == 2

def test_validate_no_leakage_passes(sample_df):
    X, _ = prepare_features(sample_df, cutoff="d1", target="roas_d7")
    validate_no_leakage(X, cutoff="d1")

def test_validate_no_leakage_catches_future():
    bad_df = pd.DataFrame({"retention_d7": [0.1], "spend": [100]})
    with pytest.raises(ValueError, match="leakage"):
        validate_no_leakage(bad_df, cutoff="d1")

def test_categoricals_are_encoded(sample_df):
    X, _ = prepare_features(sample_df, cutoff="d1", target="roas_d7")
    assert all(X[col].dtype in ["int64", "float64", "int32", "float32", "uint8"] for col in X.columns)

def test_scaler_fits_and_transforms(sample_df):
    X, _ = prepare_features(sample_df, cutoff="d1", target="roas_d7")
    scaler = fit_scaler(X, "d1")
    X_scaled = apply_scaler(X, scaler)
    assert X_scaled.shape == X.shape
    # Numeric columns should be scaled (mean ~0 for training data)
    num_cols = get_numeric_columns("d1")
    actual = [c for c in num_cols if c in X_scaled.columns]
    for col in actual:
        assert abs(X_scaled[col].mean()) < 1e-10
