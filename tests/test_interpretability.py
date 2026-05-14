import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import RidgeCV
from lightgbm import LGBMRegressor
from pipeline.interpretability import (
    extract_feature_importance,
    extract_linear_coefficients,
    extract_shap_summary,
    decompose_prediction,
)

@pytest.fixture
def trained_ridge():
    np.random.seed(42)
    X = pd.DataFrame({
        "spend": np.random.uniform(50, 500, 50),
        "cpi": np.random.uniform(1, 10, 50),
        "retention_d1": np.random.uniform(0.15, 0.45, 50),
    })
    y = np.random.uniform(0.01, 0.5, 50)
    model = RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])
    model.fit(X, y)
    return model, X, y

@pytest.fixture
def trained_lgbm():
    np.random.seed(42)
    X = pd.DataFrame({
        "spend": np.random.uniform(50, 500, 100),
        "cpi": np.random.uniform(1, 10, 100),
        "retention_d1": np.random.uniform(0.15, 0.45, 100),
    })
    y = np.random.uniform(0.01, 0.5, 100)
    model = LGBMRegressor(n_estimators=50, verbose=-1, random_state=42)
    model.fit(X, y)
    return model, X, y

def test_linear_coefficients(trained_ridge):
    model, X, _ = trained_ridge
    result = extract_linear_coefficients(model, X.columns.tolist())
    assert len(result) == 3
    assert all("feature" in r and "importance" in r for r in result)
    abs_vals = [abs(r["importance"]) for r in result]
    assert abs_vals == sorted(abs_vals, reverse=True)

def test_feature_importance_lgbm(trained_lgbm):
    model, X, _ = trained_lgbm
    result = extract_feature_importance(model, X.columns.tolist())
    assert len(result) == 3
    assert all("feature" in r and "importance" in r for r in result)

def test_shap_summary(trained_lgbm):
    model, X, _ = trained_lgbm
    result = extract_shap_summary(model, X, top_n=3)
    assert len(result) <= 3
    assert all("feature" in r and "mean_abs_shap" in r for r in result)

def test_decompose_prediction(trained_ridge):
    model, X, _ = trained_ridge
    row = X.iloc[0]
    result = decompose_prediction(model, X.columns.tolist(), row)
    assert len(result) == 3
    assert all("feature" in r and "coefficient" in r and "contribution" in r for r in result)
    # Sum of contributions + intercept should equal prediction
    total = sum(r["contribution"] for r in result) + model.intercept_
    pred = model.predict(X.iloc[[0]])[0]
    assert abs(total - pred) < 1e-4
