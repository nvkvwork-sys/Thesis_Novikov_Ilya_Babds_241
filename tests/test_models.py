import numpy as np
import pandas as pd
import pytest
from pipeline.models import get_model, AVAILABLE_MODELS, SegmentAverageBaseline

@pytest.fixture
def train_data():
    np.random.seed(42)
    n = 100
    X = pd.DataFrame({
        "spend": np.random.uniform(50, 500, n),
        "installs": np.random.randint(10, 200, n),
        "cpi": np.random.uniform(1, 10, n),
        "retention_d1": np.random.uniform(0.15, 0.45, n),
        "channel_google": np.random.choice([0, 1], n),
        "channel_meta": np.random.choice([0, 1], n),
        "country_US": np.random.choice([0, 1], n),
        "platform_ios": np.random.choice([0, 1], n),
    })
    y = np.random.uniform(0.01, 0.5, n)
    return X, y

def test_available_models_has_4():
    assert len(AVAILABLE_MODELS) == 4

def test_all_models_listed():
    expected = ["segment_avg", "ols", "ridge", "lightgbm"]
    assert list(AVAILABLE_MODELS.keys()) == expected

def test_get_model_returns_fitted(train_data):
    X, y = train_data
    for name in ["ols", "ridge"]:
        model = get_model(name)
        model.fit(X, y)
        preds = model.predict(X)
        assert len(preds) == len(y)
        assert all(np.isfinite(preds))

def test_segment_average_baseline():
    train_X = pd.DataFrame({
        "spend": [100, 200, 150],
        "channel_google": [1, 0, 1],
        "country_US": [1, 1, 0],
        "platform_ios": [1, 1, 1],
    })
    train_y = np.array([0.1, 0.3, 0.2])
    model = SegmentAverageBaseline()
    model.fit(train_X, train_y)
    preds = model.predict(train_X)
    assert len(preds) == 3
    assert all(np.isfinite(preds))

def test_lightgbm_model(train_data):
    X, y = train_data
    model = get_model("lightgbm")
    model.fit(X, y)
    preds = model.predict(X)
    assert len(preds) == len(y)

def test_ridge_selects_alpha(train_data):
    X, y = train_data
    model = get_model("ridge")
    model.fit(X, y)
    assert hasattr(model, "alpha_")
    assert model.alpha_ in [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
