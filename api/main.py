"""FastAPI backend serving ROAS prediction results."""

import io
import json
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import joblib
import pandas as pd
from fastapi import FastAPI, File, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from pipeline.features import prepare_features, apply_scaler, TARGETS

ROOT = Path(__file__).parent.parent
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"

_predictions_csv = None
_metrics = None
_features = None
_loaded_models = {}
_traffic_light = {}
_available_models = []

# D3 columns — if any of these are in uploaded CSV, use d3 cutoff
D3_INDICATOR_COLS = {"retention_d3", "sessions_d3", "iap_revenue_d3", "ad_revenue_d3"}


def _detect_cutoff(df: pd.DataFrame) -> str:
    """Auto-detect cutoff from uploaded CSV columns."""
    if D3_INDICATOR_COLS.intersection(df.columns):
        return "d3"
    return "d1"


def _load_artifacts():
    global _predictions_csv, _metrics, _features, _loaded_models, _traffic_light, _available_models

    pred_path = RESULTS_DIR / "predictions.csv"
    if pred_path.exists():
        _predictions_csv = pred_path.read_text()

    metrics_path = RESULTS_DIR / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            _metrics = json.load(f)

    features_path = RESULTS_DIR / "feature_importance.json"
    if features_path.exists():
        with open(features_path) as f:
            _features = json.load(f)

    tl_path = RESULTS_DIR / "traffic_light.json"
    if tl_path.exists():
        with open(tl_path) as f:
            _traffic_light = json.load(f)

    model_names = set()
    for model_file in MODELS_DIR.glob("*.joblib"):
        key = model_file.stem
        data = joblib.load(model_file)
        _loaded_models[key] = data
        model_names.add(data["name"])

    _available_models = sorted(model_names)



@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_artifacts()
    yield


app = FastAPI(title="ROAS Forecasting API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _classify_signal(pred: float) -> str:
    green = _traffic_light.get("green", 1.0)
    yellow = _traffic_light.get("yellow", 0.8)
    if pred >= green:
        return "green"
    elif pred >= yellow:
        return "yellow"
    else:
        return "red"


@app.get("/results")
def get_results():
    if _predictions_csv is None:
        return Response(content="No predictions available. Run the pipeline first.", status_code=404)
    return Response(content=_predictions_csv, media_type="text/csv")


@app.get("/metrics")
def get_metrics():
    if _metrics is None:
        return {"error": "No metrics available. Run the pipeline first."}
    return _metrics


@app.get("/features")
def get_features():
    if _features is None:
        return {"error": "No feature importance available. Run the pipeline first."}
    return _features


@app.get("/models")
def get_models():
    return _available_models


def _predict_df(df: pd.DataFrame, model_name: str = "ridge", cutoff: str | None = None):
    """Run predictions on a DataFrame using the specified model for all ROAS horizons."""
    if cutoff is None:
        cutoff = _detect_cutoff(df)

    result_df = df.copy()
    result_df["_cutoff_used"] = cutoff

    for target in TARGETS:
        model_key = f"{model_name}_{cutoff}_{target}"
        if model_key not in _loaded_models:
            continue

        model_data = _loaded_models[model_key]
        model = model_data["model"]
        scaler = model_data.get("scaler")

        df_with_target = df.copy()
        df_with_target[target] = 0.0
        X, _ = prepare_features(df_with_target, cutoff, target)

        expected_cols = None
        if hasattr(model, "feature_name_"):
            expected_cols = model.feature_name_
        elif hasattr(model, "feature_names_in_"):
            expected_cols = list(model.feature_names_in_)

        if expected_cols is not None:
            for col in expected_cols:
                if col not in X.columns:
                    X[col] = 0
            X = X[expected_cols]

        if scaler is not None:
            X = apply_scaler(X, scaler)

        preds = np.clip(model.predict(X), 0, None)
        result_df[f"pred_{target}"] = preds.round(4)
        result_df[f"pred_{target}_signal"] = [_classify_signal(p) for p in preds]

    result_df["pred_model"] = model_name
    return result_df


@app.post("/predict/all")
async def predict_all(
    file: UploadFile = File(...),
    model: str = Query("ridge"),
):
    """Upload CSV, auto-detect cutoff, predict all ROAS horizons."""
    contents = await file.read()
    df = pd.read_csv(io.BytesIO(contents))
    result_df = _predict_df(df, model)
    output = result_df.to_csv(index=False)
    return Response(content=output, media_type="text/csv")


@app.post("/predict/json")
async def predict_json(body: dict):
    """Accept a single cohort as JSON, return predictions for all horizons."""
    model_name = body.get("model", "ridge")
    row_data = {k: v for k, v in body.items() if k != "model"}
    df = pd.DataFrame([row_data])
    result_df = _predict_df(df, model_name)
    row = result_df.iloc[0].to_dict()
    return row


@app.get("/options")
def get_options():
    return {
        "channels": ["meta", "google", "tiktok", "applovin", "unity_ads"],
        "games": ["puzzle_blast", "kingdom_clash", "speed_racers"],
        "countries": ["US", "GB", "DE", "JP", "BR", "IN", "CA", "AU"],
        "platforms": ["ios", "android"],
        "bid_strategies": ["target_cpa", "target_roas", "max_installs"],
    }


@app.get("/traffic-light")
def get_traffic_light():
    return _traffic_light


SAMPLE_DATASETS = {
    "ua_portfolio_q1": {
        "label": "UA Portfolio Q1 2025",
        "description": "15 campaigns — Day 1 post-install signals",
        "file": "sample_top_performers_d1.csv",
    },
    "apac_ios_d3": {
        "label": "APAC iOS Cohorts",
        "description": "12 campaigns — Day 3 post-install signals",
        "file": "sample_top_performers_d3.csv",
    },
    "multi_channel_review": {
        "label": "Multi-Channel Review",
        "description": "15 campaigns across networks — Day 1 signals",
        "file": "test_d1.csv",
    },
    "budget_reallocation": {
        "label": "Budget Reallocation",
        "description": "15 campaigns — mixed performance for spend optimization",
        "file": "test_winners_losers_d1.csv",
    },
}


def _build_sample(name: str) -> pd.DataFrame | None:
    info = SAMPLE_DATASETS.get(name)
    if not info:
        return None
    path = DATA_DIR / info["file"]
    if not path.exists():
        return None
    return pd.read_csv(path)


@app.get("/samples")
def list_samples():
    return [
        {"name": k, "label": v["label"], "description": v["description"]}
        for k, v in SAMPLE_DATASETS.items()
    ]


@app.get("/samples/{name}")
def get_sample(name: str):
    if name not in SAMPLE_DATASETS:
        return Response(content="Unknown sample dataset", status_code=404)
    sample = _build_sample(name)
    if sample is None:
        return Response(content="No cohort data loaded", status_code=404)
    return Response(content=sample.to_csv(index=False), media_type="text/csv")
