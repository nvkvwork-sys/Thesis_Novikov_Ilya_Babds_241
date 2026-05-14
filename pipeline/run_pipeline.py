import json
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from pipeline.features import prepare_features, get_feature_columns, fit_scaler, apply_scaler
from pipeline.models import get_model, AVAILABLE_MODELS
from pipeline.evaluate import generate_forward_chain_splits, compute_metrics
from pipeline.interpretability import (
    extract_feature_importance,
    extract_linear_coefficients,
    extract_shap_summary,
)

ROOT = Path(__file__).parent.parent
DATA_PATH = ROOT / "data" / "cohorts.csv"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

CUTOFFS = ["d1", "d3"]
TARGETS = ["roas_d7", "roas_d30", "roas_d60", "roas_d90", "roas_d120", "roas_d360"]
MODEL_NAMES = list(AVAILABLE_MODELS.keys())

LINEAR_MODELS = {"ols", "ridge"}
TREE_MODELS = {"lightgbm"}

# Break-even traffic light (same for all horizons)
# Green: ROAS >= 100% (profitable)
# Yellow: ROAS >= 80% (near break-even)
# Red: ROAS < 80% (not profitable)
TRAFFIC_LIGHT_THRESHOLD = {"green": 1.0, "yellow": 0.8}

# Ridge is the thesis primary model — always used for production predictions
PRIMARY_MODEL = "ridge"


def classify_traffic_light(pred: float) -> str:
    if pred >= TRAFFIC_LIGHT_THRESHOLD["green"]:
        return "green"
    elif pred >= TRAFFIC_LIGHT_THRESHOLD["yellow"]:
        return "yellow"
    else:
        return "red"


def run():
    print("Loading data...")
    df = pd.read_csv(DATA_PATH)
    print(f"  {len(df)} rows loaded")

    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    all_metrics = {}
    all_importance = {}
    best_models = {}
    all_trained = {}

    for cutoff in CUTOFFS:
        for target in TARGETS:
            print(f"\n{'='*60}")
            print(f"Task: {cutoff} -> {target}")
            print(f"{'='*60}")

            X, y = prepare_features(df, cutoff, target)
            feature_names = X.columns.tolist()
            splits = generate_forward_chain_splits(df)

            for model_name in MODEL_NAMES:
                print(f"\n  Model: {model_name}")
                fold_metrics = []
                needs_scaling = model_name in LINEAR_MODELS

                for fold_i, (train_idx, test_idx) in enumerate(splits):
                    X_train = X.iloc[train_idx]
                    y_train = y.iloc[train_idx].values
                    X_test = X.iloc[test_idx]
                    y_test = y.iloc[test_idx].values
                    spend_test = df.iloc[test_idx]["spend"].values

                    if needs_scaling:
                        scaler = fit_scaler(X_train, cutoff)
                        X_train_fit = apply_scaler(X_train, scaler)
                        X_test_fit = apply_scaler(X_test, scaler)
                    else:
                        X_train_fit = X_train
                        X_test_fit = X_test

                    model = get_model(model_name)
                    model.fit(X_train_fit, y_train)

                    preds = model.predict(X_test_fit)
                    preds = np.clip(preds, 0, None)
                    metrics = compute_metrics(y_test, preds, spend_test)
                    fold_metrics.append(metrics)
                    print(f"    Fold {fold_i+1}: MAE={metrics['mae']:.4f}  RMSE={metrics['rmse']:.4f}  R2={metrics['r_squared']:.4f}")

                agg = {}
                for metric_key in ["mae", "rmse", "smape", "weighted_mae", "r_squared"]:
                    vals = [fm[metric_key] for fm in fold_metrics]
                    agg[metric_key] = round(float(np.mean(vals)), 6)
                    agg[f"{metric_key}_std"] = round(float(np.std(vals)), 6)
                agg["per_fold"] = fold_metrics

                all_metrics.setdefault(model_name, {}).setdefault(cutoff, {})[target] = agg
                print(f"  -> Avg MAE: {agg['mae']:.4f} +/- {agg['mae_std']:.4f}  R2: {agg['r_squared']:.4f}")

                # Save every model trained on full data for comparison
                ct_key = (cutoff, target)
                final_model = get_model(model_name)
                if needs_scaling:
                    final_scaler = fit_scaler(X, cutoff)
                    X_full_scaled = apply_scaler(X, final_scaler)
                    final_model.fit(X_full_scaled, y.values)
                    all_trained.setdefault(ct_key, {})[model_name] = (final_model, agg["mae"], final_scaler)
                else:
                    final_model.fit(X, y.values)
                    all_trained.setdefault(ct_key, {})[model_name] = (final_model, agg["mae"], None)

                # Track Ridge as primary for predictions CSV
                if model_name == PRIMARY_MODEL:
                    best_models[ct_key] = (model_name, final_model, agg["mae"], final_scaler if needs_scaling else None)

            # Feature importance for all models (trained on full data once)
            for model_name in MODEL_NAMES:
                needs_scaling = model_name in LINEAR_MODELS
                full_model = get_model(model_name)

                if needs_scaling:
                    full_scaler = fit_scaler(X, cutoff)
                    X_scaled = apply_scaler(X, full_scaler)
                    full_model.fit(X_scaled, y.values)
                else:
                    full_model.fit(X, y.values)

                if model_name in LINEAR_MODELS:
                    imp = extract_linear_coefficients(full_model, feature_names)
                elif model_name in TREE_MODELS:
                    imp = extract_feature_importance(full_model, feature_names)
                else:
                    imp = []

                all_importance.setdefault(model_name, {}).setdefault(cutoff, {})[target] = imp

    # Save all models (for comparison dropdown) + mark primary
    print("\n\nSaving models...")
    for (cutoff, target), models_dict in all_trained.items():
        for model_name, (model, mae, scaler) in models_dict.items():
            path = MODELS_DIR / f"{model_name}_{cutoff}_{target}.joblib"
            joblib.dump({
                "model": model,
                "name": model_name,
                "mae": mae,
                "scaler": scaler,
                "feature_names": get_feature_columns(cutoff),
                "is_primary": model_name == PRIMARY_MODEL,
            }, path)
            tag = " (PRIMARY)" if model_name == PRIMARY_MODEL else ""
            print(f"  {path.name}: MAE={mae:.4f}{tag}")

    # Generate predictions CSV with traffic light
    print("\nGenerating predictions CSV...")
    pred_df = df.copy()
    for cutoff in CUTOFFS:
        for target in TARGETS:
            ct_key = (cutoff, target)
            model_name, model, _, scaler = best_models[ct_key]
            X, _ = prepare_features(df, cutoff, target)

            if scaler is not None:
                X = apply_scaler(X, scaler)

            preds = np.clip(model.predict(X), 0, None)
            col_name = f"pred_{target}_{cutoff}"
            pred_df[col_name] = np.round(preds, 4)
            pred_df[f"{col_name}_model"] = model_name
            pred_df[f"{col_name}_signal"] = [
                classify_traffic_light(p) for p in preds
            ]

    pred_df.to_csv(RESULTS_DIR / "predictions.csv", index=False)
    print(f"  Saved {len(pred_df)} rows to results/predictions.csv")

    # Save metrics
    with open(RESULTS_DIR / "metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)
    print("  Saved results/metrics.json")

    # Save feature importance
    with open(RESULTS_DIR / "feature_importance.json", "w") as f:
        json.dump(all_importance, f, indent=2)
    print("  Saved results/feature_importance.json")

    # SHAP for best tree-based models
    print("\nComputing SHAP values for best models...")
    shap_results = {}
    for (cutoff, target), (model_name, model, _, scaler) in best_models.items():
        if model_name in TREE_MODELS:
            X, _ = prepare_features(df, cutoff, target)
            sample = X.sample(min(1000, len(X)), random_state=42)
            shap_vals = extract_shap_summary(model, sample, top_n=20)
            shap_results[f"{cutoff}_{target}"] = {
                "model": model_name,
                "features": shap_vals,
            }
            print(f"  {cutoff}->{target}: {model_name}, top feature = {shap_vals[0]['feature']}")

    with open(RESULTS_DIR / "shap_values.json", "w") as f:
        json.dump(shap_results, f, indent=2)
    print("  Saved results/shap_values.json")

    # Save traffic light config
    with open(RESULTS_DIR / "traffic_light.json", "w") as f:
        json.dump(TRAFFIC_LIGHT_THRESHOLD, f, indent=2)
    print("  Saved results/traffic_light.json")

    # Print Ridge alpha selection summary
    print("\n\nRidge (primary model) alpha selection:")
    for (cutoff, target), (model_name, model, mae, _) in best_models.items():
        alpha = model.alpha_ if hasattr(model, "alpha_") else "N/A"
        print(f"  {cutoff}->{target}: alpha={alpha}, MAE={mae:.4f}")

    print("\nPipeline complete!")


if __name__ == "__main__":
    run()
