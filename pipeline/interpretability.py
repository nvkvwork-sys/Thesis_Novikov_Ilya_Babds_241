import numpy as np
import pandas as pd
import shap


def extract_linear_coefficients(model, feature_names: list[str]) -> list[dict]:
    coefs = model.coef_
    result = [
        {"feature": name, "importance": round(float(c), 6)}
        for name, c in zip(feature_names, coefs)
    ]
    result.sort(key=lambda x: abs(x["importance"]), reverse=True)
    return result


def extract_feature_importance(model, feature_names: list[str]) -> list[dict]:
    importances = model.feature_importances_
    result = [
        {"feature": name, "importance": round(float(imp), 6)}
        for name, imp in zip(feature_names, importances)
    ]
    result.sort(key=lambda x: x["importance"], reverse=True)
    return result


def extract_shap_summary(model, X: pd.DataFrame, top_n: int = 20) -> list[dict]:
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    mean_abs = np.abs(shap_values).mean(axis=0)
    result = [
        {"feature": name, "mean_abs_shap": round(float(val), 6)}
        for name, val in zip(X.columns, mean_abs)
    ]
    result.sort(key=lambda x: x["mean_abs_shap"], reverse=True)
    return result[:top_n]


def decompose_prediction(model, feature_names: list[str], X_row: pd.Series) -> list[dict]:
    """Decompose a single Ridge/linear prediction into per-feature contributions.
    contribution_i = coefficient_i * feature_value_i"""
    coefs = model.coef_
    intercept = model.intercept_
    contributions = []
    for name, coef, val in zip(feature_names, coefs, X_row.values):
        contributions.append({
            "feature": name,
            "coefficient": round(float(coef), 6),
            "value": round(float(val), 6),
            "contribution": round(float(coef * val), 6),
        })
    contributions.sort(key=lambda x: abs(x["contribution"]), reverse=True)
    return contributions
