import pandas as pd
from sklearn.preprocessing import StandardScaler

CATEGORICAL_COLS = ["channel", "game", "country", "platform", "bid_strategy"]
CALENDAR_COLS = ["day_of_week", "is_weekend", "month"]

DELIVERY_COLS = [
    "impressions", "clicks", "installs", "spend",
    "cpm", "cpc", "ctr", "cvr", "cpi",
]

D1_ENGAGEMENT = ["retention_d1", "sessions_d1", "tutorial_completions"]
D1_REVENUE = ["iap_revenue_d1", "ad_revenue_d1"]

D3_ENGAGEMENT = ["retention_d3", "sessions_d3"]
D3_REVENUE = ["iap_revenue_d3", "ad_revenue_d3"]

TARGETS = ["roas_d7", "roas_d30", "roas_d60", "roas_d90", "roas_d120", "roas_d360"]

_FUTURE_DAYS = {
    "d1": [3, 7, 14, 30],
    "d3": [7, 14, 30],
}

def get_feature_columns(cutoff: str) -> list[str]:
    cols = DELIVERY_COLS + D1_ENGAGEMENT + D1_REVENUE + CATEGORICAL_COLS + CALENDAR_COLS
    if cutoff == "d3":
        cols = cols + D3_ENGAGEMENT + D3_REVENUE
    return cols

def validate_no_leakage(X: pd.DataFrame, cutoff: str) -> None:
    future_days = _FUTURE_DAYS[cutoff]
    for col in X.columns:
        for d in future_days:
            if f"_d{d}" in col:
                raise ValueError(
                    f"leakage: column '{col}' references day {d}, "
                    f"which is beyond the {cutoff} cutoff"
                )

def prepare_features(
    df: pd.DataFrame,
    cutoff: str,
    target: str,
) -> tuple[pd.DataFrame, pd.Series]:
    feature_cols = get_feature_columns(cutoff)
    num_cols = [c for c in feature_cols if c not in CATEGORICAL_COLS]
    cat_cols = [c for c in feature_cols if c in CATEGORICAL_COLS]
    X_num = df[num_cols].copy()
    X_cat = pd.get_dummies(df[cat_cols], drop_first=False).astype("uint8")
    X = pd.concat([X_num, X_cat], axis=1)
    y = df[target].copy()
    validate_no_leakage(X, cutoff)
    return X, y


def get_numeric_columns(cutoff: str) -> list[str]:
    feature_cols = get_feature_columns(cutoff)
    return [c for c in feature_cols if c not in CATEGORICAL_COLS]


def fit_scaler(X_train: pd.DataFrame, cutoff: str) -> StandardScaler:
    num_cols = get_numeric_columns(cutoff)
    actual_num = [c for c in num_cols if c in X_train.columns]
    scaler = StandardScaler()
    scaler.fit(X_train[actual_num])
    scaler._num_cols = actual_num
    return scaler


def apply_scaler(X: pd.DataFrame, scaler: StandardScaler) -> pd.DataFrame:
    X_scaled = X.copy()
    num_cols = scaler._num_cols
    actual_cols = [c for c in num_cols if c in X_scaled.columns]
    X_scaled[actual_cols] = scaler.transform(X_scaled[actual_cols])
    return X_scaled
