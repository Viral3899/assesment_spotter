
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import LabelEncoder
from pathlib import Path

DATA_DIR = Path("data")
OUT_DIR = Path("outputs")
OUT_DIR.mkdir(exist_ok=True)

LEXINGTON_LAT, LEXINGTON_LON = 36.99152, -84.99876
FORT_WAYNE_LAT, FORT_WAYNE_LON = 41.31561, -85.36206

def load_data(path):
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])

    df["weight"] = df["weight"].abs()

    # to just impute with median rather than drop
    df["weight"] = df["weight"].fillna(df["weight"].median())
    df["market_index"] = df["market_index"].fillna(df["market_index"].median())

    return df

def add_features(df, encoders=None):
    df = df.copy()

    df["month"] = df["date"].dt.month
    df["dayofweek"] = df["date"].dt.dayofweek
    df["dayofmonth"] = df["date"].dt.day
    df["weekofyear"] = df["date"].dt.isocalendar().week.astype(int)
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["quarter"] = df["date"].dt.quarter

    df["log_distance"] = np.log1p(df["distance"])
    df["log_weight"] = np.log1p(df["weight"])

    df["dist_quote"] = df["distance"] * df["quote_signal"]
    df["dist_weight"] = df["distance"] * df["weight"]

    fit_mode = encoders is None
    if fit_mode:
        encoders = {}

    for col in ("pickup", "delivery", "equipment"):
        if fit_mode:
            le = LabelEncoder()
            df[col + "_enc"] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        else:
            known = {v: i for i, v in enumerate(encoders[col].classes_)}
            df[col + "_enc"] = df[col].astype(str).map(known).fillna(-1).astype(int)

    return df, encoders

FEATURES = [
    "distance", "log_distance",
    "weight", "log_weight",
    "market_index", "quote_signal",
    "pickup_lat", "pickup_lon",
    "delivery_lat", "delivery_lon",
    "pickup_enc", "delivery_enc", "equipment_enc",
    "month", "dayofweek", "dayofmonth",
    "weekofyear", "is_weekend", "quarter",
    "dist_weight", "dist_quote",
]

PARAMS = {
    "objective": "regression",
    "metric": ["rmse", "mae"],
    "learning_rate": 0.05,
    "num_leaves": 127,
    "min_child_samples": 30,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    "verbose": -1,
    "seed": 42,
}

print("loading data...")
train = load_data(DATA_DIR / "train_test.csv")
val = load_data(DATA_DIR / "validation.csv")

print(f"train: {train.shape}, val: {val.shape}")
print(f"train dates: {train['date'].min().date()} to {train['date'].max().date()}")
print(f"val dates:   {val['date'].min().date()} to {val['date'].max().date()}")

holdout_from = pd.Timestamp("2025-09-01")
tr = train[train["date"] < holdout_from].copy()
hv = train[train["date"] >= holdout_from].copy()
print(f"\nsplit: {len(tr):,} train / {len(hv):,} holdout (Sep-Oct)")

tr_feat, enc = add_features(tr)
hv_feat, _ = add_features(hv, encoders=enc)

X_tr, y_tr = tr_feat[FEATURES], tr_feat["posted_rate"]
X_hv, y_hv = hv_feat[FEATURES], hv_feat["posted_rate"]

print("\ntraining...")
dtrain = lgb.Dataset(X_tr, label=y_tr)
dval = lgb.Dataset(X_hv, label=y_hv, reference=dtrain)

model = lgb.train(
    PARAMS,
    dtrain,
    num_boost_round=2000,
    valid_sets=[dtrain, dval],
    valid_names=["train", "val"],
    callbacks=[
        lgb.early_stopping(50, verbose=False),
        lgb.log_evaluation(100),
    ],
)

best_rounds = model.best_iteration

hv_pred = model.predict(X_hv)
rmse = np.sqrt(mean_squared_error(y_hv, hv_pred))
mae = mean_absolute_error(y_hv, hv_pred)
mape = np.mean(np.abs((y_hv - hv_pred) / y_hv)) * 100

print(f"\nholdout results (Sep-Oct 2025):")
print(f"  RMSE: ${rmse:,.2f}")
print(f"  MAE:  ${mae:,.2f}")
print(f"  MAPE: {mape:.2f}%")

fi = pd.Series(model.feature_importance("gain"), index=FEATURES)
print("\ntop features:")
print(fi.sort_values(ascending=False).head(8).to_string())

print(f"\nretraining on all {len(train):,} rows (n_rounds={best_rounds})...")
full_feat, full_enc = add_features(train)
final_model = lgb.train(
    PARAMS,
    lgb.Dataset(full_feat[FEATURES], label=full_feat["posted_rate"]),
    num_boost_round=best_rounds,
    callbacks=[lgb.log_evaluation(-1)],
)

# --- validation predictions ---
print("predicting on validation set...")
val_feat, _ = add_features(val, encoders=full_enc)
val_preds = final_model.predict(val_feat[FEATURES])
val_preds = np.clip(val_preds, 50, None)

tmpl = pd.read_csv(DATA_DIR / "validation_predictions_template.csv")
pred_lookup = dict(zip(val["load_id"], val_preds))
tmpl["predicted_rate"] = tmpl["load_id"].map(pred_lookup)

assert tmpl["predicted_rate"].isnull().sum() == 0, "missing predictions!"
tmpl.to_csv(OUT_DIR / "validation_predictions.csv", index=False)
print(f"saved validation_predictions.csv ({len(tmpl):,} rows)")

# --- december chart ---
# so I'm using daily averages from the december rows in validation.csv
# (there are ~200 loads per day in val so the averages should be stable)
print("\ngenerating december predictions...")

dec_signals = (
    val[val["date"].dt.month == 12]
    .groupby("date")[["market_index", "quote_signal"]]
    .mean()
    .reset_index()
)

dec_raw = pd.read_csv(DATA_DIR / "december_chart_inputs.csv")
dec_raw["date"] = pd.to_datetime(dec_raw["date"])
dec = dec_raw.merge(dec_signals, on="date", how="left")

dec["market_index"] = dec["market_index"].fillna(dec["market_index"].median())
dec["quote_signal"] = dec["quote_signal"].fillna(dec["quote_signal"].median())

dec["pickup_lat"] = LEXINGTON_LAT
dec["pickup_lon"] = LEXINGTON_LON
dec["delivery_lat"] = FORT_WAYNE_LAT
dec["delivery_lon"] = FORT_WAYNE_LON
dec["weight"] = dec["weight"].abs()

dec_feat, _ = add_features(dec, encoders=full_enc)
dec_preds = np.clip(final_model.predict(dec_feat[FEATURES]), 50, None)
dec["predicted_rate"] = dec_preds

out_dec = dec[["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]].copy()
out_dec["date"] = out_dec["date"].dt.strftime("%Y-%m-%d")
out_dec.to_csv(OUT_DIR / "december_chart_inputs_out.csv", index=False)
print(f"saved december_chart_inputs_out.csv")
print(f"december rate range: ${dec_preds.min():.2f} - ${dec_preds.max():.2f}")

# DECEMBER FREIGHT RATE CHART

print("\ngenerating December freight rate chart...")

chart_df = pd.read_csv(
    OUT_DIR / "december_chart_inputs_out.csv"
)

chart_df["date"] = pd.to_datetime(
    chart_df["date"]
)

chart_df["predicted_rate"] = pd.to_numeric(
    chart_df["predicted_rate"],
    errors="coerce"
)

chart_df = chart_df.dropna(
    subset=["date", "predicted_rate"]
)

# Daily statistics
daily_rates = (
    chart_df
    .groupby("date")["predicted_rate"]
    .agg(
        average="mean",
        minimum="min",
        maximum="max"
    )
    .reset_index()
    .sort_values("date")
)

# Chart 1: Daily average predicted freight rate

import matplotlib.pyplot as plt

plt.figure(figsize=(14, 7))

plt.plot(
    daily_rates["date"],
    daily_rates["average"],
    marker="o",
    linewidth=2,
    label="Average Predicted Rate"
)

plt.fill_between(
    daily_rates["date"],
    daily_rates["minimum"],
    daily_rates["maximum"],
    alpha=0.15,
    label="Daily Prediction Range"
)

plt.title(
    "December 2025 Freight Rate Prediction",
    fontsize=16
)

plt.xlabel(
    "Date",
    fontsize=12
)

plt.ylabel(
    "Predicted Freight Rate ($)",
    fontsize=12
)

plt.xticks(
    rotation=45
)

plt.grid(
    True,
    alpha=0.25
)

plt.legend()

plt.tight_layout()

chart_path = (
    OUT_DIR /
    "december_freight_rate_chart.png"
)

plt.savefig(
    chart_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print(
    f"saved chart: {chart_path}"
)

# Chart summary

print("\nChart summary:")
print(
    f"Total December loads: {len(chart_df):,}"
)

print(
    f"Average predicted rate: "
    f"${chart_df['predicted_rate'].mean():,.2f}"
)

print(
    f"Minimum predicted rate: "
    f"${chart_df['predicted_rate'].min():,.2f}"
)

print(
    f"Maximum predicted rate: "
    f"${chart_df['predicted_rate'].max():,.2f}"
)

print(
    f"Median predicted rate: "
    f"${chart_df['predicted_rate'].median():,.2f}"
)

print("\nAll charts generated successfully.")
print("\ndone.")
