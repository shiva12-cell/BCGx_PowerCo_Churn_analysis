import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)

sns.set_theme(style="whitegrid", palette="colorblind")
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHARTS_DIR = os.path.join(BASE_DIR, "reports", "figures")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
os.makedirs(CHARTS_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)

# 1. Load datasets
client_df = pd.read_csv(os.path.join(BASE_DIR, "data", "raw", "client_data.csv"))
price_df = pd.read_csv(os.path.join(BASE_DIR, "data", "raw", "price_data.csv"))

# Restrict price_df to known clients
price_df = price_df[price_df["id"].isin(client_df["id"])].copy()
price_df["price_date"] = pd.to_datetime(price_df["price_date"])
price_df = price_df.sort_values(["id", "price_date"]).reset_index(drop=True)

# 2. Engineer price features from price_data
# 2a. Differences between off-peak, peak, and mid-peak periods
price_df["off_peak_peak_var_diff"] = price_df["price_off_peak_var"] - price_df["price_peak_var"]
price_df["off_peak_mid_peak_var_diff"] = price_df["price_off_peak_var"] - price_df["price_mid_peak_var"]
price_df["peak_mid_peak_var_diff"] = price_df["price_peak_var"] - price_df["price_mid_peak_var"]

price_df["off_peak_peak_fix_diff"] = price_df["price_off_peak_fix"] - price_df["price_peak_fix"]
price_df["off_peak_mid_peak_fix_diff"] = price_df["price_off_peak_fix"] - price_df["price_mid_peak_fix"]
price_df["peak_mid_peak_fix_diff"] = price_df["price_peak_fix"] - price_df["price_mid_peak_fix"]

# 2b. Annual mean & range per client
base_price_cols = [
    "price_off_peak_var", "price_peak_var", "price_mid_peak_var",
    "price_off_peak_fix", "price_peak_fix", "price_mid_peak_fix",
]
period_diff_cols = [
    "off_peak_peak_var_diff", "off_peak_mid_peak_var_diff", "peak_mid_peak_var_diff",
    "off_peak_peak_fix_diff", "off_peak_mid_peak_fix_diff", "peak_mid_peak_fix_diff",
]

agg_dict = {}
for col in base_price_cols + period_diff_cols:
    agg_dict[f"{col}_mean"] = (col, "mean")
    agg_dict[f"{col}_min"] = (col, "min")
    agg_dict[f"{col}_max"] = (col, "max")

price_features = price_df.groupby("id").agg(**agg_dict)

# 2c. Dec vs Jan (last - first) difference for base price cols & period diffs
first_prices = price_df.groupby("id")[base_price_cols + period_diff_cols].first()
last_prices = price_df.groupby("id")[base_price_cols + period_diff_cols].last()
dec_jan_diff = (last_prices - first_prices).add_suffix("_diff_dec_jan")

# 2d. Max absolute monthly jump & last 6 months vs first 6 months
price_df["month"] = price_df["price_date"].dt.month
first_half = price_df[price_df["month"] <= 6].groupby("id")[base_price_cols].mean()
second_half = price_df[price_df["month"] >= 7].groupby("id")[base_price_cols].mean()
half_diff = (second_half - first_half).add_suffix("_h2_minus_h1")

# 2e. Max single-month increase per client (especially off-peak var/fix)
price_df_shifted = price_df.groupby("id")[base_price_cols].diff()
price_df_shifted["id"] = price_df["id"]
max_jump = price_df_shifted.groupby("id")[base_price_cols].max().add_suffix("_max_mom_inc")

# 2f. Range (max - min)
for col in base_price_cols:
    price_features[f"{col}_range"] = price_features[f"{col}_max"] - price_features[f"{col}_min"]

price_all = pd.concat([price_features, dec_jan_diff, half_diff, max_jump], axis=1).reset_index()

# 3. Engineer client & date features
df = client_df.copy()

# Parse dates
ref_date = pd.Timestamp("2016-01-01")
date_cols = ["date_activ", "date_end", "date_modif_prod", "date_renewal"]
for col in date_cols:
    df[col] = pd.to_datetime(df[col], errors="coerce")

# Time delta features in months (approx 30.44 days/month)
df["months_activ"] = (ref_date - df["date_activ"]).dt.days / 30.44
df["months_to_end"] = (df["date_end"] - ref_date).dt.days / 30.44
df["months_modif_prod"] = (ref_date - df["date_modif_prod"]).dt.days / 30.44
df["months_renewal"] = (df["date_renewal"] - ref_date).dt.days / 30.44
df["contract_duration_months"] = (df["date_end"] - df["date_activ"]).dt.days / 30.44

# Year features
for col in date_cols:
    df[f"{col}_year"] = df[col].dt.year

# Binary gas flag
df["has_gas_bin"] = (df["has_gas"] == "t").astype(int)

# Log-transformed skewed features (keep originals too or use in modeling)
skew_cols = [
    "cons_12m", "cons_gas_12m", "cons_last_month",
    "forecast_cons_12m", "forecast_cons_year", "imp_cons", "net_margin",
]
for col in skew_cols:
    df[f"log10_{col}"] = np.log10(np.clip(df[col], a_min=0, a_max=None) + 1)

# Domain ratio features
df["cons_last_month_ratio"] = df["cons_last_month"] / (df["cons_12m"] / 12.0 + 1.0)
df["forecast_vs_actual_cons_ratio"] = df["forecast_cons_12m"] / (df["cons_12m"] + 1.0)
df["margin_per_kw"] = df["net_margin"] / (df["pow_max"] + 1.0)
df["margin_diff_gross_net"] = df["margin_gross_pow_ele"] - df["margin_net_pow_ele"]
df["is_channel_missing"] = (df["channel_sales"] == "MISSING").astype(int)
df["is_origin_missing"] = (df["origin_up"] == "MISSING").astype(int)

# Merge price features
df = df.merge(price_all, on="id", how="left")

# Handle any remaining NaNs (e.g., clients missing H1/H2 price months) using 0 for diffs
price_na_cols = df.columns[df.isna().any()].tolist()
print(f"Columns with NaNs after merge ({len(price_na_cols)}): {price_na_cols}")
for col in price_na_cols:
    df[col] = df[col].fillna(0.0)

# Save full engineered dataset
out_csv = os.path.join(PROCESSED_DIR, "engineered_features.csv")
df.to_csv(out_csv, index=False)
print(f"Saved engineered dataset: {out_csv} (shape: {df.shape})")

# 4. Prepare train/test split (STRICT featurization ordering!)
drop_cols = ["id", "churn", "has_gas"] + date_cols
cat_cols = ["channel_sales", "origin_up"]
num_cols = [c for c in df.columns if c not in drop_cols + cat_cols]

X = df[num_cols + cat_cols].copy()
y = df["churn"].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
print(f"\nTrain shape: {X_train.shape} (churn rate: {y_train.mean()*100:.2f}%)")
print(f"Test  shape: {X_test.shape} (churn rate: {y_test.mean()*100:.2f}%)")

# Build preprocessing + RandomForest pipelines
preprocessor = ColumnTransformer(
    transformers=[
        ("num", "passthrough", num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ]
)

models = {
    "RF_Standard": Pipeline([
        ("prep", preprocessor),
        ("clf", RandomForestClassifier(
            n_estimators=500,
            max_depth=None,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )),
    ]),
    "RF_Balanced": Pipeline([
        ("prep", preprocessor),
        ("clf", RandomForestClassifier(
            n_estimators=500,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )),
    ]),
}

print("\n" + "=" * 80)
print("MODEL EVALUATION ON 25% STRATIFIED TEST SET (n = {:,})".format(len(y_test)))
print("=" * 80)

results = {}
for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    probs = pipe.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    cm = confusion_matrix(y_test, preds)
    tn, fp, fn, tp = cm.ravel()
    metrics = {
        "Accuracy": accuracy_score(y_test, preds),
        "Precision": precision_score(y_test, preds, zero_division=0),
        "Recall": recall_score(y_test, preds, zero_division=0),
        "F1": f1_score(y_test, preds, zero_division=0),
        "ROC_AUC": roc_auc_score(y_test, probs),
        "PR_AUC": average_precision_score(y_test, probs),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    }
    results[name] = (pipe, probs, preds, metrics)
    print(f"\n--- {name} (threshold = 0.50) ---")
    for k in ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC"]:
        print(f"  {k:10s}: {metrics[k]:.4f}")
    print(f"  Confusion : TN={tn:,}, FP={fp:,}, FN={fn:,}, TP={tp:,}")

# Best model by ROC_AUC for feature importance & discount analysis
best_name = max(results, key=lambda k: results[k][3]["ROC_AUC"])
best_pipe, best_probs, best_preds, best_metrics = results[best_name]
print(f"\nSelected model for deep dive: {best_name} (ROC-AUC = {best_metrics['ROC_AUC']:.4f})")

# Extract feature importances
ohe_names = best_pipe.named_steps["prep"].named_transformers_["cat"].get_feature_names_out(cat_cols).tolist()
all_feature_names = num_cols + ohe_names
importances = best_pipe.named_steps["clf"].feature_importances_
fi_df = pd.DataFrame({"feature": all_feature_names, "importance": importances}).sort_values("importance", ascending=False)

print("\nTOP 20 MOST IMPORTANT FEATURES:")
print(fi_df.head(20).to_string(index=False))

# Check share of importance from price-related features
is_price_feat = fi_df["feature"].str.contains("price|off_peak|peak|mid_peak", case=False, regex=True)
price_imp_share = fi_df.loc[is_price_feat, "importance"].sum() * 100
price_diff_feat = fi_df["feature"].str.contains("diff_dec_jan|h2_minus_h1|max_mom_inc|_range", case=False, regex=True) & is_price_feat
price_diff_share = fi_df.loc[price_diff_feat, "importance"].sum() * 100
print(f"\nTotal importance share of ALL price features      : {price_imp_share:.2f}% ({is_price_feat.sum()} features)")
print(f"Total importance share of price CHANGE features   : {price_diff_share:.2f}% ({price_diff_feat.sum()} features)")

# 5. Business impact check: 20% discount threshold sweep on test set
# Assume saving a churner retains their annual net_margin (or 80% with 20% discount);
# giving 20% discount to a non-churner loses 20% of their net_margin (simplified PowerCo sensitivity check).
test_eval = df.loc[X_test.index, ["id", "churn", "net_margin"]].copy()
test_eval["pred_prob"] = best_probs

print("\n" + "=" * 80)
print("20% DISCOUNT THRESHOLD SWEEP (TEST SET NET MARGIN IMPACT)")
print("=" * 80)
for thr in [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]:
    targeted = test_eval["pred_prob"] >= thr
    # Without discount: retain net_margin for churn==0, lose 100% for churn==1
    baseline_margin = test_eval.loc[test_eval["churn"] == 0, "net_margin"].sum()
    # With 20% discount to targeted (assume 100% save rate upper bound for illustration):
    # - untargeted non-churn: 100% net_margin
    # - targeted non-churn:    80% net_margin (20% discount cost)
    # - targeted churner:      80% net_margin (saved, minus 20% discount)
    # - untargeted churner:     0% net_margin
    new_margin = (
        test_eval.loc[(~targeted) & (test_eval["churn"] == 0), "net_margin"].sum()
        + 0.80 * test_eval.loc[targeted, "net_margin"].sum()
    )
    delta = new_margin - baseline_margin
    tp = int(((targeted) & (test_eval["churn"] == 1)).sum())
    fp = int(((targeted) & (test_eval["churn"] == 0)).sum())
    rec = tp / max(1, (test_eval["churn"] == 1).sum())
    print(f"  thr={thr:.2f} | targeted={int(targeted.sum()):4d} ({targeted.mean()*100:5.1f}%) | TP={tp:3d} FP={fp:4d} | recall={rec*100:5.1f}% | max margin delta={delta:+10,.0f}")

# 6. Save Charts
# Chart 8: Top 20 Feature Importances
fig, ax = plt.subplots(figsize=(10, 7.2))
top20 = fi_df.head(20).iloc[::-1]
bar_colors = [
    "#e53e3e" if any(k in f for k in ["price", "off_peak", "peak", "mid_peak"])
    else "#2b6cb0"
    for f in top20["feature"]
]
ax.barh(top20["feature"], top20["importance"] * 100, color=bar_colors)
ax.set_title(f"Top 20 Feature Importances ({best_name})\nRed = Price Features | Blue = Client / Contract / Margin Features", fontsize=12, fontweight="bold", pad=10)
ax.set_xlabel("Relative Importance (%)")
plt.tight_layout()
plt.savefig(os.path.join(CHARTS_DIR, "08_feature_importance.png"), dpi=150)
plt.close()

# Chart 9: Model Evaluation (ROC + PR + Confusion Matrix)
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
RocCurveDisplay.from_predictions(y_test, results["RF_Standard"][1], name=f"RF_Standard (AUC={results['RF_Standard'][3]['ROC_AUC']:.3f})", ax=axes[0])
RocCurveDisplay.from_predictions(y_test, results["RF_Balanced"][1], name=f"RF_Balanced (AUC={results['RF_Balanced'][3]['ROC_AUC']:.3f})", ax=axes[0])
axes[0].plot([0, 1], [0, 1], "k--", linewidth=1)
axes[0].set_title("ROC Curve Comparison", fontweight="bold")

PrecisionRecallDisplay.from_predictions(y_test, results["RF_Standard"][1], name=f"RF_Standard (AP={results['RF_Standard'][3]['PR_AUC']:.3f})", ax=axes[1])
PrecisionRecallDisplay.from_predictions(y_test, results["RF_Balanced"][1], name=f"RF_Balanced (AP={results['RF_Balanced'][3]['PR_AUC']:.3f})", ax=axes[1])
axes[1].set_title("Precision-Recall Curve Comparison", fontweight="bold")

cm = confusion_matrix(y_test, best_preds)
sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", cbar=False, ax=axes[2],
            xticklabels=["Pred: Retained", "Pred: Churned"],
            yticklabels=["Actual: Retained", "Actual: Churned"])
axes[2].set_title(f"Confusion Matrix ({best_name}, thr=0.50)", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(CHARTS_DIR, "09_model_evaluation.png"), dpi=150)
plt.close()

print("\nCharts saved: 08_feature_importance.png, 09_model_evaluation.png")
