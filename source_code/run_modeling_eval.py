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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)

sns.set_theme(style="whitegrid", palette="colorblind")
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHARTS_DIR = os.path.join(BASE_DIR, "reports", "figures")
os.makedirs(CHARTS_DIR, exist_ok=True)

df = pd.read_csv(os.path.join(BASE_DIR, "data", "raw", "data_for_predictions.csv"))
print(f"Shape: {df.shape}")
print(f"Null values: {df.isna().sum().sum()}")
print(f"Duplicate rows: {df.duplicated().sum()}")
print(f"First 5 columns: {df.columns[:5].tolist()}")
print(f"Churn counts:\n{df['churn'].value_counts()}")
print(f"Churn rate: {df['churn'].mean()*100:.2f}%")

# Check non-numeric columns
non_num = df.select_dtypes(exclude=[np.number]).columns.tolist()
print(f"Non-numeric columns: {non_num}")

# Drop index column if present (e.g., Unnamed: 0) and id + target
drop_cols = [c for c in ["Unnamed: 0", "id", "churn"] if c in df.columns]
X = df.drop(columns=drop_cols)
y = df["churn"]
print(f"Feature matrix X shape: {X.shape}")

# Stratified 75/25 train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
print(f"X_train: {X_train.shape} (churn={y_train.mean()*100:.2f}%)")
print(f"X_test : {X_test.shape} (churn={y_test.mean()*100:.2f}%)")

# Train Random Forest (standard - matching BCG X starter pattern)
rf = RandomForestClassifier(
    n_estimators=1000,
    random_state=42,
    n_jobs=-1,
)
rf.fit(X_train, y_train)

probs = rf.predict_proba(X_test)[:, 1]
preds = rf.predict(X_test)

cm = confusion_matrix(y_test, preds)
tn, fp, fn, tp = cm.ravel()

print("\n" + "=" * 70)
print("RANDOM FOREST EVALUATION ON data_for_predictions.csv (thr = 0.50)")
print("=" * 70)
print(f"  Accuracy  : {accuracy_score(y_test, preds):.4f}")
print(f"  Precision : {precision_score(y_test, preds, zero_division=0):.4f}")
print(f"  Recall    : {recall_score(y_test, preds, zero_division=0):.4f}")
print(f"  F1-Score  : {f1_score(y_test, preds, zero_division=0):.4f}")
print(f"  ROC-AUC   : {roc_auc_score(y_test, probs):.4f}")
print(f"  PR-AUC    : {average_precision_score(y_test, probs):.4f}")
print(f"  Confusion : TN={tn:,}, FP={fp:,}, FN={fn:,}, TP={tp:,}")
print("\nClassification Report:")
print(classification_report(y_test, preds, target_names=["Retained (0)", "Churned (1)"]))

# Threshold sensitivity check (0.20, 0.25, 0.30, 0.50)
print("Threshold sweep (for recall/precision trade-off):")
for thr in [0.15, 0.20, 0.25, 0.30, 0.40, 0.50]:
    p_t = (probs >= thr).astype(int)
    print(f"  thr={thr:.2f} | Prec={precision_score(y_test, p_t):.4f} | Rec={recall_score(y_test, p_t):.4f} | F1={f1_score(y_test, p_t):.4f} | PredPos={p_t.sum():4d}")

# Also compare class_weight='balanced' briefly
rf_bal = RandomForestClassifier(n_estimators=1000, class_weight="balanced", random_state=42, n_jobs=-1)
rf_bal.fit(X_train, y_train)
probs_bal = rf_bal.predict_proba(X_test)[:, 1]
preds_bal = rf_bal.predict(X_test)
print("\nComparison — Random Forest (class_weight='balanced', thr = 0.50):")
print(f"  Accuracy={accuracy_score(y_test, preds_bal):.4f} | Prec={precision_score(y_test, preds_bal):.4f} | "
      f"Rec={recall_score(y_test, preds_bal):.4f} | F1={f1_score(y_test, preds_bal):.4f} | "
      f"ROC-AUC={roc_auc_score(y_test, probs_bal):.4f} | PR-AUC={average_precision_score(y_test, probs_bal):.4f}")

# Feature importances
fi = pd.DataFrame({"feature": X.columns, "importance": rf.feature_importances_}).sort_values("importance", ascending=False)
print("\nTOP 20 FEATURE IMPORTANCES:")
print(fi.head(20).to_string(index=False))

# Check share of price features
is_price = fi["feature"].str.contains("price|off_peak|peak|mid_peak|var_|fix_", case=False, regex=True)
print(f"\nPrice/tariff feature importance share: {fi.loc[is_price, 'importance'].sum()*100:.2f}% ({is_price.sum()} features)")

# Save charts
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
RocCurveDisplay.from_predictions(y_test, probs, name=f"RF (AUC={roc_auc_score(y_test, probs):.3f})", ax=axes[0])
axes[0].plot([0, 1], [0, 1], "k--", linewidth=1)
axes[0].set_title("ROC Curve (data_for_predictions.csv)", fontweight="bold")

PrecisionRecallDisplay.from_predictions(y_test, probs, name=f"RF (AP={average_precision_score(y_test, probs):.3f})", ax=axes[1])
axes[1].set_title("Precision-Recall Curve", fontweight="bold")

sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", cbar=False, ax=axes[2],
            xticklabels=["Pred: Retained", "Pred: Churned"],
            yticklabels=["Actual: Retained", "Actual: Churned"])
axes[2].set_title("Confusion Matrix (thr=0.50)", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(CHARTS_DIR, "10_rf_predictions_eval.png"), dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(10, 7.2))
top20 = fi.head(20).iloc[::-1]
bar_colors = ["#e53e3e" if any(k in f for k in ["price", "off_peak", "peak", "mid_peak", "var_", "fix_"]) else "#2b6cb0" for f in top20["feature"]]
ax.barh(top20["feature"], top20["importance"] * 100, color=bar_colors)
ax.set_title("Top 20 Feature Importances — Random Forest (data_for_predictions.csv)\nRed = Price/Tariff Features | Blue = Client / Margin / Tenure Features", fontsize=11.5, fontweight="bold")
ax.set_xlabel("Relative Importance (%)")
plt.tight_layout()
plt.savefig(os.path.join(CHARTS_DIR, "11_rf_predictions_feature_importance.png"), dpi=150)
plt.close()

print("\nCharts saved: 10_rf_predictions_eval.png, 11_rf_predictions_feature_importance.png")
