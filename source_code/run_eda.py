import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="colorblind")
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, "reports", "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)

client_path = os.path.join(BASE_DIR, "data", "raw", "client_data.csv")
price_path = os.path.join(BASE_DIR, "data", "raw", "price_data.csv")

client_df = pd.read_csv(client_path)
price_df = pd.read_csv(price_path)

print("=" * 80)
print("1. DATASET SHAPES & BASIC INFO")
print("=" * 80)
print(f"client_df shape: {client_df.shape}")
print(f"price_df  shape: {price_df.shape}")
print(f"client_df unique IDs: {client_df['id'].nunique()}")
print(f"price_df  unique IDs: {price_df['id'].nunique()}")
overlap = set(client_df['id']).intersection(set(price_df['id']))
print(f"Overlapping IDs: {len(overlap)}")
print(f"client IDs missing from price_df: {client_df['id'].nunique() - len(overlap)}")
print(f"price IDs not in client_df: {price_df['id'].nunique() - len(overlap)}")
print(f"client_df exact duplicate rows: {client_df.duplicated().sum()}")
print(f"price_df  exact duplicate rows: {price_df.duplicated().sum()}")

print("\n--- client_df columns & dtypes ---")
print(client_df.dtypes.to_string())

print("\n--- price_df columns & dtypes ---")
print(price_df.dtypes.to_string())

print("\n" + "=" * 80)
print("2. MISSING VALUES & SENTINEL 'MISSING' STRINGS")
print("=" * 80)
print("client_df nulls:")
print(client_df.isnull().sum()[client_df.isnull().sum() > 0] if client_df.isnull().sum().sum() > 0 else "None (0 NaN values)")
print("\nprice_df nulls:")
print(price_df.isnull().sum()[price_df.isnull().sum() > 0] if price_df.isnull().sum().sum() > 0 else "None (0 NaN values)")

print("\nCheck 'MISSING' string values in object/string columns of client_df:")
for col in client_df.select_dtypes(include=["object", "string"]).columns:
    miss_cnt = (client_df[col] == "MISSING").sum()
    if miss_cnt > 0:
        print(f"  {col}: {miss_cnt} ({miss_cnt / len(client_df) * 100:.2f}%)")

print("\n" + "=" * 80)
print("3. CHURN DISTRIBUTION")
print("=" * 80)
churn_counts = client_df["churn"].value_counts()
churn_pct = client_df["churn"].value_counts(normalize=True) * 100
for val in sorted(churn_counts.index):
    print(f"  churn = {val}: {churn_counts[val]:,} ({churn_pct[val]:.2f}%)")

print("\n" + "=" * 80)
print("4. CLIENT NUMERIC SUMMARY & ANOMALIES")
print("=" * 80)
num_cols = client_df.select_dtypes(include=[np.number]).columns.tolist()
desc = client_df[num_cols].describe().T[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]]
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 160)
print(desc.round(3).to_string())

print("\nNegative value counts in client_df:")
for col in num_cols:
    neg = (client_df[col] < 0).sum()
    if neg > 0:
        print(f"  {col}: {neg}")

print("\nZero value counts (notable columns) in client_df:")
for col in ["cons_12m", "cons_gas_12m", "cons_last_month", "forecast_cons_12m", "forecast_cons_year", "imp_cons", "net_margin", "margin_gross_pow_ele", "margin_net_pow_ele", "forecast_discount_energy"]:
    if col in client_df.columns:
        z = (client_df[col] == 0).sum()
        print(f"  {col}: {z:,} ({z / len(client_df) * 100:.2f}%)")

print("\nSkewness (top numeric features):")
print(client_df[num_cols].skew().sort_values(ascending=False).round(2).to_string())

print("\n" + "=" * 80)
print("5. DATE COLUMNS CHECK")
print("=" * 80)
date_cols = ["date_activ", "date_end", "date_modif_prod", "date_renewal"]
for col in date_cols:
    dt = pd.to_datetime(client_df[col], errors="coerce")
    print(f"  {col}: min={dt.min().date()}, max={dt.max().date()}, nulls_after_parse={dt.isna().sum()}")

price_df["price_date"] = pd.to_datetime(price_df["price_date"], errors="coerce")
print(f"  price_date: min={price_df['price_date'].min().date()}, max={price_df['price_date'].max().date()}, unique_dates={price_df['price_date'].nunique()}")
print("  price records per client value counts:")
print(price_df.groupby("id").size().value_counts().sort_index().to_string())

print("\n" + "=" * 80)
print("6. PRICE DATA SUMMARY & ZERO/NEGATIVE CHECK")
print("=" * 80)
price_num_cols = [c for c in price_df.columns if c.startswith("price_") and c != "price_date"]
print(price_df[price_num_cols].describe().T[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]].round(4).to_string())
print("\nNegative values in price_df:")
for col in price_num_cols:
    print(f"  {col}: neg={(price_df[col] < 0).sum()}, zero={(price_df[col] == 0).sum()} ({(price_df[col] == 0).mean()*100:.2f}%)")

print("\n" + "=" * 80)
print("7. CHURN RATE BY KEY CATEGORICAL & DISCRETE FEATURES")
print("=" * 80)
for col in ["has_gas", "channel_sales", "origin_up"]:
    print(f"\n--- {col} ---")
    summary = client_df.groupby(col)["churn"].agg(["count", "sum", "mean"]).sort_values("count", ascending=False)
    summary["churn_pct"] = (summary["mean"] * 100).round(2)
    print(summary[["count", "sum", "churn_pct"]].to_string())

print("\n--- nb_prod_act ---")
prod_sum = client_df.groupby("nb_prod_act")["churn"].agg(["count", "sum", "mean"])
prod_sum["churn_pct"] = (prod_sum["mean"] * 100).round(2)
print(prod_sum[["count", "sum", "churn_pct"]].to_string())

print("\n--- num_years_antig ---")
antig_sum = client_df.groupby("num_years_antig")["churn"].agg(["count", "sum", "mean"])
antig_sum["churn_pct"] = (antig_sum["mean"] * 100).round(2)
print(antig_sum[["count", "sum", "churn_pct"]].to_string())

print("\n" + "=" * 80)
print("8. PRICE SENSITIVITY ANALYSIS (2015 PRICE CHANGES vs CHURN)")
print("=" * 80)
price_stats = price_df.groupby("id").agg(
    price_off_peak_var_mean=("price_off_peak_var", "mean"),
    price_peak_var_mean=("price_peak_var", "mean"),
    price_mid_peak_var_mean=("price_mid_peak_var", "mean"),
    price_off_peak_fix_mean=("price_off_peak_fix", "mean"),
    price_peak_fix_mean=("price_peak_fix", "mean"),
    price_mid_peak_fix_mean=("price_mid_peak_fix", "mean"),
    off_peak_var_diff_dec_jan=("price_off_peak_var", lambda x: x.iloc[-1] - x.iloc[0]),
    peak_var_diff_dec_jan=("price_peak_var", lambda x: x.iloc[-1] - x.iloc[0]),
    off_peak_fix_diff_dec_jan=("price_off_peak_fix", lambda x: x.iloc[-1] - x.iloc[0]),
    off_peak_var_range=("price_off_peak_var", lambda x: x.max() - x.min()),
    peak_var_range=("price_peak_var", lambda x: x.max() - x.min()),
    off_peak_fix_range=("price_off_peak_fix", lambda x: x.max() - x.min()),
)

# Proper sorted diff
price_sorted = price_df.sort_values(["id", "price_date"])
jan_df = price_sorted.groupby("id").first()
dec_df = price_sorted.groupby("id").last()
price_change = pd.DataFrame(index=jan_df.index)
for col in price_num_cols:
    price_change[f"{col}_diff_last_first"] = dec_df[col] - jan_df[col]
    price_change[f"{col}_mean"] = price_sorted.groupby("id")[col].mean()
    price_change[f"{col}_range"] = price_sorted.groupby("id")[col].max() - price_sorted.groupby("id")[col].min()

merged = client_df.merge(price_change.reset_index(), on="id", how="left")

# Correlations with churn for price sensitivity features
diff_cols = [c for c in merged.columns if c.endswith("_diff_last_first") or c.endswith("_range") or (c.startswith("price_") and c.endswith("_mean"))]
corrs = merged[diff_cols + ["churn"]].corr()["churn"].drop("churn").sort_values(key=abs, ascending=False)
print("Correlation of price level/change features with churn:")
print(corrs.round(4).to_string())

print("\nMean of key price differences (Last - First date in 2015) by churn status:")
print(merged.groupby("churn")[[f"{c}_diff_last_first" for c in price_num_cols]].mean().round(5).to_string())

print("\nMean of key client numeric features by churn status:")
key_client_cols = ["cons_12m", "cons_gas_12m", "cons_last_month", "forecast_cons_12m", "forecast_meter_rent_12m",
                   "margin_gross_pow_ele", "margin_net_pow_ele", "net_margin", "pow_max", "num_years_antig", "nb_prod_act",
                   "forecast_discount_energy"]
print(client_df.groupby("churn")[key_client_cols].mean().round(2).to_string())

print("\nMedian of key client numeric features by churn status:")
print(client_df.groupby("churn")[key_client_cols].median().round(2).to_string())

print("\nTop Pearson correlations of client numeric features with churn:")
client_corrs = client_df[num_cols].corr()["churn"].drop("churn").sort_values(key=abs, ascending=False)
print(client_corrs.round(4).to_string())

# Check Dec-Jan price sensitivity buckets (did price increase, stay same, or decrease?)
merged["off_peak_var_dir"] = np.where(
    merged["price_off_peak_var_diff_last_first"] > 0.001, "Increased (>+0.001)",
    np.where(merged["price_off_peak_var_diff_last_first"] < -0.001, "Decreased (<-0.001)", "Flat / Tiny Change")
)
print("\nChurn rate by off-peak variable price change direction (2015):")
print(merged.groupby("off_peak_var_dir")["churn"].agg(["count", "sum", lambda x: round(x.mean()*100, 2)]).rename(columns={"<lambda_0>": "churn_pct"}).to_string())

merged["off_peak_fix_dir"] = np.where(
    merged["price_off_peak_fix_diff_last_first"] > 0.01, "Increased (>+0.01)",
    np.where(merged["price_off_peak_fix_diff_last_first"] < -0.01, "Decreased (<-0.01)", "Flat / Tiny Change")
)
print("\nChurn rate by off-peak fixed price change direction (2015):")
print(merged.groupby("off_peak_fix_dir")["churn"].agg(["count", "sum", lambda x: round(x.mean()*100, 2)]).rename(columns={"<lambda_0>": "churn_pct"}).to_string())

# ============================================================================
# GENERATE CHARTS
# ============================================================================
# 1. Churn Distribution
fig, ax = plt.subplots(figsize=(6, 4.2))
colors = ["#2b6cb0", "#e53e3e"]
bars = ax.bar(["Retained (0)", "Churned (1)"], churn_counts.values, color=colors, width=0.55)
for bar, cnt, pct in zip(bars, churn_counts.values, churn_pct.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 250, f"{cnt:,}\n({pct:.1f}%)",
            ha="center", va="bottom", fontsize=11, fontweight="bold")
ax.set_title("PowerCo Customer Churn Distribution (n = 14,606)", fontsize=13, fontweight="bold", pad=12)
ax.set_ylabel("Number of Clients")
ax.set_ylim(0, churn_counts.max() * 1.18)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "01_churn_distribution.png"), dpi=150)
plt.close()

# 2. Churn by Categorical & Discrete Features
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
# has_gas
gas_df = client_df.groupby("has_gas")["churn"].mean().reset_index()
gas_df["churn_pct"] = gas_df["churn"] * 100
gas_df["label"] = gas_df["has_gas"].map({"f": "Electricity Only", "t": "Gas + Electricity"})
sns.barplot(data=gas_df, x="label", y="churn_pct", ax=axes[0], hue="label", legend=False, palette=["#2b6cb0", "#38a169"])
axes[0].set_title("Churn Rate by Gas Subscription", fontweight="bold")
axes[0].set_ylabel("Churn Rate (%)")
axes[0].set_xlabel("")
for p in axes[0].patches:
    axes[0].annotate(f"{p.get_height():.1f}%", (p.get_x() + p.get_width()/2., p.get_height() + 0.3), ha="center", fontsize=10, fontweight="bold")
axes[0].set_ylim(0, 14)

# channel_sales (top channels)
ch_df = client_df.groupby("channel_sales")["churn"].agg(["count", "mean"]).reset_index()
ch_df = ch_df[ch_df["count"] >= 100].sort_values("mean", ascending=False)
ch_df["churn_pct"] = ch_df["mean"] * 100
ch_df["short"] = ch_df["channel_sales"].apply(lambda s: s[:8] if s != "MISSING" else "MISSING")
sns.barplot(data=ch_df, x="short", y="churn_pct", ax=axes[1], hue="short", legend=False, palette="viridis")
axes[1].set_title("Churn Rate by Sales Channel (n ≥ 100)", fontweight="bold")
axes[1].set_ylabel("Churn Rate (%)")
axes[1].set_xlabel("Channel (truncated hash)")
axes[1].tick_params(axis="x", rotation=25)
for p in axes[1].patches:
    axes[1].annotate(f"{p.get_height():.1f}%", (p.get_x() + p.get_width()/2., p.get_height() + 0.3), ha="center", fontsize=9)
axes[1].set_ylim(0, 16)

# origin_up (top campaigns)
or_df = client_df.groupby("origin_up")["churn"].agg(["count", "mean"]).reset_index()
or_df = or_df[or_df["count"] >= 50].sort_values("mean", ascending=False)
or_df["churn_pct"] = or_df["mean"] * 100
or_df["short"] = or_df["origin_up"].apply(lambda s: s[:8] if s != "MISSING" else "MISSING")
sns.barplot(data=or_df, x="short", y="churn_pct", ax=axes[2], hue="short", legend=False, palette="magma")
axes[2].set_title("Churn Rate by Origin Campaign (n ≥ 50)", fontweight="bold")
axes[2].set_ylabel("Churn Rate (%)")
axes[2].set_xlabel("Campaign (truncated hash)")
axes[2].tick_params(axis="x", rotation=25)
for p in axes[2].patches:
    axes[2].annotate(f"{p.get_height():.1f}%", (p.get_x() + p.get_width()/2., p.get_height() + 0.3), ha="center", fontsize=9)
axes[2].set_ylim(0, 16)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "02_churn_by_categories.png"), dpi=150)
plt.close()

# 3. Consumption & Margin Distributions (Log scale / clipped for readability)
fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
dist_features = [
    ("cons_12m", "Past 12M Electricity Consumption (log10+1)"),
    ("forecast_cons_12m", "Forecast 12M Consumption (log10+1)"),
    ("net_margin", "Total Net Margin (clipped at 99th pct)"),
    ("pow_max", "Subscribed Power (clipped at 99th pct)"),
]
for ax, (col, title) in zip(axes.flatten(), dist_features):
    if "log10" in title:
        for ch, lbl, clr in [(0, "Retained (0)", "#2b6cb0"), (1, "Churned (1)", "#e53e3e")]:
            vals = np.log10(client_df.loc[(client_df["churn"] == ch) & (client_df[col] >= 0), col] + 1)
            sns.kdeplot(vals, ax=ax, label=lbl, color=clr, fill=True, alpha=0.25)
    else:
        cap = client_df[col].quantile(0.99)
        for ch, lbl, clr in [(0, "Retained (0)", "#2b6cb0"), (1, "Churned (1)", "#e53e3e")]:
            vals = client_df.loc[(client_df["churn"] == ch) & (client_df[col] <= cap), col]
            sns.kdeplot(vals, ax=ax, label=lbl, color=clr, fill=True, alpha=0.25)
    ax.set_title(title, fontweight="bold")
    ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "03_consumption_margin_distributions.png"), dpi=150)
plt.close()

# 4. Price Sensitivity: Churn by Price Change Direction
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
var_dir = merged.groupby("off_peak_var_dir")["churn"].agg(["count", "mean"]).reset_index()
var_dir["churn_pct"] = var_dir["mean"] * 100
order_v = ["Decreased (<-0.001)", "Flat / Tiny Change", "Increased (>+0.001)"]
var_dir = var_dir.set_index("off_peak_var_dir").reindex([o for o in order_v if o in var_dir["off_peak_var_dir"].values]).reset_index()
sns.barplot(data=var_dir, x="off_peak_var_dir", y="churn_pct", ax=axes[0], hue="off_peak_var_dir", legend=False, palette=["#38a169", "#718096", "#e53e3e"])
axes[0].set_title("Churn Rate vs. Off-Peak Energy Price Change (2015)", fontweight="bold")
axes[0].set_ylabel("Churn Rate (%)")
axes[0].set_xlabel("")
axes[0].tick_params(axis="x", rotation=15)
for p, cnt in zip(axes[0].patches, var_dir["count"]):
    axes[0].annotate(f"{p.get_height():.1f}%\n(n={cnt:,})", (p.get_x() + p.get_width()/2., p.get_height() + 0.3), ha="center", fontsize=9)
axes[0].set_ylim(0, 15)

fix_dir = merged.groupby("off_peak_fix_dir")["churn"].agg(["count", "mean"]).reset_index()
fix_dir["churn_pct"] = fix_dir["mean"] * 100
order_f = ["Decreased (<-0.01)", "Flat / Tiny Change", "Increased (>+0.01)"]
fix_dir = fix_dir.set_index("off_peak_fix_dir").reindex([o for o in order_f if o in fix_dir["off_peak_fix_dir"].values]).reset_index()
sns.barplot(data=fix_dir, x="off_peak_fix_dir", y="churn_pct", ax=axes[1], hue="off_peak_fix_dir", legend=False, palette=["#38a169", "#718096", "#e53e3e"])
axes[1].set_title("Churn Rate vs. Off-Peak Power (Fixed) Price Change (2015)", fontweight="bold")
axes[1].set_ylabel("Churn Rate (%)")
axes[1].set_xlabel("")
axes[1].tick_params(axis="x", rotation=15)
for p, cnt in zip(axes[1].patches, fix_dir["count"]):
    axes[1].annotate(f"{p.get_height():.1f}%\n(n={cnt:,})", (p.get_x() + p.get_width()/2., p.get_height() + 0.3), ha="center", fontsize=9)
axes[1].set_ylim(0, 15)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "04_price_sensitivity_churn.png"), dpi=150)
plt.close()

# 5. Correlation Heatmap (Client numeric + key price change features)
corr_cols = ["churn", "cons_12m", "cons_gas_12m", "cons_last_month", "forecast_cons_12m",
             "forecast_meter_rent_12m", "margin_gross_pow_ele", "margin_net_pow_ele",
             "net_margin", "pow_max", "num_years_antig", "nb_prod_act",
             "price_off_peak_var_diff_last_first", "price_off_peak_fix_diff_last_first"]
fig, ax = plt.subplots(figsize=(11, 8.5))
corr_mat = merged[corr_cols].corr()
mask = np.triu(np.ones_like(corr_mat, dtype=bool))
sns.heatmap(corr_mat, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", center=0,
            vmin=-1, vmax=1, ax=ax, square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
ax.set_title("Correlation Matrix: Client Metrics, Price Changes & Churn", fontsize=13, fontweight="bold", pad=12)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "05_correlation_heatmap.png"), dpi=150)
plt.close()

# 6. Monthly Average Prices Over 2015 by Churn
price_with_churn = price_df.merge(client_df[["id", "churn"]], on="id", how="inner")
monthly_price = price_with_churn.groupby(["price_date", "churn"])[["price_off_peak_var", "price_peak_var", "price_off_peak_fix"]].mean().reset_index()

fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
for ax, col, title in zip(
    axes,
    ["price_off_peak_var", "price_peak_var", "price_off_peak_fix"],
    ["Avg Off-Peak Energy Price", "Avg Peak Energy Price", "Avg Off-Peak Power (Fixed) Price"]
):
    for ch, lbl, clr in [(0, "Retained (0)", "#2b6cb0"), (1, "Churned (1)", "#e53e3e")]:
        sub = monthly_price[monthly_price["churn"] == ch]
        ax.plot(sub["price_date"], sub[col], marker="o", markersize=4, label=lbl, color=clr, linewidth=2)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("2015 Month")
    ax.tick_params(axis="x", rotation=30)
    ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "06_monthly_price_trends_by_churn.png"), dpi=150)
plt.close()

# 7. Churn Rate by Tenure (Antiquity) & Number of Active Products
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
antig_plot = client_df.groupby("num_years_antig")["churn"].agg(["count", "mean"]).reset_index()
antig_plot = antig_plot[antig_plot["count"] >= 30]
antig_plot["churn_pct"] = antig_plot["mean"] * 100
sns.barplot(data=antig_plot, x="num_years_antig", y="churn_pct", ax=axes[0], color="#2b6cb0")
axes[0].set_title("Churn Rate by Client Tenure (Years, n ≥ 30)", fontweight="bold")
axes[0].set_xlabel("Client Antiquity (Years)")
axes[0].set_ylabel("Churn Rate (%)")

prod_plot = client_df.groupby("nb_prod_act")["churn"].agg(["count", "mean"]).reset_index()
prod_plot = prod_plot[prod_plot["count"] >= 30]
prod_plot["churn_pct"] = prod_plot["mean"] * 100
sns.barplot(data=prod_plot, x="nb_prod_act", y="churn_pct", ax=axes[1], color="#dd6b20")
axes[1].set_title("Churn Rate by Number of Active Products (n ≥ 30)", fontweight="bold")
axes[1].set_xlabel("Number of Active Products")
axes[1].set_ylabel("Churn Rate (%)")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "07_churn_by_tenure_and_products.png"), dpi=150)
plt.close()

print("\nALL CHARTS SAVED TO:", OUTPUT_DIR)
