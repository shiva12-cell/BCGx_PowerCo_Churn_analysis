"""
BCG X Data Science Job Simulation (Forage) — Task 3: Feature Engineering
------------------------------------------------------------------------
Standalone, submission-ready Python script following the 4-step framework:
  1. Remove irrelevant, constant, or nearly identical columns
  2. Expand existing columns (especially date columns) into informative features
  3. Combine columns to create stronger domain/price-sensitivity features
  4. Merge client_data and price_data cleanly on `id`

Outputs:
  - data/processed/clean_data_after_feature_engineering.csv (model-ready dataset)
"""

import os
import numpy as np
import pandas as pd


def load_clean_data(base_dir: str):
    """Load raw datasets and apply initial post-EDA cleaning."""
    client_path = os.path.join(base_dir, "data", "raw", "client_data.csv")
    price_path = os.path.join(base_dir, "data", "raw", "price_data.csv")

    client_df = pd.read_csv(client_path)
    price_df = pd.read_csv(price_path)

    # Post-EDA cleaning: drop exact duplicates (if any) and keep only matching IDs
    client_df = client_df.drop_duplicates().copy()
    price_df = price_df.drop_duplicates().copy()
    price_df = price_df[price_df["id"].isin(client_df["id"])].copy()

    # Parse date columns cleanly
    date_cols = ["date_activ", "date_end", "date_modif_prod", "date_renewal"]
    for col in date_cols:
        client_df[col] = pd.to_datetime(client_df[col], errors="coerce")
    price_df["price_date"] = pd.to_datetime(price_df["price_date"], errors="coerce")
    price_df = price_df.sort_values(["id", "price_date"]).reset_index(drop=True)

    return client_df, price_df, date_cols


def step1_remove_redundant_columns(client_df: pd.DataFrame):
    """Step 1: Identify and remove constant or nearly identical columns."""
    removed = []

    # 1a. Constant (single unique value) columns
    const_cols = [c for c in client_df.columns if client_df[c].nunique(dropna=False) <= 1]
    if const_cols:
        client_df = client_df.drop(columns=const_cols)
        removed.extend(const_cols)

    # 1b. Near-identical pair check: margin_gross_pow_ele vs. margin_net_pow_ele
    corr_margin = client_df["margin_gross_pow_ele"].corr(client_df["margin_net_pow_ele"])
    print(f"[Step 1] Corr(margin_gross_pow_ele, margin_net_pow_ele) = {corr_margin:.6f}")
    if corr_margin > 0.99:
        client_df = client_df.drop(columns=["margin_gross_pow_ele"])
        removed.append("margin_gross_pow_ele")

    print(f"[Step 1] Removed columns: {removed}")
    return client_df, removed


def step2_expand_features(client_df: pd.DataFrame, date_cols: list):
    """Step 2: Expand date columns and apply log transforms to skewed metrics."""
    df = client_df.copy()
    ref_date = pd.Timestamp("2016-01-01")

    # 2a. Expand date columns into calendar components + month deltas
    for col in date_cols:
        prefix = col.replace("date_", "")
        df[f"{prefix}_year"] = df[col].dt.year
        df[f"{prefix}_month"] = df[col].dt.month
        df[f"{prefix}_day"] = df[col].dt.day
        df[f"{prefix}_dayofyear"] = df[col].dt.dayofyear

    df["months_activ"] = (ref_date - df["date_activ"]).dt.days / 30.44
    df["months_to_end"] = (df["date_end"] - ref_date).dt.days / 30.44
    df["months_modif_prod"] = (ref_date - df["date_modif_prod"]).dt.days / 30.44
    df["months_renewal"] = (df["date_renewal"] - ref_date).dt.days / 30.44
    df["contract_duration_months"] = (df["date_end"] - df["date_activ"]).dt.days / 30.44

    # 2b. Binary & missingness indicators (retain sentinel "MISSING" signal)
    df["has_gas_bin"] = (df["has_gas"] == "t").astype(int)
    df["is_channel_missing"] = (df["channel_sales"] == "MISSING").astype(int)
    df["is_origin_missing"] = (df["origin_up"] == "MISSING").astype(int)

    # 2c. Log10(x + 1) transforms for heavily right-skewed columns
    skew_cols = [
        "cons_12m",
        "cons_gas_12m",
        "cons_last_month",
        "forecast_cons_12m",
        "forecast_cons_year",
        "imp_cons",
        "net_margin",
    ]
    for col in skew_cols:
        df[f"log10_{col}"] = np.log10(np.clip(df[col], a_min=0, a_max=None) + 1)

    # Drop raw datetime and redundant string gas column after expansion
    df = df.drop(columns=date_cols + ["has_gas"])
    print(f"[Step 2] Shape after expanding client & date features: {df.shape}")
    return df


def step3_combine_columns(df: pd.DataFrame, price_df: pd.DataFrame):
    """Step 3: Combine existing columns into domain ratios and price-sensitivity features."""
    # 3a. Client domain ratios
    df = df.copy()
    df["cons_last_month_ratio"] = df["cons_last_month"] / (df["cons_12m"] / 12.0 + 1.0)
    df["forecast_vs_actual_cons_ratio"] = df["forecast_cons_12m"] / (df["cons_12m"] + 1.0)
    df["margin_per_kw"] = df["net_margin"] / (df["pow_max"] + 1.0)
    df["cons_per_product"] = df["cons_12m"] / (df["nb_prod_act"] + 1e-6)
    df["total_forecast_energy_price"] = (
        df["forecast_price_energy_off_peak"] + df["forecast_price_energy_peak"]
    )

    # 3b. Price period spreads & temporal differences
    pdf = price_df.copy()
    pdf["off_peak_peak_var_diff"] = pdf["price_off_peak_var"] - pdf["price_peak_var"]
    pdf["off_peak_mid_peak_var_diff"] = pdf["price_off_peak_var"] - pdf["price_mid_peak_var"]
    pdf["peak_mid_peak_var_diff"] = pdf["price_peak_var"] - pdf["price_mid_peak_var"]

    pdf["off_peak_peak_fix_diff"] = pdf["price_off_peak_fix"] - pdf["price_peak_fix"]
    pdf["off_peak_mid_peak_fix_diff"] = pdf["price_off_peak_fix"] - pdf["price_mid_peak_fix"]
    pdf["peak_mid_peak_fix_diff"] = pdf["price_peak_fix"] - pdf["price_mid_peak_fix"]

    base_price_cols = [
        "price_off_peak_var", "price_peak_var", "price_mid_peak_var",
        "price_off_peak_fix", "price_peak_fix", "price_mid_peak_fix",
    ]
    diff_cols = [
        "off_peak_peak_var_diff", "off_peak_mid_peak_var_diff", "peak_mid_peak_var_diff",
        "off_peak_peak_fix_diff", "off_peak_mid_peak_fix_diff", "peak_mid_peak_fix_diff",
    ]

    # Aggregations: mean, min, max
    agg_dict = {}
    for col in base_price_cols + diff_cols:
        agg_dict[f"{col}_mean"] = (col, "mean")
        agg_dict[f"{col}_min"] = (col, "min")
        agg_dict[f"{col}_max"] = (col, "max")
    price_agg = pdf.groupby("id").agg(**agg_dict)

    # Range (max - min)
    for col in base_price_cols:
        price_agg[f"{col}_range"] = price_agg[f"{col}_max"] - price_agg[f"{col}_min"]

    # Dec vs. Jan (last - first) difference
    first_p = pdf.groupby("id")[base_price_cols + diff_cols].first()
    last_p = pdf.groupby("id")[base_price_cols + diff_cols].last()
    dec_jan_diff = (last_p - first_p).add_suffix("_diff_dec_jan")

    # Second-half vs. First-half (H2 - H1) average difference
    pdf["month"] = pdf["price_date"].dt.month
    h1_mean = pdf[pdf["month"] <= 6].groupby("id")[base_price_cols].mean()
    h2_mean = pdf[pdf["month"] >= 7].groupby("id")[base_price_cols].mean()
    h2_h1_diff = (h2_mean - h1_mean).add_suffix("_h2_minus_h1")

    # Max single-month price increase
    mom_diff = pdf.groupby("id")[base_price_cols].diff()
    mom_diff["id"] = pdf["id"]
    max_mom_inc = mom_diff.groupby("id")[base_price_cols].max().add_suffix("_max_mom_inc")

    price_features = pd.concat([price_agg, dec_jan_diff, h2_h1_diff, max_mom_inc], axis=1).reset_index()
    print(f"[Step 3] Created {price_features.shape[1] - 1} aggregated price features.")
    return df, price_features


def step4_merge_datasets(client_feat_df: pd.DataFrame, price_features: pd.DataFrame):
    """Step 4: Merge engineered client and price datasets on `id`."""
    merged = client_feat_df.merge(price_features, on="id", how="left")

    # Fill any missing aggregated values defensively (0 for differences if any)
    na_cols = merged.columns[merged.isna().any()].tolist()
    if na_cols:
        merged[na_cols] = merged[na_cols].fillna(0.0)

    print(f"[Step 4] Merged dataset shape: {merged.shape} | Total NaNs: {merged.isna().sum().sum()}")
    return merged


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    print("Loading datasets from:", os.path.join(base_dir, "data", "raw"))
    client_df, price_df, date_cols = load_clean_data(base_dir)
    print(f"Initial client_df: {client_df.shape} | Filtered price_df: {price_df.shape}")

    client_df, _ = step1_remove_redundant_columns(client_df)
    client_feat_df = step2_expand_features(client_df, date_cols)
    client_feat_df, price_features = step3_combine_columns(client_feat_df, price_df)
    final_df = step4_merge_datasets(client_feat_df, price_features)

    # Also provide one-hot encoded categorical columns ready for modeling
    final_df = pd.get_dummies(final_df, columns=["channel_sales", "origin_up"], dtype=int)

    output_dir = os.path.join(base_dir, "data", "processed")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "clean_data_after_feature_engineering.csv")
    final_df.to_csv(output_path, index=False)
    print(f"\nSaved model-ready dataset to: {output_path}")
    print(f"Final shape: {final_df.shape} | Target churn rate: {final_df['churn'].mean() * 100:.2f}%")


if __name__ == "__main__":
    main()
