# BCG X PowerCo Churn Analysis

This repository contains my work for the PowerCo SME customer churn and pricing sensitivity case study. The goal was to check whether price changes are driving churn among PowerCo's SME clients and whether a blanket 20% discount would actually help retain customers.

## Project Structure

```
.
├── data/
│   ├── raw/
│   │   ├── client_data.csv              # 14,606 SME client records
│   │   ├── price_data.csv               # 193,002 monthly 2015 pricing records
│   │   └── data_for_predictions.csv     # Modeling dataset (14,606 rows)
│   └── processed/
│       ├── clean_data_after_eda.csv
│       ├── clean_data_after_feature_engineering.csv
│       └── engineered_features.csv
├── notebooks/
│   ├── BCGx_PowerCo_EDA.ipynb
│   ├── BCGx_PowerCo_Feature_Engineering_and_Model.ipynb
│   └── BCGx_PowerCo_Modeling_and_Evaluation.ipynb
├── src/
│   ├── run_eda.py
│   ├── run_feature_engineering.py
│   ├── feature_engineering_submission.py
│   └── run_modeling_eval.py
├── reports/
│   ├── PowerCo_Executive_Summary.pdf
│   ├── PowerCo_Executive_Summary.pptx
│   └── figures/                         # Exported charts (01 to 11)
├── docs/
│   └── Data_Description.pdf
├── requirements.txt
└── README.md
```

## Approach

1. Exploratory data analysis: Checked shapes, duplicates, missing values, and ID overlap across the 14,606 client rows and 193,002 monthly pricing rows (100% client ID match, 0 missing numeric values). Compared churn rates across fuel type, sales channels, consumption, margin, tenure, and 2015 price changes.
2. Feature engineering: Removed constant and near-duplicate columns, expanded date fields into useful tenure and timing features, built price-sensitivity and tariff-change features from the 2015 monthly pricing table, and merged the two tables cleanly on `id`.
3. Modeling and evaluation: Trained a Random Forest classifier on a stratified 75/25 split and checked accuracy, precision, recall, ROC-AUC, PR-AUC, feature importances, and net-margin impact across targeting thresholds.
4. Executive summary: Summarized findings and recommendations in a one-page steering committee slide (`reports/PowerCo_Executive_Summary.pdf`).

## Key Findings

- Overall churn rate is 9.7% (1,419 of 14,606 clients). Single-fuel electricity clients churned more than dual-fuel clients (10.1% vs. 8.2%), and churn varied clearly across sales channels (5.6% to 12.1%).
- Price changes alone are weak predictors of churn. Dec-Jan 2015 price-change correlations with churn are close to zero (-0.005 to +0.003), and non-price features (client activity, margin, and tenure) take the top 11 feature importance ranks.
- At the default 0.50 cutoff, the Random Forest model achieves ROC-AUC 0.70, precision 76.3%, PR-AUC 0.31 (vs. 0.10 random baseline), and recall 8.2% (29 of 355 churners caught in the test split).
- A blanket 20% discount hurts margin by giving discounts to loyal customers (estimated test-set net margin delta: -12.6k at 42% targeting). A targeted pilot on roughly the top 6% highest-risk, high-margin SMEs performs better (upper-bound margin delta of +5.5k at threshold 0.25).

## Recommendations

- Avoid blanket 20% discounts and instead run a 60-day targeted retention pilot with a holdout control group to measure true save rate and ROI.
- Focus on non-price levers such as dual-fuel bundling and renewal outreach.
- Improve recall before production rollout by adding external data (competitor pricing, service-ticket history, renewal feedback) and testing gradient-boosted models such as XGBoost or LightGBM.

## How to Run

Install the Python packages first:

```bash
pip install -r requirements.txt
```

Then run any of the scripts from the repository root:

```bash
python src/run_eda.py
python src/feature_engineering_submission.py
python src/run_feature_engineering.py
python src/run_modeling_eval.py
```

The notebooks in `notebooks/` walk through the same steps interactively with commentary and charts.

## Technologies Used

Python, pandas, numpy, matplotlib, seaborn, scikit-learn, Jupyter Notebook, PowerPoint.
