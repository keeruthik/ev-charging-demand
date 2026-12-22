# ⚡ EV Charging Demand Prediction & Usage Pattern Analysis

An end-to-end Machine Learning and Explainable AI project that analyzes EV charging session data, predicts charging demand (regression), classifies high-demand sessions (classification), explains model decisions using **SHAP** and **LIME**, and presents everything in an interactive **Streamlit dashboard**.

---

## 📌 Problem Statement

Develop a machine learning system to analyze EV charging station usage patterns and predict charging demand based on factors such as charger type, location, charging company, time of charging, and historical usage behavior.

The project covers:
1. **Regression** — Predict charging demand (kWh) of a session.
2. **Classification** — Predict whether a session is **High Demand** (≥ median) or **Normal Demand** (< median), including class-imbalance handling.
3. **Explainability** — SHAP & LIME to interpret which features drive predictions.
4. **Dashboard** — Interactive Streamlit app combining EDA, predictions, model comparison, and explanations.

---

## 🗂️ Project Structure

```text
ev-charging-demand/
│
├── data/
│   ├── raw/
│   │   └── charging_records.csv
│   └── processed/
│       ├── clean.csv
│       ├── features.csv
│       ├── reg_results.csv
│       └── clf_results.csv
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_regression.ipynb
│   ├── 05_classification.ipynb
│   └── 06_explainability.ipynb
│
├── src/
│   ├── data_cleaning.py
│   ├── features.py
│   ├── train_regression.py
│   ├── train_classification.py
│   └── explain.py
│
├── models/
│   ├── reg_best.pkl
│   ├── clf_best.pkl
│   └── ... (other model pickles)
│
├── reports/
│   ├── shap_clf_bar.png
│   ├── shap_clf_summary.png
│   ├── shap_reg_summary.png
│   └── lime_examples.md
│
├── app/
│   └── dashboard.py
│
├── .streamlit/
│   └── config.toml
│
├── requirements.txt
└── README.md