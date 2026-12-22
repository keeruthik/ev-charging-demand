import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)
from imblearn.over_sampling import RandomOverSampler, SMOTE, ADASYN
from imblearn.pipeline import Pipeline as ImbPipeline

# ---------- 1. DIAGNOSTIC ----------
print("="*60)
print("DIAGNOSTIC: unique values per categorical feature")
print("="*60)
df = pd.read_csv("data/processed/features.csv")
for col in ['Location', 'ChargerType', 'ChargerCompany', 'UserID']:
    if col in df.columns:
        print(f"{col:16s}: {df[col].nunique()} unique -> {df[col].unique()[:5]}")

# ---------- 2. Prepare X / y ----------
median_demand = df['Demand'].median()
df['Is_High_Demand'] = (df['Demand'] >= median_demand).astype(int)
print(f"\nMedian demand threshold: {median_demand:.2f}")
print("Class balance:\n", df['Is_High_Demand'].value_counts(normalize=True).to_dict())

drop_cols = ['Demand', 'Duration', 'StartDatetime', 'UserID', 'Is_High_Demand']
X = df.drop(columns=[c for c in drop_cols if c in df.columns])
y = df['Is_High_Demand']

cat_cols = X.select_dtypes(exclude=['number']).columns.tolist()
num_cols = X.select_dtypes(include=['number']).columns.tolist()
print(f"\nCat cols: {cat_cols}\nNum cols: {num_cols}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

preprocessor = ColumnTransformer([
    ('num', StandardScaler(), num_cols),
    ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
])

# ---------- 3. Sweep: fast models × all resamplers, slow models × None only ----------
fast_models = {
    "LogReg": LogisticRegression(max_iter=1000, random_state=42),
    "XGBoost": XGBClassifier(n_estimators=200, random_state=42,
                             eval_metric='logloss', n_jobs=-1),
    "LightGBM": LGBMClassifier(n_estimators=200, random_state=42,
                               verbose=-1, n_jobs=-1),
    "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42,
                                           n_jobs=-1),
}
slow_models = {
    "DecisionTree": DecisionTreeClassifier(max_depth=10, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=7, n_jobs=-1),
}

resamplers = {
    "None": None,
    "RandomOver": RandomOverSampler(random_state=42),
    "SMOTE": SMOTE(random_state=42),
    "ADASYN": ADASYN(random_state=42),
}

rows = []

def run_sweep(y_tr, y_te, label, resampler_names):
    print(f"\n{'='*60}\nEXPERIMENT: {label}\n{'='*60}")
    for res_name in resampler_names:
        resampler = resamplers[res_name]
        print(f"\n--- Resampling: {res_name} ---")
        for model_name, model in fast_models.items():
            steps = [('pre', preprocessor)]
            if resampler is not None:
                steps.append(('resample', resampler))
            steps.append(('model', model))
            pipe = ImbPipeline(steps)
            try:
                pipe.fit(X_train, y_tr)
            except ValueError as e:
                print(f"  {model_name:13s} SKIPPED — {e}")
                continue
            y_pred = pipe.predict(X_test)
            y_proba = pipe.predict_proba(X_test)[:, 1]
            rows.append({
                'Experiment': label, 'Resampler': res_name, 'Model': model_name,
                'Accuracy': accuracy_score(y_te, y_pred),
                'Precision': precision_score(y_te, y_pred, zero_division=0),
                'Recall': recall_score(y_te, y_pred, zero_division=0),
                'F1': f1_score(y_te, y_pred, zero_division=0),
                'ROC_AUC': roc_auc_score(y_te, y_proba),
            })
            print(f"  {model_name:13s} ROC-AUC={rows[-1]['ROC_AUC']:.4f} "
                  f"F1={rows[-1]['F1']:.4f}")

# --- Experiment 1: median split (50/50) ---
run_sweep(y_train, y_test, "Median 50/50",
          ["None", "RandomOver", "SMOTE", "ADASYN"])

# --- Experiment 2: 75th-percentile split (75/25, genuinely imbalanced) ---
p75 = df['Demand'].quantile(0.75)
df['Is_High_Demand_75'] = (df['Demand'] >= p75).astype(int)
print(f"\n75th percentile threshold: {p75:.2f}")
print("Class balance:", df['Is_High_Demand_75'].value_counts(normalize=True).to_dict())

_, _, y75_train, y75_test = train_test_split(
    X, df['Is_High_Demand_75'], test_size=0.2, random_state=42,
    stratify=df['Is_High_Demand_75']
)
run_sweep(y75_train, y75_test, "P75 75/25",
          ["None", "RandomOver", "SMOTE", "ADASYN"])

# --- Slow models (baseline only, 50/50 target) ---
print("\n--- Slow models (no resampling, 50/50) ---")
for model_name, model in slow_models.items():
    pipe = ImbPipeline([('pre', preprocessor), ('model', model)])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]
    rows.append({
        'Experiment': 'Median 50/50', 'Resampler': 'None', 'Model': model_name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred, zero_division=0),
        'Recall': recall_score(y_test, y_pred, zero_division=0),
        'F1': f1_score(y_test, y_pred, zero_division=0),
        'ROC_AUC': roc_auc_score(y_test, y_proba),
    })
    print(f"  {model_name:13s} ROC-AUC={rows[-1]['ROC_AUC']:.4f} F1={rows[-1]['F1']:.4f}")

# --- SVM on 10k subsample (50/50) ---
print("\n--- SVM on 10k subsample ---")
idx = np.random.RandomState(42).choice(len(X_train), 10000, replace=False)
svm_pipe = ImbPipeline([('pre', preprocessor),
                        ('model', SVC(probability=True, random_state=42))])
svm_pipe.fit(X_train.iloc[idx], y_train.iloc[idx])
y_pred = svm_pipe.predict(X_test)
y_proba = svm_pipe.predict_proba(X_test)[:, 1]
rows.append({
    'Experiment': 'Median 50/50', 'Resampler': 'None', 'Model': 'SVM (10k)',
    'Accuracy': accuracy_score(y_test, y_pred),
    'Precision': precision_score(y_test, y_pred, zero_division=0),
    'Recall': recall_score(y_test, y_pred, zero_division=0),
    'F1': f1_score(y_test, y_pred, zero_division=0),
    'ROC_AUC': roc_auc_score(y_test, y_proba),
})
print(f"  SVM           ROC-AUC={rows[-1]['ROC_AUC']:.4f} F1={rows[-1]['F1']:.4f}")

# --- Results ---
results = pd.DataFrame(rows).sort_values('ROC_AUC', ascending=False)
results.to_csv("data/processed/clf_results.csv", index=False)
print("\n" + "="*60)
print("TOP 10 (by ROC-AUC)")
print("="*60)
print(results.head(10).to_string(index=False))

# --- Save best pipeline (refit) ---
best = results.iloc[0]
print(f"\nBest: {best['Experiment']} | {best['Model']} + {best['Resampler']} "
      f"(ROC-AUC={best['ROC_AUC']:.4f}, F1={best['F1']:.4f})")

if 'SVM' not in best['Model']:
    # pick the right y
    y_tr_best = y75_train if best['Experiment'] == 'P75 75/25' else y_train
    r = resamplers.get(best['Resampler'])
    m = {**fast_models, **slow_models}.get(best['Model'])
    if m is not None:
        steps = [('pre', preprocessor)]
        if r is not None:
            steps.append(('resample', r))
        steps.append(('model', m))
        final_pipe = ImbPipeline(steps).fit(X_train, y_tr_best)
        joblib.dump(final_pipe, "models/clf_best.pkl")
        print("Saved -> models/clf_best.pkl")