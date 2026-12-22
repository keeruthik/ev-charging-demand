import warnings
warnings.filterwarnings("ignore")

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.model_selection import train_test_split

def main():
    os.makedirs("reports", exist_ok=True)
    
    print("Loading features dataset...")
    df = pd.read_csv("data/processed/features.csv")
    
    # Recreate the exact 50/50 target and feature split used in training
    median_demand = df['Demand'].median()
    df['Is_High_Demand'] = (df['Demand'] >= median_demand).astype(int)
    
    drop_cols = ['Demand', 'Duration', 'StartDatetime', 'UserID', 'Is_High_Demand']
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    y_clf = df['Is_High_Demand']
    y_reg = df['Demand']
    
    # Same split as training
    X_train, X_test, y_clf_train, y_clf_test, y_reg_train, y_reg_test = train_test_split(
        X, y_clf, y_reg, test_size=0.2, random_state=42
    )
    
    # ---------------------------------------------------------
    # 1. CLASSIFIER SHAP (LightGBM + SMOTE from clf_best.pkl)
    # ---------------------------------------------------------
    print("\n--- Running SHAP on Best Classifier ---")
    clf_pipe = joblib.load("models/clf_best.pkl")
    pre_clf = clf_pipe.named_steps['pre']
    model_clf = clf_pipe.named_steps['model']
    
    X_test_trans_clf = pre_clf.transform(X_test)
    feature_names_clf = pre_clf.get_feature_names_out()
    
    explainer_clf = shap.TreeExplainer(model_clf)
    # Use a 2000-row sample so it runs fast
    sample_idx = np.random.RandomState(42).choice(len(X_test_trans_clf), 
                                                  min(2000, len(X_test_trans_clf)), 
                                                  replace=False)
    shap_values_clf = explainer_clf.shap_values(X_test_trans_clf[sample_idx])
    
    # Handle different SHAP return shapes (list vs array)
    if isinstance(shap_values_clf, list):
        shap_vals_plot = shap_values_clf[1]  # class 1 (High Demand)
    elif len(shap_values_clf.shape) == 3:
        shap_vals_plot = shap_values_clf[:, :, 1]
    else:
        shap_vals_plot = shap_values_clf
        
    # Global bar plot
    plt.figure()
    shap.summary_plot(shap_vals_plot, X_test_trans_clf[sample_idx],
                      feature_names=feature_names_clf, show=False)
    plt.tight_layout()
    plt.savefig("reports/shap_clf_summary.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # Bar importance plot
    plt.figure()
    shap.summary_plot(shap_vals_plot, X_test_trans_clf[sample_idx],
                      feature_names=feature_names_clf, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig("reports/shap_clf_bar.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved -> reports/shap_clf_summary.png & shap_clf_bar.png")
    
    # ---------------------------------------------------------
    # 2. REGRESSOR SHAP (XGBoost from reg_XGBoost.pkl)
    # ---------------------------------------------------------
    print("\n--- Running SHAP on Regression (XGBoost) ---")
    reg_pipe = joblib.load("models/reg_XGBoost.pkl")
    pre_reg = reg_pipe.named_steps['preprocessor']
    model_reg = reg_pipe.named_steps['model']
    
    X_test_trans_reg = pre_reg.transform(X_test)
    feature_names_reg = pre_reg.get_feature_names_out()
    
    explainer_reg = shap.TreeExplainer(model_reg)
    shap_values_reg = explainer_reg.shap_values(X_test_trans_reg[sample_idx])
    
    plt.figure()
    shap.summary_plot(shap_values_reg, X_test_trans_reg[sample_idx],
                      feature_names=feature_names_reg, show=False)
    plt.tight_layout()
    plt.savefig("reports/shap_reg_summary.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved -> reports/shap_reg_summary.png")
    
    # ---------------------------------------------------------
    # 3. LIME on Classifier (3 example predictions)
    # ---------------------------------------------------------
    print("\n--- Running LIME on 3 Example Sessions (Classifier) ---")
    # We run LIME on the preprocessed test data + model directly.
    # Convert sparse matrix to dense for LIME (subset only).
    X_dense = X_test_trans_clf[:2000].toarray() if hasattr(X_test_trans_clf[:2000], "toarray") else X_test_trans_clf[:2000]
    feature_names_arr = list(feature_names_clf)
    
    lime_explainer = LimeTabularExplainer(
        training_data=X_dense,
        feature_names=feature_names_arr,
        class_names=['Normal', 'High Demand'],
        mode='classification',
        discretize_continuous=True,
        random_state=42
    )
    
    # Pick 3 examples: index 0, index 1, index 2 from the sample
    # Find one predicted high, one predicted normal, one borderline
    preds_proba = model_clf.predict_proba(X_dense[:2000])[:, 1]
    idx_high = int(np.argmax(preds_proba))
    idx_low = int(np.argmin(preds_proba))
    idx_mid = int(np.argmin(np.abs(preds_proba - 0.5)))
    
    lime_examples = [
        ("High Demand Example", idx_high),
        ("Normal Demand Example", idx_low),
        ("Borderline Example", idx_mid),
    ]
    
    with open("reports/lime_examples.md", "w") as f:
        f.write("# LIME Explanations — Sample Classifier Predictions\n\n")
        
        for label, idx in lime_examples:
            print(f"  Explaining {label} (index {idx})...")
            exp = lime_explainer.explain_instance(
                X_dense[idx], model_clf.predict_proba, num_features=8
            )
            prob = preds_proba[idx]
            
            f.write(f"## {label}\n")
            f.write(f"- **Predicted probability of High Demand:** {prob:.3f}\n")
            f.write(f"- **Prediction:** {'High Demand' if prob >= 0.5 else 'Normal Demand'}\n\n")
            f.write("| Feature | Contribution |\n")
            f.write("|---------|--------------|\n")
            for feat, weight in exp.as_list():
                f.write(f"| {feat} | {weight:+.4f} |\n")
            f.write("\n")
            
    print("Saved -> reports/lime_examples.md")
    print("\nAll explainability outputs generated successfully.")

if __name__ == "__main__":
    main()