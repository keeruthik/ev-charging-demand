import warnings
warnings.filterwarnings("ignore")

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def main():
    print("Loading feature-engineered data...")
    df = pd.read_csv("data/processed/features.csv")

    # Target and features
    # Duration is dropped to prevent data leakage (Demand ≈ Duration * rate)
    drop_cols = ['Demand', 'Duration', 'StartDatetime', 'UserID']
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    y = df['Demand']

    cat_cols = X.select_dtypes(exclude=['number']).columns.tolist()
    num_cols = X.select_dtypes(include=['number']).columns.tolist()
    print(f"Categorical features: {cat_cols}")
    print(f"Numerical features  : {num_cols}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), num_cols), # numerical value into common scale
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols) # ML needs numerical inputs
    ])

    # All 6 required regression models
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=12, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, random_state=42),
        "XGBoost": XGBRegressor(n_estimators=200, random_state=42,
                                eval_metric='rmse', n_jobs=-1),
        "LightGBM": LGBMRegressor(n_estimators=200, random_state=42,
                                  verbose=-1, n_jobs=-1),
    }

    print("\n" + "="*70)
    print("REGRESSION MODEL COMPARISON — Predicting Charging Demand (kWh)")
    print("="*70)
    print(f"{'Model':<20} {'MAE':>8} {'MSE':>10} {'RMSE':>8} {'R²':>8}")
    print("-"*70)

    results = []
    best_r2 = -np.inf
    best_pipeline = None
    best_name = None

    for name, model in models.items():
        pipe = Pipeline([('preprocessor', preprocessor), ('model', model)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)

        # MAE - Mean Absolute Error , average absolute difference between actual and predicted values
        # MSE - Mean Squared Error ,average of squared prediction errors.
        # RMSE , Rooted MSE , MSE is expressed in squared units, whereas RMSE brings the error back to the original unit of the target variable.
       # R² tells us how well the model explains the variation in the actual target values.

        results.append({
            "Model": name, "MAE": round(mae, 4),
            "MSE": round(mse, 4), "RMSE": round(rmse, 4), "R2": round(r2, 4)
        })
        print(f"{name:<20} {mae:>8.3f} {mse:>10.3f} {rmse:>8.3f} {r2:>8.4f}") #prints the model's performance in a neatly aligned format.

        # Save each pipeline
        os.makedirs("models", exist_ok=True)
        safe_name = name.lower().replace(" ", "_")
        joblib.dump(pipe, f"models/reg_{safe_name}.pkl") #Saves the trained pipeline as a .pkl file.

        if r2 > best_r2:
            best_r2 = r2
            best_pipeline = pipe
            best_name = name

    # Save results table
    os.makedirs("data/processed", exist_ok=True)
    results_df = pd.DataFrame(results).sort_values("R2", ascending=False)
    results_df.to_csv("data/processed/reg_results.csv", index=False)

    # Save best model under a predictable name
    joblib.dump(best_pipeline, "models/reg_best.pkl")
    # Keep alias for dashboard compatibility
    joblib.dump(best_pipeline, "models/reg_XGBoost.pkl")

    print("-"*70)
    print(f"Best Regression Model: {best_name} (R² = {best_r2:.4f})")
    print("Saved -> models/reg_best.pkl & data/processed/reg_results.csv")


if __name__ == "__main__":
    main()