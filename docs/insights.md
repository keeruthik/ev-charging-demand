# EV Charging Demand — Key Insights

## 1. Demand is heavily time-driven
- Peak average demand occurs at **23:00 (11 PM)** — late evening / nighttime charging dominates.
- **Time of day** (`Hour_Cos` / `Hour_Sin`) is the **#1 driver** in both SHAP and LIME explanations.
- Evenings have the highest high-demand rate; early morning and midday show lower demand.
- **Business meaning:** operators can schedule maintenance and staffing around late-evening peaks and manage load congestion during these hours.

## 2. Location matters significantly
- **Apartment locations have the highest average demand**, followed by hotels and public areas.
- Location is the **top categorical signal** in SHAP/LIME — more influential than charger company or charger type.
- **Business meaning:** infrastructure expansion should prioritise apartment/residential zones where demand is consistently high.

## 3. Charger type has moderate but real influence
- Certain charger types are associated with higher-demand sessions.
- Charger type is a consistent secondary driver in both classifier and regression SHAP outputs.
- **Business meaning:** charger mix at a site should match expected session demand — high-demand sites benefit from higher-capacity chargers.

## 4. Charger company has minimal impact
- `ChargerCompany` contributes the least among categorical features.
- Demand patterns depend more on **when** and **where** charging happens than on **who** operates the charger.
- **Business meaning:** operators compete on location and availability more than brand alone.

## 5. Demand is primarily duration-driven — why R² is modest
- Raw `Demand ≈ Duration × charging rate`; including `Duration` would give a trivial ~99% R².
- `Duration` was deliberately excluded to avoid **data leakage**.
- Best regression model (XGBoost): **R² ≈ 0.26**, **RMSE ≈ 11.56 kWh**, **MAE ≈ 8.56 kWh**.
- **Business meaning:** realistic ceiling for context-only prediction — the remainder is genuinely session-duration driven.

## 6. High-demand classification is learnable but hard
- Best classifier: **LightGBM + SMOTE** → **ROC-AUC 0.774, F1 0.712, Accuracy 0.702**.
- The model meaningfully separates High from Normal sessions using temporal + location features alone.
- **Business meaning:** operators can flag likely high-demand sessions in advance to plan capacity.

## 7. Class imbalance handling matters on stricter targets
- On the 50/50 median split, resampling had negligible effect (classes already balanced).
- On the **75/25 imbalanced split**, RandomOver / SMOTE / ADASYN substantially improved minority-class F1 (from ~0.00–0.10 to ~0.30–0.39).
- **Business meaning:** when targeting only the top quartile of demand, imbalance-aware training is essential to avoid models that ignore the minority class.

## 8. Upper-quartile demand is not predictable from context alone
- On the P75 75/25 experiment, ROC-AUC dropped to ≈ 0.50 — essentially random.
- The very highest-demand sessions are driven by **session duration / energy volume**, not by when or where they happen.
- **Business meaning:** peak capacity management should focus on charger power and session-length policies rather than time-based scheduling alone.

## 9. Explainability confirms a consistent story
- **SHAP classifier bar chart:** Time of day → Location → ChargerType dominate.
- **SHAP regression summary:** Same ranking — temporal features lead.
- **LIME examples:**
  - *High-demand example:* late-night hour + location pushed probability to 97.1%
  - *Normal example:* midday + charger type pushed probability down to 1.7%
  - *Borderline example:* two features nearly cancelled out (50.0%) — demonstrating why local explanations matter

## 10. Dashboard supports operational decisions
- Interactive exploration of demand by location, charger type, company, and time.
- Live regression prediction of charging demand (kWh).
- Live classification of High vs Normal demand with probability.
- Model comparison tables and SHAP/LIME explanations.
- **Business meaning:** directly supports demand forecasting, station planning, capacity planning, peak management, and customer experience.

---

## summary

Time of day and location are the dominant drivers of EV charging demand, with charger type playing a secondary role and charger company minimal. Because demand is fundamentally duration-driven, session duration was excluded to avoid data leakage — yielding an honest regression R² of ~0.26 (XGBoost) and a classification ROC-AUC of ~0.77 (LightGBM + SMOTE). On a stricter top-25% demand target, context features lose predictive power, confirming that very high-demand sessions are duration/energy-driven rather than schedule-driven. SHAP and LIME consistently confirm this hierarchy and provide interpretable local explanations. The Streamlit dashboard turns these findings into an operational tool for demand forecasting, station planning, and peak management.