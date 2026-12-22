import warnings
warnings.filterwarnings("ignore")

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="EV Charging Demand Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# SIMPLE LIGHT THEME + FIXED SIDEBAR
# =========================================================
st.markdown("""
<style>
    header[data-testid="stHeader"] { display: none !important; }
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }

    .stApp { background-color: #f6f8fb; color: #1f2937; }

    /* Fixed sidebar */
    section[data-testid="stSidebar"] {
        display: block !important;
        visibility: visible !important;
        transform: translateX(0) !important;
        background: #ffffff !important;
        border-right: 1px solid #e2e8f0 !important;
        width: 270px !important;
        min-width: 270px !important;
        max-width: 270px !important;
    }
    button[data-testid="stSidebarCollapseButton"],
    button[data-testid="stSidebarCollapsedControl"],
    div[data-testid="collapsedControl"] {
        display: none !important;
    }

    .block-container {
        padding-top: 1rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
        max-width: 100% !important;
    }

    /* Top navbar */
    .top-navbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 12px 20px;
        margin-bottom: 18px;
    }
    .nav-title { font-size: 1rem; font-weight: 700; color: #0f172a; }
    .nav-crumb { font-size: 0.8rem; color: #64748b; }
    .nav-pill {
        font-size: 0.75rem; font-weight: 600;
        padding: 5px 12px; border-radius: 999px;
        background: #eef4fb; color: #1f5fa8;
        border: 1px solid #dbe5f1;
    }

    /* Sidebar nav */
    section[data-testid="stSidebar"] div[role="radiogroup"] { gap: 4px; }
    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        background: transparent; border-radius: 8px;
        padding: 10px 12px; margin: 2px 0;
        cursor: pointer; font-size: 13.5px;
        width: 100%;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
        background: #1f5fa8; color: #ffffff !important; font-weight: 600;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) * {
        color: #ffffff !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] input { display: none; }

    /* Labels */
    label, div[data-testid="stWidgetLabel"] p {
        color: #334155 !important; font-size: 0.85rem !important;
    }

    /* Inputs */
    div[data-baseweb="select"] > div {
        background-color: #ffffff !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 8px !important;
    }

    /* KPI Card */
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #1f5fa8;
        border-radius: 10px;
        padding: 16px 18px;
    }
    .kpi-title {
        font-size: 0.75rem; color: #64748b;
        text-transform: uppercase; letter-spacing: 0.06em;
        margin-bottom: 4px;
    }
    .kpi-value { font-size: 1.7rem; font-weight: 700; color: #0f172a; }
    .kpi-sub { font-size: 0.78rem; color: #64748b; margin-top: 4px; }

    /* Page header */
    .page-header {
        background: #ffffff;
        border: 1px solid #dbe5f1;
        border-radius: 10px;
        padding: 16px 22px;
        margin-bottom: 18px;
    }
    .page-title { font-size: 1.4rem; font-weight: 700; color: #0f172a; margin: 0; }
    .page-subtitle { font-size: 0.88rem; color: #475569; margin-top: 4px; }
</style>
""", unsafe_allow_html=True)

# =========================================================
# LOAD DATA & MODELS
# =========================================================
@st.cache_data
def load_data():
    df = pd.read_csv("data/processed/features.csv")
    df['StartDatetime'] = pd.to_datetime(df['StartDatetime'])
    return df

@st.cache_resource
def load_models():
    reg = joblib.load("models/reg_best.pkl")
    clf = joblib.load("models/clf_best.pkl")
    return reg, clf

df = load_data()
reg_pipe, clf_pipe = load_models()
median_demand = df['Demand'].median()

# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 8px 0 16px 0;'>
        <div style='font-size:2rem;'>⚡</div>
        <div style='font-size:1.1rem; font-weight:700; color:#0f172a;'>EV ChargeIQ</div>
        <div style='font-size:0.72rem; color:#64748b; letter-spacing:0.1em;'>
            DEMAND INTELLIGENCE
        </div>
    </div>
    """, unsafe_allow_html=True)

    selected = st.radio(
        "Navigation",
        ["Overview", "EDA & Patterns", "Demand Predictor",
         "High-Demand Classifier", "Explainability", "Model Performance"],
        label_visibility="collapsed",
    )

    st.markdown("<hr style='border-color:#e2e8f0;'>", unsafe_allow_html=True)
    st.markdown("<div style='font-size:0.75rem; color:#64748b; font-weight:600;'>"
                "GLOBAL FILTERS</div>", unsafe_allow_html=True)

    sel_loc = st.multiselect("Location", sorted(df['Location'].unique()),
                             default=list(df['Location'].unique())[:6])
    sel_ct = st.multiselect("Charger Type", sorted(df['ChargerType'].unique()),
                            default=sorted(df['ChargerType'].unique()))
    sel_comp = st.multiselect("Charger Company", sorted(df['ChargerCompany'].unique()),
                              default=sorted(df['ChargerCompany'].unique()))

filtered = df[
    df['Location'].isin(sel_loc) &
    df['ChargerType'].isin(sel_ct) &
    df['ChargerCompany'].isin(sel_comp)
]
if len(filtered) == 0:
    filtered = df

# =========================================================
# TOP NAVBAR
# =========================================================
st.markdown(f"""
<div class='top-navbar'>
    <div>
        <div class='nav-title'>⚡ EV Charging Demand Prediction & Usage Analysis</div>
        <div class='nav-crumb'>Home / {selected}</div>
    </div>
    <span class='nav-pill'>{len(filtered):,} sessions selected</span>
</div>
""", unsafe_allow_html=True)

# =========================================================
# HELPERS
# =========================================================
def page_header(title, subtitle):
    st.markdown(f"""
    <div class='page-header'>
        <div class='page-title'>{title}</div>
        <div class='page-subtitle'>{subtitle}</div>
    </div>
    """, unsafe_allow_html=True)

def kpi(label, value, sub=""):
    st.markdown(f"""
    <div class='kpi-card'>
        <div class='kpi-title'>{label}</div>
        <div class='kpi-value'>{value}</div>
        <div class='kpi-sub'>{sub}</div>
    </div>
    """, unsafe_allow_html=True)

def chart_layout(fig, height=360):
    fig.update_layout(
        height=height,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='#ffffff',
        font=dict(color='#334155'),
        xaxis=dict(gridcolor='#e2e8f0'),
        yaxis=dict(gridcolor='#e2e8f0'),
        margin=dict(l=30, r=20, t=30, b=30),
    )
    return fig

# =========================================================
# MODULE 1: OVERVIEW
# =========================================================
if selected == "Overview":
    page_header("Overview Dashboard",
                "Key metrics and usage snapshot across EV charging sessions")

    high_rate = (filtered['Demand'] >= median_demand).mean()
    peak_hour = filtered.groupby('Hour')['Demand'].mean().idxmax()

    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi("Total Sessions", f"{len(filtered):,}", "Filtered records")
    with c2: kpi("Avg Demand", f"{filtered['Demand'].mean():.1f} kWh", f"Median {filtered['Demand'].median():.1f}")
    with c3: kpi("High-Demand Rate", f"{high_rate:.1%}", f"Threshold ≥ {median_demand:.1f}")
    with c4: kpi("Peak Hour", f"{peak_hour}:00", "Highest avg demand")

    st.markdown("")
    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("##### Avg Demand by Hour")
        hourly = filtered.groupby('Hour')['Demand'].mean().reset_index()
        fig = px.line(hourly, x='Hour', y='Demand', markers=True)
        fig.update_traces(line=dict(color='#1f5fa8', width=3))
        st.plotly_chart(chart_layout(fig, 320), use_container_width=True)

    with col2:
        st.markdown("##### Sessions by Time of Day")
        tod = filtered['TimeOfDay'].value_counts().reset_index()
        tod.columns = ['TimeOfDay', 'Sessions']
        fig = px.pie(tod, names='TimeOfDay', values='Sessions', hole=0.5,
                     color_discrete_sequence=['#1f5fa8', '#3b82f6', '#93c5fd', '#cbd5e1'])
        st.plotly_chart(chart_layout(fig, 320), use_container_width=True)

    st.markdown("##### Avg Demand by Location & Charger Type")
    loc_ct = filtered.groupby(['Location', 'ChargerType'])['Demand'].mean().reset_index()
    fig = px.bar(loc_ct, x='Location', y='Demand', color='ChargerType',
                 barmode='group', color_discrete_sequence=['#1f5fa8', '#93c5fd'])
    st.plotly_chart(chart_layout(fig, 380), use_container_width=True)

# =========================================================
# MODULE 2: EDA & PATTERNS
# =========================================================
elif selected == "EDA & Patterns":
    page_header("EDA & Usage Patterns",
                "Explore demand by location, charger type, company, and time")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("##### Avg Demand by Location")
        loc = filtered.groupby('Location')['Demand'].mean().sort_values().reset_index()
        fig = px.bar(loc, x='Demand', y='Location', orientation='h',
                     color='Demand', color_continuous_scale='Blues')
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(chart_layout(fig, 380), use_container_width=True)

    with c2:
        st.markdown("##### Avg Demand by Charger Type")
        ct = filtered.groupby('ChargerType')['Demand'].mean().reset_index()
        fig = px.bar(ct, x='ChargerType', y='Demand',
                     color_discrete_sequence=['#1f5fa8'])
        st.plotly_chart(chart_layout(fig, 380), use_container_width=True)

    c3, c4 = st.columns(2)

    with c3:
        st.markdown("##### Avg Demand by Day of Week")
        dow_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        dow = filtered.groupby('DayOfWeek')['Demand'].mean().reset_index()
        dow['Day'] = [dow_names[i] for i in dow['DayOfWeek']]
        fig = px.bar(dow, x='Day', y='Demand', color='Demand',
                     color_continuous_scale='Blues')
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(chart_layout(fig, 360), use_container_width=True)

    with c4:
        st.markdown("##### Avg Demand by Month")
        mon = filtered.groupby('Month')['Demand'].mean().reset_index()
        fig = px.line(mon, x='Month', y='Demand', markers=True)
        fig.update_traces(line=dict(color='#1f5fa8', width=3))
        st.plotly_chart(chart_layout(fig, 360), use_container_width=True)

    st.markdown("##### Demand Distribution")
    fig = px.histogram(filtered, x='Demand', nbins=50,
                       color_discrete_sequence=['#1f5fa8'])
    fig.add_vline(x=median_demand, line_dash="dash", line_color="#f59e0b")
    st.plotly_chart(chart_layout(fig, 340), use_container_width=True)

# =========================================================
# MODULE 3: DEMAND PREDICTOR (REGRESSION)
# =========================================================
elif selected == "Demand Predictor":
    page_header("Charging Demand Predictor",
                "Regression model — predict charging demand (kWh) from session context")

    left, right = st.columns([1, 1.2])

    with left:
        st.markdown("##### Session Inputs")
        with st.container(border=True):
            location = st.selectbox("Location", sorted(df['Location'].unique()))
            charger_type = st.selectbox("Charger Type", sorted(df['ChargerType'].unique()))
            company = st.selectbox("Charger Company", sorted(df['ChargerCompany'].unique()))
            hour = st.slider("Hour of Day", 0, 23, 19)
            dow = st.selectbox("Day of Week", ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
            month = st.selectbox("Month", sorted(df['Month'].unique()))

    dow_map = {"Mon": 0, "Tue": 1, "Wed": 2, "Thu": 3, "Fri": 4, "Sat": 5, "Sun": 6}
    dow_num = dow_map[dow]
    is_weekend = 1 if dow_num >= 5 else 0
    time_of_day = ("Morning" if 5 <= hour < 12 else
                   "Afternoon" if 12 <= hour < 17 else
                   "Evening" if 17 <= hour < 21 else "Night")

    input_df = pd.DataFrame([{
        'ChargerID': 1, 'ChargerCompany': company, 'ChargerType': charger_type,
        'Location': location, 'Hour': hour, 'DayOfWeek': dow_num,
        'Month': month, 'Day': 15, 'IsWeekend': is_weekend,
        'TimeOfDay': time_of_day,
        'Hour_Sin': np.sin(2 * np.pi * hour / 24),
        'Hour_Cos': np.cos(2 * np.pi * hour / 24),
    }])

    pred = reg_pipe.predict(input_df)[0]

    with right:
        st.markdown("##### Prediction Result")
        kpi("Predicted Demand", f"{pred:.2f} kWh",
            f"{'Above' if pred >= median_demand else 'Below'} median ({median_demand:.1f} kWh)")

        st.info("**Note:** Session duration is excluded from features to prevent data leakage — "
                "predictions are based on time, location, and charger characteristics.")

# =========================================================
# MODULE 4: HIGH-DEMAND CLASSIFIER
# =========================================================
elif selected == "High-Demand Classifier":
    page_header("High-Demand Session Classifier",
                "Classification model — predict if a session will be High or Normal demand")

    left, right = st.columns([1, 1.2])

    with left:
        st.markdown("##### Session Inputs")
        with st.container(border=True):
            location = st.selectbox("Location", sorted(df['Location'].unique()), key="c_loc")
            charger_type = st.selectbox("Charger Type", sorted(df['ChargerType'].unique()), key="c_ct")
            company = st.selectbox("Charger Company", sorted(df['ChargerCompany'].unique()), key="c_co")
            hour = st.slider("Hour of Day", 0, 23, 19, key="c_hr")
            dow = st.selectbox("Day of Week", ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], key="c_dow")
            month = st.selectbox("Month", sorted(df['Month'].unique()), key="c_mo")

    dow_map = {"Mon": 0, "Tue": 1, "Wed": 2, "Thu": 3, "Fri": 4, "Sat": 5, "Sun": 6}
    dow_num = dow_map[dow]
    is_weekend = 1 if dow_num >= 5 else 0
    time_of_day = ("Morning" if 5 <= hour < 12 else
                   "Afternoon" if 12 <= hour < 17 else
                   "Evening" if 17 <= hour < 21 else "Night")

    input_df = pd.DataFrame([{
        'ChargerID': 1, 'ChargerCompany': company, 'ChargerType': charger_type,
        'Location': location, 'Hour': hour, 'DayOfWeek': dow_num,
        'Month': month, 'Day': 15, 'IsWeekend': is_weekend,
        'TimeOfDay': time_of_day,
        'Hour_Sin': np.sin(2 * np.pi * hour / 24),
        'Hour_Cos': np.cos(2 * np.pi * hour / 24),
    }])

    proba = clf_pipe.predict_proba(input_df)[0][1]
    is_high = proba >= 0.5

    with right:
        st.markdown("##### Prediction Result")
        badge = "🔴 HIGH DEMAND" if is_high else "🟢 NORMAL DEMAND"
        color = "#b91c1c" if is_high else "#15803d"
        st.markdown(f"""
        <div style='background:{color}12; border:2px solid {color};
                    border-radius:10px; padding:22px; text-align:center;'>
            <div style='font-size:1.5rem; font-weight:700; color:{color};'>{badge}</div>
            <div style='font-size:0.9rem; color:#475569; margin-top:8px;'>
                Probability of High Demand: {proba:.1%}
            </div>
        </div>
        """, unsafe_allow_html=True)

# =========================================================
# MODULE 5: EXPLAINABILITY (FULL WIDTH, NO EMPTY SPACE)
# =========================================================
elif selected == "Explainability":
    page_header("Model Explainability",
                "Understand which features drive charging demand predictions (SHAP & LIME)")

    # ---------- 1. SHAP Global Feature Importance ----------
    st.markdown("### 1. Global Feature Importance (SHAP)")
    st.caption("Average impact of each feature on model predictions.")

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("**Classifier — High vs Normal Demand**")
            if os.path.exists("reports/shap_clf_bar.png"):
                st.image("reports/shap_clf_bar.png", use_container_width=True)
            else:
                st.info("Run `py src/explain.py` to generate SHAP chart.")

    with c2:
        with st.container(border=True):
            st.markdown("**Regression — Predicted Demand**")
            if os.path.exists("reports/shap_reg_summary.png"):
                st.image("reports/shap_reg_summary.png", use_container_width=True)
            else:
                st.info("Run `py src/explain.py` to generate SHAP chart.")

    # ---------- 2. SHAP Beeswarm ----------
    if os.path.exists("reports/shap_clf_summary.png"):
        st.markdown("### 2. Feature Impact Direction (SHAP Beeswarm)")
        st.caption("Red = high feature value, Blue = low feature value. Position = impact on prediction.")
        with st.container(border=True):
            st.image("reports/shap_clf_summary.png", use_container_width=True)

    st.markdown("---")

    # ---------- 3. LIME Local Examples in 3 Columns ----------
       # ---------- 3. LIME Local Examples in 3 Columns ----------
    st.markdown("### 3. Local Explanation — Individual Sessions (LIME)")
    st.caption("Explains specific session predictions — why the model chose High vs Normal demand.")

    if os.path.exists("reports/lime_examples.md"):
        with open("reports/lime_examples.md") as f:
            content = f.read()

        # Split only on "## " (example sections) — ignore the "# " document title
        sections = [s.strip() for s in content.split("## ") if s.strip() and not s.strip().startswith("# ")]

        cols = st.columns(3)

        for i, sec in enumerate(sections[:3]):
            lines = [l.strip() for l in sec.strip().split("\n") if l.strip()]
            title = lines[0].lstrip("# ").strip()
            meta_lines = [l for l in lines[1:] if l.startswith("-")]
            table_rows = [l for l in lines if l.startswith("|") and "---" not in l and "Feature" not in l]

            is_high = "High Demand" in title
            is_border = "Borderline" in title
            accent = "#b91c1c" if is_high else ("#d97706" if is_border else "#15803d")
            icon = "🔴" if is_high else ("🟡" if is_border else "🟢")

            # Build rows HTML in one string
            rows_html = ""
            for r in table_rows:
                parts = [p.strip() for p in r.strip("|").split("|")]
                if len(parts) == 2:
                    feat, val = parts
                    try:
                        v = float(val)
                        color = "#b91c1c" if v > 0 else "#15803d"
                    except Exception:
                        color = "#334155"
                    rows_html += (
                        f"<div style='display:flex; justify-content:space-between; "
                        f"border-bottom:1px solid #f1f5f9; padding:5px 0; font-size:0.78rem;'>"
                        f"<span style='color:#334155; max-width:68%; overflow:hidden; "
                        f"text-overflow:ellipsis; white-space:nowrap;' title='{feat}'>{feat}</span>"
                        f"<span style='font-weight:600; color:{color};'>{val}</span>"
                        f"</div>"
                    )

            meta_html = "".join(
                f"<div style='font-size:0.8rem; color:#475569; margin-bottom:3px;'>"
                f"• {m.replace('- **','').replace('**','')}</div>"
                for m in meta_lines
            )

            card_html = f"""
            <div style='background:#ffffff; border:1px solid #e2e8f0;
                        border-top:3px solid {accent}; border-radius:10px;
                        padding:14px 16px; height:100%; box-sizing:border-box;'>
                <div style='font-size:0.95rem; font-weight:700; color:#0f172a;
                            margin-bottom:6px;'>{icon} {title}</div>
                {meta_html}
                <div style='margin-top:8px;'>{rows_html}</div>
            </div>
            """
            with cols[i]:
                st.markdown(card_html, unsafe_allow_html=True)
    else:
        st.info("Run `py src/explain.py` to generate LIME examples.")

    st.markdown("---")

    # ---------- 4. Takeaway ----------
    st.success(
        "**Key Finding:** Time of day (Hour) and Location are the strongest drivers of charging demand. "
        "Charger type and company have secondary influence. "
        "Session duration was excluded to prevent data leakage."
    )
# =========================================================
# MODULE 6: MODEL PERFORMANCE (SIMPLE)
# =========================================================
elif selected == "Model Performance":
    page_header("Model Performance & Comparison",
                "Evaluation metrics for regression and classification models")

    # ---------- Regression ----------
    st.markdown("### Regression — Demand Prediction")
    if os.path.exists("data/processed/reg_results.csv"):
        reg_df = pd.read_csv("data/processed/reg_results.csv").rename(columns={"R2": "R²"})
    else:
        reg_df = pd.DataFrame([
            {"Model": "Linear Regression", "MAE": 9.67, "MSE": 93.4, "RMSE": 12.69, "R²": 0.1122},
            {"Model": "Random Forest",     "MAE": 8.55, "MSE": 137.4, "RMSE": 11.72, "R²": 0.2416},
            {"Model": "XGBoost",           "MAE": 8.56, "MSE": 133.6, "RMSE": 11.56, "R²": 0.2626},
            {"Model": "LightGBM",          "MAE": 8.83, "MSE": 137.8, "RMSE": 11.74, "R²": 0.2391},
        ])

    cols = ["Model", "MAE", "MSE", "RMSE", "R²"]
    st.dataframe(reg_df[cols], use_container_width=True, hide_index=True)

    melted = reg_df.melt(id_vars='Model', value_vars=['MAE', 'RMSE'],
                         var_name='Metric', value_name='Value')
    fig = px.bar(melted, x='Model', y='Value', color='Metric', barmode='group',
                 color_discrete_sequence=['#1f5fa8', '#93c5fd'])
    fig.update_layout(yaxis_title='Error (kWh)')
    st.plotly_chart(chart_layout(fig, 340), use_container_width=True)

    st.markdown("---")

    # ---------- Classification ----------
    st.markdown("### Classification — High / Normal Demand")

    if os.path.exists("data/processed/clf_results.csv"):
        clf_results = pd.read_csv("data/processed/clf_results.csv")
        exp_filter = st.selectbox("Select Experiment", clf_results['Experiment'].unique())
        sub = clf_results[clf_results['Experiment'] == exp_filter].sort_values('ROC_AUC', ascending=False)
        st.dataframe(sub, use_container_width=True, hide_index=True)

        fig = px.bar(sub, x='Model', y='ROC_AUC', color='Resampler',
                     barmode='group', text='ROC_AUC',
                     color_discrete_sequence=['#1f5fa8', '#3b82f6', '#93c5fd', '#cbd5e1'])
        fig.update_traces(texttemplate='%{text:.3f}', textposition='outside')
        fig.update_layout(yaxis=dict(range=[0, 1]), yaxis_title='ROC-AUC')
        st.plotly_chart(chart_layout(fig, 400), use_container_width=True)
    else:
        st.warning("`clf_results.csv` not found — run `py src/train_classification.py`.")