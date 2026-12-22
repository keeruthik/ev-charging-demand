import joblib
import pandas as pd
import streamlit as st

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