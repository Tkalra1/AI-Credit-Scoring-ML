# app_streamlit.py (save outside notebook)
import streamlit as st
import joblib
import pandas as pd

st.title("Credit Scoring Demo — AI Driven")
pipeline = joblib.load("models/credit_pipeline_xgb.pkl")
pre = pipeline["preprocessor"]
model = pipeline["model"]
NUMERIC_FEATURES = ["age","income","loan_amount","loan_duration","current_job_years","dependents","dti","emi"]
CATEGORICAL_FEATURES = ["credit_history"]

# User input
age = st.number_input("Age", 18, 100, 30)
income = st.number_input("Income", 1000, 1000000, 45000)
loan_amount = st.number_input("Loan Amount", 100, 1000000, 12000)
loan_duration = st.number_input("Loan Duration (months)", 6, 360, 36)
job_years = st.number_input("Years at current job", 0, 50, 2)
dependents = st.number_input("Dependents", 0, 10, 0)
credit_history = st.selectbox("Credit History", ["good","bad","unknown"])

dti = loan_amount / (income + 1)
emi = loan_amount / (loan_duration + 1)

applicant = pd.DataFrame([{
    "age": age, "income": income, "loan_amount": loan_amount, "loan_duration": loan_duration,
    "current_job_years": job_years, "dependents": dependents, "dti": dti, "emi": emi,
    "credit_history": credit_history
}])

X_app = pre.transform(applicant[NUMERIC_FEATURES + CATEGORICAL_FEATURES])
proba = model.predict_proba(X_app)[:,1][0]
st.metric("Probability of default", f"{proba:.3f}")
st.write("Risk Level:", "High" if proba>=0.5 else "Low")
