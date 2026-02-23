import streamlit as st
import pickle
import pandas as pd
import shap
import matplotlib.pyplot as plt
from utils import plot_confusion_matrix


# ------------------------
# Load saved files
# ------------------------

model = pickle.load(open("loan_model.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))
metrics = pickle.load(open("metrics.pkl", "rb"))


st.set_page_config(page_title="Loan Prediction App", layout="wide")

st.title("🏦Loan Approval Prediction App")


# Create two tabs
tab1, tab2 = st.tabs(["Prediction", "Model Info"])


# =====================================
# Prediction Tab
# =====================================

with tab1:

    st.header("Enter Applicant Details")

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        married = st.selectbox("Married", ["Yes", "No"])
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        self_emp = st.selectbox("Self Employed", ["Yes", "No"])
        property_area = st.selectbox("Property Area", ["Urban", "Rural", "Semiurban"])

    with col2:
        income = st.number_input("Applicant Income", min_value=0)
        co_income = st.number_input("Coapplicant Income", min_value=0)
        loan_amt = st.number_input("Loan Amount", min_value=0)
        loan_term = st.number_input("Loan Term", min_value=0)
        credit = st.selectbox("Credit History (1=Good, 0=Bad)", [1, 0])

    threshold = st.slider("Approval Threshold", 0.5, 0.95, 0.8)

    if st.button("Check Loan Status"):

        # Create empty input dictionary
        input_data = {col: 0 for col in columns}

        # Fill numeric values
        input_data["ApplicantIncome"] = income
        input_data["CoapplicantIncome"] = co_income
        input_data["LoanAmount"] = loan_amt
        input_data["Loan_Amount_Term"] = loan_term
        input_data["Credit_History"] = credit

        # One hot encoding manually
        for item in [
            f"Gender_{gender}",
            f"Married_{married}",
            f"Education_{education}",
            f"Self_Employed_{self_emp}",
            f"Property_Area_{property_area}"
        ]:
            if item in input_data:
                input_data[item] = 1

        input_df = pd.DataFrame([input_data])

        probability = model.predict_proba(input_df)[0][1]

        if probability >= threshold:
            st.success(f"Loan Approved ✅ (Confidence: {round(probability*100,2)}%)")
        else:
            st.error(f"Loan Rejected ❌ (Confidence: {round((1-probability)*100,2)}%)")

        # ---------------- SHAP ----------------
        st.subheader("Why this prediction?")

        explainer = shap.TreeExplainer(model)
        shap_values = explainer(input_df)

        fig, ax = plt.subplots()
        shap.plots.waterfall(shap_values[0], show=False)
        st.pyplot(fig)


# =====================================
# Model Info Tab
# =====================================

with tab2:

    st.header("Model Performance")

    st.metric("Accuracy", f"{round(metrics['accuracy']*100,2)}%")
    st.metric("ROC AUC", round(metrics["roc_auc"], 3))

    st.subheader("Confusion Matrix")

    fig = plot_confusion_matrix(metrics["confusion_matrix"])
    st.pyplot(fig)
