
import streamlit as st
import joblib
import pandas as pd

model = joblib.load("Logistic_model.pkl")

st.set_page_config(page_title="Loan Prediction", layout="centered")

st.title("🏦 Loan Prediction")
st.write("Predict loan status based on applicant information.")

st.sidebar.header("Application Information")

Gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
Married = st.sidebar.selectbox("Married", ["Yes", "No"])
Dependents = st.sidebar.selectbox("Dependents", ["0", "1", "2", "3+"])
Education = st.sidebar.selectbox("Education", ["Graduate", "Not Graduate"])
Self_Employed = st.sidebar.selectbox("Self Employed", ["Yes", "No"])

ApplicantIncome = st.sidebar.number_input("Applicant Income", 0, 1000000, 5000)
CoapplicantIncome = st.sidebar.number_input("Coapplicant Income", 0, 1000000, 0)
LoanAmount = st.sidebar.number_input("Loan Amount", 1, 10000, 150)
Loan_Amount_Term = st.sidebar.number_input("Loan Amount Term", 1, 480, 360)
Credit_History = st.sidebar.selectbox("Credit History", [1.0, 0.0])

Property_Area = st.sidebar.selectbox(
    "Property Area", ["Urban", "Semiurban", "Rural"]
)

if st.button("Predict Loan Status"):

    data = pd.DataFrame([{
        "Gender": 1 if Gender == "Male" else 0,
        "Married": 1 if Married == "Yes" else 0,
        "Dependents": 3 if Dependents == "3+" else int(Dependents),
        "Education": 0 if Education == "Graduate" else 1,
        "Self_Employed": 1 if Self_Employed == "Yes" else 0,
        "ApplicantIncome": ApplicantIncome,
        "CoapplicantIncome": CoapplicantIncome,
        "LoanAmount": LoanAmount,
        "Loan_Amount_Term": Loan_Amount_Term,
        "Credit_History": Credit_History,
        "Property_Area": {"Urban": 2, "Semiurban": 1, "Rural": 0}[Property_Area]
    }])

    try:
        prediction = model.predict(data)[0]

        st.subheader("Loan Prediction Result")

        if str(prediction).upper() in ["Y", "YES", "1", "APPROVED"]:
            st.success("🎉 Congratulations! Loan Approved")
        else:
            st.error("Loan Rejected")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(data)[0]
            st.write("Model Prediction Probabilities:")
            for label, probability in zip(model.classes_, probabilities):
                st.write(f"{label}: {probability * 100:.2f}%")

    except Exception as e:
        st.error(f"Prediction Error: {e}")

st.divider()
st.caption("Loan Prediction | Logistic Regression")
