import streamlit as st
import pandas as pd
import pickle

# Load trained SVM model
with open("fundamental.pickle", "rb") as file:
    model = pickle.load(file)

# Load dataset used in training
data = pd.read_csv("company_fundamentals.csv")

# Feature columns used during training
features = ['EPS','P/E Ratio ', 'P/B Ratio', 'ROE', 'ROA', 'Paid Up Capital']
st.title("📊 Fundamental Strength Classifier (Machine Learning)")
st.write("Enter the company name to check whether it is **Strong** or **Weak** based on fundamentals.")

company_name = st.text_input("Enter company name:")

def analyze_company(name):
    row = data[data["Company"].str.lower() == name.lower()]
    if row.empty:
        return None, "Company not found in dataset."
    X = row[features]
    pred = model.predict(X)[0]
    label = "STRONG ✅" if pred == 1 else "WEAK ❌"
    return row, label

if st.button("Analyze"):
    row, result = analyze_company(company_name)
    if row is None:
        st.error(result)
    else:
        st.subheader("📌 Company Fundamentals")
        st.write(row)
        st.subheader("🏆 Strength Classification")
        if result == "STRONG ✅":
            st.success("The company is **STRONG** fundamentally.")
        else:
            st.error("The company is **WEAK** fundamentally.")
