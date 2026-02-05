import streamlit as st
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# Title
st.title("🫀 Heart Disease Prediction App")

# Load dataset
data = pd.read_csv("heart.csv")

# 6 REAL features
features = ["age", "sex", "cp", "trestbps", "chol", "thalach"]
X = data[features]
y = data["target"]

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train model
model = LogisticRegression()
model.fit(X_scaled, y)

st.write("### Enter Patient Details")

# Inputs
age = st.number_input("Age", 20, 100, 50)
sex = st.selectbox("Sex (1 = Male, 0 = Female)", [1, 0])
cp = st.selectbox("Chest Pain Type (0–3)", [0, 1, 2, 3])
trestbps = st.number_input("Resting Blood Pressure", 80, 200, 120)
chol = st.number_input("Cholesterol", 100, 400, 200)
thalach = st.number_input("Maximum Heart Rate", 60, 220, 150)

# Prediction
if st.button("Predict"):
    input_data = [[age, sex, cp, trestbps, chol, thalach]]
    input_scaled = scaler.transform(input_data)

    prob = model.predict_proba(input_scaled)[0][1]

    if prob >= 0.4:   # threshold lowered
        st.error(f"⚠️ Heart Disease Detected (Risk: {prob:.2f})")
    else:
        st.success(f"✅ No Heart Disease (Risk: {prob:.2f})")
