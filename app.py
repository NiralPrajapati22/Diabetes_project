import streamlit as st
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import joblib

# Function to load data safely
@st.cache_data
def load_data():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(BASE_DIR, 'diabetes.csv')
    return pd.read_csv(csv_path)

# Function to train model & scaler (only runs once and caches)
@st.cache_resource
def train_model():
    df = load_data()
    X = df.drop('Outcome', axis=1).values
    y = df['Outcome'].values
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_scaled, y_train)
    
    return scaler, model

# Prediction function
def predict_diabetes(input_data, scaler, model):
    input_scaled = scaler.transform([input_data])
    prediction = model.predict(input_scaled)
    return "Diabetic" if prediction[0] == 1 else "Not Diabetic"

# Streamlit app starts here
st.title("Diabetes Prediction App")

# User inputs
pregnancies = st.number_input('Pregnancies', min_value=0, max_value=20, value=1)
glucose = st.number_input('Glucose Level', min_value=0, max_value=200, value=120)
blood_pressure = st.number_input('Blood Pressure', min_value=0, max_value=150, value=70)
skin_thickness = st.number_input('Skin Thickness', min_value=0, max_value=100, value=20)
insulin = st.number_input('Insulin', min_value=0, max_value=900, value=79)
bmi = st.number_input('BMI', min_value=0.0, max_value=70.0, value=25.0, format="%.1f")
dpf = st.number_input('Diabetes Pedigree Function', min_value=0.0, max_value=3.0, value=0.5, format="%.3f")
age = st.number_input('Age', min_value=10, max_value=100, value=33)

input_data = [pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]

# Load or train model
scaler, model = train_model()

# Predict button
if st.button("Predict"):
    result = predict_diabetes(input_data, scaler, model)
    st.success(f"Prediction: {result}")
