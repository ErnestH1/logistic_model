import streamlit as st
import pandas as pd
import numpy as np
import joblib

#load the files 
model = joblib.load('titanic_model.pkl')
scaler = joblib.load('scaler.pkl')
encoder = joblib.load('encoder.pkl')
features = joblib.load('features.pkl')

st.title("Titanic Survival Prediction")
st.write("This app predicts whether a passenger would survive the Titanic disaster based on their features.")

# Create input fields for user to enter passenger details
pclass = st.selectbox("Passenger Class (1 = 1st, 2 = 2nd, 3 = 3rd)", [1, 2, 3])
sex = st.selectbox("Sex", ["male", "female"])
age = st.number_input("Age", min_value=0, max_value=100, value=30)
sibsp = st.number_input("Number of Siblings/Spouses Aboard", min_value=0, max_value=10, value=0)
parch = st.number_input("Number of Parents/Children Aboard", min_value=0, max_value=10, value=0)
fare = st.slider("Fare", min_value=0.0, max_value=500.0, value=32.0)
embarked = st.selectbox("Port of Embarkation", ["C", "Q", "S"])

#encoding
#sex
sex=encoder.transform([sex])[0]
#embarked
embarked_Q= 1 if embarked == 'Q' else 0
embarked_S= 1 if embarked == 'S' else 0

# Create a DataFrame for the input features
input_data = pd.DataFrame({
    'Pclass': [pclass],
    'Sex': [sex],
    'Age': [age],
    'SibSp': [sibsp],
    'Parch': [parch],
    'Fare': [fare],
    'Embarked_Q': [embarked_Q],
    'Embarked_S': [embarked_S]
})

# Scale the input features
input_data_scaled = scaler.transform(input_data)
# Make prediction
if st.button("Predict Survival"):
    prediction = model.predict(input_data_scaled)
    if prediction[0] == 1:
        st.success("The passenger is predicted to survive.")
    else:
        st.error("The passenger is predicted not to survive.")