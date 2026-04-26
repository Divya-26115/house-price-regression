import streamlit as st
import pickle
import numpy as np

# Load model and scaler
model = pickle.load(open("house_price_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# Page Title
st.title("🏠 House Price Prediction App")
st.write("Enter house details below to predict price.")

# Inputs
sqft = st.number_input("Square Footage", min_value=500, max_value=10000, value=1500)
bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=3)
bathrooms = st.number_input("Bathrooms", min_value=1, max_value=10, value=2)
year = st.number_input("Year Built", min_value=1900, max_value=2026, value=2010)
lot = st.number_input("Lot Size", min_value=500, max_value=20000, value=3000)
garage = st.number_input("Garage Size", min_value=0, max_value=5, value=1)
quality = st.number_input("Neighborhood Quality", min_value=1, max_value=10, value=5)

# Prediction
if st.button("Predict Price"):
    data = np.array([[sqft, bedrooms, bathrooms, year, lot, garage, quality]])
    data = scaler.transform(data)

    prediction = model.predict(data)

    st.success(f"Estimated House Price: ₹ {prediction[0]:,.2f}")