import streamlit as st
import pandas as pd
import pickle

# 🎯 Load model and scaler
try:
    model = pickle.load(open('xgb_water_model.pkl', 'rb'))
    scaler = pickle.load(open('scaler.pkl', 'rb'))
except FileNotFoundError as e:
    st.error(f"Missing file: {e.filename}")
    st.stop()

# 🧮 Sidebar input function
def user_input():
    st.sidebar.header("Input Parameters")
    return pd.DataFrame({
        'ph': [st.sidebar.slider('pH', 0.0, 14.0, 7.0)],
        'Hardness': [st.sidebar.slider('Hardness', 47.0, 323.0, 150.0)],
        'Solids': [st.sidebar.slider('Solids', 320.0, 61000.0, 10000.0)],
        'Chloramines': [st.sidebar.slider('Chloramines', 0.3, 13.0, 7.0)],
        'Sulfate': [st.sidebar.slider('Sulfate', 129.0, 481.0, 300.0)],
        'Conductivity': [st.sidebar.slider('Conductivity', 181.0, 753.0, 400.0)],
        'Organic_carbon': [st.sidebar.slider('Organic Carbon', 2.0, 28.0, 14.0)],
        'Trihalomethanes': [st.sidebar.slider('Trihalomethanes', 0.7, 124.0, 60.0)],
        'Turbidity': [st.sidebar.slider('Turbidity', 1.0, 7.0, 3.0)]
    })

# 🧪 Main app logic
st.title("💧 Water Potability Prediction")

input_df = user_input()

try:
    scaled = scaler.transform(input_df)
    prediction = model.predict(scaled)
    prob = model.predict_proba(scaled)
except Exception as e:
    st.error(f"Prediction failed: {e}")
    st.stop()

# 📊 Display results
st.subheader("Prediction")
st.write("✅ Potable" if prediction[0] == 1 else "❌ Not Potable")
st.write(f"Confidence: {prob[0][prediction[0]]:.2f}")
