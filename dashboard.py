import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

# Load data and model
df = pd.read_csv('water_potability.csv')
model = pickle.load(open('models/rf_model.pkl', 'rb'))

st.title("📊 Water Potability Dashboard")

st.subheader("Dataset Overview")
st.write(df.describe())

st.subheader("Class Distribution")
fig, ax = plt.subplots()
sns.countplot(x='Potability', data=df, ax=ax)
st.pyplot(fig)

st.subheader("Feature Importance")
importance = model.feature_importances_
features = df.drop('Potability', axis=1).columns
imp_df = pd.DataFrame({'Feature': features, 'Importance': importance}).sort_values(by='Importance', ascending=False)

fig2, ax2 = plt.subplots()
sns.barplot(x='Importance', y='Feature', data=imp_df, ax=ax2)
st.pyplot(fig2)

st.subheader("Correlation Heatmap")
fig3, ax3 = plt.subplots(figsize=(10, 6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', ax=ax3)
st.pyplot(fig3)
