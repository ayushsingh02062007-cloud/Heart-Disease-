
import streamlit as st
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the saved model
model = joblib.load('tuned_heart_disease_model.joblib')

# Define feature names
feature_names = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']

st.title('Heart Disease Prediction App')
st.write('Enter patient data to predict the likelihood of heart disease.')

# Create input fields for all features
col1, col2 = st.columns(2)

with col1:
    age = st.number_input('Age', min_value=1, max_value=120, value=50)
    sex = st.selectbox('Sex', options=[0, 1], help='0: Female, 1: Male')
    cp = st.number_input('Chest Pain Type (cp)', min_value=0, max_value=3, value=0)
    trestbps = st.number_input('Resting Blood Pressure', value=120)
    chol = st.number_input('Serum Cholestoral in mg/dl', value=200)
    fbs = st.selectbox('Fasting Blood Sugar > 120 mg/dl', options=[0, 1])
    restecg = st.number_input('Resting ECG results', min_value=0, max_value=2, value=0)

with col2:
    thalach = st.number_input('Maximum Heart Rate Achieved', value=150)
    exang = st.selectbox('Exercise Induced Angina', options=[0, 1])
    oldpeak = st.number_input('Oldpeak (ST depression)', value=1.0)
    slope = st.number_input('Slope of peak exercise ST segment', min_value=0, max_value=2, value=1)
    ca = st.number_input('Number of major vessels (0-4)', min_value=0, max_value=4, value=0)
    thal = st.number_input('Thal (0=normal; 1=fixed defect; 2=reversable defect)', min_value=0, max_value=3, value=2)

if st.button('Predict'):
    features = [age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]
    input_df = pd.DataFrame([features], columns=feature_names)

    prediction = model.predict(input_df)
    probability = model.predict_proba(input_df)

    st.divider()
    if prediction[0] == 1:
        st.error(f'The model predicts Heart Disease (Confidence: {probability[0][1]:.2f})')
    else:
        st.success(f'The model predicts No Heart Disease (Confidence: {probability[0][0]:.2f})')

    # Feature Importance Visualization
    st.subheader('Model Insights: Feature Importance')
    importances = model.feature_importances_
    feat_importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances}).sort_values(by='Importance', ascending=False)

    fig, ax = plt.subplots()
    sns.barplot(x='Importance', y='Feature', data=feat_importance_df, palette='viridis', ax=ax)
    ax.set_title('Top Factors Influencing Prediction')
    st.pyplot(fig)