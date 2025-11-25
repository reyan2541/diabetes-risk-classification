"""
Streamlit Web Application for Diabetes Classification
Deployment component for the ML model
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

# Page configuration
st.set_page_config(
    page_title="Diabetes Classification System",
    page_icon="🏥",
    layout="wide"
)

# Title
st.title("🏥 Diabetes Classification System")
st.markdown("**Author:** Anwar Gashaw | **ID:** GSR/8817/18")
st.markdown("**Dataset:** Pima Indians Diabetes Dataset")
st.markdown("---")

# Load model and scaler
@st.cache_resource
def load_model():
    """Load the trained model and scaler"""
    try:
        # Try multiple possible paths
        possible_paths = [
            ('best_model.pkl', 'scaler.pkl'),  # If running from classification directory
            ('classification/best_model.pkl', 'classification/scaler.pkl'),  # If running from parent directory
        ]
        
        for model_path, scaler_path in possible_paths:
            if os.path.exists(model_path) and os.path.exists(scaler_path):
                with open(model_path, 'rb') as f:
                    model = pickle.load(f)
                with open(scaler_path, 'rb') as f:
                    scaler = pickle.load(f)
                return model, scaler
        
        # If no files found, show error
        st.error("Model files not found. Please run diabetes_classification.py first to train the model.")
        st.info("Looking for: best_model.pkl and scaler.pkl in current directory or classification/ subdirectory")
        return None, None
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None

model, scaler = load_model()

if model is not None:
    # Sidebar for input features
    st.sidebar.header("📊 Enter Patient Information")
    
    st.sidebar.subheader("Patient Demographics")
    features = {}
    features['Pregnancies'] = st.sidebar.number_input(
        "Number of Pregnancies", 
        min_value=0, 
        max_value=20, 
        value=3, 
        step=1,
        help="Number of times pregnant"
    )
    features['Age'] = st.sidebar.number_input(
        "Age (years)", 
        min_value=0, 
        max_value=120, 
        value=30, 
        step=1,
        help="Age in years"
    )
    
    st.sidebar.subheader("Medical Measurements")
    features['Glucose'] = st.sidebar.number_input(
        "Glucose Level (mg/dL)", 
        min_value=0.0, 
        max_value=500.0, 
        value=120.0, 
        step=1.0,
        help="Plasma glucose concentration (2 hours in oral glucose tolerance test)"
    )
    features['BloodPressure'] = st.sidebar.number_input(
        "Blood Pressure (mm Hg)", 
        min_value=0.0, 
        max_value=200.0, 
        value=70.0, 
        step=1.0,
        help="Diastolic blood pressure"
    )
    features['SkinThickness'] = st.sidebar.number_input(
        "Skin Thickness (mm)", 
        min_value=0.0, 
        max_value=100.0, 
        value=20.0, 
        step=1.0,
        help="Triceps skin fold thickness"
    )
    features['Insulin'] = st.sidebar.number_input(
        "Insulin Level (mu U/ml)", 
        min_value=0.0, 
        max_value=1000.0, 
        value=80.0, 
        step=1.0,
        help="2-Hour serum insulin"
    )
    features['BMI'] = st.sidebar.number_input(
        "Body Mass Index (BMI)", 
        min_value=0.0, 
        max_value=100.0, 
        value=30.0, 
        step=0.1,
        help="Body mass index (weight in kg/(height in m)^2)"
    )
    features['DiabetesPedigreeFunction'] = st.sidebar.number_input(
        "Diabetes Pedigree Function", 
        min_value=0.0, 
        max_value=5.0, 
        value=0.5, 
        step=0.01,
        help="Diabetes pedigree function (a function which scores likelihood of diabetes based on family history)"
    )
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("📋 Patient Information Summary")
        
        # Display input features
        info_df = pd.DataFrame({
            'Feature': list(features.keys()),
            'Value': list(features.values())
        })
        st.dataframe(info_df, use_container_width=True, hide_index=True)
        
        # Predict button
        if st.button("🔍 Predict Diabetes Risk", type="primary", use_container_width=True):
            # Create derived features
            features['Glucose_BMI'] = features['Glucose'] * features['BMI']
            features['Age_Pregnancies'] = features['Age'] * features['Pregnancies']
            features['Glucose_Insulin'] = features['Glucose'] * features['Insulin']
            features['BMI_Age'] = features['BMI'] * features['Age']
            features['BP_Glucose'] = features['BloodPressure'] * features['Glucose']
            
            # Prepare input
            feature_order = [
                'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin',
                'BMI', 'DiabetesPedigreeFunction', 'Age',
                'Glucose_BMI', 'Age_Pregnancies', 'Glucose_Insulin', 'BMI_Age', 'BP_Glucose'
            ]
            
            input_data = [features[col] for col in feature_order]
            input_df = pd.DataFrame([input_data], columns=feature_order)
            
            # Scale and predict
            input_scaled = scaler.transform(input_df)
            prediction = model.predict(input_scaled)[0]
            prediction_proba = model.predict_proba(input_scaled)[0]
            
            # Store results in session state
            st.session_state['prediction'] = prediction
            st.session_state['prediction_proba'] = prediction_proba
            st.session_state['features'] = features
    
    with col2:
        st.header("📊 Prediction Results")
        
        if 'prediction' in st.session_state:
            prediction = st.session_state['prediction']
            prediction_proba = st.session_state['prediction_proba']
            
            # Display result
            if prediction == 1:
                st.error("⚠️ **Diabetes Detected**")
                st.markdown("**Risk Level:** HIGH")
            else:
                st.success("✓ **No Diabetes**")
                st.markdown("**Risk Level:** LOW")
            
            # Confidence scores
            st.markdown("---")
            st.markdown("### Confidence Scores")
            
            no_diabetes_prob = prediction_proba[0] * 100
            diabetes_prob = prediction_proba[1] * 100
            
            st.metric("No Diabetes", f"{no_diabetes_prob:.1f}%")
            st.metric("Diabetes", f"{diabetes_prob:.1f}%")
            
            # Progress bars
            st.progress(no_diabetes_prob / 100, text="No Diabetes Probability")
            st.progress(diabetes_prob / 100, text="Diabetes Probability")
            
            # Recommendations
            st.markdown("---")
            st.markdown("### 💡 Recommendations")
            if prediction == 1:
                st.warning("""
                - Consult a healthcare professional immediately
                - Monitor blood glucose levels regularly
                - Follow a diabetes management plan
                - Maintain a healthy diet and exercise routine
                """)
            else:
                st.info("""
                - Continue maintaining a healthy lifestyle
                - Regular health check-ups
                - Balanced diet and exercise
                - Monitor risk factors
                """)
        else:
            st.info("👈 Enter patient information and click 'Predict Diabetes Risk' to see results")
    
    # Batch prediction section
    st.markdown("---")
    st.header("📁 Batch Prediction")
    st.markdown("Upload a CSV file with patient data for batch predictions")
    
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    
    if uploaded_file is not None:
        try:
            # Read CSV
            batch_df = pd.read_csv(uploaded_file)
            st.success(f"✓ Loaded {len(batch_df)} records")
            
            # Check required columns
            required_cols = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                           'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
            missing_cols = [col for col in required_cols if col not in batch_df.columns]
            
            if missing_cols:
                st.error(f"Missing required columns: {missing_cols}")
            else:
                # Display sample data
                st.subheader("Sample Data")
                st.dataframe(batch_df.head(), use_container_width=True)
                
                if st.button("🔍 Predict for All Records", type="primary"):
                    # Prepare features
                    X_batch = batch_df[required_cols].copy()
                    
                    # Apply feature engineering
                    X_batch['Glucose_BMI'] = X_batch['Glucose'] * X_batch['BMI']
                    X_batch['Age_Pregnancies'] = X_batch['Age'] * X_batch['Pregnancies']
                    X_batch['Glucose_Insulin'] = X_batch['Glucose'] * X_batch['Insulin']
                    X_batch['BMI_Age'] = X_batch['BMI'] * X_batch['Age']
                    X_batch['BP_Glucose'] = X_batch['BloodPressure'] * X_batch['Glucose']
                    
                    # Scale and predict
                    feature_order = [
                        'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin',
                        'BMI', 'DiabetesPedigreeFunction', 'Age',
                        'Glucose_BMI', 'Age_Pregnancies', 'Glucose_Insulin', 'BMI_Age', 'BP_Glucose'
                    ]
                    X_batch_scaled = scaler.transform(X_batch[feature_order])
                    predictions = model.predict(X_batch_scaled)
                    predictions_proba = model.predict_proba(X_batch_scaled)
                    
                    # Add predictions to dataframe
                    results_df = batch_df.copy()
                    results_df['Prediction'] = ['Diabetes' if p == 1 else 'No Diabetes' for p in predictions]
                    results_df['Diabetes_Probability'] = predictions_proba[:, 1] * 100
                    results_df['No_Diabetes_Probability'] = predictions_proba[:, 0] * 100
                    
                    # Display results
                    st.subheader("Prediction Results")
                    st.dataframe(results_df, use_container_width=True)
                    
                    # Summary statistics
                    st.subheader("Summary Statistics")
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Total Records", len(results_df))
                    with col2:
                        diabetes_count = (predictions == 1).sum()
                        st.metric("Diabetes Detected", diabetes_count)
                    with col3:
                        no_diabetes_count = (predictions == 0).sum()
                        st.metric("No Diabetes", no_diabetes_count)
                    
                    # Download results
                    csv = results_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Results as CSV",
                        data=csv,
                        file_name="diabetes_predictions.csv",
                        mime="text/csv"
                    )
        except Exception as e:
            st.error(f"Error processing file: {str(e)}")
    
    # Model information
    st.markdown("---")
    st.header("ℹ️ Model Information")
    
    with st.expander("About the Model"):
        st.markdown("""
        **Model Type:** Classification (Binary)
        
        **Algorithms Used:**
        - Logistic Regression
        - Random Forest Classifier
        - Gradient Boosting Classifier
        - Support Vector Machine (SVM)
        - Naive Bayes
        
        **Best Model:** Selected based on ROC-AUC score
        
        **Features:**
        - 8 original features
        - 5 engineered features (interactions)
        - Total: 13 features
        
        **Note:** This model is for educational purposes only. 
        Always consult healthcare professionals for medical diagnosis.
        """)
    
    with st.expander("Feature Descriptions"):
        st.markdown("""
        - **Pregnancies:** Number of times pregnant
        - **Glucose:** Plasma glucose concentration (mg/dL)
        - **BloodPressure:** Diastolic blood pressure (mm Hg)
        - **SkinThickness:** Triceps skin fold thickness (mm)
        - **Insulin:** 2-Hour serum insulin (mu U/ml)
        - **BMI:** Body mass index (kg/m²)
        - **DiabetesPedigreeFunction:** Diabetes pedigree function
        - **Age:** Age in years
        """)

else:
    st.warning("⚠️ Model not loaded. Please train the model first by running `python diabetes_classification.py`")




