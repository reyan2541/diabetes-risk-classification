"""
Test the trained Diabetes Classification Model
This script allows you to test the model with custom inputs or sample data
"""

import pandas as pd
import numpy as np
import pickle
import os

def load_model_and_scaler():
    """Load the trained model and scaler"""
    try:
        with open('best_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        print("✓ Model and scaler loaded successfully")
        return model, scaler
    except FileNotFoundError as e:
        print(f"⚠ Error: {e}")
        print("Please run 'python diabetes_classification.py' first to train the model")
        return None, None

def test_with_custom_input(model, scaler):
    """Test the model with custom input values"""
    print("\n" + "="*80)
    print("TESTING WITH CUSTOM INPUT")
    print("="*80)
    
    print("\nEnter patient features (or press Enter for default values):")
    
    # Get input from user or use defaults
    features = {}
    
    print("\n--- Patient Information ---")
    features['Pregnancies'] = float(input("Number of Pregnancies [default: 3.0]: ") or "3.0")
    features['Glucose'] = float(input("Glucose Level (mg/dL) [default: 120.0]: ") or "120.0")
    features['BloodPressure'] = float(input("Blood Pressure (mm Hg) [default: 70.0]: ") or "70.0")
    features['SkinThickness'] = float(input("Skin Thickness (mm) [default: 20.0]: ") or "20.0")
    features['Insulin'] = float(input("Insulin Level (mu U/ml) [default: 80.0]: ") or "80.0")
    features['BMI'] = float(input("Body Mass Index (BMI) [default: 30.0]: ") or "30.0")
    features['DiabetesPedigreeFunction'] = float(input("Diabetes Pedigree Function [default: 0.5]: ") or "0.5")
    features['Age'] = float(input("Age (years) [default: 30.0]: ") or "30.0")
    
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
    
    print("\n" + "="*80)
    print("PREDICTION RESULT")
    print("="*80)
    print(f"\nPrediction: {'Diabetes Detected' if prediction == 1 else 'No Diabetes'}")
    print(f"Confidence:")
    print(f"  No Diabetes: {prediction_proba[0]*100:.2f}%")
    print(f"  Diabetes:    {prediction_proba[1]*100:.2f}%")
    
    if prediction == 1:
        print("\n⚠️  WARNING: The model predicts diabetes. Please consult a healthcare professional.")
    else:
        print("\n✓ The model predicts no diabetes. Continue maintaining a healthy lifestyle.")
    
    return prediction, prediction_proba

def test_with_sample_data(model, scaler):
    """Test the model with sample data from the test set"""
    print("\n" + "="*80)
    print("TESTING WITH SAMPLE DATA FROM TEST SET")
    print("="*80)
    
    # Load test data
    test_path = 'classification_data_diabets/splits/test_split.csv'
    if not os.path.exists(test_path):
        print(f"⚠ Test data not found at: {test_path}")
        print("Please run split_data_simple.py first to create data splits")
        return
    
    test_df = pd.read_csv(test_path)
    print(f"✓ Loaded test data: {len(test_df)} samples")
    
    # Select a random sample
    sample = test_df.sample(1, random_state=42)
    actual_outcome = sample['Outcome'].values[0]
    
    print("\n--- Sample Patient Data ---")
    feature_cols = [col for col in sample.columns if col != 'Outcome']
    for col in feature_cols:
        print(f"{col}: {sample[col].values[0]}")
    
    # Prepare features
    X_sample = sample[feature_cols]
    
    # Apply feature engineering
    X_sample['Glucose_BMI'] = X_sample['Glucose'] * X_sample['BMI']
    X_sample['Age_Pregnancies'] = X_sample['Age'] * X_sample['Pregnancies']
    X_sample['Glucose_Insulin'] = X_sample['Glucose'] * X_sample['Insulin']
    X_sample['BMI_Age'] = X_sample['BMI'] * X_sample['Age']
    X_sample['BP_Glucose'] = X_sample['BloodPressure'] * X_sample['Glucose']
    
    # Scale and predict
    X_sample_scaled = scaler.transform(X_sample)
    prediction = model.predict(X_sample_scaled)[0]
    prediction_proba = model.predict_proba(X_sample_scaled)[0]
    
    print("\n" + "="*80)
    print("PREDICTION RESULT")
    print("="*80)
    print(f"\nActual Outcome: {'Diabetes' if actual_outcome == 1 else 'No Diabetes'}")
    print(f"Predicted Outcome: {'Diabetes' if prediction == 1 else 'No Diabetes'}")
    print(f"Prediction Confidence:")
    print(f"  No Diabetes: {prediction_proba[0]*100:.2f}%")
    print(f"  Diabetes:    {prediction_proba[1]*100:.2f}%")
    
    if prediction == actual_outcome:
        print("\n✓ Prediction is CORRECT!")
    else:
        print("\n✗ Prediction is INCORRECT")
    
    return prediction, prediction_proba, actual_outcome

def test_batch_predictions(model, scaler, n_samples=10):
    """Test the model on multiple samples from test set"""
    print("\n" + "="*80)
    print(f"BATCH TESTING ON {n_samples} SAMPLES")
    print("="*80)
    
    # Load test data
    test_path = 'classification_data_diabets/splits/test_split.csv'
    if not os.path.exists(test_path):
        print(f"⚠ Test data not found at: {test_path}")
        return
    
    test_df = pd.read_csv(test_path)
    print(f"✓ Loaded test data: {len(test_df)} samples")
    
    # Select random samples
    samples = test_df.sample(min(n_samples, len(test_df)), random_state=42)
    
    # Prepare features
    feature_cols = [col for col in samples.columns if col != 'Outcome']
    X_samples = samples[feature_cols].copy()
    
    # Apply feature engineering
    X_samples['Glucose_BMI'] = X_samples['Glucose'] * X_samples['BMI']
    X_samples['Age_Pregnancies'] = X_samples['Age'] * X_samples['Pregnancies']
    X_samples['Glucose_Insulin'] = X_samples['Glucose'] * X_samples['Insulin']
    X_samples['BMI_Age'] = X_samples['BMI'] * X_samples['Age']
    X_samples['BP_Glucose'] = X_samples['BloodPressure'] * X_samples['Glucose']
    
    # Scale and predict
    X_samples_scaled = scaler.transform(X_samples)
    predictions = model.predict(X_samples_scaled)
    predictions_proba = model.predict_proba(X_samples_scaled)
    
    # Calculate accuracy
    actual = samples['Outcome'].values
    correct = (predictions == actual).sum()
    accuracy = correct / len(predictions)
    
    print(f"\n--- Results ---")
    print(f"Correct Predictions: {correct}/{len(predictions)}")
    print(f"Accuracy: {accuracy*100:.2f}%")
    
    print("\n--- Detailed Results ---")
    for i in range(len(samples)):
        actual_outcome = 'Diabetes' if actual[i] == 1 else 'No Diabetes'
        pred_outcome = 'Diabetes' if predictions[i] == 1 else 'No Diabetes'
        confidence = predictions_proba[i][1] * 100 if predictions[i] == 1 else predictions_proba[i][0] * 100
        status = "✓" if predictions[i] == actual[i] else "✗"
        print(f"{status} Sample {i+1}: Actual={actual_outcome}, Predicted={pred_outcome}, Confidence={confidence:.1f}%")
    
    return accuracy

def main():
    """Main function"""
    print("="*80)
    print("DIABETES CLASSIFICATION MODEL TESTING")
    print("Author: Anwar Gashaw | ID: GSR/8817/18")
    print("="*80)
    
    # Load model
    model, scaler = load_model_and_scaler()
    if model is None or scaler is None:
        return
    
    # Menu
    while True:
        print("\n" + "="*80)
        print("SELECT TESTING OPTION:")
        print("="*80)
        print("1. Test with custom input")
        print("2. Test with sample data from test set")
        print("3. Batch test on multiple samples")
        print("4. Exit")
        
        choice = input("\nEnter your choice (1-4): ").strip()
        
        if choice == '1':
            test_with_custom_input(model, scaler)
        elif choice == '2':
            test_with_sample_data(model, scaler)
        elif choice == '3':
            n = input("Enter number of samples to test (default: 10): ").strip()
            n = int(n) if n.isdigit() else 10
            test_batch_predictions(model, scaler, n)
        elif choice == '4':
            print("\nExiting...")
            break
        else:
            print("\n⚠ Invalid choice. Please enter 1, 2, 3, or 4.")

if __name__ == "__main__":
    main()




