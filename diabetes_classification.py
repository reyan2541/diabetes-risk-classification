"""
Diabetes Classification Using Machine Learning Models
Author: Anwar Gashaw
ID: GSR/8817/18

This script implements a complete Machine Learning pipeline for diabetes prediction
following the ML Process steps outlined in the assignment.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import cross_val_score, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)
from sklearn.utils.class_weight import compute_class_weight
try:
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
except ImportError:
    SMOTE_AVAILABLE = False
    print("Note: imbalanced-learn not available. Using class weights instead.")
import warnings
import pickle
import os
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# ============================================================================
# STEP 1: PROBLEM DEFINITION
# ============================================================================
"""
Problem Statement:
Diabetes is a chronic disease that affects millions of people worldwide. Early 
detection and diagnosis of diabetes is crucial for effective treatment and 
prevention of complications. However, diagnosing diabetes requires medical tests 
and expert analysis, which may not always be readily available.

Goal: Classification (predicting binary outcome - diabetes or no diabetes)

Success Criteria:
- Accuracy > 0.75 (at least 75% correct predictions)
- Precision > 0.70 (at least 70% of positive predictions are correct)
- Recall > 0.65 (at least 65% of actual positives are identified)
- F1-Score > 0.70 (balanced precision and recall)
- ROC-AUC > 0.80 (good discrimination ability)
"""

# ============================================================================
# STEP 2: DATA COLLECTION
# ============================================================================
def load_data(data_path='classification_data_diabets/diabetes.csv', use_splits=False):
    """
    Load the Diabetes dataset.
    Dataset: Pima Indians Diabetes Dataset (diabetes.csv)
    
    Args:
        data_path: Path to Diabetes dataset
        use_splits: If True, use pre-split data from 'classification_data_diabets/splits/' folder
    """
    print("="*80)
    print("STEP 2: DATA COLLECTION")
    print("="*80)
    
    # Check if pre-split data exists
    if use_splits:
        split_dir = 'classification_data_diabets/splits'
        train_split = os.path.join(split_dir, 'train_split.csv')
        val_split = os.path.join(split_dir, 'validation_split.csv')
        test_split = os.path.join(split_dir, 'test_split.csv')
        
        if all(os.path.exists(f) for f in [train_split, val_split, test_split]):
            print("✓ Using pre-split data from splits folder")
            train_df = pd.read_csv(train_split)
            val_df = pd.read_csv(val_split)
            test_df = pd.read_csv(test_split)
            print(f"✓ Training: {train_df.shape[0]} samples")
            print(f"✓ Validation: {val_df.shape[0]} samples")
            print(f"✓ Test: {test_df.shape[0]} samples")
            return train_df, val_df, test_df
    
    # Load original data
    try:
        df = pd.read_csv(data_path)
        print(f"✓ Dataset loaded: {df.shape[0]} samples, {df.shape[1]} features")
        print(f"✓ Target variable: Outcome (0 = No Diabetes, 1 = Diabetes)")
        return df, None, None
    except FileNotFoundError:
        print(f"⚠ Dataset file not found at: {data_path}")
        print("Please ensure diabetes.csv is in the 'classification_data_diabets/' folder")
        print("\nAlternatively, run: python split_data_simple.py to create data splits first")
        return None, None, None

# ============================================================================
# STEP 3: DATA EXPLORATION AND PREPARATION
# ============================================================================
def exploratory_data_analysis(df):
    """
    Perform Exploratory Data Analysis (EDA)
    """
    print("\n" + "="*80)
    print("STEP 3: DATA EXPLORATION AND PREPARATION")
    print("="*80)
    
    print("\n--- Dataset Overview ---")
    print(f"Shape: {df.shape}")
    print(f"\nFirst few rows:")
    print(df.head())
    
    print(f"\n--- Data Types ---")
    print(df.dtypes.value_counts())
    
    print(f"\n--- Missing Values ---")
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    missing_df = pd.DataFrame({
        'Missing Count': missing,
        'Percentage': missing_pct
    })
    missing_df = missing_df[missing_df['Missing Count'] > 0].sort_values('Missing Count', ascending=False)
    if len(missing_df) > 0:
        print(missing_df.head(20))
    else:
        print("No missing values found!")
    
    print(f"\n--- Statistical Summary ---")
    print(df.describe())
    
    # Check for zeros that might represent missing values (common in diabetes dataset)
    print(f"\n--- Zero Values (Potential Missing Data) ---")
    zero_counts = (df == 0).sum()
    zero_pct = (zero_counts / len(df)) * 100
    zero_df = pd.DataFrame({
        'Zero Count': zero_counts,
        'Percentage': zero_pct
    })
    zero_df = zero_df[zero_df['Zero Count'] > 0].sort_values('Zero Count', ascending=False)
    print(zero_df)
    
    # Visualizations
    target_col = 'Outcome'
    if target_col in df.columns:
        print("\n--- Creating Visualizations ---")
        
        # Target variable distribution
        plt.figure(figsize=(15, 5))
        
        plt.subplot(1, 3, 1)
        df[target_col].value_counts().plot(kind='bar', color=['skyblue', 'salmon'])
        plt.title('Target Variable Distribution')
        plt.xlabel('Outcome (0=No Diabetes, 1=Diabetes)')
        plt.ylabel('Frequency')
        plt.xticks(rotation=0)
        
        plt.subplot(1, 3, 2)
        df[target_col].value_counts(normalize=True).plot(kind='pie', autopct='%1.1f%%', 
                                                          colors=['skyblue', 'salmon'])
        plt.title('Target Variable Proportion')
        plt.ylabel('')
        
        plt.subplot(1, 3, 3)
        sns.countplot(data=df, x=target_col, palette=['skyblue', 'salmon'])
        plt.title('Class Distribution')
        plt.xlabel('Outcome')
        plt.ylabel('Count')
        
        plt.tight_layout()
        plt.savefig('eda_target_distribution.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: eda_target_distribution.png")
        plt.close()
        
        # Correlation heatmap for numerical features
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        if len(numerical_cols) > 1:
            corr_matrix = df[numerical_cols].corr()
            
            plt.figure(figsize=(10, 8))
            sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0, 
                       square=True, linewidths=1, cbar_kws={"shrink": 0.8})
            plt.title('Correlation Heatmap - All Features')
            plt.tight_layout()
            plt.savefig('eda_correlation_heatmap.png', dpi=300, bbox_inches='tight')
            print("✓ Saved: eda_correlation_heatmap.png")
            plt.close()
            
            # Feature distributions by outcome
            feature_cols = [col for col in numerical_cols if col != target_col]
            n_features = len(feature_cols)
            n_cols = 4
            n_rows = (n_features + n_cols - 1) // n_cols
            
            plt.figure(figsize=(16, 4 * n_rows))
            for idx, col in enumerate(feature_cols, 1):
                plt.subplot(n_rows, n_cols, idx)
                for outcome in [0, 1]:
                    subset = df[df[target_col] == outcome][col]
                    plt.hist(subset, alpha=0.6, label=f'Class {outcome}', bins=20)
                plt.xlabel(col)
                plt.ylabel('Frequency')
                plt.title(f'{col} Distribution by Outcome')
                plt.legend()
            plt.tight_layout()
            plt.savefig('eda_feature_distributions.png', dpi=300, bbox_inches='tight')
            print("✓ Saved: eda_feature_distributions.png")
            plt.close()
    
    return df

def data_cleaning(df):
    """
    Handle missing values, remove duplicates, and address outliers
    Note: In diabetes dataset, zeros in certain columns (Glucose, BloodPressure, etc.)
    may represent missing values
    """
    print("\n--- Data Cleaning ---")
    original_shape = df.shape
    
    # Remove duplicates
    df = df.drop_duplicates()
    print(f"Duplicates removed: {original_shape[0] - df.shape[0]} rows")
    
    # Handle missing values (explicit nulls)
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    for col in numerical_cols:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].median(), inplace=True)
            print(f"✓ Filled missing values in {col} with median")
    
    # Handle zeros that likely represent missing values
    # For certain features, zero values are biologically implausible
    # We'll replace zeros with median values for these features
    features_to_fix = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    for col in features_to_fix:
        if col in df.columns:
            zero_count = (df[col] == 0).sum()
            if zero_count > 0:
                # Replace zeros with median (excluding zeros from median calculation)
                median_val = df[df[col] != 0][col].median()
                df.loc[df[col] == 0, col] = median_val
                print(f"✓ Replaced {zero_count} zero values in {col} with median ({median_val:.2f})")
    
    # For categorical columns, fill with mode
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].mode()[0] if len(df[col].mode()) > 0 else 'None', inplace=True)
    
    print(f"✓ Missing values handled")
    print(f"Final shape: {df.shape}")
    
    return df

def feature_engineering(df):
    """
    Create new features from existing ones, encode categorical variables, scale numerical features
    """
    print("\n--- Feature Engineering ---")
    
    # Create new features from existing ones
    if 'Glucose' in df.columns and 'BMI' in df.columns:
        df['Glucose_BMI'] = df['Glucose'] * df['BMI']
        print("✓ Created: Glucose_BMI (Glucose * BMI)")
    
    if 'Age' in df.columns and 'Pregnancies' in df.columns:
        df['Age_Pregnancies'] = df['Age'] * df['Pregnancies']
        print("✓ Created: Age_Pregnancies (Age * Pregnancies)")
    
    if 'Glucose' in df.columns and 'Insulin' in df.columns:
        df['Glucose_Insulin'] = df['Glucose'] * df['Insulin']
        print("✓ Created: Glucose_Insulin (Glucose * Insulin)")
    
    if 'BMI' in df.columns and 'Age' in df.columns:
        df['BMI_Age'] = df['BMI'] * df['Age']
        print("✓ Created: BMI_Age (BMI * Age)")
    
    if 'BloodPressure' in df.columns and 'Glucose' in df.columns:
        df['BP_Glucose'] = df['BloodPressure'] * df['Glucose']
        print("✓ Created: BP_Glucose (BloodPressure * Glucose)")
    
    # Encode categorical variables
    categorical_cols = df.select_dtypes(include=['object']).columns
    label_encoders = {}
    
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
        print(f"✓ Encoded: {col}")
    
    print(f"✓ Feature engineering complete. Total features: {df.shape[1]}")
    
    return df, label_encoders

# ============================================================================
# STEP 4: ALGORITHM SELECTION
# ============================================================================
"""
Selected Algorithms:
1. Logistic Regression - Baseline model, interpretable, good for binary classification
2. Random Forest Classifier - Non-linear relationships, feature importance, handles imbalance
3. Gradient Boosting Classifier - Strong performance, handles complex patterns
4. Support Vector Machine (SVM) - Good for non-linear boundaries
5. Naive Bayes - Probabilistic approach, fast training

Rationale:
- Multiple algorithms to compare performance
- Balance between interpretability and accuracy
- Ensemble methods for better generalization
- Different approaches (linear, tree-based, probabilistic)
"""

# ============================================================================
# STEP 5: MODEL DEVELOPMENT AND TRAINING
# ============================================================================
def train_models(X_train, y_train, use_class_weights=True, use_smote=False):
    """
    Train multiple classification models with class imbalance handling
    """
    print("\n" + "="*80)
    print("STEP 5: MODEL DEVELOPMENT AND TRAINING")
    print("="*80)
    
    # Handle class imbalance
    if use_smote and SMOTE_AVAILABLE:
        print("\n--- Applying SMOTE for class balancing ---")
        smote = SMOTE(random_state=42)
        X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
        print(f"Original training set: {X_train.shape[0]} samples")
        print(f"After SMOTE: {X_train_balanced.shape[0]} samples")
        print(f"Class distribution after SMOTE:")
        unique, counts = np.unique(y_train_balanced, return_counts=True)
        for u, c in zip(unique, counts):
            print(f"  Class {u}: {c} samples ({c/len(y_train_balanced)*100:.1f}%)")
        X_train_final = X_train_balanced
        y_train_final = y_train_balanced
    else:
        X_train_final = X_train
        y_train_final = y_train
    
    # Compute class weights if needed
    if use_class_weights and not use_smote:
        class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
        class_weight_dict = {0: class_weights[0], 1: class_weights[1]}
        print(f"\n--- Class Weights ---")
        print(f"Class 0 (No Diabetes): {class_weights[0]:.3f}")
        print(f"Class 1 (Diabetes): {class_weights[1]:.3f}")
    else:
        class_weight_dict = None
    
    models = {
        'Logistic Regression': LogisticRegression(
            random_state=42, max_iter=1000, 
            class_weight=class_weight_dict if use_class_weights else None
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=100, random_state=42, n_jobs=-1,
            class_weight=class_weight_dict if use_class_weights else None
        ),
        'Gradient Boosting': GradientBoostingClassifier(
            n_estimators=100, random_state=42
        ),  # Gradient Boosting doesn't support class_weight, but handles imbalance well
        'SVM': SVC(
            random_state=42, probability=True,
            class_weight=class_weight_dict if use_class_weights else None
        ),
        'Naive Bayes': GaussianNB()  # Naive Bayes doesn't support class_weight
    }
    
    trained_models = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train_final, y_train_final)
        trained_models[name] = model
        print(f"✓ {name} trained successfully")
    
    return trained_models

# ============================================================================
# STEP 6: MODEL EVALUATION AND HYPERPARAMETER TUNING
# ============================================================================
def find_optimal_threshold(y_true, y_pred_proba, metric='composite'):
    """
    Find optimal threshold that balances all metrics
    """
    thresholds = np.arange(0.1, 0.9, 0.01)
    best_threshold = 0.5
    
    if metric == 'composite':
        # Balance all criteria
        best_score = 0
        for threshold in thresholds:
            y_pred_thresh = (y_pred_proba >= threshold).astype(int)
            acc = accuracy_score(y_true, y_pred_thresh)
            prec = precision_score(y_true, y_pred_thresh, zero_division=0)
            rec = recall_score(y_true, y_pred_thresh, zero_division=0)
            f1 = f1_score(y_true, y_pred_thresh, zero_division=0)
            
            # Composite score: all metrics should be good
            score = 0
            score += 0.2 * (1 if acc > 0.75 else acc / 0.75)
            score += 0.2 * (1 if prec > 0.70 else prec / 0.70)
            score += 0.25 * (1 if rec > 0.65 else rec / 0.65)
            score += 0.2 * (1 if f1 > 0.70 else f1 / 0.70)
            score += 0.15 * f1  # F1 as tiebreaker
            
            if score > best_score:
                best_score = score
                best_threshold = threshold
    else:
        # Original F1-based approach
        best_f1 = 0
        for threshold in thresholds:
            y_pred_thresh = (y_pred_proba >= threshold).astype(int)
            f1 = f1_score(y_true, y_pred_thresh, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
    
    return best_threshold

def evaluate_models(models, X_val, y_val, optimize_threshold=True):
    """
    Evaluate models on validation set with optional threshold optimization
    """
    print("\n" + "="*80)
    print("STEP 6: MODEL EVALUATION AND HYPERPARAMETER TUNING")
    print("="*80)
    
    results = {}
    optimal_thresholds = {}
    
    for name, model in models.items():
        y_pred_proba = model.predict_proba(X_val)[:, 1] if hasattr(model, 'predict_proba') else None
        
        if optimize_threshold and y_pred_proba is not None:
            # Find optimal threshold using composite metric
            optimal_threshold = find_optimal_threshold(y_val, y_pred_proba, metric='composite')
            optimal_thresholds[name] = optimal_threshold
            y_pred = (y_pred_proba >= optimal_threshold).astype(int)
            print(f"\n{name} - Optimal Threshold: {optimal_threshold:.3f}")
        else:
            y_pred = model.predict(X_val)
            optimal_thresholds[name] = 0.5
        
        accuracy = accuracy_score(y_val, y_pred)
        precision = precision_score(y_val, y_pred, zero_division=0)
        recall = recall_score(y_val, y_pred, zero_division=0)
        f1 = f1_score(y_val, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_val, y_pred_proba) if y_pred_proba is not None else 0.0
        
        results[name] = {
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1,
            'ROC-AUC': roc_auc,
            'Threshold': optimal_thresholds[name]
        }
        
        print(f"\n{name}:")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall: {recall:.4f}")
        print(f"  F1-Score: {f1:.4f}")
        print(f"  ROC-AUC: {roc_auc:.4f}")
    
    # Create comparison DataFrame
    results_df = pd.DataFrame(results).T
    results_df = results_df.sort_values('ROC-AUC', ascending=False)
    
    print("\n--- Model Comparison ---")
    print(results_df.round(4))
    
    # Visualize results
    plt.figure(figsize=(15, 5))
    
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    for idx, metric in enumerate(metrics, 1):
        plt.subplot(1, 5, idx)
        results_df[metric].plot(kind='barh')
        plt.title(f'{metric} Comparison')
        plt.xlabel(metric)
    
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
    print("\n✓ Saved: model_comparison.png")
    plt.close()
    
    return results_df, results

def hyperparameter_tuning(X_train, y_train, X_val, y_val, use_class_weights=True):
    """
    Perform hyperparameter tuning using RandomizedSearchCV
    """
    print("\n--- Hyperparameter Tuning ---")
    
    # Random Forest Hyperparameter Tuning
    print("\nTuning Random Forest Classifier...")
    rf_param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [10, 20, 30, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    
    # Compute class weights if needed
    if use_class_weights:
        class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
        class_weight_dict = {0: class_weights[0], 1: class_weights[1]}
    else:
        class_weight_dict = None
    
    rf_base = RandomForestClassifier(
        random_state=42, n_jobs=-1,
        class_weight=class_weight_dict if use_class_weights else None
    )
    rf_grid = RandomizedSearchCV(
        rf_base, rf_param_grid, n_iter=20, cv=5, 
        scoring='roc_auc', n_jobs=-1, random_state=42
    )
    rf_grid.fit(X_train, y_train)
    
    print(f"Best parameters: {rf_grid.best_params_}")
    print(f"Best CV score: {rf_grid.best_score_:.4f}")
    
    # Gradient Boosting Hyperparameter Tuning
    print("\nTuning Gradient Boosting Classifier...")
    gb_param_grid = {
        'n_estimators': [100, 200],
        'learning_rate': [0.01, 0.1, 0.2],
        'max_depth': [3, 5, 7],
        'min_samples_split': [2, 5]
    }
    
    gb_base = GradientBoostingClassifier(random_state=42)
    gb_grid = RandomizedSearchCV(
        gb_base, gb_param_grid, n_iter=15, cv=5,
        scoring='roc_auc', n_jobs=-1, random_state=42
    )
    gb_grid.fit(X_train, y_train)
    
    print(f"Best parameters: {gb_grid.best_params_}")
    print(f"Best CV score: {gb_grid.best_score_:.4f}")
    
    # Evaluate tuned models
    tuned_models = {
        'Random Forest (Tuned)': rf_grid.best_estimator_,
        'Gradient Boosting (Tuned)': gb_grid.best_estimator_
    }
    
    # Evaluate tuned models on validation set with threshold optimization
    print("\n--- Tuned Model Performance on Validation Set ---")
    tuned_results = {}
    for name, model in tuned_models.items():
        y_pred_proba = model.predict_proba(X_val)[:, 1]
        
        # Find optimal threshold using composite metric
        optimal_threshold = find_optimal_threshold(y_val, y_pred_proba, metric='composite')
        y_pred = (y_pred_proba >= optimal_threshold).astype(int)
        
        accuracy = accuracy_score(y_val, y_pred)
        precision = precision_score(y_val, y_pred, zero_division=0)
        recall = recall_score(y_val, y_pred, zero_division=0)
        f1 = f1_score(y_val, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_val, y_pred_proba)
        
        tuned_results[name] = {
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1,
            'ROC-AUC': roc_auc,
            'Threshold': optimal_threshold
        }
        
        print(f"\n{name}:")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall: {recall:.4f}")
        print(f"  F1-Score: {f1:.4f}")
        print(f"  ROC-AUC: {roc_auc:.4f}")
    
    return tuned_models, tuned_results

def plot_confusion_matrix(y_true, y_pred, model_name):
    """
    Plot confusion matrix
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['No Diabetes', 'Diabetes'],
                yticklabels=['No Diabetes', 'Diabetes'])
    plt.title(f'{model_name} - Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(f'confusion_matrix_{model_name.replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
    plt.close()

def plot_roc_curve(y_true, y_pred_proba, model_name):
    """
    Plot ROC curve
    """
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    roc_auc = roc_auc_score(y_true, y_pred_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'{model_name} - ROC Curve')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f'roc_curve_{model_name.replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
    plt.close()

# ============================================================================
# STEP 8: MODEL TESTING AND DEPLOYMENT
# ============================================================================
def test_final_model(model, X_test, y_test, model_name, optimal_threshold=0.5):
    """
    Evaluate final model on test dataset with optimal threshold
    """
    print("\n" + "="*80)
    print("STEP 8: MODEL TESTING")
    print("="*80)
    
    y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
    
    # Use optimal threshold if available
    if y_pred_proba is not None and optimal_threshold != 0.5:
        y_pred = (y_pred_proba >= optimal_threshold).astype(int)
        print(f"Using optimal threshold: {optimal_threshold:.3f}")
    else:
        y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else 0.0
    
    print(f"\nFinal Test Results for {model_name}:")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall: {recall:.4f}")
    print(f"  F1-Score: {f1:.4f}")
    print(f"  ROC-AUC: {roc_auc:.4f}")
    
    # Classification report
    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_pred, target_names=['No Diabetes', 'Diabetes']))
    
    # Check success criteria
    print("\n--- Success Criteria Check ---")
    print(f"Accuracy > 0.75: {'✓ PASSED' if accuracy > 0.75 else '✗ FAILED'} (Accuracy = {accuracy:.4f})")
    print(f"Precision > 0.70: {'✓ PASSED' if precision > 0.70 else '✗ FAILED'} (Precision = {precision:.4f})")
    print(f"Recall > 0.65: {'✓ PASSED' if recall > 0.65 else '✗ FAILED'} (Recall = {recall:.4f})")
    print(f"F1-Score > 0.70: {'✓ PASSED' if f1 > 0.70 else '✗ FAILED'} (F1-Score = {f1:.4f})")
    print(f"ROC-AUC > 0.80: {'✓ PASSED' if roc_auc > 0.80 else '✗ FAILED'} (ROC-AUC = {roc_auc:.4f})")
    
    # Plot confusion matrix
    plot_confusion_matrix(y_test, y_pred, model_name)
    print(f"✓ Saved: confusion_matrix_{model_name.replace(' ', '_')}.png")
    
    # Plot ROC curve
    if y_pred_proba is not None:
        plot_roc_curve(y_test, y_pred_proba, model_name)
        print(f"✓ Saved: roc_curve_{model_name.replace(' ', '_')}.png")
    
    return {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'ROC-AUC': roc_auc
    }

def plot_feature_importance(model, feature_names, model_name):
    """
    Plot feature importance for tree-based models
    """
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        plt.figure(figsize=(10, 8))
        plt.title(f'{model_name} - Feature Importance')
        plt.barh(range(len(indices)), importances[indices], color='steelblue')
        plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
        plt.xlabel('Importance')
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: feature_importance.png")
        plt.close()
        
        # Print top features
        print("\n--- Top 10 Most Important Features ---")
        for i in range(min(10, len(indices))):
            idx = indices[i]
            print(f"{i+1}. {feature_names[idx]}: {importances[idx]:.4f} ({importances[idx]*100:.2f}%)")

def save_model(model, scaler, threshold=0.5, filename='best_model.pkl', scaler_filename='scaler.pkl', threshold_filename='optimal_threshold.pkl'):
    """
    Save the trained model, scaler, and optimal threshold for deployment
    """
    with open(filename, 'wb') as f:
        pickle.dump(model, f)
    print(f"\n✓ Model saved to {filename}")
    
    if scaler is not None:
        with open(scaler_filename, 'wb') as f:
            pickle.dump(scaler, f)
        print(f"✓ Scaler saved to {scaler_filename}")
    
    with open(threshold_filename, 'wb') as f:
        pickle.dump(threshold, f)
    print(f"✓ Optimal threshold ({threshold:.3f}) saved to {threshold_filename}")

# ============================================================================
# MAIN EXECUTION
# ============================================================================
def main():
    """
    Main function to execute the complete ML pipeline
    """
    print("\n" + "="*80)
    print("DIABETES CLASSIFICATION - MACHINE LEARNING PIPELINE")
    print("Author: Anwar Gashaw | ID: GSR/8817/18")
    print("="*80)
    
    # Step 2: Data Collection
    train_df, val_df, test_df = load_data(use_splits=True)
    
    if train_df is None:
        print("\n⚠ Error loading data. Please run split_data_simple.py first.")
        return
    
    # Step 3: Data Exploration and Preparation
    # EDA on training data
    train_df = exploratory_data_analysis(train_df)
    
    # Data cleaning
    train_df = data_cleaning(train_df)
    val_df = data_cleaning(val_df.copy())
    test_df = data_cleaning(test_df.copy())
    
    # Feature engineering
    train_df, label_encoders = feature_engineering(train_df)
    val_df, _ = feature_engineering(val_df)
    test_df, _ = feature_engineering(test_df)
    
    # Prepare features and target
    target_col = 'Outcome'
    feature_cols = [col for col in train_df.columns if col != target_col]
    
    X_train = train_df[feature_cols]
    y_train = train_df[target_col]
    X_val = val_df[feature_cols]
    y_val = val_df[target_col]
    X_test = test_df[feature_cols]
    y_test = test_df[target_col]
    
    # Scale features
    print("\n--- Feature Scaling ---")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    print("✓ Features scaled using StandardScaler")
    
    # Step 5: Model Training (with class weights to handle imbalance)
    print("\n--- Using Class Weights to Handle Imbalance ---")
    models = train_models(X_train_scaled, y_train, use_class_weights=True, use_smote=False)
    
    # Step 6: Model Evaluation (with threshold optimization)
    results_df, results = evaluate_models(models, X_val_scaled, y_val, optimize_threshold=True)
    
    # Hyperparameter Tuning (with class weights)
    tuned_models, tuned_results = hyperparameter_tuning(
        X_train_scaled, y_train, X_val_scaled, y_val, use_class_weights=True
    )
    
    # Select best model
    all_models = {**models, **tuned_models}
    all_results = {**results, **tuned_results}
    
    # Find best model based on balanced score (considering all criteria)
    # We want to maximize a composite score that considers all metrics
    def calculate_composite_score(result):
        """Calculate composite score giving weight to all criteria"""
        # All criteria should be met, so we penalize heavily for failures
        score = 0
        # Accuracy weight: 0.2
        score += 0.2 * (1 if result['Accuracy'] > 0.75 else result['Accuracy'] / 0.75)
        # Precision weight: 0.2
        score += 0.2 * (1 if result['Precision'] > 0.70 else result['Precision'] / 0.70)
        # Recall weight: 0.25 (most important for medical)
        score += 0.25 * (1 if result['Recall'] > 0.65 else result['Recall'] / 0.65)
        # F1-Score weight: 0.2
        score += 0.2 * (1 if result['F1-Score'] > 0.70 else result['F1-Score'] / 0.70)
        # ROC-AUC weight: 0.15
        score += 0.15 * (1 if result['ROC-AUC'] > 0.80 else result['ROC-AUC'] / 0.80)
        return score
    
    # Calculate composite scores
    composite_scores = {name: calculate_composite_score(result) for name, result in all_results.items()}
    
    # Select model with best composite score
    best_model_name = max(composite_scores.keys(), key=lambda k: composite_scores[k])
    best_model = all_models[best_model_name]
    best_threshold = all_results[best_model_name].get('Threshold', 0.5)
    
    print(f"\n--- Model Selection Summary ---")
    for name, score in sorted(composite_scores.items(), key=lambda x: x[1], reverse=True):
        print(f"{name}: Composite Score = {score:.4f}")
    
    print(f"\n--- Best Model Selected: {best_model_name} ---")
    print(f"Validation Accuracy: {all_results[best_model_name]['Accuracy']:.4f}")
    print(f"Validation Precision: {all_results[best_model_name]['Precision']:.4f}")
    print(f"Validation Recall: {all_results[best_model_name]['Recall']:.4f}")
    print(f"Validation F1-Score: {all_results[best_model_name]['F1-Score']:.4f}")
    print(f"Validation ROC-AUC: {all_results[best_model_name]['ROC-AUC']:.4f}")
    print(f"Optimal Threshold: {best_threshold:.3f}")
    
    # Step 8: Model Testing (with optimal threshold)
    test_results = test_final_model(best_model, X_test_scaled, y_test, best_model_name, best_threshold)
    
    # Feature importance
    if hasattr(best_model, 'feature_importances_'):
        plot_feature_importance(best_model, feature_cols, best_model_name)
    
    # Save model with threshold
    save_model(best_model, scaler, best_threshold)
    
    print("\n" + "="*80)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*80)

if __name__ == "__main__":
    main()

