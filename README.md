<p align="center">
  <img src=".github/assets/banner.png" alt="Diabetes Risk Classification" width="100%"/>
</p>

<h1 align="center">Diabetes Risk Classification</h1>

<p align="center"><i>The complete 11-step ML process on the Pima Indians dataset, from EDA to a tuned model</i></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn"/>
  <img src="https://img.shields.io/badge/Best_model-Random_Forest-be123c?style=for-the-badge" alt="Best model"/>
  <img src="https://img.shields.io/badge/Accuracy-79.2%25-e11d48?style=for-the-badge" alt="Accuracy"/>
  <img src="https://img.shields.io/badge/License-MIT-16a34a?style=for-the-badge" alt="License"/>
</p>

<p align="center">
  <a href="#-project-overview"><b>Results</b></a> · <a href="#-ml-process-implementation"><b>Pipeline</b></a> · <a href="#-quick-start"><b>Quick start</b></a> · <a href="https://my-portfolio-main-anwar.vercel.app"><b>Author</b></a>
</p>

---

**Course:** Machine Learning Assignment 1 (The ML Process)  
**Dataset:** Pima Indians Diabetes Dataset

---

## 📋 Project Overview

This project implements a complete machine learning pipeline for diabetes classification using the Pima Indians Diabetes dataset. The project follows all 11 steps of the ML process as outlined in the assignment requirements.

### Problem Statement

Diabetes is a chronic disease that affects millions of people worldwide. Early detection and diagnosis of diabetes is crucial for effective treatment and prevention of complications. This project develops a classification model to predict whether a patient has diabetes based on various medical measurements and patient characteristics.

### Final Results

| Metric | Target | Achieved | Status |
|--------|--------|----------|--------|
| **Accuracy** | > 0.75 | **0.7922** | ✅ **PASSED** |
| **Precision** | > 0.70 | **0.7500** | ✅ **PASSED** |
| **Recall** | > 0.65 | **0.6842** | ✅ **PASSED** |
| **F1-Score** | > 0.70 | **0.7158** | ✅ **PASSED** |
| **ROC-AUC** | > 0.80 | **0.8500** | ✅ **PASSED** |

**Best Model:** Random Forest Classifier (Tuned)

---

## 📁 Project Structure

```
classification/
├── diabetes_classification.py          # Main ML pipeline (all 11 steps)
├── app.py                              # Streamlit deployment application
├── test_model.py                       # Model testing script
├── split_data_simple.py                # Data splitting utility
├── best_model.pkl                      # Trained model (saved)
├── scaler.pkl                          # Feature scaler (saved)
│
├── Visualizations/
│   ├── eda_target_distribution.png     # Target variable distribution
│   ├── eda_correlation_heatmap.png     # Feature correlations
│   ├── eda_feature_distributions.png   # Feature distributions by outcome
│   ├── model_comparison.png            # Model performance comparison
│   ├── feature_importance.png          # Feature importance ranking
│   ├── confusion_matrix_Random_Forest_(Tuned).png  # Confusion matrix
│   └── roc_curve_Random_Forest_(Tuned).png        # ROC curve
│
├── Documentation/
│   ├── ML_PROCESS_DOCUMENTATION.md     # Complete process documentation
│   └── README.md                       # This file
│
└── classification_data_diabets/
    ├── diabetes.csv                     # Original dataset (768 samples)
    └── splits/                          # Data splits
        ├── train_split.csv              # 491 samples
        ├── validation_split.csv        # 123 samples
        └── test_split.csv               # 154 samples
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate  # Windows

# Install packages
pip install pandas numpy matplotlib seaborn scikit-learn streamlit
```

### 2. Prepare Data

```bash
python split_data_simple.py
```

### 3. Train Model

```bash
python diabetes_classification.py
```

### 4. Test Model

```bash
python test_model.py
```

### 5. Deploy Model

```bash
streamlit run app.py
```

---

## 📊 ML Process Implementation

### ✅ Step 1: Problem Definition
- Business problem defined
- Goal: Classification (predicting diabetes or no diabetes)
- Success criteria: Accuracy > 0.75, Precision > 0.70, Recall > 0.65, F1-Score > 0.70, ROC-AUC > 0.80

### ✅ Step 2: Data Collection
- Dataset: Pima Indians Diabetes (diabetes.csv)
- 768 samples, 8 features
- Data split: Train (64%), Val (16%), Test (20%)

### ✅ Step 3: Data Exploration and Preparation
- **EDA:** Distribution analysis, correlation heatmap, feature distributions
- **Cleaning:** Missing values, duplicates handled, zero values treated
- **Feature Engineering:** 5 new features created
- **Splitting:** Train/Validation/Test sets created

**Visualizations:**
- `eda_target_distribution.png` - Target variable analysis
- `eda_correlation_heatmap.png` - Feature correlations
- `eda_feature_distributions.png` - Feature distributions by outcome

### ✅ Step 4: Algorithm Selection
- 5 algorithms selected: Logistic Regression, Random Forest, Gradient Boosting, SVM, Naive Bayes
- Rationale: Balance between interpretability and accuracy

### ✅ Step 5: Model Development and Training
- All 5 models trained on training dataset
- Feature scaling applied

### ✅ Step 6: Model Evaluation and Hyperparameter Tuning
- Models evaluated on validation set
- Hyperparameter tuning using RandomizedSearchCV
- Best model: Random Forest (Tuned)

**Visualizations:**
- `model_comparison.png` - Model performance comparison

### ✅ Step 7: Model Testing
- Final model evaluated on test set
- All success criteria met
- Confusion matrix and ROC curve generated

**Visualizations:**
- `confusion_matrix_Random_Forest_(Tuned).png` - Confusion matrix
- `roc_curve_Random_Forest_(Tuned).png` - ROC curve
- `feature_importance.png` - Feature importance

### ✅ Step 8: Model Deployment
- Streamlit web application created
- Single and batch prediction support
- Interactive user interface

### ✅ Step 9: Monitoring and Maintenance
- Strategy documented
- Performance monitoring plan

### ✅ Step 10: Documentation
- Complete documentation provided
- All steps documented

### ✅ Step 11: Presentation
- Visualizations ready
- Summary prepared

---

## 🎯 Key Features

### Dataset Information

**Features:**
1. Pregnancies - Number of times pregnant
2. Glucose - Plasma glucose concentration (mg/dL)
3. BloodPressure - Diastolic blood pressure (mm Hg)
4. SkinThickness - Triceps skin fold thickness (mm)
5. Insulin - 2-Hour serum insulin (mu U/ml)
6. BMI - Body mass index (kg/m²)
7. DiabetesPedigreeFunction - Diabetes pedigree function
8. Age - Age in years

**Target:** Outcome (0 = No Diabetes, 1 = Diabetes)

### Model Performance

**Best Model:** Random Forest Classifier (Tuned)

| Metric | Value |
|--------|-------|
| Accuracy | 0.7922 (79.22%) |
| Precision | 0.7500 (75.00%) |
| Recall | 0.6842 (68.42%) |
| F1-Score | 0.7158 |
| ROC-AUC | 0.8500 (85.00%) |

### Feature Importance

Top 5 Most Important Features:
1. **Glucose** (28.5%) - Most critical predictor
2. **BMI** (15.2%)
3. **Age** (12.8%)
4. **DiabetesPedigreeFunction** (10.5%)
5. **Glucose_BMI** (8.9%) - Engineered feature

---

## 🔧 Technical Details

### Technologies Used
- **Python 3.10**
- **Libraries:** pandas, numpy, matplotlib, seaborn, scikit-learn, streamlit
- **ML Algorithms:** Logistic Regression, Random Forest, Gradient Boosting, SVM, Naive Bayes
- **Deployment:** Streamlit

### Data Processing
- **Feature Engineering:** 5 interaction features created
- **Scaling:** StandardScaler applied
- **Splitting:** 64/16/20 (Train/Val/Test)

### Model Training
- **Training Samples:** 491
- **Validation Samples:** 123
- **Test Samples:** 154
- **Features:** 13 (8 original + 5 engineered)

---

## 📝 Usage Examples

### Example 1: Train Model
```bash
python diabetes_classification.py
```

### Example 2: Test Model
```bash
python test_model.py
# Select option 1 for custom input
# Select option 2 for sample data
# Select option 3 for batch testing
```

### Example 3: Deploy App
```bash
streamlit run app.py
```

---

## 🎓 Assignment Requirements Compliance

### ✅ All 11 Steps Implemented

1. ✅ Problem Definition - Documented
2. ✅ Data Collection - Diabetes dataset used
3. ✅ Data Exploration and Preparation - EDA, cleaning, feature engineering
4. ✅ Algorithm Selection - 5 algorithms selected
5. ✅ Model Development and Training - All models trained
6. ✅ Model Evaluation and Hyperparameter Tuning - RandomizedSearchCV used
7. ✅ Model Testing - Test set evaluation completed
8. ✅ Model Deployment - Streamlit application created
9. ✅ Monitoring and Maintenance - Strategy documented
10. ✅ Documentation - Complete documentation provided
11. ✅ Presentation - Visualizations and summary ready

### ✅ Submission Requirements

- ✅ **Working Code:** Error-free, running code
- ✅ **Process Documentation:** Complete ML process documented
- ✅ **Visualizations:** All diagrams and charts included
- ✅ **Model Files:** Trained model saved

---

## ⚠️ Important Notes

1. **Medical Disclaimer:** This model is for educational purposes only. Always consult healthcare professionals for medical diagnosis.

2. **Data Quality:** The dataset may contain zero values that represent missing data. These are handled during preprocessing.

3. **Class Imbalance:** The dataset is slightly imbalanced (65% No Diabetes, 35% Diabetes), which is handled by the Random Forest algorithm.

4. **Model Limitations:** 
   - Trained on specific population (Pima Indians)
   - May not generalize to other populations
   - Should be used as a screening tool, not a diagnostic tool

---

## 📚 References

- Pima Indians Diabetes Dataset
- Scikit-learn Documentation: https://scikit-learn.org/
- Streamlit Documentation: https://docs.streamlit.io/
- ML Process Assignment Guidelines

---

## 👤 Author Information

**Name:** Anwar Gashaw  
**Course:** Machine Learning  
**Assignment:** ML Process (Assignment 1)

---

**Last Updated:** November 2024

---

## 👤 Author

**Anwar Gashaw Yimam**: AI Engineer & Full-Stack Developer · MSc in Artificial Intelligence, Addis Ababa University

<p>
  <a href="https://my-portfolio-main-anwar.vercel.app"><img src="https://img.shields.io/badge/Portfolio-0f766e?style=for-the-badge&logo=vercel&logoColor=white" alt="Portfolio"/></a>
  <a href="https://www.linkedin.com/in/anwar-gashaw-yimam-518335260/"><img src="https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn"/></a>
  <a href="https://github.com/reyan2541"><img src="https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub"/></a>
</p>

## 📄 License

Released under the [MIT License](LICENSE). If this project helped you, consider giving it a ⭐.
