#  Bank Customer Churn Prediction

## Overview

This project implements a complete machine learning solution to predict bank customer churn. The pipeline includes data preprocessing, exploratory analysis, feature engineering, model training with hyperparameter tuning, and a production-ready inference system. The best performing model (LightGBM) achieves 86.12% accuracy and 85.76% ROC-AUC score.

##  Project Workflow

## 1️. Data Preprocessing
- Missing value imputation
- Outlier detection using IQR method
- Feature scaling with StandardScaler
- One-hot encoding for categorical variables
- Stratified train-test-validation split (64-16-20)

## 2️. Exploratory Data Analysis
- Statistical analysis and distribution patterns
- Correlation analysis between features
- Churn rate analysis across different segments
- Behavioral comparisons: churners vs non-churners

## 3️. Feature Engineering
Created 18+ new features including:
- **Financial Metrics**: Credit utilization, balance ratios
- **Behavioral Indicators**: Activity scores, engagement levels
- **Customer Value**: Lifetime value (CLV), risk scores
- **Demographic Groups**: Age and tenure segments

## 4️. Class Imbalance Handling
- Applied SMOTE (Synthetic Minority Over-sampling Technique)
- Balanced training set from 20% to 50% churn rate
- Preserved validation/test sets for unbiased evaluation

## 5️. Model Training
Trained 4 machine learning models:
- **Logistic Regression**: L2 regularization baseline
- **Random Forest**: Ensemble learning with 200 trees
- **XGBoost**: Gradient boosting with optimized parameters
- **LightGBM**: Fast gradient boosting (best performer)
 
### - GridSearchCV with 5-fold Stratified Cross-Validation

## 6️. Model Evaluation & Selection
- Comprehensive metrics: Accuracy, Precision, Recall, F1-Score, ROC-AUC
- Visual comparisons: Confusion matrices and ROC curves
- Selected LightGBM for best overall performance

### Core Dependencies
```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
xgboost>=1.5.0
lightgbm>=3.3.0
imbalanced-learn>=0.9.0
matplotlib>=3.4.0
seaborn>=0.11.0
jupyter>=1.0.0
```
###  Best Model: LightGBM

| Metric | Score |
|--------|-------|
| **Accuracy** | 86.12% |
| **Precision** | 71.85% |
| **Recall** | 52.45% |
| **F1-Score** | 60.64% |
| **ROC-AUC** | 85.76% |

### Model Comparison

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| **LightGBM** | 86.12% | 71.85% | 52.45% | 60.64% | 85.76% |
| **XGBoost** | 85.69% | 69.96% | 52.15% | 59.75% | 85.68% |
| **Random Forest** | 85.38% | 67.29% | 54.91% | 60.47% | 85.41% |
| **Logistic Regression** | 70.88% | 38.14% | 69.02% | 49.13% | 76.42% |

### Key Insights
- **Age Factor**: Customers aged 45+ show significantly higher churn rates
- **Geography Impact**: Germany has the highest churn rate at 32.4%
- **Activity Matters**: Inactive members are 2.5x more likely to churn
- **Product Holdings**: Single-product customers have elevated churn risk
- **Balance Indicator**: Zero balance accounts show higher churn probability

### Training Configuration
- **Training Samples**: 10,192 (after SMOTE balancing)
- **Validation Samples**: 1,600
- **Test Samples**: 2,000
- **Cross-Validation**: 5-fold Stratified
- **Class Distribution**: Balanced to 50-50 using SMOTE

##  Methodology

### 1. Data Preprocessing
- Missing value analysis and imputation
- Outlier detection using IQR method
- Feature scaling with StandardScaler
- One-hot encoding for categorical variables
- Train-test-validation split (64-16-20)

### 2. Feature Engineering
- Created 18+ derived features
- Calculated Customer Lifetime Value (CLV)
- Generated risk scores and activity metrics
- Grouped customers by tenure and age

### 3. Class Imbalance Handling
- Applied SMOTE (Synthetic Minority Over-sampling Technique)
- Balanced training set from 20% to 50% churn rate
- Preserved validation and test sets for unbiased evaluation

### 4. Model Training
- Trained 4 different algorithms
- Hyperparameter tuning with GridSearchCV
- 5-fold stratified cross-validation
- Class weight balancing for baseline models

### 5. Model Evaluation
- Comprehensive metrics on validation set
- Confusion matrix analysis
- ROC curve comparison
- Feature importance ranking

### 6. Model Selection
- Selected LightGBM as the best performer
- Balanced precision and recall
- Highest ROC-AUC score
- Fast inference time

## 📊 Results & Visualizations

The project generates comprehensive visualizations saved in the `results/` directory:

### Distribution Analysis
![Distribution Plots](results/distribution_plots.png)
- Histograms for all numerical features
- Identifies data patterns and outliers

### Correlation Analysis
![Correlation Heatmap](results/correlation_heatmap.png)
- Feature correlation matrix
- Identifies multicollinearity

### Model Performance
![Confusion Matrices](results/confusion_matrices.png)
- True/False positives and negatives for each model

![ROC Curves](results/roc_curves.png)
- Model discrimination capability comparison

### Key Insights
1. **Age Impact**: Older customers (45+) show higher churn rates
2. **Geography Effect**: Germany has the highest churn rate (32.4%)
3. **Activity Matters**: Inactive members are 2.5x more likely to churn
4. **Product Holdings**: Customers with only 1 product have higher churn
5. **Balance Indicator**: Zero balance customers show elevated churn risk

## 🎯 Conclusion

This project successfully demonstrates a complete machine learning pipeline for predicting bank customer churn with **86.12% accuracy**.

