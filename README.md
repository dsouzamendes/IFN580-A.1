# Paddy Yield Classification — Supervised ML Case Study

**QUT IFN580 Machine Learning | Group Assignment**

A binary classification project predicting whether a rice farming plot (agriblock) exceeds the mean paddy yield per hectare. Built using real agricultural data with 2,789 observations and 45 variables covering soil type, fertiliser use, rainfall, temperature, wind and humidity across crop growth stages.

## Problem

A farmer wants to know ahead of harvest whether a given agriblock is likely to perform above or below average (useful for pricing decisions in the food market). This is a binary classification problem: predict `isAboveAvg = 1` if yield per hectare exceeds the historical mean, `0` otherwise.

## What We Did

### Task 1 — Data Preparation
- Selected relevant features and removed non-informative columns (e.g. raw Hectares, Paddy Yield)
- Handled missing values through imputation
- Encoded categorical variables (soil type, wind direction, variety, nursery)
- Created the binary target variable `isAboveAvg`
- Removed highly correlated features (pairwise correlation > 0.98) to reduce redundancy

### Task 2 — Decision Tree
- Built a default Decision Tree classifier and examined structure, split variables and feature importances
- Tuned a second tree using GridSearchCV (hyperparameters: max depth, min samples split, criterion)
- Compared both trees on training/test accuracy and ROC curves
- Identified overfitting in the default tree vs. the regularised tuned version

### Task 3 — Regression-based Classification
- Applied Logistic Regression with one-hot encoding for remaining categorical variables
- Tuned with GridSearchCV (regularisation strength, solver)
- Applied Recursive Feature Elimination (RFE) to build a reduced-variable model
- Compared full vs. reduced model on accuracy and ROC curves

### Task 4 — Neural Network
- Applied MLPClassifier with feature scaling (StandardScaler)
- Tuned network architecture, activation function, learning rate and iterations via GridSearchCV
- Built a second network using the reduced feature set from the best Decision Tree
- Compared convergence, overfitting signs and ROC performance across both networks

## Stack

- Python (pandas, scikit-learn, matplotlib)
- Models: DecisionTreeClassifier, LogisticRegression, MLPClassifier
- Tuning: GridSearchCV with cross-validation
- Evaluation: Accuracy, ROC/AUC, feature importance, overfitting analysis

## Key Takeaways

- Hyperparameter tuning consistently reduced overfitting compared to default models
- Feature selection via RFE and Decision Tree importances improved model generalisation without significant accuracy loss
- Neural networks required more careful preprocessing (scaling) and were more sensitive to hyperparameter choices than tree-based models
- The most predictive variables related to rainfall timing and fertiliser application at specific growth stages
