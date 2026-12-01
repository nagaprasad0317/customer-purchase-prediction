# Customer Purchase Prediction

A supervised machine learning classification project that predicts whether an online shopper will complete a purchase during a browsing session using **Python** and **Scikit-learn**.

## Overview
- **Dataset:** [Online Shoppers Purchasing Intention Dataset](https://archive.ics.uci.edu/ml/datasets/Online+Shoppers+Purchasing+Intention+dataset) (`12,330` e-commerce sessions, `17` behavioral and session features).
- **Target Variable:** `Revenue` (`True` = purchase completed, `False` = no purchase).
- **Challenge:** Class imbalance—only **15.5%** (`1,908` of `12,330`) of sessions end in a purchase.

## Workflow
1. **Data Loading & Inspection:** Loaded the dataset from the UCI Machine Learning Repository using `ucimlrepo` and analyzed class distribution.
2. **Exploratory Data Analysis (EDA):** Visualized purchase vs. non-purchase counts and compared conversion rates across visitor types (`New_Visitor` vs. `Returning_Visitor`).
3. **Feature Engineering & Preprocessing:** Created `TotalPages` (`Administrative + Informational + ProductRelated`), converted boolean fields, and one-hot encoded categorical columns (`Month`, `VisitorType`).
4. **Model Training & Comparison:** Split the data with stratified sampling (80% train / 20% test) and compared **Logistic Regression** (with `StandardScaler`) against **Random Forest Classifier** (`class_weight="balanced"`).
5. **Evaluation & Insights:** Evaluated both models using **Accuracy**, **F1-Score**, and **ROC-AUC**, and plotted a **Confusion Matrix** and **Top 8 Feature Importances** chart.

## Key Findings
- **PageValues**, **ExitRates**, and **TotalPages** were among the strongest predictors of purchase intent.
- Using `class_weight="balanced"` with Random Forest improved detection of the minority buyer class compared to a standard linear baseline.

## Tech Stack
- **Language:** Python
- **Libraries:** Pandas, Matplotlib, Seaborn, Scikit-learn, `ucimlrepo`
- **Environment:** Google Colab / Jupyter Notebook

## Files
- [`customer_purchase_prediction.ipynb`](customer_purchase_prediction.ipynb) — Complete notebook with EDA, feature engineering, model comparison, confusion matrix, and feature importance plots.
