# ChurnGuard AI – E-Commerce Customer Churn Prediction & Retention Platform

An AI-powered customer analytics platform that predicts customer churn, identifies at-risk customers, and provides data-driven retention insights using machine learning.

## Overview

ChurnGuard AI analyzes historical e-commerce transactions to understand customer purchasing behaviour and predict which customers are likely to stop purchasing.

The platform combines machine learning, RFM analysis, customer segmentation, and interactive visualizations to help businesses make informed customer-retention decisions.

## Key Features

- **Customer Churn Prediction:** Predicts whether a customer is Active or Churned.
- **Customer Analytics:** Analyzes purchasing behaviour and customer activity.
- **RFM Segmentation:** Groups customers based on Recency, Frequency, and Monetary value.
- **Customer Comparison:** Compares customer behaviour and metrics.
- **Risk Classification:** Categorizes predicted churn risk into Low, Medium, and High bands.
- **Retention Recommendations:** Provides rule-based recommendations for customer retention.
- **Model Performance:** Displays historical validation metrics and model evaluation results.
- **Interactive Dashboard:** Presents insights through an interactive Streamlit interface.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Frontend / Dashboard | Streamlit |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Data Visualization | Plotly |
| Model Storage | Joblib |
| Development Environment | VS Code |

## Machine Learning Approach

**Problem Type:** Supervised Binary Classification

**Selected Model:** Logistic Regression

The project also evaluates Random Forest as an experimental comparison model.

The Logistic Regression pipeline includes:
- Median imputation
- StandardScaler
- Logistic Regression classifier

The model uses 11 features derived from customer purchasing behaviour.

**Prediction classes:**
- `0` – Active Customer
- `1` – Churned Customer

## Model Performance

### Random Test Evaluation

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 69.79% | 66.67% |
| Precision | 67.44% | 64.87% |
| Recall | 74.88% | 70.66% |
| F1-Score | 70.97% | 67.64% |
| ROC-AUC | 0.7705 | 0.7372 |

### Temporal Validation

| Metric | Score |
|---|---:|
| Accuracy | 69.65% |
| Precision | 66.02% |
| Recall | 79.40% |
| F1-Score | 72.09% |
| ROC-AUC | 0.7622 |

Logistic Regression was selected because it achieved better results than Random Forest in the random test comparison.

## Dataset

The project uses the **Online Retail II** dataset.

- Total transaction records: 1,067,371
- Period: December 2009 – December 2011
- Format: Excel workbook
- Sheets: 2009–2010 and 2010–2011

The dataset is used for transaction analysis, customer profiling, and churn modelling.

## Project Structure

```text
ECommerce-Churn-Predictor/
│
├── dashboard/
│   ├── app.py
│   └── backup.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── best_churn_model.pkl
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   └── temporal_logistic_regression.pkl
│
├── reports/
│   ├── figures/
│   └── evaluation reports
│
├── src/
│   ├── data processing scripts
│   ├── feature engineering scripts
│   ├── model training scripts
│   └── evaluation scripts
│
├── main.py
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Shushi15/Ecommerce-Churn-Predictor-.git
```

### 2. Navigate to the project directory

```bash
cd Ecommerce-Churn-Predictor-
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
python -m streamlit run dashboard/app.py
```

The dashboard will open at:

`http://localhost:8501`

## Dashboard Modules

1. Dashboard Overview
2. Customer Analytics
3. Churn Prediction
4. Customer Comparison
5. Model Performance

## Future Enhancements

- Real-time customer transaction integration.
- Automated customer-retention campaigns.
- Advanced ensemble machine learning models.
- Cloud deployment and scalable data processing.
- Customer-specific retention strategy optimization.

## Project Purpose

ChurnGuard AI demonstrates how machine learning and customer analytics can help e-commerce businesses understand customer behaviour, identify potential churn, and improve customer retention.

---

**Project:** ChurnGuard AI – E-Commerce Customer Churn Prediction & Retention Platform

**Category:** Machine Learning | Data Analytics | Customer Relationship Management

**Status:** Developed as an academic project.
