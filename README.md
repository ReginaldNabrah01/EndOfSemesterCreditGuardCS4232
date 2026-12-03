# CS4232 Machine Learning End-of-Semester Examination (Track A: Credit Risk)

**Project Title:** Credit Card Default Prediction Using Ensemble Machine Learning and Responsible AI  
**Institution:** Academic City University, Faculty of Computational Sciences and Informatics  
**Course:** CS4232 - Machine Learning (Lecturer: Dr. Peter Yamak)  
**Client Scenario:** DataHarbor Analytics (Accra-based consulting firm) - FinTech Microfinance Credit Risk Engagement  
**Live Deployed App:** https://endofsemestercreditguardcs4232-2nicijhda6fv8adkc6mu7k.streamlit.app/  

---

## Project Overview

This repository contains the end-to-end machine learning workflow and deployed **CREDITGUARD** Streamlit decision-support web application for predicting whether a credit borrower will default on their next monthly repayment (`default.payment.next.month`: `0` = Non-default, `1` = Default), using the official **UCI Default of Credit Card Clients Dataset** (30,000 clients, 25 columns).

- **Learning Type:** Supervised Learning (Binary Classification)
- **Primary Evaluation Metric:** Recall on the default class (Class 1)
- **Selected Best Model:** Tuned **Gradient Boosting Classifier** (`n_estimators=100`, `learning_rate=0.1`, `max_depth=4`, `subsample=0.8`, `min_samples_leaf=10`) inside a leakage-free scikit-learn `Pipeline`
- **Frozen Decision Threshold:** `0.12` (selected strictly on the validation set by maximizing F2-score)

### Summary of Verified Experimental Results

| Model / Evaluation | Threshold | Recall (Class 1) | Precision (Class 1) | F1-Score | F2-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline, Val) | 0.50 | 0.2422 | 0.6925 | 0.3589 | - | 0.7143 |
| Random Forest (Tuned, Val) | 0.50 | 0.3518 | 0.6542 | 0.4575 | 0.3876 | 0.7626 |
| Gradient Boosting (Tuned, Val) | 0.50 | 0.3578 | 0.6667 | 0.4657 | 0.3943 | 0.7785 |
| **Gradient Boosting (Tuned, Val)** | **0.12** | **0.8452** | **0.3156** | **0.4596** | **0.6328** | **0.7785** |
| **Gradient Boosting (Tuned, Test)** | **0.12** | **0.8564** | **0.3172** | **0.4630** | **0.6391** | **0.7831** |

- **Gender Fairness Audit (Untouched Test Set, `SEX`):** Male Recall = `0.8527` (`n=1,766`), Female Recall = `0.8595` (`n=2,734`), Recall Difference = `0.0068` (ratio `0.9921`).

---

## Project Structure

```text
MachineLearningEndOfSem/
├── app.py                              # CREDITGUARD Streamlit web application
├── convert_dataset.py                  # Converts UCI .xls workbook to CSV
├── verify_dataset.py                   # Verifies CSV dimensions and target column
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation & deployment guide
├── .gitignore                          # Excludes .venv, secrets, exam PDF, raw .xls
├── data/
│   ├── raw/default_of_credit_card_clients.csv
│   └── processed/
├── models/
│   ├── best_credit_default_pipeline.joblib
│   └── model_config.json
├── notebooks/
│   └── CS4232_Credit_Risk_Analysis.ipynb
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── evaluation.py
│   ├── train.py
│   └── day2_experiments.py
├── reports/
│   ├── figures/                        # High-resolution PNG charts
│   ├── screenshots/                    # Manual application & verification screenshots
│   ├── results/                        # CSV/JSON experimental outputs
│   └── CS4232_Project_Report_[INDEX]_[FULL_NAME].pdf
└── presentation/
    └── CS4232_Showcase_[INDEX]_[FULL_NAME].pptx
```

---

## Running Locally

```powershell
# 1. Create and activate virtual environment (Windows PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Reproduce Day 1 and Day 2 experiments
python -m src.train
python -m src.day2_experiments

# 4. Launch the CREDITGUARD Streamlit web app locally
streamlit run app.py
```

---

## Deploying to Streamlit Community Cloud

1. Push this repository (`app.py`, `requirements.txt`, `models/`, `src/`, `README.md`, `.gitignore`) to a GitHub repository.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with your GitHub account.
3. Click **Create app** -> select your repository, branch (`main`) and main file path `app.py`.
4. Click **Deploy** and test the generated public URL with sample borrower inputs.
