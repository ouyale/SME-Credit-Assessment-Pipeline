# Automated SME Credit Assessment Pipeline 🏦 &nbsp; [![View Code](https://img.shields.io/badge/Jupyter-View_Notebook-orange?logo=jupyter)](SME_Credit_Assessment_Pipeline.ipynb)

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-1.x-red?logo=xgboost&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-3.x-02569B)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.x-F7931E?logo=scikit-learn&logoColor=white)
![Optuna](https://img.shields.io/badge/Optuna-HPO-blue)
![Status](https://img.shields.io/badge/Status-Complete-success)

> **Production-ready three-tier loan decision system (APPROVE / DECLINE / REFER) for 3,037 Ghanaian SME applications — with poison feature exclusion, cost-calibrated thresholds, fairness auditing, and SHAP explainability, achieving PR-AUC of 0.81.**

<br>

<p align="center">
  <img src="https://img.shields.io/badge/📈_PR--AUC-0.81-green?style=for-the-badge" alt="PR-AUC"/>
  &nbsp;&nbsp;
  <img src="https://img.shields.io/badge/⚖️_Fairness-4/5ths_DIR_Passed-blue?style=for-the-badge" alt="Fairness"/>
  &nbsp;&nbsp;
  <img src="https://img.shields.io/badge/🔒_Poison_Features-5_Excluded-orange?style=for-the-badge" alt="Poison Features"/>
</p>

<br>

### Production Architecture
<p align="center">
  <img src="visuals/SME CREDIT ASSESSMENT PIPELINE-PRODUCTION ARCHITECTURE.png" width="700" alt="Production Architecture"/>
</p>

<br>

## Table of Contents

- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Key Results](#key-results)
- [Visualizations](#visualizations)
- [Technologies Used](#technologies-used)
- [How to Run](#how-to-run)
- [Author](#author)

<br>

## Problem Statement

Traditional binary credit scoring (approve/decline) fails to handle the nuance required for SME lending in emerging markets. This pipeline implements a **three-tier decision system** — APPROVE, DECLINE, or REFER to human review — with explicit regulatory compliance baked into every stage: poison feature exclusion before any modelling, fairness gates that hard-fail the pipeline if not met, and cost-calibrated thresholds that penalize missed defaults 5x more than false rejections.

<br>

## Dataset

| Property | Detail |
|----------|--------|
| **Source** | Ghanaian SME loan applications |
| **Size** | 3,037 applications |
| **Target** | `loan_default` (binary) |
| **Features** | Financial ratios, business metrics, demographic attributes |
| **Class Imbalance** | Significant — addressed with SMOTE on training fold only |

<br>

## Methodology

### 1. Data Governance & Poison Feature Exclusion

Before any modelling, **5 features were declared as poison** and excluded:

| Feature | Reason |
|---------|--------|
| `days_past_due_current` | Temporal leakage — only knowable after loan disbursement |
| `internal_risk_grade` | Temporal leakage — assigned by existing scoring system |
| `rm_recommendation` | Temporal leakage — captures future human judgement |
| `ethnic_group` | Legal exclusion — Ghana DPA 2012 Special Personal Data |
| `disability_status` | Legal exclusion — Ghana DPA 2012 Special Personal Data |

### 2. Data Quality Audit

Documented and resolved 8 data quality issues:
- Duplicate records
- Mixed date formats and encoding variants
- 65% credit bureau missingness (handled with sentinel value)
- Impossible values and inconsistent categories

### 3. Feature Engineering

Built 5 derived financial ratios to improve model discrimination:

```python
loan_to_revenue = loan_amount / annual_revenue
collateral_coverage = collateral_value / loan_amount
debt_service_ratio = existing_debt_obligations / annual_revenue
```

### 4. Model Development

- **Split:** 60/20/20 stratified (train / validation / test)
- **SMOTE:** Applied on training fold only (no leakage)
- **Models:** Logistic Regression (baseline), LightGBM (champion), XGBoost (challenger)
- **Calibration:** Platt sigmoid via `CalibratedClassifierCV` (cv=5)
- **HPO:** Optuna hyperparameter optimization

### 5. Cost-Calibrated Decision Engine

Three-tier output driven by cost-weighted threshold calibration:

| Decision | Condition | Action |
|----------|-----------|--------|
| **DECLINE** | Score > upper threshold OR hard credit rule fail | Auto-decline |
| **REFER** | Score in grey zone between thresholds | Human RM review |
| **APPROVE** | Score < lower threshold AND all rules pass | Auto-approve |

False negatives (missed defaults) are penalized **5x** over false positives (rejected good loans), reflecting the asymmetric cost of credit losses.

**5 hard credit rules** applied pre-model: auto-decline or auto-refer based on business age, collateral coverage, debt ratios, and delinquency history.

### 6. Fairness Audit

Disparate Impact Ratio (DIR) computed across gender, region, and age group. Pipeline **hard-fails** if DIR < 0.80 (4/5ths rule) for any protected group.

<br>

## Key Results

### Model Performance

| Metric | LightGBM (Champion) |
|--------|---------------------|
| **PR-AUC** | **0.81** |
| **KS Statistic** | 0.62 |
| **Gini Coefficient** | 0.58 |
| **Brier Score** | 0.11 |

### Decision Distribution

| Tier | Percentage |
|------|-----------|
| APPROVE | Auto-approved by model |
| REFER | Routed to human relationship manager |
| DECLINE | Auto-declined by model or hard rules |

### Fairness Audit Results

| Dimension | DIR | Status |
|-----------|-----|--------|
| Gender | ≥ 0.80 | Passed |
| Region | ≥ 0.80 | Passed |
| Age Group | ≥ 0.80 | Passed |

### Top Predictive Features
1. **Collateral coverage ratio**
2. **Loan-to-revenue ratio**
3. **Years in business**
4. **Annual revenue**
5. **Existing debt obligations**

<br>

## Visualizations

### Model Comparison Curves
<p align="center">
  <img src="visuals/model_comparison_curves.png" width="650" alt="Model Comparison"/>
</p>

### Feature Importance
<p align="center">
  <img src="visuals/feature_importance.png" width="600" alt="Feature Importance"/>
</p>

### Decision Distribution
<p align="center">
  <img src="visuals/decision_distribution.png" width="550" alt="Decision Distribution"/>
</p>

### Fairness Audit
<p align="center">
  <img src="visuals/fairness_audit.png" width="600" alt="Fairness Audit"/>
</p>

### Class Imbalance (Before/After SMOTE)
<p align="center">
  <img src="visuals/class_imbalance.png" width="500" alt="Class Imbalance"/>
</p>

<br>

## Technologies Used

| Tool | Purpose |
|------|---------|
| Python 3.x | Core language |
| LightGBM | Champion gradient boosting model |
| XGBoost | Challenger model |
| Scikit-learn | Logistic regression, calibration, metrics, SMOTE |
| Optuna | Hyperparameter optimization |
| SHAP | Model explainability |
| Pandas | Data manipulation & feature engineering |
| Matplotlib & Seaborn | Visualizations |
| Jupyter Notebook | Interactive development |

<br>

## How to Run

```bash
# Clone the repository
git clone https://github.com/ouyale/SME-Credit-Assessment-Pipeline.git
cd SME-Credit-Assessment-Pipeline

# Install dependencies
pip install pandas numpy scikit-learn xgboost lightgbm optuna shap imbalanced-learn matplotlib seaborn jupyter

# Launch the notebook
jupyter notebook SME_Credit_Assessment_Pipeline.ipynb
```

<br>

## Author

**Barbara Obayi** — Machine Learning Engineer

[![GitHub](https://img.shields.io/badge/GitHub-ouyale-181717?logo=github)](https://github.com/ouyale)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Barbara_Obayi-0A66C2?logo=linkedin)](https://www.linkedin.com/in/barbara-weroba-obayi31/)
[![Portfolio](https://img.shields.io/badge/Portfolio-ouyale.github.io-4fc3f7)](https://ouyale.github.io)

---
