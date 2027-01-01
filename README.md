# A Semi-Supervised Ensemble Framework for Financial
# Anomaly Detection: Evaluating Out-of-Distribution
# Temporal Robustness

## Project Overview

Financial anomaly detection is an important task in identifying
potentially fraudulent transactions. Traditional supervised
machine learning models may experience performance degradation
when transaction patterns change over time.

This research presents a semi-supervised ensemble framework
for financial anomaly detection using Variational Autoencoder
(VAE)-based pseudo-labelling, supervised ensemble learning,
hyperparameter optimization, and temporal out-of-distribution
(OOD) evaluation.

## Research Objectives

- Develop a semi-supervised framework for financial anomaly detection.
- Generate pseudo-labels using a Variational Autoencoder.
- Compare six supervised ensemble learning models.
- Evaluate model performance using five-fold cross-validation.
- Investigate temporal distribution shift and OOD robustness.
- Apply hyperparameter optimization using Optuna.
- Interpret model predictions using SHAP.
- Deploy a Streamlit-based financial anomaly detection application.

## Dataset

**Dataset:** Synthetic Financial Datasets for Fraud Detection

The research uses a chronological subset of 20,000 transactions.

| Dataset Partition | Transactions |
|---|---:|
| Q1–Q2 Training | 14,007 |
| Q3–Q4 Blind Evaluation | 5,993 |
| Total | 20,000 |

The blind evaluation contains 17 fraud cases.

Dataset source:
https://www.kaggle.com/datasets/ealaxi/paysim1

Please obtain the dataset from its original source and
follow its applicable usage conditions.

## Research Methodology

### Phase 1 – Dataset Preparation
- Dataset inspection and cleaning.
- Exploratory data analysis.
- Feature engineering.
- Chronological data partitioning.

### Phase 2 – VAE-Based Pseudo-Labelling
- Variational Autoencoder architecture.
- Latent representation learning.
- Anomaly score calculation.
- Pseudo-label generation and uncertainty assessment.

### Phase 3 – Ensemble Benchmarking
Six supervised models were evaluated:

1. Random Forest
2. AdaBoost
3. XGBoost
4. LightGBM
5. CatBoost
6. Stacking Classifier

Evaluation included five-fold cross-validation and
performance metrics such as Macro-F1, PR-AUC and ROC-AUC.

### Phase 4 – Temporal OOD Evaluation and Deployment
- Optuna hyperparameter optimization.
- Pre- and post-tuning comparison.
- Temporal blind evaluation.
- PSI and Wasserstein drift analysis.
- SHAP-based model explainability.
- Streamlit application development.

### Phase 5 – Statistical Validation
- Friedman statistical test.
- Nemenyi post-hoc analysis.
- Wilcoxon signed-rank tests.
- Holm multiple-testing correction.
- Research pipeline documentation.

## Statistical Validation

The statistical evaluation uses a significance level of 0.05.

The Friedman test indicated differences among model
performance rankings.

The Nemenyi post-hoc test and Wilcoxon tests with
Holm correction were used for further comparisons.

The five-fold paired tests did not establish statistically
significant differences in the reported Wilcoxon comparisons
after Holm correction.

## Repository Structure

```text
Financial_Anomaly_Detection_GitHub/
│
├── notebooks/
├── src/
├── models/
├── data/
├── app/
├── figures/
├── documentation/
│
├── results/
│   ├── phase1/
│   ├── phase2/
│   ├── phase3/
│   ├── phase4/
│   └── phase5/
│
├── README.md
├── requirements.txt
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone https://github.com/sumayyasamad09/Financial_Anomaly_Detection.git
cd Financial_Anomaly_Detection
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Application Execution

After placing the application source code and its required
model assets in the appropriate folders, run:

```bash
streamlit run app/app.py
```
## Docker Instructions:

```bash
docker build -t financial-anomaly-detection .
docker run -p 8501:8501 financial-anomaly-detection
```

## Reproducibility

The repository is organized to maintain research notebooks,
source code, model assets, figures, and experimental results
separately.

Large datasets and model files may need to be obtained
separately. Their exact versions and locations should be
documented before reproducing the experiments.

## Research Team

- Sumayya
- Reshal
- Sameeksha

**Project Guide:** Dr Ravindra Swami K.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- PyTorch
- XGBoost
- LightGBM
- CatBoost
- Optuna
- SHAP
- Matplotlib
- Seaborn
- Streamlit

## Research Focus

Semi-supervised learning | Financial anomaly detection |
Ensemble learning | Concept drift | Temporal OOD robustness |
Explainable AI
