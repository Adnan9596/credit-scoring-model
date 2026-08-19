# FORMAL INTERNSHIP REPORT
## PROJECT TITLE: CREDIT SCORING MODEL
**Field of Study**: Machine Learning & Data Science  
**Project Category**: Predictive Financial Analytics & Risk Assessment  
**Author**: Machine Learning Intern  

---

### EXECUTIVE SUMMARY / ABSTRACT
In the modern financial sector, credit risk assessment is a fundamental operational pillar for banking institutions and credit providers. The objective of this internship project is to design, implement, and evaluate an automated end-to-end Machine Learning pipeline titled **"Credit Scoring Model"** to predict applicant creditworthiness based on historical loan data. 

Using a public credit dataset comprising 614 applicant profiles, we performed comprehensive data preprocessing, missing value imputation, domain-specific feature engineering (Total Income, Loan-to-Income Ratio, EMI, Balance Income), and feature scaling. Three classification algorithms—Logistic Regression, Decision Tree, and Random Forest—were trained and benchmarked using 5-Fold Stratified Cross-Validation. The candidate models were evaluated on unseen test data using Accuracy, Precision, Recall, F1-Score, and ROC-AUC metrics. Hyperparameter optimization via `GridSearchCV` yielded a tuned Random Forest pipeline achieving an **83.74% Accuracy**, **88.10% F1-Score**, and **0.8605 ROC-AUC**. The pipeline was serialized using Joblib and deployed as an interactive Streamlit web application.

---

### 1. INTRODUCTION
Credit scoring is the systemic process of evaluating the risk associated with extending credit or issuing loans to prospective borrowers. Historically, financial institutions relied on manual underwriting guidelines, credit officer evaluations, and rigid scorecard frameworks. However, manual assessments suffer from subjective bias, operational delays, and limited capacity to detect complex interaction effects among multidimensional financial metrics.

With the proliferation of digital financial data and supervised machine learning algorithms, automated credit scoring systems provide objective, data-driven decisions in real time. This project documents the complete lifecycle of developing an internship-grade Credit Scoring Model from raw data ingestion to interactive cloud deployment.

---

### 2. PROBLEM STATEMENT
Lending institutions incur severe capital impairment when credit defaults occur. Conversely, overly strict approval criteria lead to customer attrition and missed revenue opportunities. The challenge lies in constructing a predictive classifier that minimizes False Positives (approving non-creditworthy applicants who default) while maintaining high Sensitivity (Recall) for creditworthy applicants.

Furthermore, real-world credit datasets present operational challenges:
1. **Missing Data**: Attributes such as credit history, applicant income, and loan amounts often contain null values.
2. **Data Leakage**: Preprocessing transformers fitted on entire datasets corrupt model validity during evaluation.
3. **Class Imbalance**: Creditworthy applicants typically outnumber default/rejected applicants.

---

### 3. PROJECT OBJECTIVES
1. **Data Preprocessing & Cleaning**: Build a leakage-free Scikit-learn preprocessing pipeline with automated median/mode imputers and feature scaling.
2. **Domain Feature Engineering**: Formulate logical credit-scoring metrics including Total Household Income, Loan-to-Income (LTI) ratio, Estimated Monthly Installments (EMI), and Net Disposable Income.
3. **Model Development & Benchmarking**: Train and compare Logistic Regression, Decision Tree, and Random Forest Classifiers using 5-Fold Stratified Cross-Validation.
4. **Hyperparameter Tuning**: Optimize the candidate ensemble model using `GridSearchCV`.
5. **Evaluation & Verification**: Compute empirical performance metrics (Accuracy, Precision, Recall, F1-Score, ROC-AUC) on unseen test data.
6. **Deployment**: Develop a user-friendly Streamlit web interface for real-time inference.

---

### 4. METHODOLOGY
The project followed the standard Crisp-DM (Cross-Industry Standard Process for Data Mining) methodology:

```
[Dataset Ingestion] 
       │
       ▼
[Data Cleaning & Missing Value Imputation]
       │
       ▼
[Domain Feature Engineering]
       │
       ▼
[Stratified 80/20 Train-Test Split]
       │
       ▼
[Scikit-Learn ColumnTransformer Preprocessing]
       │
       ▼
[Model Training & 5-Fold Stratified CV]
       │
       ▼
[Hyperparameter Tuning (GridSearchCV)]
       │
       ▼
[Model Evaluation & Metrics Export]
       │
       ▼
[Pipeline Serialization (Joblib)]
       │
       ▼
[Streamlit UI Web Application]
```

---

### 5. DATASET DESCRIPTION
The project utilizes the standard public Credit / Loan Prediction Dataset consisting of 614 rows and 13 attributes:

* **Target Variable**: `Loan_Status` (`Y`: 422 [68.7%], `N`: 192 [31.3%])
* **Categorical Features**: `Gender`, `Married`, `Dependents`, `Education`, `Self_Employed`, `Property_Area`
* **Numerical Features**: `ApplicantIncome`, `CoapplicantIncome`, `LoanAmount`, `Loan_Amount_Term`, `Credit_History`

---

### 6. DATA PREPROCESSING & FEATURE ENGINEERING

#### Data Leakage Prevention
All transformation steps were wrapped inside a Scikit-Learn `ColumnTransformer` fitted exclusively on the training split ($X_{train}$):
* **Numerical Imputer**: `SimpleImputer(strategy='median')`
* **Categorical Imputer**: `SimpleImputer(strategy='most_frequent')`
* **Numerical Scaler**: `StandardScaler()`
* **Categorical Encoder**: `OneHotEncoder(handle_unknown='ignore')`

#### Engineered Domain Features
1. **Total Income**: 
   $$\text{Total\_Income} = \text{ApplicantIncome} + \text{CoapplicantIncome}$$
2. **Loan-to-Income Ratio (LTI)**: 
   $$\text{LTI} = \frac{\text{LoanAmount} \times 1000}{\text{Total\_Income} + 1}$$
3. **Estimated Monthly Installment (EMI)**: 
   $$\text{EMI} = \frac{\text{LoanAmount} \times 1000}{\text{Loan\_Amount\_Term} + 10^{-5}}$$
4. **Balance Income**: 
   $$\text{Balance\_Income} = \left(\frac{\text{Total\_Income}}{12}\right) - \text{EMI}$$

---

### 7. MODEL DEVELOPMENT & HYPERPARAMETER TUNING

Three candidate models were evaluated:
1. **Logistic Regression**: Linear baseline ($C=1.0$, `class_weight='balanced'`).
2. **Decision Tree Classifier**: Non-linear tree classifier (`max_depth=5`, `class_weight='balanced'`).
3. **Random Forest Classifier**: Ensemble classifier (`n_estimators=100`, `max_depth=6`, `class_weight='balanced'`).

#### Hyperparameter Optimization
Using `GridSearchCV` with 5-Fold Stratified Cross-Validation on the Random Forest architecture across 1,080 candidate combinations:
* **Optimal Hyperparameters**: `n_estimators=50`, `max_depth=4`, `min_samples_split=10`, `criterion='entropy'`.

---

### 8. EXPERIMENTAL RESULTS & EVALUATION

#### Quantitative Performance Summary (Unseen Test Set: N=123)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tuned Random Forest** | **83.74%** | **89.16%** | **87.06%** | **0.8810** | **0.8605** |
| **Logistic Regression** | 83.74% | 89.16% | 87.06% | 0.8810 | 0.8789 |
| **Random Forest (Base)** | 82.11% | 85.39% | 89.41% | 0.8736 | 0.8536 |
| **Decision Tree** | 71.54% | 84.72% | 71.76% | 0.7771 | 0.7300 |

#### Key Insights
1. **Credit History Primary Indicator**: Feature importance analysis confirmed that `Credit_History` is the single most decisive attribute in predicting loan repayment.
2. **Ratio Impact**: Engineered features `Loan_to_Income_Ratio` and `Balance_Income` ranked among the top continuous predictor variables.
3. **Ensemble Generalization**: The Tuned Random Forest achieved an optimal balance between Precision (89.16%) and Recall (87.06%), providing robust risk control against false approvals.

---

### 9. STREAMLIT APPLICATION DEPLOYMENT
The final Joblib pipeline (`models/credit_scoring_model.joblib`) was integrated into an interactive Streamlit application (`app.py`). 

**Key System Features**:
* Interactive applicant parameter entry form.
* Automatic real-time execution of domain feature engineering.
* Visual output display: Prediction status badge (`CREDITWORTHY` / `NOT CREDITWORTHY`), confidence score percentage, net disposable balance calculation, and risk factor highlights.

---

### 10. CONCLUSION & FUTURE SCOPE

#### Conclusion
This internship project successfully demonstrated the end-to-end development of an enterprise-grade Machine Learning credit scoring model. By strictly maintaining zero data leakage, engineering relevant financial metrics, and performing hyperparameter tuning, we achieved an **88.10% F1-score** and **86.05% ROC-AUC**. The resulting model was successfully packaged and deployed via Streamlit.

#### Future Scope
1. **XGBoost & LightGBM Integration**: Benchmark advanced gradient boosting framework variants.
2. **Model Explainability (SHAP / LIME)**: Integrate Shapley additive explanations into the web UI for regulatory transparency.
3. **Containerization & API Deployment**: Package the prediction service as a Docker container with FastAPI endpoints for seamless enterprise banking integration.
