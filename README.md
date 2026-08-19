# 💳 CREDIT SCORING MODEL
### End-to-End Machine Learning Internship Project

![Python Version](https://img.shields.io/badge/Python-3.9%2B-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.25%2B-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## 1. Project Title
**Credit Scoring Model: Predicting Financial Creditworthiness using Machine Learning**

---

## 2. Project Objective
The primary objective of this project is to develop an automated, reproducible, and explainable Machine Learning system capable of evaluating individual loan applications and predicting applicant creditworthiness. By leveraging historical financial indicators, demographic attributes, and past repayment behavior, the model assists financial institutions in minimizing credit default risks while maintaining fair and transparent lending decisions.

---

## 3. Problem Statement
Financial institutions face significant financial losses when issuing credit loans to applicants who subsequently default on their obligations. Traditional manual credit underwriting processes are often time-consuming, prone to human bias, and unable to capture complex non-linear feature interactions present in large applicant datasets. 

This project solves this challenge by training supervised machine learning algorithms to automate credit risk assessment, outputting both binary approval decisions (Creditworthy vs. Not Creditworthy) and continuous risk probability scores.

---

## 4. Dataset Description & Source
* **Dataset Name**: Kaggle Loan Prediction Dataset (Credit Risk Data)
* **Source**: Publicly available financial loan dataset ([Kaggle / GitHub Mirror](https://raw.githubusercontent.com/shrikant-temburwar/Loan-Prediction-Dataset/master/train.csv))
* **Dataset Size**: 614 rows × 13 attributes
* **Target Variable**: `Loan_Status` (`Y` = Creditworthy / Approved [422 instances], `N` = Not Creditworthy / Rejected [192 instances])

| Attribute Name | Data Type | Description |
| :--- | :--- | :--- |
| `Loan_ID` | Object | Unique Loan Identification Number |
| `Gender` | Object | Male / Female |
| `Married` | Object | Applicant Marital Status (Yes / No) |
| `Dependents` | Object | Number of Dependents (0, 1, 2, 3+) |
| `Education` | Object | Education Qualification (Graduate / Not Graduate) |
| `Self_Employed` | Object | Self Employment Status (Yes / No) |
| `ApplicantIncome` | Integer | Primary Applicant Monthly Income ($) |
| `CoapplicantIncome` | Float | Co-Applicant Monthly Income ($) |
| `LoanAmount` | Float | Loan Amount Requested ($ in Thousands) |
| `Loan_Amount_Term` | Float | Term of Loan in Months (e.g., 360 = 30 years) |
| `Credit_History` | Float | Credit History meets guidelines (1.0 = Good, 0.0 = Poor) |
| `Property_Area` | Object | Urban / Semiurban / Rural |
| `Loan_Status` | Object | Target Class (Y = Approved, N = Rejected) |

---

## 5. Technologies Used
* **Programming Language**: Python 3.9+
* **Data Handling**: Pandas, NumPy
* **Data Visualization**: Matplotlib, Seaborn
* **Machine Learning**: Scikit-Learn (LogisticRegression, DecisionTreeClassifier, RandomForestClassifier, Pipeline, ColumnTransformer, GridSearchCV, StratifiedKFold)
* **Model Serialization**: Joblib
* **Web Application Framework**: Streamlit
* **Interactive Analysis**: Jupyter Notebook

---

## 6. Project Architecture

```
credit-scoring-model/
│
├── data/
│   └── credit_dataset.csv            # Source credit dataset
│
├── notebooks/
│   └── credit_scoring_analysis.ipynb # Interactive EDA & ML experiment notebook
│
├── src/
│   ├── preprocessing.py             # Feature engineering & ColumnTransformer pipeline
│   ├── train_model.py               # Model training, CV, hyperparameter tuning & saving
│   └── evaluate_model.py            # Evaluation metrics, confusion matrix & ROC plotting
│
├── models/
│   └── credit_scoring_model.joblib   # Final serialized Scikit-learn Pipeline
│
├── reports/
│   ├── confusion_matrices.png       # Confusion matrix visualization artifact
│   ├── roc_curves.png               # ROC-AUC curve visualization artifact
│   ├── feature_importance.png       # Top feature importance chart
│   └── model_comparison.csv         # Exported model evaluation summary
│
├── app.py                           # Streamlit Web Application
├── internship_report.md             # Formal Academic Internship Report
├── requirements.txt                 # Project dependencies
├── README.md                        # Documentation manual
└── .gitignore                       # Git ignore rules
```

---

## 7. Data Preprocessing
To guarantee **zero data leakage**, all preprocessing operations that infer statistics from data (such as median imputation and scaling) are strictly isolated within a Scikit-Learn `ColumnTransformer` pipeline fitted only on the training split:
1. **Missing Value Imputation**:
   * **Numerical Features**: Median imputation (`SimpleImputer(strategy='median')`) to prevent outlier distortion.
   * **Categorical Features**: Most frequent value imputation (`SimpleImputer(strategy='most_frequent')`).
2. **Feature Scaling**:
   * Standardized all continuous numerical variables using `StandardScaler` ($\mu=0, \sigma=1$).
3. **Categorical Encoding**:
   * Nominal features (`Gender`, `Married`, `Education`, `Self_Employed`, `Property_Area`, `Dependents`) transformed via `OneHotEncoder(handle_unknown='ignore')`.

---

## 8. Feature Engineering
We engineered four domain-specific financial features grounded in credit underwriting principles:
1. **Total Income**: $\text{ApplicantIncome} + \text{CoapplicantIncome}$
2. **Loan-to-Income Ratio (LTI)**: $\frac{\text{LoanAmount} \times 1000}{\text{Total Income} + 1} \times 100$
3. **Estimated Monthly Installment (EMI)**: $\frac{\text{LoanAmount} \times 1000}{\text{Loan Term in Months} + 10^{-5}}$
4. **Disposable Balance Income**: $\frac{\text{Total Income}}{12} - \text{EMI}$

---

## 9. Machine Learning Algorithms
We trained and benchmarked three distinct supervised classification models using 5-Fold Stratified Cross-Validation:
1. **Logistic Regression**: Linear baseline with balanced class weights.
2. **Decision Tree Classifier**: Non-linear tree model (`max_depth=5`).
3. **Random Forest Classifier**: Ensemble of 100 decision trees (`n_estimators=100`, `max_depth=6`).

---

## 10. Evaluation Metrics
In credit risk assessment, evaluating models purely on Accuracy is misleading due to class imbalance. Therefore, we prioritize:
* **Accuracy**: Overall proportion of correct predictions.
* **Precision**: $\frac{TP}{TP + FP}$ — Measures avoidance of false positive credit approvals.
* **Recall**: $\frac{TP}{TP + FN}$ — Measures capability to catch all creditworthy applicants.
* **F1-Score**: $2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$ — Harmonic mean balancing Precision & Recall.
* **ROC-AUC**: Area under Receiver Operating Characteristic curve measuring class separation capability across all thresholds.

---

## 11. Model Comparison Table (Unseen Test Set)

| Model Name | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tuned Random Forest** | **83.74%** | **89.16%** | **87.06%** | **0.8810** | **0.8605** |
| **Logistic Regression** | 83.74% | 89.16% | 87.06% | 0.8810 | 0.8789 |
| **Random Forest (Base)** | 82.11% | 85.39% | 89.41% | 0.8736 | 0.8536 |
| **Decision Tree** | 71.54% | 84.72% | 71.76% | 0.7771 | 0.7300 |

*All metrics calculated directly on unseen test dataset (123 test instances).*

---

## 12. Final Model & Hyperparameter Tuning
The **Random Forest Classifier** was selected as the optimal production model following hyperparameter tuning via `GridSearchCV` across 1,080 candidate configurations:
* `criterion`: `entropy`
* `max_depth`: 4
* `min_samples_split`: 10
* `min_samples_leaf`: 1
* `n_estimators`: 50

The best tuned pipeline achieved **83.74% Accuracy**, **88.10% F1-Score**, and **86.05% ROC-AUC** on unseen test data.

---

## 13. How to Install Dependencies

1. Clone or download project workspace.
2. Open terminal in project root directory.
3. Install required packages:
```bash
pip install -r requirements.txt
```

---

## 14. How to Run the Training Pipeline & Notebook

### Execute Full Training Pipeline
To retrain models, run cross-validation, perform hyperparameter tuning, and export plots:
```bash
python src/train_model.py
```

### Launch Interactive Jupyter Notebook
```bash
jupyter notebook notebooks/credit_scoring_analysis.ipynb
```

---

## 15. How to Run the Streamlit Web Application

Launch the interactive web user interface:
```bash
streamlit run app.py
```
The application will open automatically in your browser at `http://localhost:8501`.

---

## 16. Example Usage & Input Validation

1. Enter Applicant Income (e.g. `$6,000/month`), Co-Applicant Income (e.g. `$2,000/month`).
2. Enter Requested Loan Amount (e.g. `$150,000` -> enter `150`), Loan Term (`360` months).
3. Select Credit History (`Good Credit Record`).
4. Click **Predict Creditworthiness**.
5. **Output**:
   * **Prediction**: `CREDITWORTHY`
   * **Approval Probability**: `89.4%`
   * **Risk Assessment**: `LOW RISK`
   * **Financial Summary**: Calculated EMI, Total Monthly Income, Net Disposable Balance.

---

## 17. Limitations
* **Dataset Size**: 614 applicant records. While sufficient for statistical modeling, larger industrial datasets would further enhance generalization.
* **Geographic Specificity**: Features are tailored to consumer loan applicants in moderate-income sectors.

---

## 18. Future Improvements
1. Integration of advanced boosting algorithms (XGBoost, LightGBM, CatBoost).
2. Addition of SHAP (SHapley Additive exPlanations) for real-time model explainability in the Streamlit UI.
3. Deployment as a RESTful API via FastAPI / Docker containerization.
