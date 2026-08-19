"""
Data Preprocessing and Feature Engineering Module for Credit Scoring Model.

This module provides utility functions for loading data, performing domain-specific
feature engineering, and constructing a robust, leakage-free Scikit-learn ColumnTransformer
pipeline for numerical and categorical attributes.
"""

import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


def load_dataset(file_path: str) -> pd.DataFrame:
    """
    Loads credit dataset from a CSV file.
    
    Parameters:
        file_path (str): Path to credit dataset CSV.
        
    Returns:
        pd.DataFrame: Loaded DataFrame.
    """
    df = pd.read_csv(file_path)
    return df


def preprocess_target(df: pd.DataFrame, target_col: str = 'Loan_Status') -> pd.DataFrame:
    """
    Converts target variable to binary integer (1 for Approved/Creditworthy, 0 for Rejected).
    Drop Loan_ID as it is a non-informative identifier.
    
    Parameters:
        df (pd.DataFrame): Raw dataframe.
        target_col (str): Name of target column.
        
    Returns:
        pd.DataFrame: Cleaned dataframe with target encoded as binary integer.
    """
    df_clean = df.copy()
    if 'Loan_ID' in df_clean.columns:
        df_clean = df_clean.drop(columns=['Loan_ID'])
        
    if target_col in df_clean.columns:
        # Convert Y -> 1, N -> 0
        df_clean[target_col] = df_clean[target_col].map({'Y': 1, 'N': 0}).astype(int)
        
    return df_clean


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineers domain-specific financial ratios for credit risk modeling:
    1. Total_Income: ApplicantIncome + CoapplicantIncome
    2. Loan_to_Income_Ratio: (LoanAmount * 1000) / (Total_Income + 1)
    3. EMI: Monthly loan repayment estimate = (LoanAmount * 1000) / (Loan_Amount_Term + 1)
    4. Balance_Income: Monthly disposable income remaining after EMI payment = Total_Income - EMI
    5. Dependents_Clean: Cleaned numeric count for dependents ('3+' converted to 3)
    
    Parameters:
        df (pd.DataFrame): DataFrame containing base loan features.
        
    Returns:
        pd.DataFrame: DataFrame augmented with engineered features.
    """
    df_feat = df.copy()
    
    # 1. Total Income
    applicant_inc = df_feat['ApplicantIncome'].fillna(0)
    coapplicant_inc = df_feat['CoapplicantIncome'].fillna(0)
    df_feat['Total_Income'] = applicant_inc + coapplicant_inc
    
    # 2. Loan to Income Ratio (LoanAmount is in thousands)
    loan_amt = df_feat['LoanAmount'].fillna(df_feat['LoanAmount'].median() if len(df_feat) > 1 else 146)
    df_feat['Loan_to_Income_Ratio'] = (loan_amt * 1000) / (df_feat['Total_Income'] + 1)
    
    # 3. Estimated Monthly Installment (EMI)
    loan_term = df_feat['Loan_Amount_Term'].fillna(df_feat['Loan_Amount_Term'].median() if len(df_feat) > 1 else 360)
    df_feat['EMI'] = (loan_amt * 1000) / (loan_term + 1e-5)
    
    # 4. Remaining Balance Income after EMI
    # Convert annual total income to monthly equivalent approx: (Total_Income / 12) - EMI
    df_feat['Balance_Income'] = (df_feat['Total_Income'] / 12.0) - df_feat['EMI']
    
    # 5. Dependents cleaning ('3+' -> '3')
    if 'Dependents' in df_feat.columns:
        df_feat['Dependents'] = df_feat['Dependents'].astype(str).str.replace('+', '', regex=False)
        df_feat['Dependents'] = df_feat['Dependents'].replace('nan', np.nan)
        
    return df_feat


def get_feature_lists():
    """
    Returns list of numerical and categorical column names for the preprocessing pipeline.
    """
    numerical_cols = [
        'ApplicantIncome',
        'CoapplicantIncome',
        'LoanAmount',
        'Loan_Amount_Term',
        'Credit_History',
        'Total_Income',
        'Loan_to_Income_Ratio',
        'EMI',
        'Balance_Income'
    ]
    
    categorical_cols = [
        'Gender',
        'Married',
        'Dependents',
        'Education',
        'Self_Employed',
        'Property_Area'
    ]
    
    return numerical_cols, categorical_cols


def create_preprocessor():
    """
    Creates a Scikit-Learn ColumnTransformer pipeline.
    
    - Numerical features: Imputed with median, scaled with StandardScaler.
    - Categorical features: Imputed with most frequent, encoded with OneHotEncoder.
    
    Returns:
        ColumnTransformer: Complete feature transformer.
    """
    num_cols, cat_cols = get_feature_lists()
    
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, num_cols),
            ('cat', categorical_transformer, cat_cols)
        ],
        remainder='drop'
    )
    
    return preprocessor


if __name__ == '__main__':
    # Quick test of preprocessing module
    data_path = 'data/credit_dataset.csv'
    raw_df = load_dataset(data_path)
    clean_df = preprocess_target(raw_df)
    engineered_df = engineer_features(clean_df)
    
    num_cols, cat_cols = get_feature_lists()
    preproc = create_preprocessor()
    
    X = engineered_df.drop(columns=['Loan_Status'])
    y = engineered_df['Loan_Status']
    
    X_trans = preproc.fit_transform(X)
    print("Preprocessing Test Success!")
    print("Original features shape:", X.shape)
    print("Transformed feature matrix shape:", X_trans.shape)
