"""
Model Training, Cross-Validation, Tuning, and Pipeline Serialization Script.

This script executes the machine learning training pipeline:
1. Loads dataset and applies feature engineering.
2. Performs stratified train/test split.
3. Builds Scikit-Learn pipelines for Logistic Regression, Decision Tree, and Random Forest.
4. Performs 5-fold Stratified Cross-Validation.
5. Evaluates candidate models on the unseen test set.
6. Performs GridSearchCV hyperparameter tuning on the top candidate.
7. Generates evaluation artifacts and plots.
8. Serializes the final trained pipeline to models/credit_scoring_model.joblib.
"""

import os
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from preprocessing import (
    load_dataset,
    preprocess_target,
    engineer_features,
    create_preprocessor
)
from evaluate_model import (
    evaluate_model_performance,
    create_comparison_table,
    plot_confusion_matrices,
    plot_roc_curves,
    plot_feature_importance
)


def run_training_pipeline(data_path: str = 'data/credit_dataset.csv', output_dir: str = 'models'):
    """
    Executes end-to-end model training, evaluation, tuning, and saving.
    """
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs('reports', exist_ok=True)
    
    print("=" * 60)
    print("STEP 1: LOADING AND PREPROCESSING DATASET")
    print("=" * 60)
    raw_df = load_dataset(data_path)
    clean_df = preprocess_target(raw_df)
    df_engineered = engineer_features(clean_df)
    
    print(f"Dataset shape after feature engineering: {df_engineered.shape}")
    
    X = df_engineered.drop(columns=['Loan_Status'])
    y = df_engineered['Loan_Status']
    
    print(f"Features count: {X.shape[1]}")
    print(f"Class Distribution: Approved (1) = {(y == 1).sum()}, Rejected (0) = {(y == 0).sum()}")
    
    # Stratified Train-Test Split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Training instances: {X_train.shape[0]}, Test instances: {X_test.shape[0]}")
    
    print("\n" + "=" * 60)
    print("STEP 2: BUILDING PIPELINES & MODEL COMPARISON")
    print("=" * 60)
    
    preprocessor = create_preprocessor()
    
    models = {
        'Logistic Regression': Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced'))
        ]),
        'Decision Tree': Pipeline(steps=[
            ('preprocessor', create_preprocessor()),
            ('classifier', DecisionTreeClassifier(random_state=42, max_depth=5, class_weight='balanced'))
        ]),
        'Random Forest': Pipeline(steps=[
            ('preprocessor', create_preprocessor()),
            ('classifier', RandomForestClassifier(random_state=42, n_estimators=100, max_depth=6, class_weight='balanced'))
        ])
    }
    
    # Cross Validation (5-Fold Stratified)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_summary = []
    
    for name, pipeline in models.items():
        cv_results = cross_validate(
            pipeline, X_train, y_train, cv=cv,
            scoring=['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        )
        mean_f1 = cv_results['test_f1'].mean()
        mean_auc = cv_results['test_roc_auc'].mean()
        mean_acc = cv_results['test_accuracy'].mean()
        print(f"[{name}] 5-Fold CV -> F1: {mean_f1:.4f} | ROC-AUC: {mean_auc:.4f} | Accuracy: {mean_acc:.4f}")
        cv_summary.append({
            'Model': name,
            'CV F1 Score': mean_f1,
            'CV ROC-AUC': mean_auc,
            'CV Accuracy': mean_acc
        })
        
    # Evaluate models on unseen test set
    test_results = []
    trained_models = {}
    
    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        trained_models[name] = pipeline
        metrics = evaluate_model_performance(pipeline, X_test, y_test, model_name=name)
        test_results.append(metrics)
        
    df_comparison = create_comparison_table(test_results)
    print("\n--- UNSEEN TEST SET MODEL COMPARISON TABLE ---")
    print(df_comparison.to_string(index=False))
    
    print("\n" + "=" * 60)
    print("STEP 3: HYPERPARAMETER TUNING ON BEST CANDIDATE MODEL")
    print("=" * 60)
    
    # Define Grid for Random Forest
    rf_pipeline = Pipeline(steps=[
        ('preprocessor', create_preprocessor()),
        ('classifier', RandomForestClassifier(random_state=42, class_weight='balanced'))
    ])
    
    param_grid = {
        'classifier__n_estimators': [50, 100, 200],
        'classifier__max_depth': [4, 6, 8, 10],
        'classifier__min_samples_split': [2, 5, 10],
        'classifier__min_samples_leaf': [1, 2, 4],
        'classifier__criterion': ['gini', 'entropy']
    }
    
    print("Running GridSearchCV for Random Forest...")
    grid_search = GridSearchCV(
        rf_pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring='roc_auc',
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    best_tuned_pipeline = grid_search.best_estimator_
    
    print("\nBest Parameters found by GridSearchCV:")
    for param, value in grid_search.best_params_.items():
        print(f"  - {param}: {value}")
        
    tuned_metrics = evaluate_model_performance(best_tuned_pipeline, X_test, y_test, model_name="Tuned Random Forest")
    print("\n--- TUNED RANDOM FOREST TEST RESULTS ---")
    for k, v in tuned_metrics.items():
        if k != 'Model':
            print(f"  - {k}: {v:.4f}")
        else:
            print(f"Model: {v}")
            
    trained_models['Tuned Random Forest'] = best_tuned_pipeline
    
    # Save Evaluation Plots
    print("\n" + "=" * 60)
    print("STEP 4: GENERATING EVALUATION PLOTS & ARTIFACTS")
    print("=" * 60)
    plot_confusion_matrices(trained_models, X_test, y_test, save_path='reports/confusion_matrices.png')
    plot_roc_curves(trained_models, X_test, y_test, save_path='reports/roc_curves.png')
    plot_feature_importance(best_tuned_pipeline, X.columns.tolist(), model_name="Tuned Random Forest", save_path='reports/feature_importance.png')
    print("Saved plots: reports/confusion_matrices.png, reports/roc_curves.png, reports/feature_importance.png")
    
    print("\n" + "=" * 60)
    print("STEP 5: SAVING FINAL MODEL PIPELINE")
    print("=" * 60)
    model_save_path = os.path.join(output_dir, 'credit_scoring_model.joblib')
    joblib.dump(best_tuned_pipeline, model_save_path)
    print(f"Successfully serialized end-to-end trained model to: {model_save_path}")
    
    # Save comparative table CSV for reporting
    df_comparison.to_csv('reports/model_comparison.csv', index=False)
    print("Saved evaluation table to: reports/model_comparison.csv")
    
    return best_tuned_pipeline, df_comparison


if __name__ == '__main__':
    run_training_pipeline()
