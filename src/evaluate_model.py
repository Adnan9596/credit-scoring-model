"""
Model Evaluation and Visualization Module for Credit Scoring Model.

This module provides functions to calculate performance metrics (Accuracy, Precision, Recall,
F1-Score, ROC-AUC), generate comparison tables, plot confusion matrices, ROC curves,
and feature importances.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve
)


def evaluate_model_performance(model, X_test, y_test, model_name: str = "Model") -> dict:
    """
    Evaluates a trained model on unseen test data.
    
    Parameters:
        model: Trained Scikit-Learn Pipeline or Model.
        X_test: Test features.
        y_test: True test labels.
        model_name (str): Name of the model.
        
    Returns:
        dict: Dictionary containing calculated metrics.
    """
    y_pred = model.predict(X_test)
    
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        y_proba = model.decision_function(X_test)
    else:
        y_proba = y_pred
        
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_proba)
    
    metrics = {
        'Model': model_name,
        'Accuracy': float(acc),
        'Precision': float(prec),
        'Recall': float(rec),
        'F1 Score': float(f1),
        'ROC-AUC': float(roc_auc)
    }
    
    return metrics


def create_comparison_table(results_list: list) -> pd.DataFrame:
    """
    Creates a formatted summary comparison DataFrame of all model evaluation metrics.
    
    Parameters:
        results_list (list): List of metric dictionaries.
        
    Returns:
        pd.DataFrame: Formatted comparison table sorted by F1 Score and ROC-AUC.
    """
    df_results = pd.DataFrame(results_list)
    df_results = df_results.sort_values(by=['F1 Score', 'ROC-AUC'], ascending=False).reset_index(drop=True)
    return df_results


def plot_confusion_matrices(models_dict: dict, X_test, y_test, save_path: str = None):
    """
    Plots confusion matrices for all models side by side.
    """
    num_models = len(models_dict)
    fig, axes = plt.subplots(1, num_models, figsize=(5 * num_models, 4))
    if num_models == 1:
        axes = [axes]
        
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    
    for ax, (name, model) in zip(axes, models_dict.items()):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            cbar=False,
            ax=ax,
            annot_kws={"size": 14, "weight": "bold"}
        )
        ax.set_title(f'{name}\nConfusion Matrix', fontsize=12, fontweight='bold', pad=10)
        ax.set_xlabel('Predicted Label', fontsize=10)
        ax.set_ylabel('True Label', fontsize=10)
        ax.set_xticklabels(['Not Creditworthy (0)', 'Creditworthy (1)'])
        ax.set_yticklabels(['Not Creditworthy (0)', 'Creditworthy (1)'])
        
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_roc_curves(models_dict: dict, X_test, y_test, save_path: str = None):
    """
    Plots ROC curves for all models on a single graph.
    """
    plt.figure(figsize=(8, 6))
    sns.set_theme(style='whitegrid')
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    for i, (name, model) in enumerate(models_dict.items()):
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, "decision_function"):
            y_proba = model.decision_function(X_test)
        else:
            y_proba = model.predict(X_test)
            
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc_score = roc_auc_score(y_test, y_proba)
        
        plt.plot(
            fpr, tpr,
            label=f'{name} (AUC = {auc_score:.3f})',
            linewidth=2.5,
            color=colors[i % len(colors)]
        )
        
    plt.plot([0, 1], [0, 1], 'k--', label='Random Chance (AUC = 0.500)', linewidth=1.5)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=11, fontweight='bold')
    plt.ylabel('True Positive Rate (Sensitivity / Recall)', fontsize=11, fontweight='bold')
    plt.title('Receiver Operating Characteristic (ROC) Curves', fontsize=13, fontweight='bold', pad=12)
    plt.legend(loc="lower right", fontsize=10)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_feature_importance(pipeline, feature_names: list, model_name: str = "Random Forest", save_path: str = None, top_n: int = 15):
    """
    Extracts and plots feature importances from a fitted pipeline with a tree estimator.
    """
    estimator = pipeline.named_steps['classifier']
    preprocessor = pipeline.named_steps['preprocessor']
    
    # Get feature names from ColumnTransformer
    try:
        encoded_feature_names = preprocessor.get_feature_names_out()
    except Exception:
        encoded_feature_names = [f"feature_{i}" for i in range(len(estimator.feature_importances_))]
        
    if hasattr(estimator, 'feature_importances_'):
        importances = estimator.feature_importances_
        df_imp = pd.DataFrame({
            'Feature': encoded_feature_names,
            'Importance': importances
        }).sort_values(by='Importance', ascending=False).head(top_n)
        
        # Clean feature names for plot readability
        df_imp['Clean_Feature'] = df_imp['Feature'].str.replace('num__', '').str.replace('cat__', '')
        
        plt.figure(figsize=(10, 6))
        sns.barplot(
            data=df_imp,
            x='Importance',
            y='Clean_Feature',
            hue='Clean_Feature',
            palette='viridis',
            legend=False
        )
        plt.title(f'Top {top_n} Feature Importances - {model_name}', fontsize=13, fontweight='bold', pad=12)
        plt.xlabel('Importance Score', fontsize=11, fontweight='bold')
        plt.ylabel('Feature', fontsize=11, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        return df_imp
    return None
