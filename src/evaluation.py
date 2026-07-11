"""
Model Evaluation and Visualization for KKBox Churn Prediction
============================================================
Includes SHAP analysis, feature importance, and submission generation.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, confusion_matrix,
    classification_report, f1_score, precision_score, recall_score
)
import warnings
warnings.filterwarnings('ignore')

import os
from typing import List, Optional, Dict, Any, Tuple
import joblib


def plot_roc_curve(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    model_name: str = "Model",
    save_path: Optional[str] = None,
    show: bool = True
) -> None:
    """
    Plot ROC Curve.
    
    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities
        model_name: Name of the model
        save_path: Path to save figure
        show: Whether to display the plot
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(10, 8))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
             label='Random Classifier')
    plt.fill_between(fpr, tpr, alpha=0.3, color='darkorange')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title(f'Receiver Operating Characteristic - {model_name}', fontsize=14)
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(True, alpha=0.3)
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  ROC curve saved to: {save_path}")
    
    if show:
        plt.show()
    
    plt.close()


def plot_precision_recall_curve(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    model_name: str = "Model",
    save_path: Optional[str] = None,
    show: bool = True
) -> None:
    """
    Plot Precision-Recall Curve.
    
    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities
        model_name: Name of the model
        save_path: Path to save figure
        show: Whether to display the plot
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
    pr_auc = auc(recall, precision)
    
    # Calculate baseline (random classifier)
    baseline = y_true.sum() / len(y_true)
    
    plt.figure(figsize=(10, 8))
    plt.plot(recall, precision, color='blue', lw=2,
             label=f'PR curve (AUC = {pr_auc:.4f})')
    plt.axhline(y=baseline, color='red', linestyle='--',
                label=f'Baseline ({baseline:.4f})')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title(f'Precision-Recall Curve - {model_name}', fontsize=14)
    plt.legend(loc="lower left", fontsize=11)
    plt.grid(True, alpha=0.3)
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  PR curve saved to: {save_path}")
    
    if show:
        plt.show()
    
    plt.close()


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: List[str] = ['Not Churn', 'Churn'],
    save_path: Optional[str] = None,
    show: bool = True
) -> None:
    """
    Plot Confusion Matrix as heatmap.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        labels: Class labels
        save_path: Path to save figure
        show: Whether to display the plot
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels,
                annot_kws={'size': 14})
    
    plt.title('Confusion Matrix', fontsize=14)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    
    # Add metrics as text
    accuracy = (cm[0,0] + cm[1,1]) / cm.sum()
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp)
    sensitivity = tp / (tp + fn)
    
    text = f'Accuracy: {accuracy:.4f}\nSensitivity (Recall): {sensitivity:.4f}\nSpecificity: {specificity:.4f}'
    plt.figtext(0.5, 0.02, text, ha='center', fontsize=10, 
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Confusion matrix saved to: {save_path}")
    
    if show:
        plt.show()
    
    plt.close()


def plot_feature_importance(
    model: Any,
    feature_names: List[str],
    model_name: str = "Model",
    top_n: int = 30,
    save_path: Optional[str] = None,
    show: bool = True
) -> pd.DataFrame:
    """
    Plot feature importance from tree-based models.
    
    Args:
        model: Trained model
        feature_names: List of feature names
        model_name: Name of the model
        top_n: Number of top features to display
        save_path: Path to save figure
        show: Whether to display the plot
    
    Returns:
        pd.DataFrame: Feature importance values
    """
    # Get feature importance
    if hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
    else:
        raise ValueError("Model does not have feature_importances_ attribute")
    
    # Create DataFrame
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    }).sort_values('importance', ascending=False)
    
    # Plot top N features
    plt.figure(figsize=(12, 10))
    top_features = importance_df.head(top_n)
    
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, top_n))
    
    plt.barh(range(top_n), top_features['importance'].values[::-1], 
             color=colors[::-1])
    plt.yticks(range(top_n), top_features['feature'].values[::-1], fontsize=10)
    plt.xlabel('Feature Importance', fontsize=12)
    plt.title(f'Top {top_n} Feature Importance - {model_name}', fontsize=14)
    plt.grid(True, alpha=0.3, axis='x')
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Feature importance saved to: {save_path}")
    
    if show:
        plt.show()
    
    plt.close()
    
    return importance_df


def plot_prediction_distribution(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    save_path: Optional[str] = None,
    show: bool = True
) -> None:
    """
    Plot distribution of prediction probabilities.
    
    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities
        save_path: Path to save figure
        show: Whether to display the plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Overall distribution
    axes[0].hist(y_pred_proba, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    axes[0].set_xlabel('Predicted Probability', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].set_title('Distribution of Predicted Probabilities', fontsize=14)
    axes[0].axvline(x=0.5, color='red', linestyle='--', label='Threshold (0.5)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Distribution by class
    churn_proba = y_pred_proba[y_true == 1]
    no_churn_proba = y_pred_proba[y_true == 0]
    
    axes[1].hist(no_churn_proba, bins=50, alpha=0.7, label='Not Churn', color='green')
    axes[1].hist(churn_proba, bins=50, alpha=0.7, label='Churn', color='red')
    axes[1].set_xlabel('Predicted Probability', fontsize=12)
    axes[1].set_ylabel('Frequency', fontsize=12)
    axes[1].set_title('Prediction Distribution by Actual Class', fontsize=14)
    axes[1].axvline(x=0.5, color='black', linestyle='--', label='Threshold (0.5)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Prediction distribution saved to: {save_path}")
    
    if show:
        plt.show()
    
    plt.close()


def analyze_shap(
    model: Any,
    X_sample: np.ndarray,
    feature_names: List[str],
    save_dir: Optional[str] = None,
    show: bool = True
) -> Dict[str, Any]:
    """
    Perform SHAP analysis for model explainability.
    
    Args:
        model: Trained model (LightGBM or XGBoost)
        X_sample: Sample of features for SHAP analysis
        feature_names: List of feature names
        save_dir: Directory to save SHAP plots
        show: Whether to display plots
    
    Returns:
        Dict: SHAP values and explanation
    """
    try:
        import shap
    except ImportError:
        print("⚠️ SHAP not installed. Install with: pip install shap")
        return {}
    
    print("\n" + "="*50)
    print("🔍 SHAP Analysis")
    print("="*50)
    
    # Create SHAP explainer
    if hasattr(model, 'predict_proba'):
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
        
        # For binary classification, shap_values might be a list
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # Take positive class
    else:
        print("⚠️ Model doesn't support SHAP analysis")
        return {}
    
    # SHAP Summary Plot
    print("\n  Creating SHAP summary plot...")
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X_sample, feature_names=feature_names,
                     show=False, max_display=30)
    plt.title("SHAP Summary Plot - Top 30 Features", fontsize=14)
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        plt.savefig(os.path.join(save_dir, 'shap_summary.png'), 
                   dpi=150, bbox_inches='tight')
        print(f"  SHAP summary saved to: {save_dir}/shap_summary.png")
    
    if show:
        plt.show()
    
    plt.close()
    
    # SHAP Bar Plot (Mean Absolute SHAP)
    print("  Creating SHAP feature importance plot...")
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X_sample, feature_names=feature_names,
                     plot_type='bar', show=False, max_display=30)
    plt.title("SHAP Feature Importance (Mean |SHAP|)", fontsize=14)
    
    if save_dir:
        plt.savefig(os.path.join(save_dir, 'shap_importance.png'), 
                   dpi=150, bbox_inches='tight')
        print(f"  SHAP importance saved to: {save_dir}/shap_importance.png")
    
    if show:
        plt.show()
    
    plt.close()
    
    # Calculate mean SHAP values
    mean_shap = np.abs(shap_values).mean(axis=0)
    shap_importance = pd.DataFrame({
        'feature': feature_names,
        'mean_shap': mean_shap
    }).sort_values('mean_shap', ascending=False)
    
    print(f"\n  Top 10 features by SHAP:")
    print(shap_importance.head(10).to_string(index=False))
    
    return {
        'shap_values': shap_values,
        'explainer': explainer,
        'importance': shap_importance
    }


def create_submission(
    test_df: pd.DataFrame,
    model: Any,
    feature_cols: List[str],
    submission_path: str = 'submission.csv'
) -> pd.DataFrame:
    """
    Create submission file for Kaggle.
    
    Args:
        test_df: Test DataFrame with features
        model: Trained model
        feature_cols: List of feature columns used in training
        submission_path: Path to save submission
    
    Returns:
        pd.DataFrame: Submission DataFrame
    """
    print("\n" + "="*50)
    print("📝 Creating Submission")
    print("="*50)
    
    # Prepare features (ensure same columns as training)
    missing_cols = set(feature_cols) - set(test_df.columns)
    if missing_cols:
        print(f"  ⚠️ Missing columns in test data: {missing_cols}")
        for col in missing_cols:
            test_df[col] = 0
    
    X_test = test_df[feature_cols].values
    
    # Predict
    print("  Generating predictions...")
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Create submission
    submission = pd.DataFrame({
        'msno': test_df['msno'],
        'is_churn': y_pred_proba
    })
    
    # Save
    submission.to_csv(submission_path, index=False)
    print(f"  ✅ Submission saved to: {submission_path}")
    print(f"  Shape: {submission.shape}")
    print(f"\n  Submission Preview:")
    print(submission.head(10).to_string(index=False))
    
    # Statistics
    print(f"\n  Prediction Statistics:")
    print(f"    Mean probability: {y_pred_proba.mean():.4f}")
    print(f"    Min probability: {y_pred_proba.min():.4f}")
    print(f"    Max probability: {y_pred_proba.max():.4f}")
    print(f"    Std probability: {y_pred_proba.std():.4f}")
    
    return submission


def generate_model_report(
    results: Dict[str, Any],
    feature_importance: pd.DataFrame,
    shap_importance: Optional[pd.DataFrame] = None,
    save_path: str = 'reports/model_report.md'
) -> None:
    """
    Generate a markdown report of model results.
    
    Args:
        results: Model evaluation results
        feature_importance: Feature importance DataFrame
        shap_importance: SHAP importance DataFrame (optional)
        save_path: Path to save report
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    report = f"""# KKBox Churn Prediction - Model Report

## Model Performance

| Metric | Value |
|--------|-------|
| Model | {results.get('model_name', 'N/A')} |
| ROC-AUC | {results.get('roc_auc', 0):.4f} |
| Log Loss | {results.get('log_loss', 0):.4f} |
| F1 Score | {results.get('f1_score', 0):.4f} |
| Precision | {results.get('precision', 0):.4f} |
| Recall | {results.get('recall', 0):.4f} |

## Confusion Matrix

|  | Predicted 0 | Predicted 1 |
|--|------------|-------------|
| **Actual 0** | {results.get('confusion_matrix', [[0,0],[0,0]])[0,0]:,} | {results.get('confusion_matrix', [[0,0],[0,0]])[0,1]:,} |
| **Actual 1** | {results.get('confusion_matrix', [[0,0],[0,0]])[1,0]:,} | {results.get('confusion_matrix', [[0,0],[0,0]])[1,1]:,} |

## Top 20 Feature Importance

| Rank | Feature | Importance |
|------|---------|------------|
"""
    
    for i, row in feature_importance.head(20).iterrows():
        report += f"| {i+1} | {row['feature']} | {row['importance']:.6f} |\n"
    
    if shap_importance is not None:
        report += f"""
## SHAP Feature Importance

| Rank | Feature | Mean |SHAP| |
|------|---------|------------|
"""
        for i, row in shap_importance.head(20).iterrows():
            report += f"| {i+1} | {row['feature']} | {row['mean_shap']:.6f} |\n"
    
    report += """
## Recommendations

1. **Focus on Auto-Renew**: Users with auto-renew enabled are significantly less likely to churn
2. **Early Intervention**: Target customers with low transaction frequency
3. **Monitor High-Value Customers**: Pay attention to high-revenue users who show signs of churn
4. **Tenure-Based Campaigns**: Different strategies for new vs. long-term customers
"""
    
    with open(save_path, 'w') as f:
        f.write(report)
    
    print(f"\n✅ Model report saved to: {save_path}")


if __name__ == "__main__":
    print("Evaluation Utilities - Example Usage")
    print("=" * 50)
    
    print("""
    from src.evaluation import (
        plot_roc_curve,
        plot_confusion_matrix,
        plot_feature_importance,
        analyze_shap,
        create_submission,
        generate_model_report
    )
    
    # Plot ROC curve
    plot_roc_curve(y_test, y_pred_proba, model_name="LightGBM")
    
    # Plot confusion matrix
    plot_confusion_matrix(y_test, y_pred)
    
    # Plot feature importance
    importance_df = plot_feature_importance(model, feature_cols, top_n=30)
    
    # SHAP analysis
    shap_results = analyze_shap(model, X_sample, feature_cols)
    
    # Create submission
    submission = create_submission(test_df, model, feature_cols)
    
    # Generate report
    generate_model_report(results, importance_df, shap_importance)
    """)
