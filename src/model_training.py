"""
Model Training Utilities for KKBox Churn Prediction Challenge
=============================================================
Train and compare multiple machine learning models.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, log_loss, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report, roc_curve
)
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

import joblib
import os
from typing import Tuple, Dict, Optional, Any


def prepare_data(
    df: pd.DataFrame,
    feature_cols: list,
    target_col: str = 'is_churn',
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Prepare data for model training.
    
    Args:
        df: Feature DataFrame with target column
        feature_cols: List of feature column names
        target_col: Name of target column
        test_size: Proportion of data for test set
        random_state: Random seed for reproducibility
    
    Returns:
        Tuple: X_train, X_test, y_train, y_test
    """
    X = df[feature_cols].values
    y = df[target_col].values
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"\n📊 Data Split:")
    print(f"   Training set: {X_train.shape[0]:,} samples ({X_train.shape[1]} features)")
    print(f"   Test set: {X_test.shape[0]:,} samples")
    print(f"   Train churn rate: {y_train.mean()*100:.2f}%")
    print(f"   Test churn rate: {y_test.mean()*100:.2f}%")
    
    return X_train, X_test, y_train, y_test


def calculate_class_weight(y: np.ndarray) -> float:
    """
    Calculate scale_pos_weight for imbalanced datasets.
    
    Args:
        y: Target array
    
    Returns:
        float: Scale weight for positive class
    """
    n_negative = (y == 0).sum()
    n_positive = (y == 1).sum()
    return n_negative / n_positive


def train_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    scale_pos_weight: Optional[float] = None,
    random_state: int = 42
) -> Dict[str, Any]:
    """
    Train Logistic Regression model.
    
    Args:
        X_train, y_train: Training data
        X_test, y_test: Test data
        scale_pos_weight: Class weight for imbalanced data
        random_state: Random seed
    
    Returns:
        Dict: Model and evaluation results
    """
    print("\n" + "="*50)
    print("📈 Training: Logistic Regression")
    print("="*50)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    model = LogisticRegression(
        class_weight='balanced' if scale_pos_weight else None,
        max_iter=1000,
        random_state=random_state,
        n_jobs=-1
    )
    
    model.fit(X_train_scaled, y_train)
    
    # Predict
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    # Evaluate
    results = evaluate_model(y_test, y_pred, y_pred_proba, model_name="Logistic Regression")
    results['model'] = model
    results['scaler'] = scaler
    
    return results


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_estimators: int = 200,
    max_depth: int = 15,
    min_samples_split: int = 50,
    n_jobs: int = -1,
    random_state: int = 42
) -> Dict[str, Any]:
    """
    Train Random Forest model.
    
    Args:
        X_train, y_train: Training data
        X_test, y_test: Test data
        n_estimators: Number of trees
        max_depth: Maximum tree depth
        min_samples_split: Minimum samples to split node
        n_jobs: Number of parallel jobs
        random_state: Random seed
    
    Returns:
        Dict: Model and evaluation results
    """
    print("\n" + "="*50)
    print("📈 Training: Random Forest")
    print("="*50)
    print(f"   n_estimators: {n_estimators}")
    print(f"   max_depth: {max_depth}")
    
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        class_weight='balanced',
        n_jobs=n_jobs,
        random_state=random_state,
        verbose=1
    )
    
    model.fit(X_train, y_train)
    
    # Predict
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Evaluate
    results = evaluate_model(y_test, y_pred, y_pred_proba, model_name="Random Forest")
    results['model'] = model
    
    return results


def train_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    scale_pos_weight: Optional[float] = None,
    n_estimators: int = 500,
    max_depth: int = 7,
    learning_rate: float = 0.05,
    random_state: int = 42
) -> Dict[str, Any]:
    """
    Train XGBoost model.
    
    Args:
        X_train, y_train: Training data
        X_test, y_test: Test data
        scale_pos_weight: Class weight for imbalanced data
        n_estimators: Number of boosting rounds
        max_depth: Maximum tree depth
        learning_rate: Step size shrinkage
        random_state: Random seed
    
    Returns:
        Dict: Model and evaluation results
    """
    print("\n" + "="*50)
    print("📈 Training: XGBoost")
    print("="*50)
    print(f"   n_estimators: {n_estimators}")
    print(f"   max_depth: {max_depth}")
    print(f"   learning_rate: {learning_rate}")
    if scale_pos_weight:
        print(f"   scale_pos_weight: {scale_pos_weight:.2f}")
    
    model = xgb.XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        scale_pos_weight=scale_pos_weight,
        subsample=0.8,
        colsample_bytree=0.8,
        objective='binary:logistic',
        eval_metric='auc',
        use_label_encoder=False,
        n_jobs=-1,
        random_state=random_state,
        verbosity=1
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=50
    )
    
    # Predict
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Evaluate
    results = evaluate_model(y_test, y_pred, y_pred_proba, model_name="XGBoost")
    results['model'] = model
    
    return results


def train_lightgbm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    scale_pos_weight: Optional[float] = None,
    n_estimators: int = 500,
    num_leaves: int = 31,
    learning_rate: float = 0.05,
    random_state: int = 42
) -> Dict[str, Any]:
    """
    Train LightGBM model (RECOMMENDED for this dataset).
    
    Args:
        X_train, y_train: Training data
        X_test, y_test: Test data
        scale_pos_weight: Class weight for imbalanced data
        n_estimators: Number of boosting rounds
        num_leaves: Number of leaves in tree
        learning_rate: Step size shrinkage
        random_state: Random seed
    
    Returns:
        Dict: Model and evaluation results
    """
    print("\n" + "="*50)
    print("📈 Training: LightGBM (RECOMMENDED)")
    print("="*50)
    print(f"   n_estimators: {n_estimators}")
    print(f"   num_leaves: {num_leaves}")
    print(f"   learning_rate: {learning_rate}")
    if scale_pos_weight:
        print(f"   scale_pos_weight: {scale_pos_weight:.2f}")
    
    model = lgb.LGBMClassifier(
        n_estimators=n_estimators,
        num_leaves=num_leaves,
        learning_rate=learning_rate,
        scale_pos_weight=scale_pos_weight,
        subsample=0.8,
        colsample_bytree=0.8,
        objective='binary',
        metric='auc',
        n_jobs=-1,
        random_state=random_state,
        verbose=-1
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        callbacks=[lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(50)]
    )
    
    # Predict
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Evaluate
    results = evaluate_model(y_test, y_pred, y_pred_proba, model_name="LightGBM")
    results['model'] = model
    
    return results


def train_catboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    scale_pos_weight: Optional[float] = None,
    n_estimators: int = 500,
    depth: int = 7,
    learning_rate: float = 0.05,
    random_state: int = 42
) -> Dict[str, Any]:
    """
    Train CatBoost model.
    
    Args:
        X_train, y_train: Training data
        X_test, y_test: Test data
        scale_pos_weight: Class weight for imbalanced data
        n_estimators: Number of boosting rounds
        depth: Tree depth
        learning_rate: Step size shrinkage
        random_state: Random seed
    
    Returns:
        Dict: Model and evaluation results
    """
    print("\n" + "="*50)
    print("📈 Training: CatBoost")
    print("="*50)
    
    try:
        from catboost import CatBoostClassifier
        
        model = CatBoostClassifier(
            n_estimators=n_estimators,
            depth=depth,
            learning_rate=learning_rate,
            auto_class_weights='Balanced' if scale_pos_weight else None,
            eval_metric='AUC',
            random_seed=random_state,
            verbose=50
        )
        
        model.fit(
            X_train, y_train,
            eval_set=(X_test, y_test),
            early_stopping_rounds=50
        )
        
        # Predict
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Evaluate
        results = evaluate_model(y_test, y_pred, y_pred_proba, model_name="CatBoost")
        results['model'] = model
        
        return results
        
    except ImportError:
        print("⚠️ CatBoost not installed. Skipping...")
        return {'model_name': 'CatBoost', 'error': 'Not installed'}


def evaluate_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_pred_proba: np.ndarray,
    model_name: str = "Model"
) -> Dict[str, Any]:
    """
    Evaluate model performance.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_pred_proba: Predicted probabilities
        model_name: Name of the model
    
    Returns:
        Dict: Evaluation metrics
    """
    # Calculate metrics
    roc_auc = roc_auc_score(y_true, y_pred_proba)
    logloss = log_loss(y_true, y_pred_proba)
    f1 = f1_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Print results
    print(f"\n📊 Results for {model_name}:")
    print("-" * 40)
    print(f"   ROC-AUC: {roc_auc:.4f}")
    print(f"   Log Loss: {logloss:.4f}")
    print(f"   F1 Score: {f1:.4f}")
    print(f"   Precision: {precision:.4f}")
    print(f"   Recall: {recall:.4f}")
    print(f"\n   Confusion Matrix:")
    print(f"   TN: {cm[0,0]:,}  FP: {cm[0,1]:,}")
    print(f"   FN: {cm[1,0]:,}  TP: {cm[1,1]:,}")
    
    return {
        'model_name': model_name,
        'roc_auc': roc_auc,
        'log_loss': logloss,
        'f1_score': f1,
        'precision': precision,
        'recall': recall,
        'confusion_matrix': cm,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }


def train_all_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    scale_pos_weight: Optional[float] = None
) -> pd.DataFrame:
    """
    Train all models and compare performance.
    
    Args:
        X_train, y_train: Training data
        X_test, y_test: Test data
        scale_pos_weight: Class weight for imbalanced data
    
    Returns:
        pd.DataFrame: Comparison of all models
    """
    print("\n" + "="*60)
    print("🚀 Training All Models")
    print("="*60)
    
    results_list = []
    
    # Train all models
    models = {
        'Logistic Regression': train_logistic_regression,
        'Random Forest': train_random_forest,
        'XGBoost': train_xgboost,
        'LightGBM': train_lightgbm,
        'CatBoost': train_catboost
    }
    
    for name, train_func in models.items():
        try:
            results = train_func(
                X_train, y_train, X_test, y_test,
                scale_pos_weight=scale_pos_weight
            )
            results_list.append(results)
        except Exception as e:
            print(f"\n❌ Error training {name}: {str(e)}")
    
    # Create comparison DataFrame
    comparison_df = pd.DataFrame([
        {
            'Model': r['model_name'],
            'ROC-AUC': r['roc_auc'],
            'Log Loss': r['log_loss'],
            'F1 Score': r['f1_score'],
            'Precision': r['precision'],
            'Recall': r['recall']
        }
        for r in results_list
    ])
    
    comparison_df = comparison_df.sort_values('ROC-AUC', ascending=False)
    
    print("\n" + "="*60)
    print("📊 Model Comparison Summary")
    print("="*60)
    print(comparison_df.to_string(index=False))
    
    return comparison_df, results_list


def save_model(model: Any, filepath: str) -> None:
    """
    Save trained model to disk.
    
    Args:
        model: Trained model
        filepath: Path to save model
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(model, filepath)
    print(f"\n✅ Model saved to: {filepath}")


def load_model(filepath: str) -> Any:
    """
    Load trained model from disk.
    
    Args:
        filepath: Path to model file
    
    Returns:
        Loaded model
    """
    model = joblib.load(filepath)
    print(f"\n✅ Model loaded from: {filepath}")
    return model


if __name__ == "__main__":
    print("Model Training Utilities - Example Usage")
    print("=" * 50)
    
    print("""
    from src.model_training import (
        prepare_data,
        calculate_class_weight,
        train_lightgbm,
        train_xgboost,
        train_all_models,
        save_model
    )
    
    # Prepare data
    X_train, X_test, y_train, y_test = prepare_data(df, feature_cols)
    
    # Calculate class weight for imbalanced data
    scale_pos_weight = calculate_class_weight(y_train)
    
    # Train best model (LightGBM)
    results = train_lightgbm(
        X_train, y_train, X_test, y_test,
        scale_pos_weight=scale_pos_weight,
        n_estimators=500,
        num_leaves=31
    )
    
    # Save model
    save_model(results['model'], 'models/lightgbm_model.pkl')
    
    # Train all models
    comparison_df, results_list = train_all_models(
        X_train, y_train, X_test, y_test,
        scale_pos_weight=scale_pos_weight
    )
    """)
