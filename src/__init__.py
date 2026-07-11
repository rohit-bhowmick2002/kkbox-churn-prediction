# KKBox Churn Prediction - Source Package
"""
Core utilities for the KKBox Churn Prediction Challenge project.
"""

__version__ = "1.0.0"
__author__ = "Your Name"

from .data_loader import (
    load_members,
    load_transactions,
    load_user_logs,
    load_train,
    load_test
)

from .preprocessing import (
    clean_age_outliers,
    handle_missing_values,
    convert_dates,
    optimize_memory
)

from .feature_engineering import (
    create_transaction_features,
    create_user_log_features,
    create_temporal_features,
    create_final_features
)

from .model_training import (
    train_logistic_regression,
    train_random_forest,
    train_xgboost,
    train_lightgbm,
    train_catboost
)

from .evaluation import (
    evaluate_model,
    plot_roc_curve,
    plot_confusion_matrix,
    plot_feature_importance,
    create_submission
)

__all__ = [
    # Data loading
    "load_members",
    "load_transactions", 
    "load_user_logs",
    "load_train",
    "load_test",
    
    # Preprocessing
    "clean_age_outliers",
    "handle_missing_values",
    "convert_dates",
    "optimize_memory",
    
    # Feature engineering
    "create_transaction_features",
    "create_user_log_features",
    "create_temporal_features",
    "create_final_features",
    
    # Model training
    "train_logistic_regression",
    "train_random_forest",
    "train_xgboost",
    "train_lightgbm",
    "train_catboost",
    
    # Evaluation
    "evaluate_model",
    "plot_roc_curve",
    "plot_confusion_matrix",
    "plot_feature_importance",
    "create_submission"
]
