"""
Data Loading Utilities for KKBox Churn Prediction Challenge
============================================================
Handles loading and initial inspection of all datasets.
"""

import pandas as pd
import numpy as np
import os
from typing import Optional, Tuple
import warnings
warnings.filterwarnings('ignore')


# Define data paths
DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw')
PROCESSED_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed')


def load_members(filepath: Optional[str] = None) -> pd.DataFrame:
    """
    Load members dataset.
    
    Features:
    - msno: User ID (join key)
    - city: City code (1-22)
    - bd: Age (note: has outliers - values < 0 or > 87)
    - gender: male/female/unknown
    - registered_via: Registration method (1, 3, 4, 7, 9, etc.)
    - registration_init_time: Registration date (YYYYMMDD format)
    
    Returns:
        pd.DataFrame: Members data
    """
    if filepath is None:
        filepath = os.path.join(DATA_PATH, 'members_v3.csv')
    
    print(f"Loading members from: {filepath}")
    
    members = pd.read_csv(
        filepath,
        dtype={
            'msno': 'str',
            'city': 'int8',
            'bd': 'int16',
            'registered_via': 'int8'
        }
    )
    
    print(f"  Shape: {members.shape}")
    print(f"  Memory: {members.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    return members


def load_transactions(filepath: Optional[str] = None) -> pd.DataFrame:
    """
    Load transactions dataset.
    
    Features:
    - msno: User ID (join key)
    - payment_method_id: Payment method code
    - payment_plan_days: Length of subscription plan
    - plan_list_price: Listed price
    - actual_amount_paid: Actual amount paid
    - is_auto_renew: Whether auto-renewal is enabled (1/0)
    - is_cancel: Whether this transaction was a cancellation (1/0)
    - transaction_date: Transaction date (YYYYMMDD format)
    - membership_expire_date: When membership expires (YYYYMMDD format)
    
    Returns:
        pd.DataFrame: Transactions data
    """
    if filepath is None:
        filepath = os.path.join(DATA_PATH, 'transactions.csv')
    
    print(f"Loading transactions from: {filepath}")
    
    transactions = pd.read_csv(
        filepath,
        dtype={
            'msno': 'str',
            'payment_method_id': 'int8',
            'payment_plan_days': 'int16',
            'plan_list_price': 'int16',
            'actual_amount_paid': 'int16',
            'is_auto_renew': 'int8',
            'is_cancel': 'int8'
        }
    )
    
    print(f"  Shape: {transactions.shape}")
    print(f"  Memory: {transactions.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    return transactions


def load_user_logs(filepath: Optional[str] = None, nrows: Optional[int] = None) -> pd.DataFrame:
    """
    Load user logs dataset.
    
    Features:
    - msno: User ID (join key)
    - date: Activity date (YYYYMMDD format)
    - num_25: Songs played less than 25% of length
    - num_50: Songs played 25-50% of length
    - num_75: Songs played 50-75% of length
    - num_985: Songs played 75-98.5% of length
    - num_100: Songs played 100% of length
    - num_unq: Unique songs played
    - total_secs: Total listening time in seconds
    
    Returns:
        pd.DataFrame: User logs data
    """
    if filepath is None:
        filepath = os.path.join(DATA_PATH, 'user_logs.csv')
    
    print(f"Loading user_logs from: {filepath}")
    
    user_logs = pd.read_csv(
        filepath,
        nrows=nrows,  # Use nrows for sampling if needed
        dtype={
            'msno': 'str',
            'num_25': 'int16',
            'num_50': 'int16',
            'num_75': 'int16',
            'num_985': 'int16',
            'num_100': 'int16',
            'num_unq': 'int16',
            'total_secs': 'float32'
        }
    )
    
    print(f"  Shape: {user_logs.shape}")
    print(f"  Memory: {user_logs.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    return user_logs


def load_train(filepath: Optional[str] = None) -> pd.DataFrame:
    """
    Load training data with target variable.
    
    Features:
    - msno: User ID (join key)
    - is_churn: Target variable (1 = churn, 0 = renewal)
    
    Returns:
        pd.DataFrame: Training data with labels
    """
    if filepath is None:
        filepath = os.path.join(DATA_PATH, 'train_v2.csv')
    
    print(f"Loading train data from: {filepath}")
    
    train = pd.read_csv(
        filepath,
        dtype={
            'msno': 'str',
            'is_churn': 'int8'
        }
    )
    
    print(f"  Shape: {train.shape}")
    print(f"  Churn rate: {train['is_churn'].mean()*100:.2f}%")
    
    return train


def load_test(filepath: Optional[str] = None) -> pd.DataFrame:
    """
    Load test data (without labels).
    
    Features:
    - msno: User ID (join key)
    
    Returns:
        pd.DataFrame: Test data (no target)
    """
    if filepath is None:
        filepath = os.path.join(DATA_PATH, 'sample_submission.csv')
    
    print(f"Loading test data from: {filepath}")
    
    test = pd.read_csv(
        filepath,
        dtype={
            'msno': 'str'
        }
    )
    
    # is_churn column exists but contains placeholder values
    if 'is_churn' in test.columns:
        test = test.drop('is_churn', axis=1)
    
    print(f"  Shape: {test.shape}")
    
    return test


def load_all_data(
    members_path: Optional[str] = None,
    transactions_path: Optional[str] = None,
    user_logs_path: Optional[str] = None,
    train_path: Optional[str] = None,
    sample_logs: Optional[int] = None
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load all datasets at once.
    
    Args:
        members_path: Path to members_v3.csv
        transactions_path: Path to transactions.csv
        user_logs_path: Path to user_logs.csv
        train_path: Path to train_v2.csv
        sample_logs: Number of user_logs rows to sample (for memory efficiency)
    
    Returns:
        Tuple of (members, transactions, user_logs, train)
    """
    members = load_members(members_path)
    transactions = load_transactions(transactions_path)
    user_logs = load_user_logs(user_logs_path, nrows=sample_logs)
    train = load_train(train_path)
    
    return members, transactions, user_logs, train


def inspect_dataset(df: pd.DataFrame, name: str = "Dataset") -> None:
    """
    Print comprehensive dataset inspection.
    
    Args:
        df: DataFrame to inspect
        name: Name of the dataset for printing
    """
    print(f"\n{'='*60}")
    print(f"📊 {name} Inspection")
    print(f"{'='*60}")
    
    print(f"\n📐 Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    
    print(f"\n📋 Column Info:")
    print("-" * 60)
    info_df = pd.DataFrame({
        'Column': df.columns,
        'Dtype': df.dtypes.values,
        'Non-Null': df.notna().sum().values,
        'Null%': (df.isna().sum() / len(df) * 100).round(2).values,
        'Unique': df.nunique().values
    })
    print(info_df.to_string(index=False))
    
    print(f"\n📈 Numeric Summary:")
    print("-" * 60)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        print(df[numeric_cols].describe().round(2).to_string())
    
    print(f"\n📝 Sample Data:")
    print("-" * 60)
    print(df.head(3).to_string())
    
    print(f"\n{'='*60}\n")


def get_churn_statistics(df: pd.DataFrame, label_col: str = 'is_churn') -> dict:
    """
    Calculate churn-related statistics.
    
    Args:
        df: DataFrame with churn label
        label_col: Name of the target column
    
    Returns:
        dict: Churn statistics
    """
    total = len(df)
    churned = df[label_col].sum()
    not_churned = total - churned
    churn_rate = (churned / total) * 100
    
    stats = {
        'total_users': total,
        'churned_users': int(churned),
        'not_churned_users': int(not_churned),
        'churn_rate_pct': round(churn_rate, 2),
        'not_churn_rate_pct': round(100 - churn_rate, 2),
        'imbalance_ratio': round(not_churned / churned, 2) if churned > 0 else float('inf')
    }
    
    print(f"\n📈 Churn Statistics:")
    print("-" * 40)
    print(f"  Total Users:     {stats['total_users']:,}")
    print(f"  Churned:         {stats['churned_users']:,} ({stats['churn_rate_pct']}%)")
    print(f"  Not Churned:     {stats['not_churned_users']:,} ({stats['not_churn_rate_pct']}%)")
    print(f"  Imbalance Ratio: {stats['imbalance_ratio']}:1")
    
    return stats


if __name__ == "__main__":
    # Example usage
    print("KKBox Data Loader - Example Usage")
    print("=" * 50)
    
    # Note: You'll need to download the data from Kaggle first
    # This is just demonstrating the function signatures
    
    print("\nTo load data, run:")
    print("""
    from src.data_loader import load_all_data
    
    # Load all data (may take a while due to large size)
    members, transactions, user_logs, train = load_all_data()
    
    # Or load individual datasets
    from src.data_loader import load_train, inspect_dataset
    
    train = load_train()
    inspect_dataset(train, "Training Data")
    """)
