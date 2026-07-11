"""
Data Preprocessing Utilities for KKBox Churn Prediction Challenge
=================================================================
Handles cleaning, transformation, and memory optimization.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional, List
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


def clean_age_outliers(
    df: pd.DataFrame,
    column: str = 'bd',
    min_age: int = 0,
    max_age: int = 87,
    fill_value: int = -1
) -> pd.DataFrame:
    """
    Clean age outliers in the members dataset.
    
    Age outliers are common in this dataset - values < 0 or > 87 (99th percentile)
    
    Args:
        df: DataFrame containing age column
        column: Name of the age column (default: 'bd')
        min_age: Minimum valid age (default: 0)
        max_age: Maximum valid age (default: 87, 99th percentile)
        fill_value: Value to replace outliers with (default: -1)
    
    Returns:
        pd.DataFrame: DataFrame with cleaned ages
    
    Example:
        >>> members = clean_age_outliers(members)
        >>> print(f"Outliers removed: {outliers_count}")
    """
    df = df.copy()
    
    initial_count = len(df)
    
    # Count outliers
    outliers_mask = (df[column] < min_age) | (df[column] > max_age)
    outliers_count = outliers_mask.sum()
    outliers_pct = (outliers_count / len(df)) * 100
    
    # Replace outliers
    df.loc[outliers_mask, column] = fill_value
    
    print(f"  Age outliers cleaned: {outliers_count:,} ({outliers_pct:.2f}%)")
    print(f"    Valid range: {min_age} to {max_age}")
    print(f"    Replaced with: {fill_value}")
    
    return df


def handle_missing_values(
    df: pd.DataFrame,
    strategy: Optional[dict] = None
) -> pd.DataFrame:
    """
    Handle missing values with customizable strategies.
    
    Args:
        df: DataFrame with missing values
        strategy: Dictionary mapping column names to strategies
                  Options: 'mean', 'median', 'mode', 'forward_fill', 
                           'backward_fill', 'drop', or a specific value
    
    Returns:
        pd.DataFrame: DataFrame with handled missing values
    
    Example:
        >>> strategy = {
        ...     'gender': 'unknown',
        ...     'bd': -1,
        ...     'city': 'mode'
        ... }
        >>> df = handle_missing_values(df, strategy)
    """
    df = df.copy()
    
    if strategy is None:
        # Default strategies for KKBox data
        strategy = {
            'gender': 'unknown',  # Fill with 'unknown' string
            'bd': -1,             # Fill outliers with -1 (after cleaning)
            'city': -1,           # Missing city
            'registered_via': -1  # Missing registration method
        }
    
    print("\n  Handling missing values:")
    print("-" * 50)
    
    for col, fill_strategy in strategy.items():
        if col not in df.columns:
            continue
            
        missing_count = df[col].isna().sum()
        missing_pct = (missing_count / len(df)) * 100
        
        if missing_count == 0:
            continue
            
        if fill_strategy == 'mean':
            df[col] = df[col].fillna(df[col].mean())
            print(f"    {col}: {missing_count:,} missing → filled with mean")
            
        elif fill_strategy == 'median':
            df[col] = df[col].fillna(df[col].median())
            print(f"    {col}: {missing_count:,} missing → filled with median")
            
        elif fill_strategy == 'mode':
            mode_val = df[col].mode()[0] if len(df[col].mode()) > 0 else 'unknown'
            df[col] = df[col].fillna(mode_val)
            print(f"    {col}: {missing_count:,} missing → filled with mode ({mode_val})")
            
        elif fill_strategy == 'forward_fill':
            df[col] = df[col].fillna(method='ffill')
            print(f"    {col}: {missing_count:,} missing → forward filled")
            
        elif fill_strategy == 'backward_fill':
            df[col] = df[col].fillna(method='bfill')
            print(f"    {col}: {missing_count:,} missing → backward filled")
            
        elif fill_strategy == 'drop':
            df = df.dropna(subset=[col])
            print(f"    {col}: {missing_count:,} rows dropped")
            
        else:
            # Fill with specific value
            df[col] = df[col].fillna(fill_strategy)
            print(f"    {col}: {missing_count:,} missing → filled with '{fill_strategy}'")
    
    return df


def convert_date_columns(
    df: pd.DataFrame,
    date_columns: List[str],
    format: str = '%Y%m%d'
) -> pd.DataFrame:
    """
    Convert integer date columns to datetime.
    
    KKBox dates are in YYYYMMDD integer format (e.g., 20170131)
    
    Args:
        df: DataFrame with date columns
        date_columns: List of column names to convert
        format: Date format string (default: '%Y%m%d')
    
    Returns:
        pd.DataFrame: DataFrame with converted datetime columns
    
    Example:
        >>> df = convert_date_columns(df, ['registration_init_time', 'transaction_date'])
    """
    df = df.copy()
    
    print("\n  Converting date columns:")
    print("-" * 50)
    
    for col in date_columns:
        if col not in df.columns:
            continue
            
        # Convert to string first (in case they're integers)
        df[col] = df[col].astype(str)
        
        # Replace invalid dates with NaT
        df[col] = pd.to_datetime(df[col], format=format, errors='coerce')
        
        valid_count = df[col].notna().sum()
        invalid_count = df[col].isna().sum()
        
        print(f"    {col}: {valid_count:,} valid, {invalid_count:,} invalid → converted to datetime")
    
    return df


def encode_categorical(
    df: pd.DataFrame,
    columns: List[str],
    method: str = 'label'
) -> Tuple[pd.DataFrame, dict]:
    """
    Encode categorical columns.
    
    Args:
        df: DataFrame with categorical columns
        columns: List of column names to encode
        method: Encoding method ('label' or 'onehot')
    
    Returns:
        Tuple: (encoded DataFrame, encoding map)
    
    Example:
        >>> df, encoding_map = encode_categorical(df, ['city', 'gender'])
    """
    df = df.copy()
    encoding_map = {}
    
    print(f"\n  Encoding categorical columns ({method}):")
    print("-" * 50)
    
    for col in columns:
        if col not in df.columns:
            continue
            
        if method == 'label':
            # Label encoding
            unique_vals = df[col].unique()
            encoding_map[col] = {v: i for i, v in enumerate(unique_vals)}
            df[col + '_encoded'] = df[col].map(encoding_map[col])
            print(f"    {col}: {len(unique_vals)} unique values → label encoded")
            
        elif method == 'onehot':
            # One-hot encoding
            dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
            df = pd.concat([df, dummies], axis=1)
            print(f"    {col}: {len(df[col].unique())} unique values → one-hot encoded ({len(dummies.columns)} columns)")
    
    return df, encoding_map


def remove_duplicates(
    df: pd.DataFrame,
    subset: Optional[List[str]] = None,
    keep: str = 'first'
) -> Tuple[pd.DataFrame, int]:
    """
    Remove duplicate rows from DataFrame.
    
    Args:
        df: DataFrame to deduplicate
        subset: Columns to consider for identifying duplicates (None = all)
        keep: Which duplicate to keep ('first', 'last', or False)
    
    Returns:
        Tuple: (deduplicated DataFrame, number of duplicates removed)
    
    Example:
        >>> transactions, dup_count = remove_duplicates(transactions, subset=['msno', 'transaction_date'])
    """
    initial_shape = df.shape
    
    df = df.drop_duplicates(subset=subset, keep=keep)
    
    duplicates_removed = initial_shape[0] - df.shape[0]
    
    if duplicates_removed > 0:
        print(f"  Duplicates removed: {duplicates_removed:,} rows")
    
    return df, duplicates_removed


def optimize_memory(df: pd.DataFrame) -> pd.DataFrame:
    """
    Optimize DataFrame memory usage by downcasting numeric types.
    
    Args:
        df: DataFrame to optimize
    
    Returns:
        pd.DataFrame: Memory-optimized DataFrame
    
    Example:
        >>> df = optimize_memory(df)
        >>> print(f"Memory reduced: {initial_mem} MB → {new_mem} MB")
    """
    initial_mem = df.memory_usage(deep=True).sum() / 1024**2
    
    # Downcast integers
    int_cols = df.select_dtypes(include=['int64']).columns
    for col in int_cols:
        col_min = df[col].min()
        col_max = df[col].max()
        
        if col_min >= 0:
            if col_max < 255:
                df[col] = df[col].astype('uint8')
            elif col_max < 65535:
                df[col] = df[col].astype('uint16')
            elif col_max < 4294967295:
                df[col] = df[col].astype('uint32')
        else:
            if col_min > np.iinfo('int8').min and col_max < np.iinfo('int8').max:
                df[col] = df[col].astype('int8')
            elif col_min > np.iinfo('int16').min and col_max < np.iinfo('int16').max:
                df[col] = df[col].astype('int16')
            elif col_min > np.iinfo('int32').min and col_max < np.iinfo('int32').max:
                df[col] = df[col].astype('int32')
    
    # Downcast floats
    float_cols = df.select_dtypes(include=['float64']).columns
    for col in float_cols:
        df[col] = df[col].astype('float32')
    
    final_mem = df.memory_usage(deep=True).sum() / 1024**2
    reduction = ((initial_mem - final_mem) / initial_mem) * 100
    
    print(f"\n  Memory optimization: {initial_mem:.2f} MB → {final_mem:.2f} MB ({reduction:.1f}% reduction)")
    
    return df


def preprocess_members(
    members: pd.DataFrame,
    clean_age: bool = True,
    encode_gender: bool = True
) -> pd.DataFrame:
    """
    Complete preprocessing pipeline for members dataset.
    
    Args:
        members: Raw members DataFrame
        clean_age: Whether to clean age outliers
        encode_gender: Whether to encode gender column
    
    Returns:
        pd.DataFrame: Preprocessed members data
    """
    print("\n" + "="*60)
    print("📋 Preprocessing Members Dataset")
    print("="*60)
    
    df = members.copy()
    original_mem = df.memory_usage(deep=True).sum() / 1024**2
    print(f"\nInitial shape: {df.shape}")
    print(f"Initial memory: {original_mem:.2f} MB")
    
    # Step 1: Clean age outliers
    if clean_age and 'bd' in df.columns:
        df = clean_age_outliers(df, column='bd', min_age=0, max_age=87, fill_value=-1)
    
    # Step 2: Handle missing values
    df = handle_missing_values(df)
    
    # Step 3: Convert registration date
    if 'registration_init_time' in df.columns:
        df = convert_date_columns(df, ['registration_init_time'])
    
    # Step 4: Encode gender
    if encode_gender and 'gender' in df.columns:
        df['gender'] = df['gender'].fillna('unknown')
        gender_map = {'male': 0, 'female': 1, 'unknown': 2}
        df['gender_encoded'] = df['gender'].map(gender_map)
        print(f"    gender: encoded to {gender_map}")
    
    # Step 5: Optimize memory
    df = optimize_memory(df)
    
    print(f"\n✅ Members preprocessing complete!")
    print(f"   Final shape: {df.shape}")
    
    return df


def preprocess_transactions(
    transactions: pd.DataFrame,
    remove_dups: bool = True
) -> pd.DataFrame:
    """
    Complete preprocessing pipeline for transactions dataset.
    
    Args:
        transactions: Raw transactions DataFrame
        remove_dups: Whether to remove duplicates
    
    Returns:
        pd.DataFrame: Preprocessed transactions data
    """
    print("\n" + "="*60)
    print("📋 Preprocessing Transactions Dataset")
    print("="*60)
    
    df = transactions.copy()
    print(f"\nInitial shape: {df.shape}")
    
    # Step 1: Remove duplicates
    if remove_dups:
        df, _ = remove_duplicates(df, subset=['msno', 'transaction_date'], keep='last')
    
    # Step 2: Handle missing values
    df = handle_missing_values(df)
    
    # Step 3: Convert date columns
    date_cols = ['transaction_date', 'membership_expire_date']
    existing_date_cols = [c for c in date_cols if c in df.columns]
    if existing_date_cols:
        df = convert_date_columns(df, existing_date_cols)
    
    # Step 4: Optimize memory
    df = optimize_memory(df)
    
    print(f"\n✅ Transactions preprocessing complete!")
    print(f"   Final shape: {df.shape}")
    
    return df


def preprocess_user_logs(
    user_logs: pd.DataFrame,
    remove_dups: bool = True
) -> pd.DataFrame:
    """
    Complete preprocessing pipeline for user_logs dataset.
    
    Args:
        user_logs: Raw user_logs DataFrame
        remove_dups: Whether to remove duplicates
    
    Returns:
        pd.DataFrame: Preprocessed user_logs data
    """
    print("\n" + "="*60)
    print("📋 Preprocessing User Logs Dataset")
    print("="*60)
    
    df = user_logs.copy()
    print(f"\nInitial shape: {df.shape}")
    
    # Step 1: Remove duplicates
    if remove_dups:
        df, _ = remove_duplicates(df, subset=['msno', 'date'], keep='last')
    
    # Step 2: Convert date
    if 'date' in df.columns:
        df = convert_date_columns(df, ['date'])
    
    # Step 3: Handle missing values in numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        df[col] = df[col].fillna(0)
    
    # Step 4: Optimize memory
    df = optimize_memory(df)
    
    print(f"\n✅ User Logs preprocessing complete!")
    print(f"   Final shape: {df.shape}")
    
    return df


if __name__ == "__main__":
    # Example usage
    print("Preprocessing Utilities - Example Usage")
    print("=" * 50)
    
    print("""
    from src.preprocessing import preprocess_members, preprocess_transactions
    
    # Preprocess members
    members_clean = preprocess_members(members)
    
    # Preprocess transactions
    transactions_clean = preprocess_transactions(transactions)
    
    # Custom preprocessing
    from src.preprocessing import (
        clean_age_outliers,
        handle_missing_values,
        convert_date_columns,
        encode_categorical
    )
    
    df = clean_age_outliers(df, column='bd', min_age=0, max_age=87)
    df = handle_missing_values(df, strategy={'gender': 'unknown', 'bd': -1})
    df = convert_date_columns(df, ['transaction_date'])
    df, enc_map = encode_categorical(df, ['city'], method='label')
    """)
