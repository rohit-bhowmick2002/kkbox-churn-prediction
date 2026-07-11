"""
Feature Engineering for KKBox Churn Prediction Challenge
========================================================
Creates aggregated features from transactions, user logs, and members data.
"""

import pandas as pd
import numpy as np
from typing import Optional, List
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


def create_transaction_features(
    transactions: pd.DataFrame,
    reference_date: Optional[datetime] = None
) -> pd.DataFrame:
    """
    Create aggregated transaction features per user (msno).
    
    Features created:
    - num_transactions: Total number of transactions
    - total_revenue: Sum of actual_amount_paid
    - avg_plan_price: Average plan_list_price
    - avg_actual_amount: Average actual_amount_paid
    - num_cancels: Sum of is_cancel
    - num_auto_renew: Sum of is_auto_renew
    - is_auto_renew_flag: Whether user ever enabled auto-renew
    - is_cancel_flag: Whether user ever cancelled
    - payment_method_mode: Most frequent payment method
    - price_per_day: Average price per day of subscription
    - days_since_first_transaction: Days from first transaction to reference
    - days_since_last_transaction: Days from last transaction to reference
    - transaction_recency: Days since last transaction
    - avg_payment_plan_days: Average subscription length
    
    Args:
        transactions: Preprocessed transactions DataFrame
        reference_date: Reference date for recency calculations (default: today)
    
    Returns:
        pd.DataFrame: User-level transaction features
    """
    if reference_date is None:
        reference_date = pd.Timestamp('2017-03-31')  # Common reference for this dataset
    
    print("\n  Creating transaction features...")
    print("-" * 50)
    
    # Ensure date columns are datetime
    transactions['transaction_date'] = pd.to_datetime(transactions['transaction_date'])
    transactions['membership_expire_date'] = pd.to_datetime(transactions['membership_expire_date'])
    
    # Basic aggregations
    agg_funcs = {
        'transaction_date': ['count', 'min', 'max'],
        'actual_amount_paid': ['sum', 'mean', 'std', 'min', 'max'],
        'plan_list_price': ['mean', 'std'],
        'payment_plan_days': ['mean', 'sum', 'min', 'max'],
        'is_auto_renew': ['sum', 'mean'],
        'is_cancel': ['sum', 'max'],
        'payment_method_id': ['nunique', lambda x: x.mode()[0] if len(x.mode()) > 0 else -1],
        'membership_expire_date': ['max']
    }
    
    # Rename aggregation functions
    transactions_agg = transactions.groupby('msno').agg(agg_funcs)
    transactions_agg.columns = ['_'.join(col).strip() for col in transactions_agg.columns.values]
    transactions_agg = transactions_agg.reset_index()
    
    # Rename columns for clarity
    transactions_agg = transactions_agg.rename(columns={
        'transaction_date_count': 'num_transactions',
        'transaction_date_min': 'first_transaction_date',
        'transaction_date_max': 'last_transaction_date',
        'actual_amount_paid_sum': 'total_revenue',
        'actual_amount_paid_mean': 'avg_actual_amount',
        'actual_amount_paid_std': 'std_actual_amount',
        'actual_amount_paid_min': 'min_actual_amount',
        'actual_amount_paid_max': 'max_actual_amount',
        'plan_list_price_mean': 'avg_plan_price',
        'plan_list_price_std': 'std_plan_price',
        'payment_plan_days_mean': 'avg_payment_plan_days',
        'payment_plan_days_sum': 'total_payment_days',
        'payment_plan_days_min': 'min_payment_plan_days',
        'payment_plan_days_max': 'max_payment_plan_days',
        'is_auto_renew_sum': 'num_auto_renew',
        'is_auto_renew_mean': 'pct_auto_renew',
        'is_cancel_sum': 'num_cancels',
        'is_cancel_max': 'is_cancel_flag',
        'payment_method_id_nunique': 'num_payment_methods',
        'payment_method_id_<lambda>': 'payment_method_mode',
        'membership_expire_date_max': 'membership_expire_date'
    })
    
    # Calculate recency features
    transactions_agg['days_since_first_transaction'] = (
        reference_date - transactions_agg['first_transaction_date']
    ).dt.days
    transactions_agg['days_since_last_transaction'] = (
        reference_date - transactions_agg['last_transaction_date']
    ).dt.days
    transactions_agg['transaction_recency'] = transactions_agg['days_since_last_transaction']
    
    # Tenure (days between first and last transaction)
    transactions_agg['transaction_tenure_days'] = (
        transactions_agg['last_transaction_date'] - transactions_agg['first_transaction_date']
    ).dt.days
    
    # Price per day
    transactions_agg['price_per_day'] = np.where(
        transactions_agg['total_payment_days'] > 0,
        transactions_agg['total_revenue'] / transactions_agg['total_payment_days'],
        0
    )
    
    # Auto-renew flag (binary)
    transactions_agg['is_auto_renew_flag'] = (transactions_agg['num_auto_renew'] > 0).astype('int8')
    
    # Transaction frequency
    transactions_agg['transaction_frequency'] = np.where(
        transactions_agg['transaction_tenure_days'] > 0,
        transactions_agg['num_transactions'] / (transactions_agg['transaction_tenure_days'] / 30),
        transactions_agg['num_transactions']
    )
    
    # Revenue per transaction
    transactions_agg['revenue_per_transaction'] = np.where(
        transactions_agg['num_transactions'] > 0,
        transactions_agg['total_revenue'] / transactions_agg['num_transactions'],
        0
    )
    
    # Drop datetime columns (not needed for modeling)
    transactions_agg = transactions_agg.drop([
        'first_transaction_date', 'last_transaction_date', 'membership_expire_date'
    ], axis=1)
    
    # Convert to appropriate dtypes
    for col in transactions_agg.columns:
        if col != 'msno' and transactions_agg[col].dtype == 'float64':
            transactions_agg[col] = transactions_agg[col].astype('float32')
        elif col != 'msno' and transactions_agg[col].dtype == 'int64':
            transactions_agg[col] = transactions_agg[col].astype('int32')
    
    print(f"    Created {len(transactions_agg.columns) - 1} transaction features")
    print(f"    Users with transactions: {len(transactions_agg):,}")
    
    return transactions_agg


def create_user_log_features(
    user_logs: pd.DataFrame,
    reference_date: Optional[datetime] = None
) -> pd.DataFrame:
    """
    Create aggregated user log features per user (msno).
    
    Features created:
    - num_logs: Total number of log entries
    - mean_total_secs: Average listening time per day
    - max_total_secs: Maximum listening time in a day
    - mean_num_unq: Average unique songs per day
    - total_songs_*: Aggregations for each play completion level
    - total_songs: Total songs listened
    - completion_rate: Ratio of fully played songs
    - avg_min_per_song: Average minutes per song
    - is_weekend_activity_ratio: Ratio of weekend activity
    
    Args:
        user_logs: Preprocessed user_logs DataFrame
        reference_date: Reference date for recency calculations
    
    Returns:
        pd.DataFrame: User-level user log features
    """
    if reference_date is None:
        reference_date = pd.Timestamp('2017-03-31')
    
    print("\n  Creating user log features...")
    print("-" * 50)
    
    # Ensure date column is datetime
    user_logs['date'] = pd.to_datetime(user_logs['date'])
    
    # Total songs listened
    song_cols = ['num_25', 'num_50', 'num_75', 'num_985', 'num_100']
    user_logs['total_songs'] = user_logs[song_cols].sum(axis=1)
    
    # Aggregate per user
    agg_funcs = {
        'date': ['count', 'min', 'max'],
        'total_secs': ['sum', 'mean', 'std', 'max'],
        'num_unq': ['sum', 'mean', 'std'],
        'num_25': ['sum', 'mean'],
        'num_50': ['sum', 'mean'],
        'num_75': ['sum', 'mean'],
        'num_985': ['sum', 'mean'],
        'num_100': ['sum', 'mean'],
        'total_songs': ['sum', 'mean']
    }
    
    logs_agg = user_logs.groupby('msno').agg(agg_funcs)
    logs_agg.columns = ['_'.join(col).strip() for col in logs_agg.columns.values]
    logs_agg = logs_agg.reset_index()
    
    # Rename columns
    logs_agg = logs_agg.rename(columns={
        'date_count': 'num_logs',
        'date_min': 'first_log_date',
        'date_max': 'last_log_date',
        'total_secs_sum': 'total_listening_secs',
        'total_secs_mean': 'mean_listening_secs',
        'total_secs_std': 'std_listening_secs',
        'total_secs_max': 'max_listening_secs',
        'num_unq_sum': 'total_unique_songs',
        'num_unq_mean': 'mean_unique_songs',
        'num_unq_std': 'std_unique_songs',
        'total_songs_sum': 'total_songs_played',
        'total_songs_mean': 'mean_songs_per_day',
        'num_25_sum': 'total_num_25',
        'num_25_mean': 'mean_num_25',
        'num_50_sum': 'total_num_50',
        'num_50_mean': 'mean_num_50',
        'num_75_sum': 'total_num_75',
        'num_75_mean': 'mean_num_75',
        'num_985_sum': 'total_num_985',
        'num_985_mean': 'mean_num_985',
        'num_100_sum': 'total_num_100',
        'num_100_mean': 'mean_num_100'
    })
    
    # Recency features
    logs_agg['days_since_first_log'] = (reference_date - logs_agg['first_log_date']).dt.days
    logs_agg['days_since_last_log'] = (reference_date - logs_agg['last_log_date']).dt.days
    logs_agg['log_recency'] = logs_agg['days_since_last_log']
    
    # Activity span
    logs_agg['log_activity_span'] = (logs_agg['last_log_date'] - logs_agg['first_log_date']).dt.days
    
    # Completion rate (fully played songs / total songs)
    logs_agg['completion_rate'] = np.where(
        logs_agg['total_songs_played'] > 0,
        logs_agg['total_num_100'] / logs_agg['total_songs_played'],
        0
    )
    
    # Average minutes per song
    logs_agg['avg_min_per_song'] = np.where(
        logs_agg['total_songs_played'] > 0,
        (logs_agg['total_listening_secs'] / 60) / logs_agg['total_songs_played'],
        0
    )
    
    # Average unique song ratio
    logs_agg['unique_song_ratio'] = np.where(
        logs_agg['total_songs_played'] > 0,
        logs_agg['total_unique_songs'] / logs_agg['total_songs_played'],
        0
    )
    
    # Drop datetime columns
    logs_agg = logs_agg.drop(['first_log_date', 'last_log_date'], axis=1)
    
    # Convert dtypes
    for col in logs_agg.columns:
        if col != 'msno' and logs_agg[col].dtype == 'float64':
            logs_agg[col] = logs_agg[col].astype('float32')
        elif col != 'msno' and logs_agg[col].dtype == 'int64':
            logs_agg[col] = logs_agg[col].astype('int32')
    
    print(f"    Created {len(logs_agg.columns) - 1} user log features")
    print(f"    Users with logs: {len(logs_agg):,}")
    
    return logs_agg


def create_temporal_features(
    members: pd.DataFrame,
    reference_date: Optional[datetime] = None
) -> pd.DataFrame:
    """
    Create temporal features from registration dates.
    
    Args:
        members: Preprocessed members DataFrame with registration_init_time
        reference_date: Reference date for tenure calculation
    
    Returns:
        pd.DataFrame: Members with temporal features
    """
    if reference_date is None:
        reference_date = pd.Timestamp('2017-03-31')
    
    print("\n  Creating temporal features...")
    print("-" * 50)
    
    df = members.copy()
    
    # Ensure date column is datetime
    if df['registration_init_time'].dtype != 'datetime64[ns]':
        df['registration_init_time'] = pd.to_datetime(df['registration_init_time'])
    
    # Tenure in days
    df['tenure_days'] = (reference_date - df['registration_init_time']).dt.days
    df['tenure_months'] = df['tenure_days'] / 30
    df['tenure_years'] = df['tenure_days'] / 365
    
    # Registration temporal features
    df['registration_month'] = df['registration_init_time'].dt.month
    df['registration_day'] = df['registration_init_time'].dt.day
    df['registration_dayofweek'] = df['registration_init_time'].dt.dayofweek
    df['registration_quarter'] = df['registration_init_time'].dt.quarter
    df['registration_year'] = df['registration_init_time'].dt.year
    df['registration_is_weekend'] = (df['registration_dayofweek'] >= 5).astype('int8')
    
    # Tenure groups
    df['tenure_group'] = pd.cut(
        df['tenure_days'],
        bins=[-1, 30, 90, 180, 365, 730, float('inf')],
        labels=['0-30d', '31-90d', '91-180d', '181-365d', '1-2y', '2y+']
    )
    
    # Binary flags
    df['is_new_customer'] = (df['tenure_days'] <= 30).astype('int8')
    df['is_long_term_customer'] = (df['tenure_days'] > 365).astype('int8')
    df['is_2year_customer'] = ((df['tenure_days'] > 700) & (df['tenure_days'] <= 760)).astype('int8')
    
    # Drop original date column
    df = df.drop('registration_init_time', axis=1)
    
    # Convert dtypes
    for col in df.columns:
        if col != 'msno' and df[col].dtype == 'float64':
            df[col] = df[col].astype('float32')
        elif col != 'msno' and df[col].dtype == 'int64':
            df[col] = df[col].astype('int32')
    
    print(f"    Created {len([c for c in df.columns if c not in members.columns])} temporal features")
    
    return df


def create_member_features(members: pd.DataFrame) -> pd.DataFrame:
    """
    Create additional member-based features.
    
    Args:
        members: Preprocessed members DataFrame
    
    Returns:
        pd.DataFrame: Members with additional features
    """
    print("\n  Creating member features...")
    print("-" * 50)
    
    df = members.copy()
    
    # City-based flags
    df['is_city_1'] = (df['city'] == 1).astype('int8')  # City 1 is most common
    df['is_city_13'] = (df['city'] == 13).astype('int8')  # Second most common
    
    # Age-based flags
    df['is_age_valid'] = (df['bd'] > 0).astype('int8')
    df['is_age_20_24'] = ((df['bd'] >= 20) & (df['bd'] <= 24)).astype('int8')
    df['is_age_25_34'] = ((df['bd'] >= 25) & (df['bd'] <= 34)).astype('int8')
    df['is_age_35_plus'] = (df['bd'] >= 35).astype('int8')
    
    # Age groups
    df['age_group'] = pd.cut(
        df['bd'],
        bins=[-2, 0, 17, 24, 34, 44, 54, 100],
        labels=['invalid', '0-17', '18-24', '25-34', '35-44', '45-54', '55+']
    )
    
    # Registration method flags
    df['registered_via_9'] = (df['registered_via'] == 9).astype('int8')
    df['registered_via_4'] = (df['registered_via'] == 4).astype('int8')
    df['registered_via_16'] = (df['registered_via'] == 16).astype('int8')
    
    print(f"    Created {len([c for c in df.columns if c not in members.columns])} member features")
    
    return df


def create_final_features(
    members: pd.DataFrame,
    transactions: pd.DataFrame,
    user_logs: pd.DataFrame,
    train: pd.DataFrame,
    reference_date: Optional[datetime] = None
) -> tuple:
    """
    Complete feature engineering pipeline - creates all features and merges.
    
    Args:
        members: Preprocessed members DataFrame
        transactions: Preprocessed transactions DataFrame
        user_logs: Preprocessed user_logs DataFrame
        train: Training data with labels
        reference_date: Reference date for recency calculations
    
    Returns:
        Tuple: (feature DataFrame, feature names list)
    """
    print("\n" + "="*60)
    print("🔧 Creating Final Features")
    print("="*60)
    
    if reference_date is None:
        reference_date = pd.Timestamp('2017-03-31')
    
    # Step 1: Create transaction features
    print("\n[1/4] Processing transaction features...")
    trans_features = create_transaction_features(transactions, reference_date)
    
    # Step 2: Create user log features
    print("\n[2/4] Processing user log features...")
    log_features = create_user_log_features(user_logs, reference_date)
    
    # Step 3: Create temporal features
    print("\n[3/4] Processing temporal features...")
    members_temporal = create_temporal_features(members, reference_date)
    members_features = create_member_features(members_temporal)
    
    # Step 4: Merge all features
    print("\n[4/4] Merging all features...")
    
    # Start with train (contains msno and is_churn)
    df = train.copy()
    print(f"    Starting with train: {len(df):,} users")
    
    # Merge with members features
    df = df.merge(members_features, on='msno', how='left')
    print(f"    After merging members: {len(df):,} users, {df.shape[1]} columns")
    
    # Merge with transaction features
    df = df.merge(trans_features, on='msno', how='left')
    print(f"    After merging transactions: {len(df):,} users, {df.shape[1]} columns")
    
    # Merge with user log features
    df = df.merge(log_features, on='msno', how='left')
    print(f"    After merging user logs: {len(df):,} users, {df.shape[1]} columns")
    
    # Fill missing values for users without transactions/logs
    df = df.fillna(0)
    
    # Handle categorical columns
    if 'tenure_group' in df.columns:
        df['tenure_group'] = df['tenure_group'].astype(str)
    if 'age_group' in df.columns:
        df['age_group'] = df['age_group'].astype(str)
    
    # Get feature names (exclude msno and target)
    feature_cols = [c for c in df.columns if c not in ['msno', 'is_churn']]
    
    print(f"\n✅ Feature Engineering Complete!")
    print(f"   Total users: {len(df):,}")
    print(f"   Total features: {len(feature_cols)}")
    print(f"   Target distribution: {df['is_churn'].value_counts().to_dict()}")
    
    return df, feature_cols


if __name__ == "__main__":
    print("Feature Engineering - Example Usage")
    print("=" * 50)
    
    print("""
    from src.feature_engineering import create_final_features
    
    # Create all features
    df, feature_cols = create_final_features(
        members=members_clean,
        transactions=transactions_clean,
        user_logs=user_logs_clean,
        train=train,
        reference_date=pd.Timestamp('2017-03-31')
    )
    
    # Separate features and target
    X = df[feature_cols]
    y = df['is_churn']
    
    # For transaction-only features
    from src.feature_engineering import create_transaction_features
    
    trans_features = create_transaction_features(transactions)
    """)
