"""
Exploratory Data Analysis (EDA) for KKBox Churn Prediction
==========================================================
Comprehensive EDA with visualizations and insights.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

import os
from typing import Optional, List, Dict, Tuple


# Set style for all plots
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


def plot_target_distribution(
    train: pd.DataFrame,
    target_col: str = 'is_churn',
    save_path: Optional[str] = None,
    show: bool = True
) -> Dict[str, float]:
    """
    Plot target variable (churn) distribution.
    
    Args:
        train: Training DataFrame
        target_col: Name of target column
        save_path: Path to save figure
        show: Whether to display plot
    
    Returns:
        Dict: Distribution statistics
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Count plot
    churn_counts = train[target_col].value_counts()
    colors = ['#2ecc71', '#e74c3c']
    
    axes[0].bar(['Not Churn (0)', 'Churn (1)'], churn_counts.values, color=colors)
    axes[0].set_title('Churn Distribution (Count)', fontsize=14)
    axes[0].set_ylabel('Count', fontsize=12)
    for i, v in enumerate(churn_counts.values):
        axes[0].text(i, v + 5000, f'{v:,}\n({v/len(train)*100:.1f}%)', 
                    ha='center', fontsize=10)
    
    # Pie chart
    axes[1].pie(churn_counts.values, labels=['Not Churn', 'Churn'],
               autopct='%1.1f%%', colors=colors, explode=[0, 0.1],
               shadow=True, startangle=90)
    axes[1].set_title('Churn Distribution (Percentage)', fontsize=14)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved to: {save_path}")
    
    if show:
        plt.show()
    
    plt.close()
    
    stats = {
        'total': len(train),
        'not_churn': churn_counts.get(0, 0),
        'churn': churn_counts.get(1, 0),
        'churn_rate': churn_counts.get(1, 0) / len(train) * 100
    }
    
    return stats


def plot_age_distribution(
    members: pd.DataFrame,
    column: str = 'bd',
    save_path: Optional[str] = None,
    show: bool = True
) -> None:
    """
    Plot age distribution with outliers highlighted.
    
    Args:
        members: Members DataFrame
        column: Age column name
        save_path: Path to save figure
        show: Whether to display plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Distribution with outliers
    axes[0].hist(members[column], bins=100, edgecolor='black', alpha=0.7, color='steelblue')
    axes[0].set_title('Age Distribution (Raw)', fontsize=14)
    axes[0].set_xlabel('Age (bd)', fontsize=12)
    axes[0].set_ylabel('Count', fontsize=12)
    axes[0].axvline(x=0, color='red', linestyle='--', label='Valid range start')
    axes[0].axvline(x=87, color='red', linestyle='--', label='Valid range end (99th pctl)')
    axes[0].legend()
    
    # Box plot to show outliers
    axes[1].boxplot(members[column].dropna(), vert=True)
    axes[1].set_title('Age Box Plot (Outliers Visible)', fontsize=14)
    axes[1].set_ylabel('Age', fontsize=12)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved to: {save_path}")
    
    if show:
        plt.show()
    
    plt.close()
    
    # Print outlier statistics
    outliers = members[(members[column] < 0) | (members[column] > 87)][column]
    print(f"\n  Age Statistics:")
    print(f"    Valid range: 0-87 (99th percentile)")
    print(f"    Outliers: {len(outliers):,} ({len(outliers)/len(members)*100:.1f}%)")
    print(f"    Min: {members[column].min()}, Max: {members[column].max()}")


def plot_gender_distribution(
    members: pd.DataFrame,
    save_path: Optional[str] = None,
    show: bool = True
) -> Dict[str, int]:
    """
    Plot gender distribution.
    
    Args:
        members: Members DataFrame
        save_path: Path to save figure
        show: Whether to display plot
    
    Returns:
        Dict: Gender counts
    """
    gender_counts = members['gender'].fillna('missing').value_counts()
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Bar plot
    colors = ['#3498db', '#e74c3c', '#95a5a6']
    axes[0].bar(gender_counts.index, gender_counts.values, color=colors[:len(gender_counts)])
    axes[0].set_title('Gender Distribution', fontsize=14)
    axes[0].set_ylabel('Count', fontsize=12)
    for i, v in enumerate(gender_counts.values):
        axes[0].text(i, v + 50000, f'{v:,}\n({v/len(members)*100:.1f}%)', 
                    ha='center', fontsize=10)
    
    # Pie chart
    axes[1].pie(gender_counts.values, labels=gender_counts.index,
               autopct='%1.1f%%', colors=colors[:len(gender_counts)],
               shadow=True, startangle=90)
    axes[1].set_title('Gender Distribution (Percentage)', fontsize=14)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved to: {save_path}")
    
    if show:
        plt.show()
    
    plt.close()
    
    return gender_counts.to_dict()


def plot_city_distribution(
    members: pd.DataFrame,
    train: Optional[pd.DataFrame] = None,
    save_path: Optional[str] = None,
    show: bool = True
) -> None:
    """
    Plot city distribution with optional churn rate overlay.
    
    Args:
        members: Members DataFrame
        train: Optional training DataFrame with churn labels
        save_path: Path to save figure
        show: Whether to display plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    
    # City distribution
    city_counts = members['city'].value_counts().sort_index()
    axes[0].bar(city_counts.index.astype(str), city_counts.values, color='steelblue')
    axes[0].set_title('Users by City', fontsize=14)
    axes[0].set_xlabel('City Code', fontsize=12)
    axes[0].set_ylabel('Count', fontsize=12)
    axes[0].tick_params(axis='x', rotation=45)
    
    # Churn rate by city (if train provided)
    if train is not None:
        merged = members[['msno', 'city']].merge(train, on='msno')
        city_churn = merged.groupby('city')['is_churn'].mean() * 100
        city_churn = city_churn.sort_index()
        
        axes[1].bar(city_churn.index.astype(str), city_churn.values, color='coral')
        axes[1].set_title('Churn Rate by City (%)', fontsize=14)
        axes[1].set_xlabel('City Code', fontsize=12)
        axes[1].set_ylabel('Churn Rate (%)', fontsize=12)
        axes[1].axhline(y=merged['is_churn'].mean()*100, color='red', 
                       linestyle='--', label='Overall avg')
        axes[1].legend()
        axes[1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved to: {save_path}")
    
    if show:
        plt.show()
    
    plt.close()


def plot_churn_by_tenure(
    members: pd.DataFrame,
    train: pd.DataFrame,
    save_path: Optional[str] = None,
    show: bool = True
) -> None:
    """
    Plot churn rate by customer tenure.
    
    Args:
        members: Members DataFrame
        train: Training DataFrame with churn labels
        save_path: Path to save figure
        show: Whether to display plot
    """
    # Merge and calculate tenure
    merged = members[['msno', 'registration_init_time']].merge(train, on='msno')
    merged['registration_init_time'] = pd.to_datetime(merged['registration_init_time'])
    
    reference_date = pd.Timestamp('2017-03-31')
    merged['tenure_days'] = (reference_date - merged['registration_init_time']).dt.days
    
    # Create tenure groups
    merged['tenure_group'] = pd.cut(
        merged['tenure_days'],
        bins=[-1, 30, 90, 180, 365, 730, float('inf')],
        labels=['0-30d', '31-90d', '91-180d', '181-365d', '1-2y', '2y+']
    )
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    
    # Customer count by tenure
    tenure_counts = merged['tenure_group'].value_counts().sort_index()
    axes[0].bar(tenure_counts.index.astype(str), tenure_counts.values, color='steelblue')
    axes[0].set_title('Customer Count by Tenure', fontsize=14)
    axes[0].set_xlabel('Tenure Group', fontsize=12)
    axes[0].set_ylabel('Count', fontsize=12)
    for i, v in enumerate(tenure_counts.values):
        axes[0].text(i, v + 2000, f'{v:,}', ha='center', fontsize=9)
    
    # Churn rate by tenure
    churn_by_tenure = merged.groupby('tenure_group')['is_churn'].mean() * 100
    churn_by_tenure = churn_by_tenure.sort_index()
    
    colors = ['#e74c3c' if x > merged['is_churn'].mean()*100 else '#2ecc71' 
              for x in churn_by_tenure.values]
    
    axes[1].bar(churn_by_tenure.index.astype(str), churn_by_tenure.values, color=colors)
    axes[1].set_title('Churn Rate by Tenure (%)', fontsize=14)
    axes[1].set_xlabel('Tenure Group', fontsize=12)
    axes[1].set_ylabel('Churn Rate (%)', fontsize=12)
    axes[1].axhline(y=merged['is_churn'].mean()*100, color='red', 
                   linestyle='--', label='Overall avg')
    axes[1].legend()
    for i, v in enumerate(churn_by_tenure.values):
        axes[1].text(i, v + 0.2, f'{v:.1f}%', ha='center', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved to: {save_path}")
    
    if show:
        plt.show()
    
    plt.close()
    
    # Print insights
    print("\n  Tenure Insights:")
    highest_churn_tenure = churn_by_tenure.idxmax()
    lowest_churn_tenure = churn_by_tenure.idxmin()
    print(f"    Highest churn: {highest_churn_tenure} ({churn_by_tenure.max():.1f}%)")
    print(f"    Lowest churn: {lowest_churn_tenure} ({churn_by_tenure.min():.1f}%)")


def plot_registration_method(
    members: pd.DataFrame,
    train: Optional[pd.DataFrame] = None,
    save_path: Optional[str] = None,
    show: bool = True
) -> None:
    """
    Plot registration method distribution and churn impact.
    
    Args:
        members: Members DataFrame
        train: Optional training DataFrame with churn labels
        save_path: Path to save figure
        show: Whether to display plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    
    # Registration method distribution
    reg_counts = members['registered_via'].value_counts().sort_index()
    axes[0].bar(reg_counts.index.astype(str), reg_counts.values, color='steelblue')
    axes[0].set_title('Registration Method Distribution', fontsize=14)
    axes[0].set_xlabel('Registered Via', fontsize=12)
    axes[0].set_ylabel('Count', fontsize=12)
    axes[0].tick_params(axis='x', rotation=0)
    
    # Churn rate by registration method
    if train is not None:
        merged = members[['msno', 'registered_via']].merge(train, on='msno')
        churn_by_reg = merged.groupby('registered_via')['is_churn'].mean() * 100
        churn_by_reg = churn_by_reg.sort_index()
        
        axes[1].bar(churn_by_reg.index.astype(str), churn_by_reg.values, color='coral')
        axes[1].set_title('Churn Rate by Registration Method (%)', fontsize=14)
        axes[1].set_xlabel('Registered Via', fontsize=12)
        axes[1].set_ylabel('Churn Rate (%)', fontsize=12)
        axes[1].axhline(y=merged['is_churn'].mean()*100, color='red', 
                       linestyle='--', label='Overall avg')
        axes[1].legend()
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved to: {save_path}")
    
    if show:
        plt.show()
    
    plt.close()


def plot_transaction_analysis(
    transactions: pd.DataFrame,
    train: Optional[pd.DataFrame] = None,
    save_path: Optional[str] = None,
    show: bool = True
) -> None:
    """
    Plot transaction analysis - amount distribution and trends.
    
    Args:
        transactions: Transactions DataFrame
        train: Optional training DataFrame with churn labels
        save_path: Path to save figure
        show: Whether to display plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Transaction amount distribution
    axes[0, 0].hist(transactions['actual_amount_paid'], bins=50, 
                    edgecolor='black', alpha=0.7, color='steelblue')
    axes[0, 0].set_title('Transaction Amount Distribution', fontsize=14)
    axes[0, 0].set_xlabel('Actual Amount Paid', fontsize=12)
    axes[0, 0].set_ylabel('Frequency', fontsize=12)
    axes[0, 0].axvline(x=transactions['actual_amount_paid'].median(), 
                       color='red', linestyle='--', 
                       label=f"Median: {transactions['actual_amount_paid'].median():.0f}")
    axes[0, 0].legend()
    
    # Transaction amount by churn (if train provided)
    if train is not None:
        merged = transactions[['msno', 'actual_amount_paid']].merge(train, on='msno')
        churn_avg = merged[merged['is_churn']==1]['actual_amount_paid'].mean()
        no_churn_avg = merged[merged['is_churn']==0]['actual_amount_paid'].mean()
        
        axes[0, 1].bar(['Not Churn', 'Churn'], [no_churn_avg, churn_avg], 
                      color=['#2ecc71', '#e74c3c'])
        axes[0, 1].set_title('Average Transaction Amount by Churn', fontsize=14)
        axes[0, 1].set_ylabel('Average Amount', fontsize=12)
        for i, v in enumerate([no_churn_avg, churn_avg]):
            axes[0, 1].text(i, v + 1, f'{v:.1f}', ha='center', fontsize=11)
    
    # Auto-renew distribution
    auto_renew_counts = transactions.groupby('msno')['is_auto_renew'].max().value_counts()
    colors = ['#2ecc71', '#e74c3c']
    axes[1, 0].pie(auto_renew_counts.sort_index().values, 
                  labels=['Auto-Renew OFF', 'Auto-Renew ON'],
                  autopct='%1.1f%%', colors=colors, shadow=True)
    axes[1, 0].set_title('Auto-Renew Status Distribution', fontsize=14)
    
    # Churn by auto-renew
    if train is not None:
        merged = transactions[['msno', 'is_auto_renew']].merge(train, on='msno')
        merged['has_auto_renew'] = merged.groupby('msno')['is_auto_renew'].transform('max')
        merged_unique = merged.drop_duplicates('msno')
        
        churn_by_auto = merged_unique.groupby('has_auto_renew')['is_churn'].mean() * 100
        churn_by_auto = churn_by_auto.sort_index()
        
        colors = ['#e74c3c', '#2ecc71']
        axes[1, 1].bar(['Auto-Renew OFF', 'Auto-Renew ON'], 
                      churn_by_auto.values, color=colors)
        axes[1, 1].set_title('Churn Rate by Auto-Renew Status (%)', fontsize=14)
        axes[1, 1].set_ylabel('Churn Rate (%)', fontsize=12)
        axes[1, 1].axhline(y=merged_unique['is_churn'].mean()*100, 
                           color='red', linestyle='--', label='Overall avg')
        for i, v in enumerate(churn_by_auto.values):
            axes[1, 1].text(i, v + 0.3, f'{v:.1f}%', ha='center', fontsize=11)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved to: {save_path}")
    
    if show:
        plt.show()
    
    plt.close()


def plot_correlation_matrix(
    df: pd.DataFrame,
    numeric_cols: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    show: bool = True
) -> pd.DataFrame:
    """
    Plot correlation matrix heatmap.
    
    Args:
        df: DataFrame with numeric columns
        numeric_cols: List of columns to include (default: all numeric)
        save_path: Path to save figure
        show: Whether to display plot
    
    Returns:
        pd.DataFrame: Correlation matrix
    """
    if numeric_cols is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Limit columns for readability
    if len(numeric_cols) > 20:
        numeric_cols = numeric_cols[:20]
    
    corr_matrix = df[numeric_cols].corr()
    
    plt.figure(figsize=(14, 12))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f',
                cmap='coolwarm', center=0, square=True,
                linewidths=0.5, annot_kws={'size': 8})
    plt.title('Feature Correlation Matrix', fontsize=14)
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved to: {save_path}")
    
    if show:
        plt.show()
    
    plt.close()
    
    return corr_matrix


def plot_user_log_analysis(
    user_logs: pd.DataFrame,
    train: Optional[pd.DataFrame] = None,
    save_path: Optional[str] = None,
    show: bool = True
) -> None:
    """
    Plot user activity log analysis.
    
    Args:
        user_logs: User logs DataFrame
        train: Optional training DataFrame with churn labels
        save_path: Path to save figure
        show: Whether to display plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Total listening time distribution
    axes[0, 0].hist(user_logs['total_secs'].dropna() / 3600, bins=50, 
                    edgecolor='black', alpha=0.7, color='steelblue')
    axes[0, 0].set_title('Daily Listening Time Distribution (Hours)', fontsize=14)
    axes[0, 0].set_xlabel('Hours', fontsize=12)
    axes[0, 0].set_ylabel('Frequency', fontsize=12)
    
    # Songs completion breakdown
    song_cols = ['num_25', 'num_50', 'num_75', 'num_985', 'num_100']
    song_totals = user_logs[song_cols].sum()
    labels = ['<25%', '25-50%', '50-75%', '75-98.5%', '100%']
    colors = ['#ff6b6b', '#feca57', '#48dbfb', '#1dd1a1', '#5f27cd']
    
    axes[0, 1].pie(song_totals.values, labels=labels, autopct='%1.1f%%',
                  colors=colors, shadow=True, startangle=90)
    axes[0, 1].set_title('Songs by Completion Level', fontsize=14)
    
    # Unique songs distribution
    axes[1, 0].hist(user_logs['num_unq'], bins=50, edgecolor='black', 
                    alpha=0.7, color='coral')
    axes[1, 0].set_title('Unique Songs per Day Distribution', fontsize=14)
    axes[1, 0].set_xlabel('Number of Unique Songs', fontsize=12)
    axes[1, 0].set_ylabel('Frequency', fontsize=12)
    
    # Activity by churn status
    if train is not None:
        merged = user_logs[['msno', 'total_secs', 'num_unq']].merge(train, on='msno')
        activity_by_churn = merged.groupby('is_churn').agg({
            'total_secs': 'mean',
            'num_unq': 'mean'
        })
        
        x = np.arange(2)
        width = 0.35
        
        axes[1, 1].bar(x - width/2, activity_by_churn['total_secs'] / 3600, 
                      width, label='Avg Listening (hrs)', color='steelblue')
        axes[1, 1].bar(x + width/2, activity_by_churn['num_unq'], 
                      width, label='Avg Unique Songs', color='coral')
        axes[1, 1].set_title('Activity by Churn Status', fontsize=14)
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels(['Not Churn', 'Churn'])
        axes[1, 1].legend()
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved to: {save_path}")
    
    if show:
        plt.show()
    
    plt.close()


def generate_eda_report(
    members: pd.DataFrame,
    transactions: pd.DataFrame,
    user_logs: pd.DataFrame,
    train: pd.DataFrame,
    output_dir: str = 'images/eda'
) -> Dict[str, any]:
    """
    Generate comprehensive EDA report with all visualizations.
    
    Args:
        members: Members DataFrame
        transactions: Transactions DataFrame
        user_logs: User logs DataFrame
        train: Training DataFrame
        output_dir: Directory to save visualizations
    
    Returns:
        Dict: Summary statistics
    """
    print("\n" + "="*60)
    print("📊 Generating EDA Report")
    print("="*60)
    
    os.makedirs(output_dir, exist_ok=True)
    
    summary = {}
    
    # 1. Target Distribution
    print("\n[1/8] Plotting target distribution...")
    summary['target'] = plot_target_distribution(
        train, save_path=f'{output_dir}/target_distribution.png', show=False
    )
    
    # 2. Age Distribution
    print("[2/8] Plotting age distribution...")
    plot_age_distribution(
        members, save_path=f'{output_dir}/age_distribution.png', show=False
    )
    
    # 3. Gender Distribution
    print("[3/8] Plotting gender distribution...")
    summary['gender'] = plot_gender_distribution(
        members, save_path=f'{output_dir}/gender_distribution.png', show=False
    )
    
    # 4. City Distribution
    print("[4/8] Plotting city distribution...")
    plot_city_distribution(
        members, train, save_path=f'{output_dir}/city_distribution.png', show=False
    )
    
    # 5. Churn by Tenure
    print("[5/8] Plotting churn by tenure...")
    plot_churn_by_tenure(
        members, train, save_path=f'{output_dir}/churn_by_tenure.png', show=False
    )
    
    # 6. Registration Method
    print("[6/8] Plotting registration method...")
    plot_registration_method(
        members, train, save_path=f'{output_dir}/registration_method.png', show=False
    )
    
    # 7. Transaction Analysis
    print("[7/8] Plotting transaction analysis...")
    plot_transaction_analysis(
        transactions, train, save_path=f'{output_dir}/transaction_analysis.png', show=False
    )
    
    # 8. User Log Analysis
    print("[8/8] Plotting user log analysis...")
    plot_user_log_analysis(
        user_logs, train, save_path=f'{output_dir}/user_log_analysis.png', show=False
    )
    
    print("\n✅ EDA visualizations saved to:", output_dir)
    print(f"   Files: {len(os.listdir(output_dir))} images")
    
    return summary


if __name__ == "__main__":
    print("EDA Utilities - Example Usage")
    print("=" * 50)
    
    print("""
    from src.eda import (
        plot_target_distribution,
        plot_age_distribution,
        plot_gender_distribution,
        plot_city_distribution,
        plot_churn_by_tenure,
        plot_correlation_matrix,
        generate_eda_report
    )
    
    # Generate all EDA plots
    summary = generate_eda_report(
        members, transactions, user_logs, train,
        output_dir='images/eda'
    )
    
    # Individual plots
    plot_target_distribution(train)
    plot_age_distribution(members)
    plot_correlation_matrix(df, numeric_cols=feature_cols)
    """)
