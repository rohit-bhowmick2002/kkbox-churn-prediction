"""
Unit Tests for Feature Engineering Module
==========================================
Run with: pytest tests/test_feature_engineering.py -v
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.feature_engineering import (
    create_transaction_features,
    create_user_log_features,
    create_temporal_features,
    create_member_features
)


class TestCreateTransactionFeatures:
    """Test cases for create_transaction_features function."""
    
    @pytest.fixture
    def sample_transactions(self):
        """Create sample transactions data."""
        return pd.DataFrame({
            'msno': ['user1', 'user1', 'user2', 'user2', 'user3'],
            'actual_amount_paid': [100, 150, 200, 250, 300],
            'plan_list_price': [100, 150, 200, 250, 300],
            'payment_plan_days': [30, 30, 90, 90, 365],
            'is_auto_renew': [1, 1, 0, 1, 1],
            'is_cancel': [0, 1, 0, 0, 0],
            'payment_method_id': [1, 1, 2, 2, 3],
            'transaction_date': pd.to_datetime(['2017-01-01', '2017-02-01', 
                                                '2017-01-15', '2017-02-15',
                                                '2017-01-20']),
            'membership_expire_date': pd.to_datetime(['2017-02-01', '2017-03-01',
                                                       '2017-04-15', '2017-05-15',
                                                       '2018-01-20'])
        })
    
    def test_transaction_features_output_shape(self, sample_transactions):
        """Test that output has correct shape."""
        result = create_transaction_features(sample_transactions)
        
        # Should have one row per user
        assert len(result) == 3
        assert 'msno' in result.columns
    
    def test_transaction_features_aggregations(self, sample_transactions):
        """Test that aggregations are computed correctly."""
        result = create_transaction_features(sample_transactions)
        
        # Check user1 aggregations
        user1 = result[result['msno'] == 'user1'].iloc[0]
        
        assert user1['num_transactions'] == 2
        assert user1['total_revenue'] == 250  # 100 + 150
    
    def test_recency_features(self, sample_transactions):
        """Test that recency features are created."""
        result = create_transaction_features(sample_transactions)
        
        assert 'days_since_last_transaction' in result.columns
        assert 'days_since_first_transaction' in result.columns


class TestCreateUserLogFeatures:
    """Test cases for create_user_log_features function."""
    
    @pytest.fixture
    def sample_logs(self):
        """Create sample user logs data."""
        return pd.DataFrame({
            'msno': ['user1', 'user1', 'user2', 'user3'],
            'date': pd.to_datetime(['2017-01-01', '2017-01-15', 
                                   '2017-01-10', '2017-01-20']),
            'num_25': [10, 20, 30, 40],
            'num_50': [5, 10, 15, 20],
            'num_75': [3, 5, 8, 10],
            'num_985': [2, 3, 5, 6],
            'num_100': [1, 2, 3, 4],
            'num_unq': [21, 40, 61, 80],
            'total_secs': [3600, 7200, 10800, 14400]
        })
    
    def test_user_log_features_output(self, sample_logs):
        """Test that output has correct structure."""
        result = create_user_log_features(sample_logs)
        
        # Should have one row per user
        assert len(result) == 3
        assert 'msno' in result.columns
    
    def test_total_songs_calculation(self, sample_logs):
        """Test total songs aggregation."""
        result = create_user_log_features(sample_logs)
        
        # user1 should have num_25=10+20=30, num_50=5+10=15, etc.
        user1 = result[result['msno'] == 'user1'].iloc[0]
        
        assert user1['total_num_25'] == 30


class TestCreateTemporalFeatures:
    """Test cases for create_temporal_features function."""
    
    @pytest.fixture
    def sample_members(self):
        """Create sample members data."""
        return pd.DataFrame({
            'msno': ['user1', 'user2'],
            'registration_init_time': pd.to_datetime(['2017-01-01', '2016-06-15'])
        })
    
    def test_temporal_features_created(self, sample_members):
        """Test that temporal features are created."""
        result = create_temporal_features(sample_members)
        
        # Check expected columns exist
        expected_cols = ['tenure_days', 'tenure_months', 'registration_month', 
                        'registration_dayofweek', 'is_new_customer']
        
        for col in expected_cols:
            assert col in result.columns
    
    def test_tenure_calculation(self, sample_members):
        """Test tenure is calculated correctly."""
        result = create_temporal_features(sample_members)
        
        # user1 registered 2017-01-01, reference is 2017-03-31
        user1 = result[result['msno'] == 'user1'].iloc[0]
        
        # Should be approximately 89 days (Jan + Feb + 31 days of Mar)
        assert user1['tenure_days'] > 80
        assert user1['tenure_days'] < 100


class TestCreateMemberFeatures:
    """Test cases for create_member_features function."""
    
    @pytest.fixture
    def sample_members(self):
        """Create sample members data."""
        return pd.DataFrame({
            'msno': ['user1', 'user2', 'user3', 'user4'],
            'city': [1, 1, 13, 22],
            'bd': [22, 30, 45, 75]
        })
    
    def test_member_features_created(self, sample_members):
        """Test that member features are created."""
        result = create_member_features(sample_members)
        
        # Check city flags
        assert 'is_city_1' in result.columns
        assert 'is_city_13' in result.columns
        
        # Check age flags
        assert 'is_age_valid' in result.columns
        assert 'is_age_20_24' in result.columns
    
    def test_city_flags(self, sample_members):
        """Test city flags are correctly set."""
        result = create_member_features(sample_members)
        
        # user1 and user2 are in city 1
        assert result[result['msno'] == 'user1']['is_city_1'].values[0] == 1
        assert result[result['msno'] == 'user3']['is_city_1'].values[0] == 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
