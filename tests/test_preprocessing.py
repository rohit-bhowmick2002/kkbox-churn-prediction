"""
Unit Tests for Preprocessing Module
=====================================
Run with: pytest tests/test_preprocessing.py -v
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing import (
    clean_age_outliers,
    handle_missing_values,
    convert_date_columns,
    remove_duplicates,
    optimize_memory
)


class TestCleanAgeOutliers:
    """Test cases for clean_age_outliers function."""
    
    def test_clean_age_outliers_basic(self):
        """Test basic age outlier cleaning."""
        df = pd.DataFrame({'bd': [-5, 25, 30, 150, 50]})
        result = clean_age_outliers(df, column='bd', min_age=0, max_age=87, fill_value=-1)
        
        assert result['bd'].tolist() == [-1, 25, 30, -1, 50]
    
    def test_clean_age_outliers_no_change(self):
        """Test when no outliers exist."""
        df = pd.DataFrame({'bd': [25, 30, 50, 45, 35]})
        result = clean_age_outliers(df, column='bd', min_age=0, max_age=87, fill_value=-1)
        
        assert result['bd'].tolist() == [25, 30, 50, 45, 35]
    
    def test_clean_age_outliers_all_outliers(self):
        """Test when all values are outliers."""
        df = pd.DataFrame({'bd': [-10, -5, 100, 200, 500]})
        result = clean_age_outliers(df, column='bd', min_age=0, max_age=87, fill_value=-1)
        
        assert all(result['bd'] == -1)


class TestHandleMissingValues:
    """Test cases for handle_missing_values function."""
    
    def test_handle_missing_values_numeric(self):
        """Test handling missing numeric values."""
        df = pd.DataFrame({
            'col1': [1, 2, np.nan, 4],
            'col2': ['a', np.nan, 'c', 'd']
        })
        result = handle_missing_values(df, strategy={'col1': 'mean', 'col2': 'unknown'})
        
        assert result['col1'].isna().sum() == 0
        assert result.loc[1, 'col2'] == 'unknown'
    
    def test_handle_missing_values_no_missing(self):
        """Test when no missing values exist."""
        df = pd.DataFrame({'col1': [1, 2, 3, 4], 'col2': ['a', 'b', 'c', 'd']})
        result = handle_missing_values(df, strategy={'col1': 'mean'})
        
        assert result.equals(df)


class TestRemoveDuplicates:
    """Test cases for remove_duplicates function."""
    
    def test_remove_duplicates_full_row(self):
        """Test removing exact duplicate rows."""
        df = pd.DataFrame({
            'col1': [1, 2, 1, 3],
            'col2': ['a', 'b', 'a', 'c']
        })
        result, count = remove_duplicates(df)
        
        assert len(result) == 3
        assert count == 1
    
    def test_remove_duplicates_subset(self):
        """Test removing duplicates based on subset."""
        df = pd.DataFrame({
            'id': [1, 1, 2, 3],
            'value': [10, 20, 30, 40]
        })
        result, count = remove_duplicates(df, subset=['id'], keep='last')
        
        assert len(result) == 3
        assert result.loc[result['id']==1, 'value'].values[0] == 20  # kept last


class TestOptimizeMemory:
    """Test cases for optimize_memory function."""
    
    def test_optimize_memory_reduction(self):
        """Test that memory is optimized."""
        df = pd.DataFrame({
            'int_col': np.random.randint(0, 100, 1000),
            'float_col': np.random.randn(1000)
        })
        
        initial_mem = df.memory_usage(deep=True).sum()
        result = optimize_memory(df)
        final_mem = result.memory_usage(deep=True).sum()
        
        # Memory should be reduced
        assert final_mem < initial_mem
        # But data should be preserved
        assert len(result) == len(df)


class TestConvertDateColumns:
    """Test cases for convert_date_columns function."""
    
    def test_convert_date_columns(self):
        """Test date column conversion."""
        df = pd.DataFrame({
            'date1': ['20170131', '20170228', '20170315'],
            'date2': [20170131, 20170228, 20170315]
        })
        result = convert_date_columns(df, ['date1', 'date2'])
        
        assert result['date1'].dtype == 'datetime64[ns]'
        assert result['date2'].dtype == 'datetime64[ns]'
    
    def test_convert_date_columns_invalid(self):
        """Test handling of invalid dates."""
        df = pd.DataFrame({
            'date': ['20170131', 'invalid', '20170315']
        })
        result = convert_date_columns(df, ['date'])
        
        # Invalid dates should become NaT
        assert result['date'].isna().sum() == 1


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
