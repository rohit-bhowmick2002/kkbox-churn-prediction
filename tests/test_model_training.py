"""
Unit Tests for Model Training Module
====================================
Run with: pytest tests/test_model_training.py -v
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model_training import (
    prepare_data,
    calculate_class_weight,
    evaluate_model
)


class TestPrepareData:
    """Test cases for prepare_data function."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample dataset."""
        np.random.seed(42)
        n_samples = 100
        
        return pd.DataFrame({
            'msno': [f'user_{i}' for i in range(n_samples)],
            'feature1': np.random.randn(n_samples),
            'feature2': np.random.randn(n_samples),
            'feature3': np.random.randn(n_samples),
            'is_churn': np.random.choice([0, 1], n_samples, p=[0.9, 0.1])
        })
    
    def test_prepare_data_output_shape(self, sample_data):
        """Test that data is split correctly."""
        X_train, X_test, y_train, y_test = prepare_data(
            sample_data, 
            ['feature1', 'feature2', 'feature3'],
            test_size=0.2,
            random_state=42
        )
        
        assert X_train.shape[0] == 80  # 80% of 100
        assert X_test.shape[0] == 20   # 20% of 100
        assert len(y_train) == 80
        assert len(y_test) == 20
    
    def test_prepare_data_stratification(self, sample_data):
        """Test that stratification is applied."""
        X_train, X_test, y_train, y_test = prepare_data(
            sample_data, 
            ['feature1', 'feature2', 'feature3'],
            test_size=0.2,
            random_state=42
        )
        
        # Check churn rates are similar
        train_churn_rate = y_train.mean()
        test_churn_rate = y_test.mean()
        
        # Should be approximately equal (within some tolerance)
        assert abs(train_churn_rate - test_churn_rate) < 0.1


class TestCalculateClassWeight:
    """Test cases for calculate_class_weight function."""
    
    def test_calculate_class_weight_imbalanced(self):
        """Test class weight for imbalanced data."""
        y = np.array([0] * 90 + [1] * 10)
        weight = calculate_class_weight(y)
        
        assert weight == 9.0  # 90/10 = 9
    
    def test_calculate_class_weight_balanced(self):
        """Test class weight for balanced data."""
        y = np.array([0] * 50 + [1] * 50)
        weight = calculate_class_weight(y)
        
        assert weight == 1.0  # 50/50 = 1
    
    def test_calculate_class_weight_all_positive(self):
        """Test class weight when all positive."""
        y = np.array([1] * 10)
        weight = calculate_class_weight(y)
        
        assert weight == 0  # No negative samples


class TestEvaluateModel:
    """Test cases for evaluate_model function."""
    
    def test_evaluate_model_perfect_predictions(self):
        """Test evaluation with perfect predictions."""
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 0, 1, 1])
        y_pred_proba = np.array([0.1, 0.2, 0.9, 0.8])
        
        results = evaluate_model(y_true, y_pred, y_pred_proba, "Test Model")
        
        assert results['roc_auc'] == 1.0
        assert results['f1_score'] == 1.0
        assert results['precision'] == 1.0
        assert results['recall'] == 1.0
    
    def test_evaluate_model_random_predictions(self):
        """Test evaluation with random predictions."""
        np.random.seed(42)
        y_true = np.random.choice([0, 1], 100)
        y_pred = np.random.choice([0, 1], 100)
        y_pred_proba = np.random.rand(100)
        
        results = evaluate_model(y_true, y_pred, y_pred_proba, "Random Model")
        
        # Random should have AUC around 0.5
        assert results['roc_auc'] < 0.7  # Should not be too high
    
    def test_evaluate_model_confusion_matrix(self):
        """Test that confusion matrix is returned."""
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 1, 0, 1])
        y_pred_proba = np.array([0.2, 0.7, 0.3, 0.8])
        
        results = evaluate_model(y_true, y_pred, y_pred_proba, "Test")
        
        assert 'confusion_matrix' in results
        assert results['confusion_matrix'].shape == (2, 2)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
