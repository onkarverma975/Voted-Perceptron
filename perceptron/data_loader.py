"""
Data Loading Utilities

Functions for loading and preprocessing classification datasets.
"""

import numpy as np
from typing import Tuple, Optional
import os


class DataLoader:
    """
    Utility class for loading classification datasets.
    
    Supports loading breast cancer and ionosphere datasets,
    as well as generic CSV files.
    
    Examples
    --------
    >>> from perceptron import DataLoader
    >>> loader = DataLoader()
    >>> X, y = loader.load_breast_cancer('path/to/breast-cancer-wisconsin.data')
    """
    
    @staticmethod
    def load_breast_cancer(filepath: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load the Wisconsin Breast Cancer dataset.
        
        Parameters
        ----------
        filepath : str
            Path to the breast-cancer-wisconsin.data file.
        
        Returns
        -------
        X : ndarray of shape (n_samples, 9)
            Feature matrix (9 features).
        y : ndarray of shape (n_samples,)
            Labels: 1 for benign (class 2), -1 for malignant (class 4).
        
        Notes
        -----
        Samples with missing values (marked as '?') are automatically excluded.
        """
        X = []
        y = []
        
        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or '?' in line:
                    continue
                
                parts = line.split(',')
                # Features are columns 1-9 (0 is ID, 10 is class)
                features = [float(p) for p in parts[1:10]]
                X.append(features)
                
                # Class 2 = benign (1), Class 4 = malignant (-1)
                label = int(float(parts[10]))
                y.append(1 if label == 2 else -1)
        
        return np.array(X), np.array(y)
    
    @staticmethod
    def load_ionosphere(filepath: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load the Ionosphere dataset.
        
        Parameters
        ----------
        filepath : str
            Path to the ionosphere.data file.
        
        Returns
        -------
        X : ndarray of shape (n_samples, 34)
            Feature matrix (34 features).
        y : ndarray of shape (n_samples,)
            Labels: 1 for 'good', -1 for 'bad'.
        """
        X = []
        y = []
        
        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                parts = line.split(',')
                # Features are columns 0-33
                features = [float(p) for p in parts[:34]]
                X.append(features)
                
                # 'g' = good (1), 'b' = bad (-1)
                label = parts[34].strip()
                y.append(1 if label == 'g' else -1)
        
        return np.array(X), np.array(y)
    
    @staticmethod
    def load_csv(filepath: str, 
                 feature_cols: Optional[range] = None,
                 label_col: int = -1,
                 positive_class: str = '1',
                 delimiter: str = ',',
                 skip_header: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load a generic CSV file for binary classification.
        
        Parameters
        ----------
        filepath : str
            Path to the CSV file.
        feature_cols : range, optional
            Range of column indices for features. If None, uses all
            columns except label_col.
        label_col : int, default=-1
            Column index for the label.
        positive_class : str, default='1'
            String representation of the positive class.
        delimiter : str, default=','
            Column delimiter.
        skip_header : bool, default=False
            Whether to skip the first line (header).
        
        Returns
        -------
        X : ndarray of shape (n_samples, n_features)
            Feature matrix.
        y : ndarray of shape (n_samples,)
            Labels: 1 for positive class, -1 for negative class.
        """
        X = []
        y = []
        
        with open(filepath, 'r') as f:
            if skip_header:
                next(f)
            
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                parts = line.split(delimiter)
                
                # Determine feature columns
                if feature_cols is None:
                    n_cols = len(parts)
                    if label_col < 0:
                        label_idx = n_cols + label_col
                    else:
                        label_idx = label_col
                    feat_indices = [i for i in range(n_cols) if i != label_idx]
                else:
                    feat_indices = list(feature_cols)
                    label_idx = label_col if label_col >= 0 else len(parts) + label_col
                
                features = [float(parts[i]) for i in feat_indices]
                X.append(features)
                
                label = parts[label_idx].strip()
                y.append(1 if label == positive_class else -1)
        
        return np.array(X), np.array(y)
    
    @staticmethod
    def normalize(X: np.ndarray) -> np.ndarray:
        """
        Normalize features to zero mean and unit variance.
        
        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Feature matrix.
        
        Returns
        -------
        X_normalized : ndarray of shape (n_samples, n_features)
            Normalized feature matrix.
        """
        mean = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        std[std == 0] = 1  # Avoid division by zero
        return (X - mean) / std
