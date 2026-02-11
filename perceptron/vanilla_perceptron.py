"""
Vanilla Perceptron Classifier

Standard perceptron implementation for comparison with Voted Perceptron.
"""

import numpy as np
from typing import Optional


class VanillaPerceptron:
    """
    Vanilla (standard) Perceptron classifier for binary classification.
    
    Uses only the final weight vector for predictions, unlike the Voted
    Perceptron which maintains all weight vectors.
    
    Parameters
    ----------
    n_epochs : int, default=20
        Number of training epochs (passes through the training data).
    
    Attributes
    ----------
    weights_ : ndarray of shape (n_features,)
        Weight vector after training.
    bias_ : float
        Bias term after training.
    n_features_ : int
        Number of features in the training data.
    is_fitted_ : bool
        Whether the model has been fitted.
    
    Examples
    --------
    >>> from perceptron import VanillaPerceptron
    >>> import numpy as np
    >>> X = np.array([[1, 2], [2, 1], [-1, -2], [-2, -1]])
    >>> y = np.array([1, 1, -1, -1])
    >>> clf = VanillaPerceptron(n_epochs=10)
    >>> clf.fit(X, y)
    >>> clf.predict(np.array([[1, 1]]))
    array([1])
    """
    
    def __init__(self, n_epochs: int = 20):
        self.n_epochs = n_epochs
        self.weights_: Optional[np.ndarray] = None
        self.bias_: float = 0.0
        self.n_features_: Optional[int] = None
        self.is_fitted_: bool = False
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'VanillaPerceptron':
        """
        Fit the Vanilla Perceptron model.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : array-like of shape (n_samples,)
            Target values. Must be -1 or 1.
        
        Returns
        -------
        self : VanillaPerceptron
            Fitted estimator.
        """
        X = np.asarray(X)
        y = np.asarray(y)
        
        n_samples, n_features = X.shape
        self.n_features_ = n_features
        
        # Initialize weights
        self.weights_ = np.zeros(n_features)
        self.bias_ = 0.0
        
        for _ in range(self.n_epochs):
            for i in range(n_samples):
                # Compute prediction
                prediction = self.bias_ + np.dot(self.weights_, X[i])
                
                if y[i] * prediction <= 0:
                    # Mistake - update weights
                    self.weights_ = self.weights_ + y[i] * X[i]
                    self.bias_ = self.bias_ + y[i]
        
        self.is_fitted_ = True
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to predict.
        
        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Predicted class labels (-1 or 1).
        """
        if not self.is_fitted_:
            raise RuntimeError("Model must be fitted before making predictions.")
        
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        predictions = np.dot(X, self.weights_) + self.bias_
        return np.where(predictions > 0, 1, -1)
    
    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Calculate classification accuracy.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test samples.
        y : array-like of shape (n_samples,)
            True labels.
        
        Returns
        -------
        accuracy : float
            Classification accuracy (0.0 to 1.0).
        """
        y_pred = self.predict(X)
        y = np.asarray(y)
        return np.mean(y_pred == y)
