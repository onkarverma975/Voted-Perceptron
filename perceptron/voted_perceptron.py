"""
Voted Perceptron Classifier

Implementation of the Voted Perceptron algorithm as described in:
"Large Margin Classification Using the Perceptron Algorithm" by Freund and Schapire (1999)
"""

import numpy as np
from typing import List, Tuple, Optional


class VotedPerceptron:
    """
    Voted Perceptron classifier for binary classification.
    
    The Voted Perceptron maintains a list of all weight vectors encountered
    during training, along with their "votes" (how long they survived without
    making a mistake). During prediction, each weight vector gets a vote
    proportional to its survival time.
    
    Parameters
    ----------
    n_epochs : int, default=20
        Number of training epochs (passes through the training data).
    
    Attributes
    ----------
    weight_vectors_ : list of tuple
        List of (weights, bias, vote_count) tuples representing all
        perceptrons learned during training.
    n_features_ : int
        Number of features in the training data.
    is_fitted_ : bool
        Whether the model has been fitted.
    
    Examples
    --------
    >>> from perceptron import VotedPerceptron
    >>> import numpy as np
    >>> X = np.array([[1, 2], [2, 1], [-1, -2], [-2, -1]])
    >>> y = np.array([1, 1, -1, -1])
    >>> clf = VotedPerceptron(n_epochs=10)
    >>> clf.fit(X, y)
    >>> clf.predict(np.array([[1, 1]]))
    array([1])
    """
    
    def __init__(self, n_epochs: int = 20):
        self.n_epochs = n_epochs
        self.weight_vectors_: List[Tuple[np.ndarray, float, int]] = []
        self.n_features_: Optional[int] = None
        self.is_fitted_: bool = False
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'VotedPerceptron':
        """
        Fit the Voted Perceptron model.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : array-like of shape (n_samples,)
            Target values. Must be -1 or 1.
        
        Returns
        -------
        self : VotedPerceptron
            Fitted estimator.
        """
        X = np.asarray(X)
        y = np.asarray(y)
        
        n_samples, n_features = X.shape
        self.n_features_ = n_features
        
        # Initialize first weight vector
        self.weight_vectors_ = []
        weights = np.zeros(n_features)
        bias = 0.0
        vote_count = 1
        
        for _ in range(self.n_epochs):
            for i in range(n_samples):
                # Compute prediction
                prediction = bias + np.dot(weights, X[i])
                
                if y[i] * prediction <= 0:
                    # Mistake - save current weight vector and update
                    self.weight_vectors_.append((weights.copy(), bias, vote_count))
                    weights = weights + y[i] * X[i]
                    bias = bias + y[i]
                    vote_count = 1
                else:
                    # Correct - increment vote count
                    vote_count += 1
        
        # Save final weight vector
        self.weight_vectors_.append((weights.copy(), bias, vote_count))
        self.is_fitted_ = True
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels using voted prediction.
        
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
        
        n_samples = X.shape[0]
        predictions = np.zeros(n_samples)
        
        for i in range(n_samples):
            # Sum weighted votes from all perceptrons
            vote_sum = 0
            for weights, bias, vote_count in self.weight_vectors_:
                prediction = np.dot(weights, X[i]) + bias
                sign = 1 if prediction > 0 else -1
                vote_sum += vote_count * sign
            
            predictions[i] = 1 if vote_sum > 0 else -1
        
        return predictions.astype(int)
    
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
    
    @property
    def n_perceptrons(self) -> int:
        """Number of perceptrons (weight vectors) stored."""
        return len(self.weight_vectors_)
    
    def get_final_weights(self) -> Tuple[np.ndarray, float]:
        """
        Get the final weight vector (equivalent to vanilla perceptron).
        
        Returns
        -------
        weights : ndarray
            Final weight vector.
        bias : float
            Final bias term.
        """
        if not self.is_fitted_:
            raise RuntimeError("Model must be fitted first.")
        return self.weight_vectors_[-1][0], self.weight_vectors_[-1][1]
