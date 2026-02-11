"""
Cross-Validation Utilities

Functions for performing k-fold cross-validation.
"""

import numpy as np
from typing import List, Tuple, Dict, Any, Union


def cross_validate(model_class,
                   X: np.ndarray,
                   y: np.ndarray,
                   n_folds: int = 10,
                   epochs_to_track: List[int] = None,
                   **model_kwargs) -> Dict[str, Any]:
    """
    Perform k-fold cross-validation.
    
    Parameters
    ----------
    model_class : class
        The classifier class to use (e.g., VotedPerceptron, VanillaPerceptron).
    X : ndarray of shape (n_samples, n_features)
        Feature matrix.
    y : ndarray of shape (n_samples,)
        Labels.
    n_folds : int, default=10
        Number of cross-validation folds.
    epochs_to_track : list of int, optional
        Specific epoch values at which to record accuracy.
        If None, only returns final accuracy.
    **model_kwargs
        Additional keyword arguments passed to the model constructor.
    
    Returns
    -------
    results : dict
        Dictionary containing:
        - 'fold_accuracies': list of accuracies for each fold
        - 'mean_accuracy': mean accuracy across folds
        - 'std_accuracy': standard deviation of accuracies
        - 'epoch_accuracies': dict mapping epoch -> mean accuracy (if epochs_to_track provided)
    
    Examples
    --------
    >>> from perceptron import VotedPerceptron, cross_validate
    >>> import numpy as np
    >>> X = np.random.randn(100, 5)
    >>> y = np.sign(X[:, 0])
    >>> results = cross_validate(VotedPerceptron, X, y, n_folds=5)
    >>> print(f"Accuracy: {results['mean_accuracy']:.2%}")
    """
    X = np.asarray(X)
    y = np.asarray(y)
    n_samples = X.shape[0]
    fold_size = n_samples // n_folds
    
    # If tracking epochs, we need to train multiple times per fold
    if epochs_to_track is not None:
        max_epochs = max(epochs_to_track)
        epoch_fold_accuracies = {epoch: [] for epoch in epochs_to_track}
    
    fold_accuracies = []
    
    for fold in range(n_folds):
        # Determine test set indices
        start_idx = fold * fold_size
        end_idx = (fold + 1) * fold_size if fold < n_folds - 1 else n_samples
        
        # Create test set
        test_indices = list(range(start_idx, end_idx))
        train_indices = list(range(0, start_idx)) + list(range(end_idx, n_samples))
        
        X_train = X[train_indices]
        y_train = y[train_indices]
        X_test = X[test_indices]
        y_test = y[test_indices]
        
        if epochs_to_track is not None:
            # Train for each epoch checkpoint
            for epoch in epochs_to_track:
                model = model_class(n_epochs=epoch, **model_kwargs)
                model.fit(X_train, y_train)
                accuracy = model.score(X_test, y_test)
                epoch_fold_accuracies[epoch].append(accuracy)
            
            # Use max epoch for final accuracy
            fold_accuracies.append(epoch_fold_accuracies[max_epochs][-1])
        else:
            # Train once with default/specified epochs
            model = model_class(**model_kwargs)
            model.fit(X_train, y_train)
            fold_accuracies.append(model.score(X_test, y_test))
    
    results = {
        'fold_accuracies': fold_accuracies,
        'mean_accuracy': np.mean(fold_accuracies),
        'std_accuracy': np.std(fold_accuracies)
    }
    
    if epochs_to_track is not None:
        results['epoch_accuracies'] = {
            epoch: np.mean(accs) for epoch, accs in epoch_fold_accuracies.items()
        }
        results['epoch_std'] = {
            epoch: np.std(accs) for epoch, accs in epoch_fold_accuracies.items()
        }
    
    return results


def train_test_split(X: np.ndarray,
                     y: np.ndarray,
                     test_size: float = 0.2,
                     random_state: int = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split data into training and test sets.
    
    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Feature matrix.
    y : ndarray of shape (n_samples,)
        Labels.
    test_size : float, default=0.2
        Proportion of data to use for testing.
    random_state : int, optional
        Random seed for reproducibility.
    
    Returns
    -------
    X_train : ndarray
        Training features.
    X_test : ndarray
        Test features.
    y_train : ndarray
        Training labels.
    y_test : ndarray
        Test labels.
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    n_samples = X.shape[0]
    n_test = int(n_samples * test_size)
    
    indices = np.random.permutation(n_samples)
    test_indices = indices[:n_test]
    train_indices = indices[n_test:]
    
    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]
