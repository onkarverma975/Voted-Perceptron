"""
Visualization Utilities

Functions for plotting classification results.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Optional


def plot_comparison(results: Dict[str, Dict],
                    epochs: List[int],
                    title: str = "Perceptron Comparison",
                    save_path: Optional[str] = None) -> None:
    """
    Plot accuracy comparison across epochs for multiple models/datasets.
    
    Parameters
    ----------
    results : dict
        Nested dictionary with structure:
        {
            'Dataset1 - Model1': {'epoch_accuracies': {10: 0.9, 20: 0.92, ...}},
            'Dataset1 - Model2': {'epoch_accuracies': {10: 0.85, 20: 0.88, ...}},
            ...
        }
    epochs : list of int
        Epochs to plot on x-axis.
    title : str, default="Perceptron Comparison"
        Plot title.
    save_path : str, optional
        If provided, save the plot to this path instead of displaying.
    
    Examples
    --------
    >>> results = {
    ...     'Cancer - Voted': {'epoch_accuracies': {10: 0.95, 20: 0.96}},
    ...     'Cancer - Vanilla': {'epoch_accuracies': {10: 0.92, 20: 0.93}},
    ... }
    >>> plot_comparison(results, epochs=[10, 20])
    """
    plt.figure(figsize=(10, 6))
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    markers = ['o', 's', '^', 'D', 'v', '<']
    
    for i, (label, data) in enumerate(results.items()):
        if 'epoch_accuracies' in data:
            accuracies = [data['epoch_accuracies'][e] * 100 for e in epochs]
            color = colors[i % len(colors)]
            marker = markers[i % len(markers)]
            plt.plot(epochs, accuracies, color=color, marker=marker, 
                    label=label, linewidth=2, markersize=6)
    
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.ylim(bottom=0, top=100)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    else:
        plt.show()


def plot_accuracy_bars(results: Dict[str, float],
                       title: str = "Model Accuracy Comparison",
                       save_path: Optional[str] = None) -> None:
    """
    Plot bar chart comparing model accuracies.
    
    Parameters
    ----------
    results : dict
        Dictionary mapping model names to accuracies.
    title : str, default="Model Accuracy Comparison"
        Plot title.
    save_path : str, optional
        If provided, save the plot to this path instead of displaying.
    """
    plt.figure(figsize=(10, 6))
    
    names = list(results.keys())
    accuracies = [v * 100 for v in results.values()]
    
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(names)))
    
    bars = plt.bar(names, accuracies, color=colors, edgecolor='black')
    
    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f'{acc:.1f}%', ha='center', va='bottom', fontsize=10)
    
    plt.xlabel('Model', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title(title, fontsize=14)
    plt.ylim(0, 105)
    plt.xticks(rotation=45, ha='right')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    else:
        plt.show()


def plot_learning_curve(epochs: List[int],
                        train_accuracies: List[float],
                        test_accuracies: List[float],
                        title: str = "Learning Curve",
                        save_path: Optional[str] = None) -> None:
    """
    Plot learning curve showing train and test accuracy over epochs.
    
    Parameters
    ----------
    epochs : list of int
        Epoch values.
    train_accuracies : list of float
        Training accuracy at each epoch.
    test_accuracies : list of float
        Test accuracy at each epoch.
    title : str, default="Learning Curve"
        Plot title.
    save_path : str, optional
        If provided, save the plot to this path instead of displaying.
    """
    plt.figure(figsize=(10, 6))
    
    plt.plot(epochs, [a * 100 for a in train_accuracies], 
             'b-o', label='Training', linewidth=2, markersize=6)
    plt.plot(epochs, [a * 100 for a in test_accuracies], 
             'r-s', label='Test', linewidth=2, markersize=6)
    
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    else:
        plt.show()
