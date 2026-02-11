"""
Voted Perceptron Implementation

A Python implementation of the Voted Perceptron algorithm for binary classification,
along with a Vanilla Perceptron for comparison.
"""

from .voted_perceptron import VotedPerceptron
from .vanilla_perceptron import VanillaPerceptron
from .data_loader import DataLoader
from .cross_validation import cross_validate
from .visualization import plot_comparison

__all__ = [
    'VotedPerceptron',
    'VanillaPerceptron', 
    'DataLoader',
    'cross_validate',
    'plot_comparison'
]

__version__ = '1.0.0'
