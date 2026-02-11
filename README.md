# Voted Perceptron

A Python implementation of the **Voted Perceptron** algorithm for binary classification, with comparison against the standard **Vanilla Perceptron**.

## Overview

The Voted Perceptron is a variant of the perceptron algorithm introduced by Freund and Schapire (1999) in their paper *"Large Margin Classification Using the Perceptron Algorithm"*. Unlike the standard perceptron which only uses the final weight vector for predictions, the Voted Perceptron maintains all weight vectors encountered during training and uses weighted voting for predictions.

### Key Differences

| Feature | Vanilla Perceptron | Voted Perceptron |
|---------|-------------------|------------------|
| Prediction | Uses final weights only | Weighted vote from all weight vectors |
| Memory | O(d) - single weight vector | O(k×d) - k weight vectors |
| Stability | Can oscillate, sensitive to order | More stable, less sensitive to outliers |
| Accuracy | Good baseline | Often better generalization |

## Installation

### Requirements
- Python 3.7+
- NumPy
- Matplotlib (for visualization)

### Setup

```bash
# Clone the repository
git clone https://github.com/onkarverma975/Voted-Perceptron.git
cd Voted-Perceptron

# Install dependencies
pip install numpy matplotlib

# Or create a virtual environment first
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install numpy matplotlib
```

## Usage

### Command Line Interface

```bash
# Run with both datasets
python main.py --breast-cancer path/to/breast-cancer-wisconsin.data \
               --ionosphere path/to/ionosphere.data

# Run with just one dataset
python main.py --breast-cancer path/to/breast-cancer-wisconsin.data

# Customize epochs and folds
python main.py --breast-cancer data.csv --epochs 5,10,15,20,25 --folds 5

# Save plot to file (useful for headless environments)
python main.py --breast-cancer data.csv --save-plot results.png

# Disable plotting
python main.py --breast-cancer data.csv --no-plot
```

### Python API

```python
from perceptron import VotedPerceptron, VanillaPerceptron, DataLoader, cross_validate
import numpy as np

# Load data
loader = DataLoader()
X, y = loader.load_breast_cancer('path/to/breast-cancer-wisconsin.data')

# Train Voted Perceptron
voted = VotedPerceptron(n_epochs=20)
voted.fit(X_train, y_train)
accuracy = voted.score(X_test, y_test)
print(f"Voted Perceptron Accuracy: {accuracy:.2%}")

# Train Vanilla Perceptron
vanilla = VanillaPerceptron(n_epochs=20)
vanilla.fit(X_train, y_train)
accuracy = vanilla.score(X_test, y_test)
print(f"Vanilla Perceptron Accuracy: {accuracy:.2%}")

# Cross-validation
results = cross_validate(
    VotedPerceptron, X, y,
    n_folds=10,
    epochs_to_track=[10, 20, 30, 40, 50]
)
print(f"Mean Accuracy: {results['mean_accuracy']:.2%} ± {results['std_accuracy']:.2%}")
```

## Project Structure

```
Voted-Perceptron/
├── README.md                 # This file
├── LICENSE                   # MIT License
├── main.py                   # Main script with CLI
├── p1_voted.py              # Original implementation (for reference)
├── perceptron/
│   ├── __init__.py          # Package exports
│   ├── voted_perceptron.py  # Voted Perceptron class
│   ├── vanilla_perceptron.py # Vanilla Perceptron class
│   ├── data_loader.py       # Dataset loading utilities
│   ├── cross_validation.py  # Cross-validation utilities
│   └── visualization.py     # Plotting functions
```

## Datasets

This project was originally designed for:

1. **Wisconsin Breast Cancer Dataset** - 699 samples, 9 features
   - Features: Clump thickness, cell size uniformity, etc.
   - Classes: Benign (2) / Malignant (4)
   - Source: [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/breast+cancer+wisconsin+%28original%29)

2. **Ionosphere Dataset** - 351 samples, 34 features
   - Features: Radar signal attributes
   - Classes: Good (g) / Bad (b)
   - Source: [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/ionosphere)

## Algorithm Details

### Voted Perceptron Training

```
Initialize: w₀ = 0, b₀ = 0, c₀ = 1, k = 0

For each epoch:
    For each sample (xᵢ, yᵢ):
        If yᵢ(wₖ · xᵢ + bₖ) ≤ 0:  # Mistake
            wₖ₊₁ = wₖ + yᵢxᵢ
            bₖ₊₁ = bₖ + yᵢ
            cₖ₊₁ = 1
            k = k + 1
        Else:  # Correct
            cₖ = cₖ + 1
```

### Voted Perceptron Prediction

```
For a new sample x:
    s = Σₖ cₖ · sign(wₖ · x + bₖ)
    Return sign(s)
```

The vote count `cₖ` represents how many consecutive correct predictions weight vector `wₖ` made before being updated. This gives more weight to vectors that performed well on the training data.

## Expected Results

With 10-fold cross-validation on the benchmark datasets:

| Dataset | Epochs | Voted (%) | Vanilla (%) |
|---------|--------|-----------|-------------|
| Breast Cancer | 50 | ~96-97 | ~95-96 |
| Ionosphere | 50 | ~88-92 | ~85-88 |

*Note: Results may vary slightly due to data ordering.*

## References

1. Freund, Y., & Schapire, R. E. (1999). *Large margin classification using the perceptron algorithm*. Machine Learning, 37(3), 277-296.

2. Rosenblatt, F. (1958). *The perceptron: A probabilistic model for information storage and organization in the brain*. Psychological Review, 65(6), 386-408.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request. Some ideas for improvements:

- [ ] Add feature normalization/standardization
- [ ] Implement kernel perceptron variants
- [ ] Add more evaluation metrics (precision, recall, F1)
- [ ] Include sample datasets in the repository
- [ ] Add unit tests
- [ ] Create a pip-installable package

## Author

Onkar Verma
