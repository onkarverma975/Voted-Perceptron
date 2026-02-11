#!/usr/bin/env python3
"""
Main script for comparing Voted Perceptron vs Vanilla Perceptron.

This script reproduces the original experiment comparing both algorithms
on the Wisconsin Breast Cancer and Ionosphere datasets using 10-fold
cross-validation.

Usage:
    python main.py --breast-cancer <path> --ionosphere <path>
    python main.py --help
"""

import argparse
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from perceptron import (
    VotedPerceptron,
    VanillaPerceptron,
    DataLoader,
    cross_validate,
    plot_comparison
)


def main():
    parser = argparse.ArgumentParser(
        description='Compare Voted Perceptron vs Vanilla Perceptron on classification datasets.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python main.py --breast-cancer ../dataset/breast-cancer-wisconsin.data \\
                   --ionosphere ../dataset/ionosphere.data
    
    python main.py --breast-cancer data.csv --no-plot
        """
    )
    
    parser.add_argument('--breast-cancer', type=str, 
                        help='Path to breast cancer dataset file')
    parser.add_argument('--ionosphere', type=str,
                        help='Path to ionosphere dataset file')
    parser.add_argument('--epochs', type=str, default='10,15,20,25,30,35,40,45,50',
                        help='Comma-separated list of epochs to evaluate (default: 10,15,20,25,30,35,40,45,50)')
    parser.add_argument('--folds', type=int, default=10,
                        help='Number of cross-validation folds (default: 10)')
    parser.add_argument('--no-plot', action='store_true',
                        help='Disable plotting (useful for headless environments)')
    parser.add_argument('--save-plot', type=str,
                        help='Save plot to specified path instead of displaying')
    
    args = parser.parse_args()
    
    # Check that at least one dataset is provided
    if not args.breast_cancer and not args.ionosphere:
        parser.print_help()
        print("\nError: At least one dataset must be provided.")
        sys.exit(1)
    
    # Parse epochs
    epochs = [int(e.strip()) for e in args.epochs.split(',')]
    
    # Store all results for plotting
    all_results = {}
    
    # Process breast cancer dataset
    if args.breast_cancer:
        print("\n" + "=" * 60)
        print("BREAST CANCER DATASET")
        print("=" * 60)
        
        try:
            X, y = DataLoader.load_breast_cancer(args.breast_cancer)
            print(f"Loaded {len(y)} samples with {X.shape[1]} features")
            
            # Voted Perceptron
            print("\nVoted Perceptron:")
            voted_results = cross_validate(
                VotedPerceptron, X, y, 
                n_folds=args.folds,
                epochs_to_track=epochs
            )
            all_results['Breast Cancer - Voted'] = voted_results
            
            # Vanilla Perceptron
            print("Vanilla Perceptron:")
            vanilla_results = cross_validate(
                VanillaPerceptron, X, y,
                n_folds=args.folds,
                epochs_to_track=epochs
            )
            all_results['Breast Cancer - Vanilla'] = vanilla_results
            
            # Print results table
            print(f"\n{'Epoch':<10}{'Voted (%)':<15}{'Vanilla (%)':<15}")
            print("-" * 40)
            for epoch in epochs:
                voted_acc = voted_results['epoch_accuracies'][epoch] * 100
                vanilla_acc = vanilla_results['epoch_accuracies'][epoch] * 100
                print(f"{epoch:<10}{voted_acc:<15.2f}{vanilla_acc:<15.2f}")
            
        except FileNotFoundError:
            print(f"Error: Could not find file '{args.breast_cancer}'")
            sys.exit(1)
    
    # Process ionosphere dataset
    if args.ionosphere:
        print("\n" + "=" * 60)
        print("IONOSPHERE DATASET")
        print("=" * 60)
        
        try:
            X, y = DataLoader.load_ionosphere(args.ionosphere)
            print(f"Loaded {len(y)} samples with {X.shape[1]} features")
            
            # Voted Perceptron
            print("\nVoted Perceptron:")
            voted_results = cross_validate(
                VotedPerceptron, X, y,
                n_folds=args.folds,
                epochs_to_track=epochs
            )
            all_results['Ionosphere - Voted'] = voted_results
            
            # Vanilla Perceptron
            print("Vanilla Perceptron:")
            vanilla_results = cross_validate(
                VanillaPerceptron, X, y,
                n_folds=args.folds,
                epochs_to_track=epochs
            )
            all_results['Ionosphere - Vanilla'] = vanilla_results
            
            # Print results table
            print(f"\n{'Epoch':<10}{'Voted (%)':<15}{'Vanilla (%)':<15}")
            print("-" * 40)
            for epoch in epochs:
                voted_acc = voted_results['epoch_accuracies'][epoch] * 100
                vanilla_acc = vanilla_results['epoch_accuracies'][epoch] * 100
                print(f"{epoch:<10}{voted_acc:<15.2f}{vanilla_acc:<15.2f}")
                
        except FileNotFoundError:
            print(f"Error: Could not find file '{args.ionosphere}'")
            sys.exit(1)
    
    # Plot results
    if not args.no_plot and all_results:
        print("\n" + "=" * 60)
        print("Generating comparison plot...")
        plot_comparison(
            all_results,
            epochs,
            title="Voted Perceptron vs Vanilla Perceptron",
            save_path=args.save_plot
        )
    
    print("\nDone!")


if __name__ == '__main__':
    main()
