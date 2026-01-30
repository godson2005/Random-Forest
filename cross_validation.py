"""
Cross-Validation Implementation
Implements K-fold and Stratified K-fold cross-validation for model evaluation
"""

import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.datasets import make_classification
import pandas as pd

class CrossValidationEvaluator:
    def __init__(self, n_splits=5, random_state=42):
        self.n_splits = n_splits
        self.random_state = random_state
        
    def k_fold_evaluation(self, model, X, y, scoring='accuracy'):
        """Perform K-fold cross-validation"""
        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        scores = cross_val_score(model, X, y, cv=kf, scoring=scoring)
        return scores
    
    def stratified_k_fold_evaluation(self, model, X, y, scoring='accuracy'):
        """Perform Stratified K-fold cross-validation"""
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        scores = cross_val_score(model, X, y, cv=skf, scoring=scoring)
        return scores
    
    def comprehensive_evaluation(self, model, X, y):
        """Comprehensive evaluation with multiple metrics"""
        metrics = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']
        results = {}
        
        for metric in metrics:
            kf_scores = self.k_fold_evaluation(model, X, y, scoring=metric)
            skf_scores = self.stratified_k_fold_evaluation(model, X, y, scoring=metric)
            
            results[metric] = {
                'k_fold': {'mean': np.mean(kf_scores), 'std': np.std(kf_scores)},
                'stratified_k_fold': {'mean': np.mean(skf_scores), 'std': np.std(skf_scores)}
            }
        
        return results

def generate_sample_data():
    """Generate sample classification dataset"""
    X, y = make_classification(n_samples=1000, n_features=20, n_informative=15, 
                             n_redundant=5, n_classes=3, random_state=42)
    return X, y

if __name__ == "__main__":
    # Generate sample data
    X, y = generate_sample_data()
    
    # Initialize evaluator
    evaluator = CrossValidationEvaluator()
    
    # Example with a simple model
    from sklearn.ensemble import RandomForestClassifier
    model = RandomForestClassifier(random_state=42)
    
    # Perform evaluation
    results = evaluator.comprehensive_evaluation(model, X, y)
    
    # Display results
    for metric, scores in results.items():
        print(f"\n{metric.upper()}:")
        print(f"K-Fold: {scores['k_fold']['mean']:.4f} (+/- {scores['k_fold']['std']:.4f})")
        print(f"Stratified K-Fold: {scores['stratified_k_fold']['mean']:.4f} (+/- {scores['stratified_k_fold']['std']:.4f})")