"""
Main Execution Script
Demonstrates all components of the model evaluation project
"""

from cross_validation import CrossValidationEvaluator, generate_sample_data
from random_forest_model import OptimizedRandomForest
from model_comparison import ModelComparator
from sklearn.model_selection import train_test_split
import numpy as np

def main():
    """Main function to demonstrate all project components"""
    print("="*80)
    print("MODEL EVALUATION WITH CROSS-VALIDATION AND RANDOM FOREST")
    print("="*80)
    
    # Generate sample data
    print("\n1. Generating sample dataset...")
    X, y = generate_sample_data()
    print(f"Dataset shape: {X.shape}, Classes: {len(np.unique(y))}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 1. Cross-Validation Implementation
    print("\n2. Cross-Validation Evaluation...")
    evaluator = CrossValidationEvaluator()
    
    from sklearn.ensemble import RandomForestClassifier
    base_rf = RandomForestClassifier(random_state=42)
    
    results = evaluator.comprehensive_evaluation(base_rf, X_train, y_train)
    
    print("\nCross-Validation Results (Base Random Forest):")
    for metric, scores in results.items():
        print(f"{metric.upper()}:")
        print(f"  K-Fold: {scores['k_fold']['mean']:.4f} (+/- {scores['k_fold']['std']:.4f})")
        print(f"  Stratified K-Fold: {scores['stratified_k_fold']['mean']:.4f} (+/- {scores['stratified_k_fold']['std']:.4f})")
    
    # 2. Random Forest Optimization
    print("\n3. Random Forest Hyperparameter Optimization...")
    rf_optimizer = OptimizedRandomForest()
    
    # Use random search for faster execution
    best_score, best_params = rf_optimizer.random_search_tuning(X_train, y_train, n_iter=20)
    
    print(f"Best CV Score: {best_score:.4f}")
    print(f"Best Parameters: {best_params}")
    
    # Evaluate optimized model
    y_pred, report, cm = rf_optimizer.evaluate_model(X_test, y_test)
    print(f"Test Accuracy: {report['accuracy']:.4f}")
    print(f"Test F1-Score (Macro): {report['macro avg']['f1-score']:.4f}")
    
    # 3. Model Comparison
    print("\n4. Model Comparison...")
    comparator = ModelComparator(cv_folds=3)  # Reduced folds for faster execution
    comparator.compare_models(X_train, y_train)
    
    report_df = comparator.generate_comparison_report()
    print("\nModel Performance Comparison:")
    print(report_df[['Model', 'accuracy_mean', 'f1_macro_mean']].round(4).to_string(index=False))
    
    # Best model identification
    best_model, best_acc = comparator.get_best_model('accuracy')
    print(f"\nBest Model (Accuracy): {best_model} ({best_acc:.4f})")
    
    # Feature importance from optimized Random Forest
    print("\n5. Feature Importance Analysis...")
    importance = rf_optimizer.feature_importance()
    top_features = sorted(enumerate(importance), key=lambda x: x[1], reverse=True)[:5]
    
    print("Top 5 Most Important Features:")
    for idx, (feature_idx, imp) in enumerate(top_features, 1):
        print(f"{idx}. Feature {feature_idx}: {imp:.4f}")
    
    print("\n" + "="*80)
    print("PROJECT DELIVERABLES COMPLETED:")
    print("✓ Cross-Validation Implementation (cross_validation.py)")
    print("✓ Random Forest Model with Hyperparameter Tuning (random_forest_model.py)")
    print("✓ Model Comparison Report (model_comparison.py)")
    print("="*80)

if __name__ == "__main__":
    main()