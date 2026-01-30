# Model Evaluation with Cross-Validation and Random Forest

## Project Overview
This project implements comprehensive model evaluation using cross-validation techniques and Random Forest optimization to assess machine learning model performance reliably.

## Objectives Achieved
- ✅ K-fold and Stratified K-fold cross-validation implementation
- ✅ Random Forest ensemble method with hyperparameter tuning
- ✅ Model performance comparison across multiple algorithms
- ✅ Comprehensive evaluation metrics (accuracy, precision, recall, F1-score)

## Project Structure
```
godson/
├── cross_validation.py      # Cross-validation implementation
├── random_forest_model.py   # Random Forest with hyperparameter tuning
├── model_comparison.py      # Multi-model performance comparison
├── main.py                  # Main execution script
├── requirements.txt         # Project dependencies
└── README.md               # This documentation
```

## Installation
```bash
pip install -r requirements.txt
```

## Usage

### Quick Start
```bash
python main.py
```

### Individual Components

#### 1. Cross-Validation
```python
from cross_validation import CrossValidationEvaluator
evaluator = CrossValidationEvaluator()
results = evaluator.comprehensive_evaluation(model, X, y)
```

#### 2. Random Forest Optimization
```python
from random_forest_model import OptimizedRandomForest
rf_optimizer = OptimizedRandomForest()
best_score, best_params = rf_optimizer.random_search_tuning(X, y)
```

#### 3. Model Comparison
```python
from model_comparison import ModelComparator
comparator = ModelComparator()
comparator.compare_models(X, y)
report = comparator.generate_comparison_report()
```

## Key Features

### Cross-Validation Implementation
- K-fold cross-validation
- Stratified K-fold cross-validation
- Multiple evaluation metrics
- Statistical analysis of results

### Random Forest Optimization
- Grid search hyperparameter tuning
- Random search hyperparameter tuning
- Feature importance analysis
- Model persistence (save/load)

### Model Comparison
- Compares Random Forest vs SVM, Decision Tree, Logistic Regression, KNN
- Statistical significance testing
- Visualization of results
- Comprehensive performance reports

## Output Files
- `model_comparison_report.csv` - Detailed comparison results
- `model_comparison.png` - Performance visualization
- Trained model files (when saved)

## Performance Metrics
- Accuracy
- Precision (Macro)
- Recall (Macro)
- F1-Score (Macro)

## Technical Implementation
- Uses scikit-learn for ML algorithms
- Implements proper cross-validation techniques
- Includes statistical significance testing
- Provides comprehensive error handling
- Optimized for performance and reliability