"""
Model Comparison Report
Compares Random Forest performance with other models using cross-validation
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns

class ModelComparator:
    def __init__(self, cv_folds=5, random_state=42):
        self.cv_folds = cv_folds
        self.random_state = random_state
        self.models = {
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=random_state),
            'SVM': SVC(random_state=random_state),
            'Decision Tree': DecisionTreeClassifier(random_state=random_state),
            'Logistic Regression': LogisticRegression(random_state=random_state, max_iter=1000),
            'K-Nearest Neighbors': KNeighborsClassifier()
        }
        self.results = {}
    
    def compare_models(self, X, y):
        """Compare all models using cross-validation"""
        cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)
        metrics = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']
        
        for model_name, model in self.models.items():
            self.results[model_name] = {}
            
            for metric in metrics:
                scores = cross_val_score(model, X, y, cv=cv, scoring=metric)
                self.results[model_name][metric] = {
                    'mean': np.mean(scores),
                    'std': np.std(scores),
                    'scores': scores
                }
    
    def generate_comparison_report(self):
        """Generate detailed comparison report"""
        if not self.results:
            raise ValueError("No results available. Run compare_models first.")
        
        # Create DataFrame for easy comparison
        comparison_data = []
        for model_name, metrics in self.results.items():
            row = {'Model': model_name}
            for metric_name, metric_data in metrics.items():
                row[f'{metric_name}_mean'] = metric_data['mean']
                row[f'{metric_name}_std'] = metric_data['std']
            comparison_data.append(row)
        
        df = pd.DataFrame(comparison_data)
        return df
    
    def plot_comparison(self, save_path=None):
        """Create visualization of model comparison"""
        if not self.results:
            raise ValueError("No results available. Run compare_models first.")
        
        metrics = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.ravel()
        
        for i, metric in enumerate(metrics):
            model_names = list(self.results.keys())
            means = [self.results[model][metric]['mean'] for model in model_names]
            stds = [self.results[model][metric]['std'] for model in model_names]
            
            bars = axes[i].bar(model_names, means, yerr=stds, capsize=5)
            axes[i].set_title(f'{metric.replace("_", " ").title()} Comparison')
            axes[i].set_ylabel('Score')
            axes[i].tick_params(axis='x', rotation=45)
            
            # Add value labels on bars
            for bar, mean in zip(bars, means):
                axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           f'{mean:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def get_best_model(self, metric='accuracy'):
        """Get the best performing model for a specific metric"""
        if not self.results:
            raise ValueError("No results available. Run compare_models first.")
        
        best_model = max(self.results.items(), 
                        key=lambda x: x[1][metric]['mean'])
        return best_model[0], best_model[1][metric]['mean']
    
    def statistical_significance_test(self, model1, model2, metric='accuracy'):
        """Perform statistical significance test between two models"""
        from scipy import stats
        
        if not self.results:
            raise ValueError("No results available. Run compare_models first.")
        
        scores1 = self.results[model1][metric]['scores']
        scores2 = self.results[model2][metric]['scores']
        
        t_stat, p_value = stats.ttest_rel(scores1, scores2)
        return t_stat, p_value

def generate_comprehensive_report():
    """Generate comprehensive model comparison report"""
    from cross_validation import generate_sample_data
    
    # Generate data
    X, y = generate_sample_data()
    
    # Initialize comparator
    comparator = ModelComparator()
    
    # Compare models
    print("Comparing models using cross-validation...")
    comparator.compare_models(X, y)
    
    # Generate report
    report_df = comparator.generate_comparison_report()
    
    print("\n" + "="*80)
    print("MODEL COMPARISON REPORT")
    print("="*80)
    
    # Display results
    print("\nPerformance Summary:")
    print(report_df.round(4).to_string(index=False))
    
    # Best models for each metric
    metrics = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']
    print("\nBest Models by Metric:")
    for metric in metrics:
        best_model, best_score = comparator.get_best_model(metric)
        print(f"{metric.replace('_', ' ').title()}: {best_model} ({best_score:.4f})")
    
    # Statistical significance test
    print("\nStatistical Significance Test (Random Forest vs SVM):")
    try:
        t_stat, p_value = comparator.statistical_significance_test('Random Forest', 'SVM')
        significance = "Significant" if p_value < 0.05 else "Not Significant"
        print(f"t-statistic: {t_stat:.4f}, p-value: {p_value:.4f} ({significance})")
    except Exception as e:
        print(f"Could not perform test: {e}")
    
    # Create visualization
    comparator.plot_comparison('model_comparison.png')
    
    # Save detailed report
    report_df.to_csv('model_comparison_report.csv', index=False)
    print("\nDetailed report saved to 'model_comparison_report.csv'")
    
    return comparator, report_df

if __name__ == "__main__":
    comparator, report = generate_comprehensive_report()