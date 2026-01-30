"""
Random Forest Model Implementation
Includes hyperparameter tuning and model optimization
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import joblib

class OptimizedRandomForest:
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.best_model = None
        self.best_params = None
        
    def grid_search_tuning(self, X, y, cv=5):
        """Hyperparameter tuning using GridSearchCV"""
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [None, 10, 20, 30],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
        
        rf = RandomForestClassifier(random_state=self.random_state)
        grid_search = GridSearchCV(rf, param_grid, cv=cv, scoring='accuracy', n_jobs=-1)
        grid_search.fit(X, y)
        
        self.best_model = grid_search.best_estimator_
        self.best_params = grid_search.best_params_
        
        return grid_search.best_score_, grid_search.best_params_
    
    def random_search_tuning(self, X, y, n_iter=50, cv=5):
        """Hyperparameter tuning using RandomizedSearchCV"""
        param_dist = {
            'n_estimators': [50, 100, 200, 300],
            'max_depth': [None, 10, 20, 30, 40],
            'min_samples_split': [2, 5, 10, 15],
            'min_samples_leaf': [1, 2, 4, 6],
            'max_features': ['sqrt', 'log2', None]
        }
        
        rf = RandomForestClassifier(random_state=self.random_state)
        random_search = RandomizedSearchCV(rf, param_dist, n_iter=n_iter, cv=cv, 
                                         scoring='accuracy', n_jobs=-1, random_state=self.random_state)
        random_search.fit(X, y)
        
        self.best_model = random_search.best_estimator_
        self.best_params = random_search.best_params_
        
        return random_search.best_score_, random_search.best_params_
    
    def evaluate_model(self, X_test, y_test):
        """Evaluate the optimized model"""
        if self.best_model is None:
            raise ValueError("Model not trained. Run tuning first.")
        
        y_pred = self.best_model.predict(X_test)
        report = classification_report(y_test, y_pred, output_dict=True)
        cm = confusion_matrix(y_test, y_pred)
        
        return y_pred, report, cm
    
    def feature_importance(self):
        """Get feature importance from the trained model"""
        if self.best_model is None:
            raise ValueError("Model not trained. Run tuning first.")
        
        return self.best_model.feature_importances_
    
    def save_model(self, filepath):
        """Save the trained model"""
        if self.best_model is None:
            raise ValueError("Model not trained. Run tuning first.")
        
        joblib.dump(self.best_model, filepath)
    
    def load_model(self, filepath):
        """Load a trained model"""
        self.best_model = joblib.load(filepath)

def train_random_forest_model():
    """Main function to train and optimize Random Forest model"""
    from cross_validation import generate_sample_data
    
    # Generate data
    X, y = generate_sample_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Initialize optimizer
    rf_optimizer = OptimizedRandomForest()
    
    # Perform hyperparameter tuning
    print("Performing hyperparameter tuning...")
    best_score, best_params = rf_optimizer.random_search_tuning(X_train, y_train)
    
    print(f"Best Cross-Validation Score: {best_score:.4f}")
    print(f"Best Parameters: {best_params}")
    
    # Evaluate on test set
    y_pred, report, cm = rf_optimizer.evaluate_model(X_test, y_test)
    
    print(f"\nTest Set Accuracy: {report['accuracy']:.4f}")
    print(f"Macro F1-Score: {report['macro avg']['f1-score']:.4f}")
    
    # Feature importance
    importance = rf_optimizer.feature_importance()
    print(f"\nTop 5 Most Important Features:")
    for i, imp in enumerate(sorted(enumerate(importance), key=lambda x: x[1], reverse=True)[:5]):
        print(f"Feature {imp[0]}: {imp[1]:.4f}")
    
    return rf_optimizer

if __name__ == "__main__":
    model = train_random_forest_model()