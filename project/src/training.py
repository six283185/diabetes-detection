import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib

class ModelTrainer:
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.models = {}
        self.best_model = None
        self.best_score = 0
        
    def initialize_models(self):
        self.models = {
            'Logistic Regression': LogisticRegression(
                random_state=self.random_state, max_iter=1000
            ),
            'Random Forest': RandomForestClassifier(
                random_state=self.random_state, n_jobs=-1
            ),
            'XGBoost': XGBClassifier(
                random_state=self.random_state, n_jobs=-1, eval_metric='logloss'
            ),
            'LightGBM': LGBMClassifier(
                random_state=self.random_state, n_jobs=-1, verbose=-1
            ),
            'CatBoost': CatBoostClassifier(
                random_state=self.random_state, verbose=False
            )
        }
    
    def train_models(self, X_train, y_train, cv=5):
        results = {}
        
        for name, model in self.models.items():
            print(f"Training {name}...")
            
            cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc')
            model.fit(X_train, y_train)
            
            results[name] = {
                'model': model,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'cv_scores': cv_scores
            }
            
            print(f"{name} - CV AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
            
            if cv_scores.mean() > self.best_score:
                self.best_score = cv_scores.mean()
                self.best_model = model
        
        return results
    
    def hyperparameter_tuning(self, X_train, y_train, model_name, param_grid, cv=3, n_iter=3, scoring='roc_auc'):
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found in initialized models")
        
        print(f"Performing hyperparameter tuning for {model_name}...")
        print(f"Parameter grid: {param_grid}")
    
        from sklearn.model_selection import RandomizedSearchCV
        
        grid_search = RandomizedSearchCV(
            self.models[model_name],
            param_grid,
            n_iter=n_iter,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            random_state=self.random_state,
            verbose=1
        )
        
        print(f"Fitting {n_iter} parameter combinations with {cv}-fold CV...")
        grid_search.fit(X_train, y_train)
        
        print(f"✅ Tuning completed for {model_name}")
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best CV {scoring}: {grid_search.best_score_:.4f}")
        
        # Update the model with best parameters
        self.models[model_name] = grid_search.best_estimator_
        
        return grid_search.best_estimator_, grid_search.best_score_
    
    def get_model_feature_importance(self, model, feature_names, top_n=15):
        if hasattr(model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False).head(top_n)
            
            return importance_df
        else:
            print("Model doesn't have feature_importances_ attribute")
            return None
    
    def save_model(self, model, filepath):
        joblib.dump(model, filepath)
    
    def load_model(self, filepath):
        return joblib.load(filepath)