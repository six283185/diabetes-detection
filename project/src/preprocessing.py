import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import joblib

class DataPreprocessor:
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.preprocessor = None
        self.feature_names = None
        
    def get_feature_types(self, X):
        """Identify numerical and categorical features"""
        numerical_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
        categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
        
        # Remove target if present
        if 'diagnosed_diabetes' in numerical_features:
            numerical_features.remove('diagnosed_diabetes')
            
        return numerical_features, categorical_features
    
    def create_preprocessor(self, numerical_features, categorical_features):
        """Create preprocessing pipeline"""
        numerical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numerical_transformer, numerical_features),
                ('cat', categorical_transformer, categorical_features)
            ]
        )
        
        return preprocessor
    
    def fit(self, X):
        """Fit preprocessor on training data"""
        numerical_features, categorical_features = self.get_feature_types(X)
        self.preprocessor = self.create_preprocessor(numerical_features, categorical_features)
        self.preprocessor.fit(X)
        
        if categorical_features:
            cat_encoder = self.preprocessor.named_transformers_['cat'].named_steps['onehot']
            cat_features = cat_encoder.get_feature_names_out(categorical_features)
            self.feature_names = numerical_features + cat_features.tolist()
        else:
            self.feature_names = numerical_features
            
        return self
    
    def transform(self, X):
        if self.preprocessor is None:
            raise ValueError("Preprocessor not fitted yet. Call fit() first.")
        
        X_transformed = self.preprocessor.transform(X)
        return X_transformed
    
    def fit_transform(self, X):
        return self.fit(X).transform(X)
    
    def save(self, filepath):
        joblib.dump(self.preprocessor, filepath)
    
    def load(self, filepath):
        self.preprocessor = joblib.load(filepath)
        return self

def handle_outliers(df, method='IQR'):
    df_clean = df.copy()
    numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns
    
    for col in numerical_cols:
        if col in ['diagnosed_diabetes', 'patient_id']:
            continue
            
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        if method == 'clip':
            df_clean[col] = df[col].clip(lower_bound, upper_bound)
        elif method == 'remove':
            df_clean = df_clean[(df_clean[col] >= lower_bound) & (df_clean[col] <= upper_bound)]
    
    return df_clean