import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import os

def load_dataset(file_path):
    print(f"Loading dataset from {file_path}")
    df = pd.read_csv(file_path)
    
    print(f"Dataset shape: {df.shape}")
    return df

def split_data(df, target_col='diagnosed_diabetes', test_size=0.2, random_state=42):
    """
    Split data into train and test sets
    """
    from sklearn.model_selection import train_test_split
    
    X = df.drop(columns=[target_col, 'patient_id', 'diabetes_stage'], errors='ignore')
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")
    print(f"Target distribution - Train: {y_train.mean():.3f}, Test: {y_test.mean():.3f}")
    
    return X_train, X_test, y_train, y_test