#!/usr/bin/env python3
"""
Training script for Adult Income Prediction Model
Trains XGBoost classifier and saves the model along with preprocessing objects
"""

import pandas as pd
import numpy as np
import pickle
import os
import tarfile
import gzip
import shutil
from sklearn.preprocessing import LabelEncoder, StandardScaler
import xgboost as xgb
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report


def extract_data():
    """Extract adult dataset from tar.gz if needed"""
    data_dir = 'data'
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
        print(f"Created directory: {data_dir}")

    # Extract tar.gz file
    tar_path = 'adult.tar.gz'
    if not os.path.exists(os.path.join(data_dir, 'adult.data')):
        print("Extracting data files...")
        with tarfile.open(tar_path, 'r:gz') as tar:
            tar.extractall(data_dir)
        
        # Extract gzipped data files
        source_dir = os.path.join(data_dir, 'adult', 'Source')
        
        # Extract adult.data.gz
        with gzip.open(os.path.join(source_dir, 'adult.data.gz'), 'rb') as f_in:
            with open(os.path.join(data_dir, 'adult.data'), 'wb') as f_out:
                shutil.copyfileobj(f_in, f_out)
        print(f"Extracted adult.data")
        
        # Extract adult.test.gz
        with gzip.open(os.path.join(source_dir, 'adult.test.gz'), 'rb') as f_in:
            with open(os.path.join(data_dir, 'adult.test'), 'wb') as f_out:
                shutil.copyfileobj(f_in, f_out)
        print(f"Extracted adult.test")
    else:
        print("Data files already exist")


def load_data():
    """Load training and test datasets"""
    print("\nLoading data...")
    column_names = [
        'age', 'workclass', 'fnlwgt', 'education', 'education-num',
        'marital-status', 'occupation', 'relationship', 'race', 'sex',
        'capital-gain', 'capital-loss', 'hours-per-week', 'native-country', 'income'
    ]
    
    train_df = pd.read_csv('data/adult.data', names=column_names, sep=',\s*', 
                          engine='python', na_values='?')
    test_df = pd.read_csv('data/adult.test', names=column_names, sep=',\s*', 
                         engine='python', na_values='?', skiprows=1)
    
    print(f"Training data shape: {train_df.shape}")
    print(f"Test data shape: {test_df.shape}")
    
    return train_df, test_df


def preprocess_data(train_df, test_df):
    """Preprocess the data: handle missing values, encode categoricals"""
    print("\nPreprocessing data...")
    
    # Clean income labels
    train_df['income'] = train_df['income'].str.strip()
    test_df['income'] = test_df['income'].str.strip().str.replace('.', '', regex=False)
    
    # Combine for consistent preprocessing
    train_df['dataset'] = 'train'
    test_df['dataset'] = 'test'
    df_combined = pd.concat([train_df, test_df], ignore_index=True)
    
    # Define features
    numerical_features = ['age', 'fnlwgt', 'education-num', 'capital-gain', 
                         'capital-loss', 'hours-per-week']
    categorical_features = ['workclass', 'education', 'marital-status', 'occupation', 
                           'relationship', 'race', 'sex', 'native-country']
    
    # Handle missing values
    print(f"Missing values before filling:")
    print(df_combined[numerical_features + categorical_features].isnull().sum())
    
    # Fill numerical missing values with median
    for col in numerical_features:
        if df_combined[col].isnull().any():
            median_val = df_combined[col].median()
            df_combined[col].fillna(median_val, inplace=True)
            print(f"Filled {col} with median: {median_val}")
    
    # Fill categorical missing values with mode (most frequent)
    for col in categorical_features:
        if df_combined[col].isnull().any():
            mode_val = df_combined[col].mode()[0]
            df_combined[col].fillna(mode_val, inplace=True)
            print(f"Filled {col} with mode: {mode_val}")
    
    print(f"\nMissing values after filling:")
    print(df_combined[numerical_features + categorical_features].isnull().sum())
    
    # Encode target variable
    df_combined['income_binary'] = (df_combined['income'] == '>50K').astype(int)
    
    # Encode categorical variables
    label_encoders = {}
    for col in categorical_features:
        le = LabelEncoder()
        df_combined[col + '_encoded'] = le.fit_transform(df_combined[col])
        label_encoders[col] = le
    
    # Select features for modeling
    feature_columns = numerical_features + [col + '_encoded' for col in categorical_features]
    
    # Split back into train and test
    train_processed = df_combined[df_combined['dataset'] == 'train'].copy()
    test_processed = df_combined[df_combined['dataset'] == 'test'].copy()
    
    X_train = train_processed[feature_columns]
    y_train = train_processed['income_binary']
    
    X_test = test_processed[feature_columns]
    y_test = test_processed['income_binary']
    
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train, y_train, X_test, y_test, label_encoders, scaler, feature_columns, numerical_features, categorical_features


def train_model(X_train, y_train, X_test, y_test):
    """Train XGBoost model"""
    print("\n" + "="*80)
    print("Training XGBoost Model")
    print("="*80)
    
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        eval_metric='logloss'
    )
    
    model.fit(X_train, y_train)
    
    # Evaluate
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    y_train_proba = model.predict_proba(X_train)[:, 1]
    y_test_proba = model.predict_proba(X_test)[:, 1]
    
    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    train_auc = roc_auc_score(y_train, y_train_proba)
    test_auc = roc_auc_score(y_test, y_test_proba)
    
    print(f"\nModel Performance:")
    print(f"Train Accuracy: {train_acc:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Train AUC-ROC: {train_auc:.4f}")
    print(f"Test AUC-ROC: {test_auc:.4f}")
    
    print("\nTest Classification Report:")
    print(classification_report(y_test, y_test_pred))
    
    return model


def save_model(model, label_encoders, scaler, feature_columns, numerical_features, categorical_features):
    """Save model and preprocessing objects"""
    print("\nSaving model and preprocessing objects...")
    
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    # Save everything in one pickle file
    model_artifacts = {
        'model': model,
        'label_encoders': label_encoders,
        'scaler': scaler,
        'feature_columns': feature_columns,
        'numerical_features': numerical_features,
        'categorical_features': categorical_features
    }
    
    with open('models/model.pkl', 'wb') as f:
        pickle.dump(model_artifacts, f)
    
    print("Model saved to models/model.pkl")


def main():
    """Main training pipeline"""
    print("="*80)
    print("Adult Income Prediction - Model Training")
    print("="*80)
    
    # Extract data
    extract_data()
    
    # Load data
    train_df, test_df = load_data()
    
    # Preprocess
    X_train, y_train, X_test, y_test, label_encoders, scaler, feature_columns, numerical_features, categorical_features = preprocess_data(train_df, test_df)
    
    # Train model
    model = train_model(X_train, y_train, X_test, y_test)
    
    # Save model
    save_model(model, label_encoders, scaler, feature_columns, numerical_features, categorical_features)
    
    print("\n" + "="*80)
    print("Training completed successfully!")
    print("="*80)


if __name__ == "__main__":
    main()
