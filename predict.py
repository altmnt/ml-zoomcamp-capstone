#!/usr/bin/env python3
"""
Prediction service for Adult Income Prediction Model
Flask web service that loads the trained model and serves predictions
"""

from flask import Flask, request, jsonify, send_from_directory
import pickle
import pandas as pd
import numpy as np
import os

app = Flask(__name__, static_folder='static')

# Global variable to store model artifacts
model_artifacts = None


def load_model():
    """Load the trained model and preprocessing objects"""
    global model_artifacts
    
    model_path = 'models/model.pkl'
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}. Please run train.py first.")
    
    with open(model_path, 'rb') as f:
        model_artifacts = pickle.load(f)
    
    print("Model loaded successfully!")
    print(f"Features: {model_artifacts['feature_columns']}")


# Load model on module import (for Gunicorn)
load_model()


def preprocess_input(data):
    """Preprocess input data for prediction"""
    # Convert to DataFrame if dict
    if isinstance(data, dict):
        df = pd.DataFrame([data])
    else:
        df = pd.DataFrame(data)
    
    # Encode categorical features
    for col in model_artifacts['categorical_features']:
        if col in df.columns:
            le = model_artifacts['label_encoders'][col]
            # Handle unknown categories
            try:
                df[col + '_encoded'] = le.transform(df[col])
            except ValueError as e:
                # If unknown category, use most frequent value
                print(f"Warning: Unknown category in {col}. Using default encoding.")
                df[col + '_encoded'] = 0
        else:
            # If column missing, use default value
            df[col + '_encoded'] = 0
    
    # Ensure all numerical features are present
    for col in model_artifacts['numerical_features']:
        if col not in df.columns:
            df[col] = 0
    
    # Select features in correct order
    X = df[model_artifacts['feature_columns']]
    
    return X


@app.route('/')
def home():
    """Serve the HTML interface"""
    return send_from_directory('static', 'index.html')


@app.route('/api')
def api_info():
    """API information endpoint"""
    return jsonify({
        'service': 'Adult Income Prediction API',
        'version': '1.0',
        'endpoints': {
            '/predict': 'POST - Predict income category',
            '/health': 'GET - Health check',
            '/api': 'GET - API information'
        },
        'model': 'XGBoost Classifier'
    })


@app.route('/health')
def health():
    """Health check endpoint"""
    if model_artifacts is None:
        return jsonify({'status': 'error', 'message': 'Model not loaded'}), 500
    
    return jsonify({
        'status': 'healthy',
        'model_loaded': True
    })


@app.route('/predict', methods=['POST'])
def predict():
    """Prediction endpoint"""
    try:
        # Get JSON data from request
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Handle both single prediction and batch predictions
        if isinstance(data, dict) and not any(isinstance(v, list) for v in data.values()):
            # Single prediction
            input_data = [data]
        elif isinstance(data, list):
            # Batch prediction
            input_data = data
        else:
            # Dictionary with lists
            input_data = data
        
        # Preprocess input
        X = preprocess_input(input_data)
        
        # Make predictions
        predictions = model_artifacts['model'].predict(X)
        probabilities = model_artifacts['model'].predict_proba(X)
        
        # Format results
        results = []
        for i in range(len(predictions)):
            results.append({
                'prediction': '>50K' if predictions[i] == 1 else '<=50K',
                'probability': {
                    '<=50K': float(probabilities[i][0]),
                    '>50K': float(probabilities[i][1])
                }
            })
        
        # Return single result or list based on input
        if len(results) == 1:
            return jsonify(results[0])
        else:
            return jsonify({'predictions': results})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/predict_example', methods=['GET'])
def predict_example():
    """Example prediction to demonstrate API usage"""
    example_input = {
        'age': 39,
        'workclass': 'State-gov',
        'fnlwgt': 77516,
        'education': 'Bachelors',
        'education-num': 13,
        'marital-status': 'Never-married',
        'occupation': 'Adm-clerical',
        'relationship': 'Not-in-family',
        'race': 'White',
        'sex': 'Male',
        'capital-gain': 2174,
        'capital-loss': 0,
        'hours-per-week': 40,
        'native-country': 'United-States'
    }
    
    X = preprocess_input(example_input)
    prediction = model_artifacts['model'].predict(X)[0]
    probability = model_artifacts['model'].predict_proba(X)[0]
    
    return jsonify({
        'example_input': example_input,
        'prediction': '>50K' if prediction == 1 else '<=50K',
        'probability': {
            '<=50K': float(probability[0]),
            '>50K': float(probability[1])
        }
    })


if __name__ == '__main__':
    # Model already loaded at module level
    print("Starting Flask server...")
    
    # Run the app
    app.run(host='0.0.0.0', port=9696, debug=True)
