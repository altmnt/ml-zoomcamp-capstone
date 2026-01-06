#!/usr/bin/env python3
"""
Test script for the prediction service
"""

import requests
import json

# Base URL
BASE_URL = "http://localhost:9696"

def test_health():
    """Test health endpoint"""
    print("Testing /health endpoint...")
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}\n")

def test_home():
    """Test home endpoint"""
    print("Testing / endpoint...")
    response = requests.get(BASE_URL)
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}\n")

def test_predict_example():
    """Test example prediction endpoint"""
    print("Testing /predict_example endpoint...")
    response = requests.get(f"{BASE_URL}/predict_example")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}\n")

def test_predict_single():
    """Test single prediction"""
    print("Testing /predict with single input (high income example)...")
    
    data = {
        "age": 52,
        "workclass": "Self-emp-inc",
        "fnlwgt": 287927,
        "education": "Doctorate",
        "education-num": 16,
        "marital-status": "Married-civ-spouse",
        "occupation": "Prof-specialty",
        "relationship": "Husband",
        "race": "White",
        "sex": "Male",
        "capital-gain": 15024,
        "capital-loss": 0,
        "hours-per-week": 50,
        "native-country": "United-States"
    }
    
    response = requests.post(f"{BASE_URL}/predict", json=data)
    print(f"Status: {response.status_code}")
    print(f"Input: {json.dumps(data, indent=2)}")
    print(f"Response: {json.dumps(response.json(), indent=2)}\n")

def test_predict_low_income():
    """Test prediction for low income example"""
    print("Testing /predict with single input (low income example)...")
    
    data = {
        "age": 25,
        "workclass": "Private",
        "fnlwgt": 100000,
        "education": "HS-grad",
        "education-num": 9,
        "marital-status": "Never-married",
        "occupation": "Handlers-cleaners",
        "relationship": "Not-in-family",
        "race": "White",
        "sex": "Male",
        "capital-gain": 0,
        "capital-loss": 0,
        "hours-per-week": 20,
        "native-country": "United-States"
    }
    
    response = requests.post(f"{BASE_URL}/predict", json=data)
    print(f"Status: {response.status_code}")
    print(f"Input: {json.dumps(data, indent=2)}")
    print(f"Response: {json.dumps(response.json(), indent=2)}\n")

def test_predict_batch():
    """Test batch prediction"""
    print("Testing /predict with batch input...")
    
    data = [
        {
            "age": 39,
            "workclass": "State-gov",
            "fnlwgt": 77516,
            "education": "Bachelors",
            "education-num": 13,
            "marital-status": "Never-married",
            "occupation": "Adm-clerical",
            "relationship": "Not-in-family",
            "race": "White",
            "sex": "Male",
            "capital-gain": 2174,
            "capital-loss": 0,
            "hours-per-week": 40,
            "native-country": "United-States"
        },
        {
            "age": 50,
            "workclass": "Self-emp-inc",
            "fnlwgt": 83311,
            "education": "Masters",
            "education-num": 14,
            "marital-status": "Married-civ-spouse",
            "occupation": "Exec-managerial",
            "relationship": "Husband",
            "race": "White",
            "sex": "Male",
            "capital-gain": 0,
            "capital-loss": 0,
            "hours-per-week": 60,
            "native-country": "United-States"
        }
    ]
    
    response = requests.post(f"{BASE_URL}/predict", json=data)
    print(f"Status: {response.status_code}")
    print(f"Number of predictions: {len(data)}")
    print(f"Response: {json.dumps(response.json(), indent=2)}\n")

def main():
    """Run all tests"""
    print("="*80)
    print("Adult Income Prediction Service - Test Suite")
    print("="*80)
    print()
    
    try:
        test_home()
        test_health()
        test_predict_example()
        test_predict_single()
        test_predict_low_income()
        test_predict_batch()
        
        print("="*80)
        print("All tests completed!")
        print("="*80)
        
    except requests.exceptions.ConnectionError:
        print("ERROR: Could not connect to the service.")
        print("Make sure the service is running on http://localhost:9696")
        print("\nTo start the service, run:")
        print("  python predict.py")
        print("or")
        print("  docker run -p 9696:9696 adult-income-predictor")

if __name__ == "__main__":
    main()
