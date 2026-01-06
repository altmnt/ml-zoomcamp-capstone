# Adult Income Prediction - ML Zoomcamp Capstone Project

## 🚀 Live Demo

**Try it now:** [http://capstone1.a7e.top/](http://capstone1.a7e.top/)

The model is deployed and ready to use! Visit the link above to test predictions with an interactive web interface.

## Problem Description

This project predicts whether an individual's income exceeds $50,000 per year based on census data. This is a binary classification problem using the UCI Adult dataset (also known as Census Income dataset).

The model can be used by:
- Financial institutions for credit risk assessment
- Social services for benefit eligibility screening
- Research organizations studying income inequality
- HR departments for salary benchmarking

## Dataset

The **Adult Dataset** from the UCI Machine Learning Repository contains census data extracted from the 1994 Census database.

- **Training samples**: 32,561
- **Test samples**: 16,281
- **Features**: 14 attributes (6 continuous, 8 categorical)
- **Target**: Income category (>50K or <=50K)

YOU CAN DOWNLOAD IT HERE:
https://www.cs.toronto.edu/~delve/data/adult/desc.html

### Features:
- **Numerical**: age, fnlwgt, education-num, capital-gain, capital-loss, hours-per-week
- **Categorical**: workclass, education, marital-status, occupation, relationship, race, sex, native-country

Dataset source: UCI Machine Learning Repository

## Project Structure

```
capstone-3/
├── notebook.ipynb          # EDA and model experimentation
├── train.py                # Model training script
├── predict.py              # Flask prediction service
├── Dockerfile              # Docker configuration
├── requirements.txt        # Python dependencies
├── adult.tar.gz            # Dataset (compressed)
├── data/                   # Extracted dataset
├── models/                 # Trained model artifacts
└── README.md              # This file
```

## Installation and Setup

### Local Setup (without Docker)

1. **Clone or navigate to the project directory**:
```bash
cd /Users/spgtty/edu/ml-zoomcamp/capstone-3
```

2. **Create and activate virtual environment**:
```bash
python -m venv venv
source venv/bin/activate  # On macOS/Linux
# or
venv\Scripts\activate     # On Windows
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **Train the model**:
```bash
python train.py
```

5. **Run the prediction service**:
```bash
python predict.py
```

The service will be available at `http://localhost:9696`

### Docker Setup (Recommended for deployment)

1. **Build the Docker image**:
```bash
docker build -t adult-income-predictor .
```

2. **Run the container**:
```bash
docker run -p 9696:9696 adult-income-predictor
```

The service will be available at `http://localhost:9696`

## Model Details

### Models Evaluated

Three models were compared in the notebook:
1. **Logistic Regression** - Baseline linear model
2. **Linear Regression** - For comparison purposes
3. **XGBoost** - Final selected model ✓

### Final Model: XGBoost Classifier

**Hyperparameters**:
- n_estimators: 100
- max_depth: 6
- learning_rate: 0.1
- random_state: 42

**Performance** (approximate):
- Test Accuracy: ~87%
- Test AUC-ROC: ~0.92

The XGBoost model was selected due to its superior performance in handling both categorical and numerical features, and its robustness to overfitting.

## API Usage

### Endpoints

1. **GET /** - Service information
2. **GET /health** - Health check
3. **POST /predict** - Make predictions
4. **GET /predict_example** - Example prediction

### Making Predictions

**Single prediction**:
```bash
curl -X POST http://localhost:9696/predict \
  -H "Content-Type: application/json" \
  -d '{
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
  }'
```

**Response**:
```json
{
  "prediction": "<=50K",
  "probability": {
    "<=50K": 0.85,
    ">50K": 0.15
  }
}
```

**Test with example**:
```bash
curl http://localhost:9696/predict_example
```

### Python Client Example

```python
import requests

data = {
    "age": 52,
    "workclass": "Self-emp-inc",
    "fnlwgt": 287927,
    "education": "HS-grad",
    "education-num": 9,
    "marital-status": "Married-civ-spouse",
    "occupation": "Exec-managerial",
    "relationship": "Wife",
    "race": "White",
    "sex": "Female",
    "capital-gain": 15024,
    "capital-loss": 0,
    "hours-per-week": 40,
    "native-country": "United-States"
}

response = requests.post('http://localhost:9696/predict', json=data)
print(response.json())
```

## Files Description

### notebook.ipynb
Jupyter notebook containing:
- Data loading and extraction
- Exploratory Data Analysis (EDA)
- Feature engineering
- Model training and comparison (Logistic Regression, Linear Regression, XGBoost)
- Model evaluation and visualization
- Feature importance analysis

### train.py
Standalone training script that:
- Extracts and loads the dataset
- Performs data preprocessing (encoding, scaling)
- Trains the XGBoost model
- Saves the model and preprocessing objects to `models/model.pkl`

### predict.py
Flask web service that:
- Loads the trained model
- Provides REST API endpoints for predictions
- Handles single and batch predictions
- Includes input validation and error handling

### Dockerfile
Containerizes the application:
- Uses Python 3.11 slim image
- Installs dependencies
- Trains model during build (optional)
- Runs prediction service with Gunicorn

## Development

### Running Locally for Development

```bash
# Activate virtual environment
source venv/bin/activate

# Run with Flask development server
python predict.py
```

### Running Tests

```bash
# Test the API
curl http://localhost:9696/health
curl http://localhost:9696/predict_example
```

## Deployment Notes

- The Docker container trains the model during build time for reproducibility
- For production, consider training separately and mounting the model as a volume
- Gunicorn is used as WSGI server for better performance
- Default port: 9696 (can be changed in Dockerfile or predict.py)

## Dependencies

Main dependencies:
- pandas: Data manipulation
- numpy: Numerical operations
- scikit-learn: Preprocessing and evaluation
- xgboost: Machine learning model
- flask: Web framework
- gunicorn: WSGI server

See `requirements.txt` for complete list with versions.

## Future Improvements

- [ ] Add model versioning
- [ ] Implement CI/CD pipeline
- [ ] Add monitoring and logging
- [ ] Deploy to cloud (AWS/GCP/Azure)
- [ ] Add batch prediction endpoint
- [ ] Implement model retraining pipeline
- [ ] Add unit tests and integration tests
- [ ] Create web UI for predictions

## License

This project is for educational purposes as part of the ML Zoomcamp course.

## Author

ML Zoomcamp Capstone Project - 2026

## Acknowledgments

- Dataset: UCI Machine Learning Repository
- Course: DataTalks.Club ML Zoomcamp
