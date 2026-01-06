FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY predict.py .
COPY static/ ./static/

# Copy pre-trained model
COPY models/ ./models/

# Expose port
EXPOSE 9696

# Run the prediction service
CMD ["gunicorn", "--bind", "0.0.0.0:9696", "--workers", "1", "predict:app"]
