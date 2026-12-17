# TF-IDF Spam Classifier

A production-oriented SMS Spam Classification system built using **TF-IDF, Machine Learning, FastAPI, Streamlit, and Docker**.

The application classifies text messages into two categories:

- **Spam** – Unwanted or potentially fraudulent messages.
- **Ham** – Legitimate messages.

It uses a Scikit-learn Pipeline combining TF-IDF feature extraction (unigrams and bigrams) with a Multinomial Naive Bayes classifier. The trained model is served through a FastAPI backend, with a Streamlit frontend for interactive predictions.

---

## Features

- SMS spam detection using TF-IDF.
- Unigram and bigram text feature extraction.
- Multinomial Naive Bayes classification.
- Single-message prediction API.
- Batch prediction API.
- Prediction confidence scores.
- Interactive Streamlit frontend.
- REST API built with FastAPI.
- Dockerized API and frontend.
- Docker Compose orchestration.
- Automated API tests using Pytest.
- Health-check endpoint.
- Non-root Docker container execution.

## Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.11 |
| Machine Learning | Scikit-learn |
| Feature Extraction | TF-IDF |
| Classification | Multinomial Naive Bayes |
| Backend | FastAPI |
| Frontend | Streamlit |
| Data Processing | Pandas |
| Model Serialization | Joblib |
| Containerization | Docker |
| Orchestration | Docker Compose |
| Testing | Pytest, HTTPX |

## System Architecture

```text
             SMS Message
                  |
                  v
          Streamlit Frontend
                  |
                  v
             FastAPI
                  |
                  v
          Input Validation
                  |
                  v
           TF-IDF Vectorizer
                  |
                  v
       Multinomial Naive Bayes
                  |
                  v
          Prediction Result
                  |
          +-------+-------+
          |               |
          v               v
         HAM             SPAM
          |
          v
     Confidence Score
```

## Project Structure

```text
tfidf-spam-classifier/
│
├── .devcontainer/
│   ├── Dockerfile
│   ├── devcontainer.json
│   └── devcontainer-lock.json
│
├── data/
│   └── .gitkeep
│
├── models/
│   ├── spam_classifier.joblib
│   ├── metrics.json
│   └── .gitkeep
│
├── src/
│   ├── __init__.py
│   ├── download_data.py
│   ├── train.py
│   └── main.py
│
├── tests/
│   └── test_api.py
│
├── app.py
├── Dockerfile
├── Dockerfile.streamlit
├── docker-compose.yml
├── requirements.txt
├── .dockerignore
├── .gitignore
└── README.md
```

## Machine Learning Pipeline

The classification pipeline consists of two major components:

**1. TF-IDF Vectorization**

Converts text messages into numerical feature vectors using Term Frequency–Inverse Document Frequency.

Configuration:
- Unigrams and bigrams
- Maximum features: 10,000
- Minimum document frequency: 2
- Sublinear term frequency enabled

**2. Multinomial Naive Bayes**

The extracted TF-IDF features are passed to a Multinomial Naive Bayes classifier.

Configuration:
- Alpha: 0.5

The complete fitted pipeline is saved using Joblib and reused during inference.

## Model Evaluation

The model was evaluated on a held-out test dataset.

| Metric | Result |
|---|---:|
| Accuracy | 98% |
| Ham Precision | 0.98 |
| Ham Recall | 1.00 |
| Ham F1-score | 0.99 |
| Spam Precision | 0.99 |
| Spam Recall | 0.86 |
| Spam F1-score | 0.92 |

**Test dataset:** 1,115 messages  
- Ham: 966
- Spam: 149

These results represent one evaluation split. Performance may vary on new messages and real-world data.

## Getting Started

### Prerequisites

Install the following:

- Python 3.11
- Git
- Docker Engine
- Docker Compose

### 1. Clone the repository

```bash
git clone https://github.com/anshusharma2033/tfidf-spam-classifier.git

cd tfidf-spam-classifier
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
```

Activate it:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the dataset

```bash
python -m src.download_data
```

This downloads the UCI SMS Spam Collection dataset into the `data/` directory.

### 5. Train the model

```bash
python -m src.train
```

The training process generates:

- `models/spam_classifier.joblib`
- `models/metrics.json`

The repository also contains a previously trained model artifact.

## Running the API

Start the FastAPI development server:

```bash
uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload
```

API documentation:

http://localhost:8000/docs

Health check:

http://localhost:8000/health

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | API and model health |
| POST | `/predict` | Single-message prediction |
| POST | `/predict/batch` | Batch-message prediction |
| GET | `/docs` | Swagger API documentation |

### Single Prediction Example

Request:

```bash
curl -X POST "http://localhost:8000/predict" \
-H "Content-Type: application/json" \
-d '{"text":"Congratulations! You have won a free prize. Claim now!"}'
```

Example response:

```json
{
  "label": "spam",
  "is_spam": true,
  "confidence": 0.97
}
```

The response is illustrative. Actual predictions and confidence scores depend on the input.

### Batch Prediction Example

```bash
curl -X POST "http://localhost:8000/predict/batch" \
-H "Content-Type: application/json" \
-d '{"texts":["Hey, are we meeting today?","Claim your free cash prize now"]}'
```

## Running the Streamlit Frontend

The project includes a Streamlit interface for interacting with the spam classification API.

When running the complete application through Docker Compose, access:

http://localhost:8501

The API is available at:

http://localhost:8000

## Docker Deployment

Build and start the API and Streamlit services:

```bash
docker compose up --build -d
```

Check running containers:

```bash
docker compose ps
```

View API logs:

```bash
docker compose logs -f spam-api
```

Check API health:

```bash
curl http://localhost:8000/health
```

The Docker setup includes:
- Separate API and Streamlit containers.
- Docker Compose service orchestration.
- API health checks.
- Non-root user execution for the API container.
- Restart policies.

To stop the application:

```bash
docker compose down
```

## Running Tests

Run the API test suite:

```bash
python -m pytest -v
```

Tests cover:
- Health endpoint.
- Single-message prediction.
- Batch prediction.
- Blank input validation.
- Missing input validation.
- Invalid input type validation.
- Empty text inside batch requests.

## Production Considerations

- The same fitted TF-IDF pipeline is used during training and inference.
- Input length and batch size are bounded.
- Model artifacts should come from trusted sources.
- Confidence scores are not guarantees of prediction correctness.
- Model quality should be validated on representative, recent datasets.
- Public deployment should include authentication, HTTPS, rate limiting, monitoring, and model/data drift checks.

This project is a practical machine learning deployment baseline, not a complete enterprise security solution.

## Future Improvements

- GitHub Actions for automated testing and CI.
- Model monitoring and drift detection.
- Improved spam detection using advanced NLP techniques.
- Model versioning and experiment tracking.
- Cloud deployment.
- Authentication and API rate limiting.

## Author

**Anshu Sharma**

B.Tech – Artificial Intelligence and Data Science

GitHub: https://github.com/anshusharma2033

---

If you find this project useful, consider giving the repository a ⭐ on GitHub.