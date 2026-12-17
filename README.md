# TF-IDF Spam Classifier — FastAPI + Docker + Dev Container

A small, production-oriented text classification service. It uses a scikit-learn
pipeline containing `TfidfVectorizer` (unigrams + bigrams) and `MultinomialNB`.
The API returns `spam` or `ham` (not spam), plus a model probability score.

## Project structure

```text
tfidf-spam-classifier/
├── .devcontainer/
│   ├── devcontainer.json
│   └── Dockerfile
├── data/
│   └── .gitkeep
├── models/
│   └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── download_data.py
│   ├── train.py
│   └── main.py
├── tests/
│   └── test_api.py
├── .dockerignore
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## 1. Open the project in VS Code Dev Container

1. Extract/open this project folder in VS Code.
2. Install the **Dev Containers** extension if it is not already installed.
3. Press `Ctrl+Shift+P` → choose **Dev Containers: Reopen in Container**.
4. Wait for the image build and Python dependencies to finish.
5. Open VS Code's integrated terminal. You should be inside the Dev Container.

The Dev Container includes Docker-in-Docker, so Docker commands can be run from
its terminal. The API uses port `8000`; it does not use or replace port `5000`.

## 2. Download the training dataset

From the project root, inside the Dev Container terminal:

```bash
python -m src.download_data
```

This downloads the public UCI SMS Spam Collection dataset into
`data/SMSSpamCollection`. The raw dataset is intentionally excluded from Git
and from the production Docker image.

## 3. Train and evaluate the model

```bash
python -m src.train
```

This creates:

- `models/spam_classifier.joblib` — the complete fitted TF-IDF + classifier pipeline.
- `models/metrics.json` — held-out test metrics and confusion matrix.

Do not start the API until training has completed successfully.

## 4. Run the API directly inside the Dev Container

```bash
uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload
```

Open `http://localhost:8000/docs` for interactive Swagger documentation.
Health endpoint: `http://localhost:8000/health`.

Example request:

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text":"Congratulations! You have won a free prize. Call now!"}'
```

Example batch request:

```bash
curl -X POST "http://localhost:8000/predict/batch" \
  -H "Content-Type: application/json" \
  -d '{"texts":["Hey, are we meeting today?","Claim your free cash prize now"]}'
```

## 5. Build and run the production Docker container

Stop the local Uvicorn development server with `Ctrl+C`, then run:

```bash
docker compose up --build -d
docker compose ps
docker compose logs -f spam-api
```

Test the container:

```bash
curl http://localhost:8000/health
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text":"You have won a free gift. Claim now!"}'
```

Stop it:

```bash
docker compose down
```

The Compose service maps only port `8000`. It does not stop, remove, or
reconfigure any other container, including a local registry on port `5000`.

## 6. Run tests

```bash
pytest -q
```

## API reference

- `GET /health` — readiness check; returns 503 if the model is not loaded.
- `POST /predict` — classify one text.
- `POST /predict/batch` — classify up to 32 texts in one request.
- `GET /docs` — Swagger UI.

Example response:

```json
{
  "label": "spam",
  "is_spam": true,
  "confidence": 0.97
}
```

`confidence` is the probability assigned by the fitted Naive Bayes model. It
is not a guarantee that the prediction is correct.

## Important production notes

- Training and inference use the exact same saved scikit-learn pipeline, so
  TF-IDF vocabulary and IDF weights are preserved at inference time.
- Input length and batch size are bounded.
- The container runs as a non-root user and has a health check.
- Pin and regularly update dependencies; scan images and dependencies in CI.
- Validate model quality on representative, recent data before real deployment.
- `joblib` model files must come from a trusted source. Loading an untrusted
  serialized model can execute arbitrary code.
- This is a practical baseline, not a complete enterprise deployment. Add
  authentication, TLS termination, rate limiting, monitoring, and model/data
  drift checks before exposing it publicly.
