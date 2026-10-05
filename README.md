# VisionML API — Production ML Model Serving & Computer Vision Platform

Backend API for **registering vision models**, **running inference** (classification, detection, embeddings), **logging predictions**, **A/B testing**, **dataset evaluation**, and **operational monitoring**. Built to demonstrate **ML engineering**, **computer vision pipelines**, **model serving**, and **MLOps-style** patterns to recruiters and hiring managers.

**Latest:** Vision-language explain agent (`POST /api/agents/explain`) with Celery worker `vision.run_explain_agent`.

## Architecture (ASCII)

**End-to-end flow**

```
Image Input -> Preprocessing -> Model Registry -> Inference Engine (ONNX / PyTorch / sklearn)
    -> Postprocessing -> Predictions
                              |
                              +-- A/B Testing -> Model Comparison
                              |
                              +-- Dataset -> Evaluation -> Metrics
```

**Component diagram**

```
                         +------------------+
   Image Input --------> |  Preprocessing   |
   (upload / base64)     | OpenCV / Pillow  |
                         +--------+---------+
                                  |
                                  v
                         +------------------+
                         |  Model Registry  |
                         | artifacts + LRU  |
                         +--------+---------+
                                  |
          +-----------------------+-----------------------+
          |                       |                       |
          v                       v                       v
 +----------------+    +-------------------+    +------------------+
 | ONNX Runtime   |    | PyTorch (JIT/nn)  |    | scikit-learn     |
 | Inference      |    | Inference         |    | predict_proba    |
 +--------+-------+    +---------+---------+    +---------+--------+
          |                      |                        |
          +----------------------+--------+---------------+
                                 v
                         +------------------+
                         |  Postprocessing  |
                         | labels / bbox /  |
                         | confidences      |
                         +--------+---------+
                                  |
              +-------------------+--------------------+
              |                                        |
              v                                        v
     +----------------+                       +----------------+
     | Predictions    |                       | A/B Testing    |
     | + logs + stats |                       | traffic split  |
     +----------------+                       +--------+-------+
                                                       |
                                                       v
                                              +----------------+
                                              | Dataset eval   |
                                              | metrics / CM   |
                                              +----------------+
```

## Model serving pipeline

1. **Register** a model via `POST /api/models/upload` (artifact stored under `MODEL_REGISTRY_PATH`, metadata in Postgres).
2. **Load** on demand into an **LRU in-memory cache** (`ModelRegistry`) to bound RAM.
3. **Preprocess** images (resize, normalize, RGB/BGR) consistently with training-time config (`preprocessing_config` JSON).
4. **Infer** using **ONNX Runtime**, **PyTorch**, or **sklearn** (TensorFlow/Keras optional if installed).
5. **Postprocess** outputs into structured **labels**, **confidences**, and optional **bounding boxes** (detection layouts).
6. **Persist** `PredictionLog` rows, update rolling **latency** and **prediction counts** on `MLModel`.

## Computer vision preprocessing

- **Decode & validate**: size limits, corruption checks (Pillow + OpenCV).
- **Resize / letterbox-style resize** via OpenCV `INTER_AREA`.
- **Normalize** with ImageNet-style mean/std (configurable).
- **Augment** (flip, rotate, brightness, contrast) for dataset preparation.
- **Embeddings**: L2-normalized **ResNet-18** (ImageNet weights) vectors for **similarity search** demos (`ImageProcessor.extract_features` / `compute_similarity`).

## A/B testing workflow

1. Create test with **model A**, **model B**, and **traffic split** (`POST /api/ab-tests`).
2. **Start** (`POST /api/ab-tests/{id}/start`) → `route_request` assigns traffic stochastically.
3. Optionally use **`POST /api/predict/ab/{test_id}`** so routing increments `total_requests`.
4. Record human or business **feedback** (`POST /api/ab-tests/{id}/record` with `feedback`: `a` / `b`).
5. **Evaluate** (`POST /api/ab-tests/{id}/evaluate`) → approximate **two-proportion z-test**, optional **winner** + completed status.

## Example prediction response (JSON)

```json
{
  "model_id": 3,
  "model_name": "coco_detector",
  "model_type": "object_detection",
  "framework": "onnx",
  "latency_ms": 42,
  "predictions": [
    {
      "label": "person",
      "confidence": 0.91,
      "bbox": { "x1": 120.0, "y1": 80.0, "x2": 300.0, "y2": 400.0 }
    }
  ],
  "raw_metadata": { "input_shape": [1, 3, 640, 640] }
}
```

## Supported model types

| Type             | Role                                      | Postprocessing                         |
|-----------------|-------------------------------------------|----------------------------------------|
| classification | Image → class probabilities               | Top-k softmax / logits                 |
| object_detection | Boxes + classes                         | Rows `[cls, score, x1,y1,x2,y2]`       |
| embedding      | Similarity / search                       | Vector + cosine helpers                |
| segmentation   | Treated like dense classification logits | Top labels per-pixel (extend as needed) |
| custom         | Generic logits / probs                    | Same as classification                 |

## Monitoring & observability

- **Health**: DB probe + Redis ping — `GET /api/monitoring/health`
- **Loaded models**: LRU cache snapshot — `GET /api/monitoring/models`
- **Recent predictions** — `GET /api/monitoring/predictions`
- **Latency percentiles** (p50 / p95 / p99) — `GET /api/monitoring/latency`
- **Accuracy trends** (when `was_correct` is populated) — `GET /api/monitoring/accuracy`

## API endpoints (summary)

| Area        | Method & path |
|------------|----------------|
| Auth       | `POST /api/auth/register`, `POST /api/auth/token`, `GET /api/auth/me` |
| API keys   | `POST /api/auth/api-keys`, `GET /api/auth/api-keys` |
| Models     | `GET/POST/PATCH/DELETE /api/models`, `POST /api/models/upload`, `POST .../activate`, `POST .../deactivate`, `GET .../metrics`, `POST/GET .../versions` |
| Predict    | `POST /api/predict`, `POST /api/predict/json`, `POST /api/predict/batch`, `POST /api/predict/{model_id}`, `POST /api/predict/ab/{test_id}` |
| A/B tests  | `CRUD /api/ab-tests`, `POST .../start`, `POST .../stop`, `POST .../evaluate`, `GET .../results`, `POST .../record` |
| Datasets   | `CRUD /api/datasets`, `POST .../images`, `POST .../evaluate`, `GET .../compare`, `GET .../distribution` |
| Monitoring | `GET /api/monitoring/*` |

## Tech stack

| Layer        | Choices |
|-------------|---------|
| API         | **FastAPI**, Pydantic v2, Uvicorn |
| Data        | **SQLAlchemy 2 async**, **asyncpg**, PostgreSQL |
| Queue       | **Celery**, **Redis** |
| **CV**      | **OpenCV (headless)**, Pillow, NumPy |
| **ML**      | **ONNX Runtime**, **PyTorch**, **torchvision**, **scikit-learn** |
| Auth        | JWT (PyJWT), bcrypt (passlib), API keys (SHA-256 hash at rest) |

## Project structure

```
app/
  main.py                 # FastAPI app + CORS + routers
  core/                   # settings, DB, security, dependencies
  models/                 # SQLAlchemy ORM (users, ML entities)
  schemas/                # Pydantic request/response models
  api/routes/             # HTTP routers
  services/ml/            # registry, inference, CV, A/B, evaluation
  tasks/                  # Celery app + long-running ML jobs
tests/
```

## Run locally

```bash
cp .env.example .env
# edit SECRET_KEY and DATABASE_URL
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## Docker

```bash
export SECRET_KEY=$(openssl rand -hex 32)
docker compose up --build
```

API: `http://localhost:8000/docs`

## Celery worker

```bash
celery -A app.tasks.celery_app worker --loglevel=info
```

Tasks: `batch_prediction_task`, `model_evaluation_task`, `dataset_import_task`.

## Scaling notes

- **Horizontal scaling**: run **stateless API** replicas; **shared Postgres**; **Redis** for Celery; **shared volume** or object storage for `MODEL_REGISTRY_PATH` / `STORAGE_PATH`.
- **GPU**: set `ONNX_PROVIDERS=CUDAExecutionProvider` (with CUDA-enabled ORT / drivers).
- **Cold start**: preload hot models in lifespan hooks; tune **LRU size** in `model_registry.py`.
- **Production**: replace `create_all` with **Alembic** migrations; add **Prometheus** metrics and structured logging.

## CI/CD

GitHub Actions pipeline: lint (ruff) → test (pytest) → Docker build with multi-stage caching.

## Observability

- **Model Metrics**: Prediction latency (p50/p95/p99), accuracy trends, throughput
- **Infrastructure**: GPU utilization, memory usage, model load times
- **Prometheus**: `/api/monitoring/metrics` endpoint
- **Alerting**: Model degradation detection, latency SLA violations

## Cloud Deployment — ML Pipeline

- **AWS SageMaker**: Model training, hyperparameter tuning, hosted endpoints
- **AWS ECR**: Container registry for inference images
- **AWS S3**: Model artifact storage, dataset versioning
- **MLflow on EC2**: Experiment tracking and model registry
- **AWS Lambda**: Lightweight inference for low-latency predictions
- **GPU Instances**: g4dn/g5 for PyTorch/ONNX inference at scale

## License

MIT (or your choice — add a `LICENSE` file before publishing).
