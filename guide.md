# Private reference — VisionML API (recruiter & interview prep)

> Keep this file out of public talking points if you treat it as personal notes; the **README** is the public portfolio surface.

## What this project signals

- **ML engineering**: consistent preprocessing, multi-framework inference, postprocessing contracts, evaluation metrics, batch/offline jobs.
- **Computer vision**: OpenCV decode/resize, normalization, augmentation, pretrained **embedding** extraction, detection output parsing.
- **Model serving**: artifact storage, version records, process-level **LRU cache**, latency and prediction logging.
- **MLOps patterns**: **A/B routing**, dataset registry, **Celery** workers, health checks, configurable execution providers (CPU/GPU ONNX).

## How to explain the model registry

- **Persistence**: filesystem path per `(name, version)` + **Postgres row** (`MLModel`) for metadata and governance (`is_active`, `is_default`, metrics).
- **Runtime**: `ModelRegistry.load_model` builds framework-specific handles (**ONNX InferenceSession**, **TorchScript / torch.load**, **joblib** sklearn).
- **Memory**: **LRU eviction** prevents unbounded RAM growth when many models are registered.

## How to explain A/B testing here

- **Routing**: `traffic_split_percent` is the probability of choosing **model A**; each routed request increments `total_requests`.
- **Feedback**: `record_result` turns explicit labels (`a` / `b`) or high-confidence heuristics into **win counters**.
- **Evaluation**: a **two-proportion z-test** (no SciPy dependency) gives a **p-value approximation**; significant gaps can auto-set `winner_model_id`.

## Interview Q&A (deployment)

**Q: How would you deploy this safely?**  
A: Secrets via env/secret manager; migrations with Alembic; TLS termination at ingress; non-root container; read-only root FS where possible; pinned dependency images.

**Q: How do you optimize latency?**  
A: ONNX + batching where safe; GPU providers; model quantization; warm pools; cache preprocessed tensors for repeated keys; avoid Python GIL-bound paths via thread pool for CPU inference.

**Q: How does this scale?**  
A: Stateless API behind a load balancer; shared DB; Celery workers for heavy jobs; central object storage for artifacts; optional dedicated inference GPU nodes; rate limits per API key (field exists on `APIKey`; extend with Redis sliding window).

**Q: sklearn on raw images?**  
A: Demo path flattens normalized pixels or **histogram** features—production would use a trained **feature pipeline** saved with the model (joblib pipeline).

## Interview Q&A (model deployment)

**Q: Walk through registering a new vision model.**  
A: Upload artifact to `POST /api/models/upload`; service writes bytes under `MODEL_REGISTRY_PATH` keyed by name/version, inserts `MLModel` with `preprocessing_config` and `output_classes` so serving matches training. Activate and optionally set `is_default` for the default inference route.

**Q: How do you avoid serving a broken artifact?**  
A: In production: CI validation (ONNX checker, TorchScript `torch.jit.freeze` smoke test), staging rollout, canary via A/B test, and monitoring on error rate and latency before promoting `ModelVersion`.

**Q: What is the contract between training and serving?**  
A: Same preprocessing (resize, mean/std, RGB vs BGR, NCHW layout), same class index order for detection outputs, and documented tensor shapes in `input_shape` / model metadata.

## Interview Q&A (latency optimization)

**Q: Where does time go in a single prediction?**  
A: Typically decode + resize, memory copies, framework forward pass, postprocess, and DB write. Profile with timestamps; this codebase measures end-to-end `latency_ms` and stores rolling averages on `MLModel`.

**Q: What would you change first for lower p99?**  
A: ONNX Runtime with appropriate `ONNX_PROVIDERS`, fixed batch size where applicable, smaller input resolution if accuracy allows, and warming the LRU cache at startup (see `main.py` preload) to avoid cold loads.

**Q: How do you keep Python from bottlenecking inference?**  
A: Run heavy forward passes in a thread pool (`asyncio.to_thread` here), or move to a dedicated inference worker (gRPC/HTTP) in C++/ONNX; keep the API process thin.

## Interview Q&A (scaling inference)

**Q: How do multiple API replicas share models?**  
A: Each replica has its own in-memory LRU; artifacts live on shared disk or object storage with the same `MODEL_REGISTRY_PATH` layout, or download-on-demand from a versioned blob URI.

**Q: When do you split sync API from async workers?**  
A: Interactive requests stay under a timeout; batch scoring, full-dataset evaluation, and bulk imports go to Celery (`batch_prediction_task`, `model_evaluation_task`, `dataset_import_task`) backed by Redis.

**Q: How would you add GPU autoscaling?**  
A: Queue depth or latency SLO triggers replica count; GPU nodes run ORT/Torch with CUDA; separate CPU API tier from GPU inference tier if cost requires it.
