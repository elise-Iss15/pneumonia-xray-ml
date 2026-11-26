# Chest X-Ray Pneumonia Screening: End-to-End ML Pipeline

**Author:** Elyse Ishimwe

Classifies chest X-rays as **NORMAL** or **PNEUMONIA** with a fine-tuned MobileNetV2. Recall is prioritised because a missed case is the costly error. Includes an API, a dashboard, bulk upload, retraining, and Docker scaling behind an nginx load balancer.

| | |
|---|---|
| Video demo | TODO: YouTube link |
| GitHub | https://github.com/elise-Iss15/pneumonia-xray-ml |
| Live URL | Not deployed publicly. Runs locally with Docker (see Run with Docker). |

## Features
1. **Predict** one X-ray and get a label and probability.
2. **Visualise** the dataset (class balance, image dimensions, brightness) with written interpretations.
3. **Upload** many labelled images. They are validated, saved to `data/train/<CLASS>/` and logged in SQLite.
4. **Retrain** with a button, or automatically once enough new images accumulate. Retraining loads `models/pneumonia_mobilenetv2.h5` as the pretrained starting point.
5. **Monitor** uptime, request counters, model version and test metrics.

## Model results (held-out test set, 849 images)
MobileNetV2 (ImageNet backbone) with dropout, L2, Adam, LR scheduling, early stopping, class weights and two-stage fine-tuning. The threshold (0.444) was chosen on validation data for recall >= 95%. Values below come from `models/model_meta.json` (model version 1).

| Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | PR-AUC | Loss |
|---|---|---|---|---|---|---|---|
| 0.933 | 0.981 | 0.927 | 0.950 | 0.953 | 0.987 | 0.995 | 0.170 |

Confusion matrix: TP 582, FN 46, FP 11, TN 210.

## Project structure
```
notebook/pneumonia_xray.ipynb   EDA, preprocessing, training, evaluation, model export
src/                            config, preprocessing, model, prediction, retrain, database, insights
api/main.py                     FastAPI service
ui/app.py                       Streamlit dashboard
docker/                         Dockerfiles and nginx.conf
docker-compose.yml              API (scalable) + nginx gateway + UI
scripts/                        make_repo_sample.py (builds the small data sample)
tests/                          pytest suite
locust_results/                 load-test CSVs and locustfile
samples/                        a few X-rays for quick demos
data/                           small downscaled sample of the dataset
models/                         pneumonia_mobilenetv2.h5, model_meta.json
```

## Run with Docker
Requires Docker Desktop. The model and data sample are included in the repo.

```bash
docker compose up -d --build                    # 1 API container
docker compose up -d --build --scale api=3      # 3 API containers behind nginx
docker compose restart gateway                  # after changing the replica count
docker compose ps                               # wait until everything is "healthy"
docker compose down                             # stop (keeps uploads, retrained models, database)
docker compose down -v                          # stop and reset to the shipped model and data
```
- UI: http://localhost:8501
- API via gateway: http://localhost:8000 (docs at `/docs`, health at `/health`)
- The first build downloads TensorFlow and can take 5 to 15 minutes.
- Uploads, retrained models and the database live in named Docker volumes shared by all API replicas.
- Give Docker Desktop at least 4 GB of RAM, because retraining needs more memory than serving.

## Run without Docker
Requires Python 3.10 to 3.12.
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-ui.txt
uvicorn api.main:app --port 8000
API_URL=http://localhost:8000 streamlit run ui/app.py
```
On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` and set the variable with `$env:API_URL="http://localhost:8000"`. Tests: `pip install -r requirements-dev.txt && pytest tests -q`.

## API
| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | liveness probe |
| GET | `/status` | uptime, model version and metrics, counters, retrain state |
| POST | `/predict` | one image (`file`) -> label, probability, threshold, model version |
| POST | `/upload` | many images (`files`) + `label` -> saved and logged |
| POST | `/retrain` | start retraining (`?force=true` to run without new uploads) |
| GET | `/retrain/status` | progress and result of the current or last run |
| GET | `/models/history` | every model version with before/after metrics |

## How retraining works
1. **Upload and save.** Images are checked (type, size, decodable), saved under `data/train/<CLASS>/` and recorded in SQLite as pending.
2. **Trigger.** The Retrain button, `POST /retrain`, or automatically when pending uploads reach `AUTO_RETRAIN_THRESHOLD` (default 50).
3. **Preprocess.** The same pipeline as the notebook (resize, augmentation), with class weights recomputed on the combined data.
4. **Fine-tune from the custom model.** `models/pneumonia_mobilenetv2.h5` is loaded, the top 30 backbone layers and the head are unfrozen (BatchNorm frozen), and training runs at a low learning rate with early stopping.
5. **Evaluate and version.** The model is scored on the validation set before and after, the threshold is re-tuned, and the test set is scored once. Each run is archived and logged in `model_versions`. The shipped model is version 1, and each retrain creates the next version.
6. **Promote or keep.** The new model goes live unless validation PR-AUC dropped by more than `PROMOTE_TOLERANCE` (default 0.01). Running servers hot-reload it without a restart.

Only one retraining run can happen at a time (file lock), so multiple API containers sharing the `models/` volume behave consistently.

## Flood-request simulation (Locust)
20 concurrent users, spawn rate 5/s, 120 s, `POST /predict` through the nginx gateway, identical settings for each run, on a single laptop. Raw CSVs and the locustfile are in `locust_results/`.

| API containers | Requests | Median (ms) | p95 (ms) | Req/s | Failures |
|---|---|---|---|---|---|
| 1 | 80 | 25,000 | 31,000 | 0.71 | 0 |
| 2 | 201 | 9,100 | 22,000 | 1.70 | 0 |
| 3 | 251 | 7,100 | 19,000 | 2.12 | 0 |

With one container the model is saturated. Two containers cut median latency by about 64% and raised throughput 2.4x. Three containers reached a 72% reduction and 3.0x throughput. The second-to-third gain is smaller because all replicas share one machine's CPU. No requests failed. A single unloaded request takes about 0.4 s, so the high latency is queueing.

Reproduce (`sample.jpg` is in that folder):
```bash
cd locust_results
locust -f locustfile.py --host http://localhost:8000 --headless -u 20 -r 5 -t 120s --csv results
```

## Limitations
- Pediatric X-rays from a single source, with no external validation. Image size differs by class, so acquisition artefacts may help the model.
- Patient IDs for the grouped split were inferred from file names.
- Test recall (0.927) fell short of the 0.95 validation target, which is common when a threshold is tuned on one split.
- Uploaded labels are trusted. In a real setting they would need clinician review.


