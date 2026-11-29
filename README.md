# MP209 – Cab Pickup Time Prediction (Kochi)

**Group ID:** G132  
**Problem ID:** MP209

## Team Members

| Name | Enrollment Number |
|---|---|
| Vanshika Ahlawat | S24CSEU1205 |
| Daksh | S24CSEU1177 |
| Tanush Sharma | S24CSEU1169 |
| Reddy Narayana Navaneeth | S24CSEU1183 |

## Train and verify v1

Use Python 3.12 and run these commands from the repository root. Restore the
original `train.csv` and `later.csv` from the assignment package into
`data/raw/`. The v1 trainer reads only `train.csv`.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.mp209.clean_data
python -m src.mp209.train
pytest
```

Training compares a median baseline, linear regression, a shallow decision
tree, and a random forest using five expanding-window folds. The latest
roughly 20% of the January–June records provide a separate validation score.
The winning pipeline is then fitted to all cleaned January–June rows.

MLflow records the training CSV hash and MAE for every run in `mlflow.db`.
The winner is registered as `mp209-pickup-eta@champion` (version 1), exported
to `models/model.joblib`, and recorded in `reports/findings.yaml`. Running the
trainer again with the same data and registry reuses version 1.

Run the MLflow UI from the repository root.

```sh
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

## Run the prediction API

Start the service from the repository root with the model exported in Stage 2.
The API documentation is available at `http://127.0.0.1:8000/docs`.

```sh
uvicorn app.main:app --host 0.0.0.0 --port 8000 --no-access-log
```

`GET /health` reports service health. `POST /predict` returns `prediction`
in minutes and writes one JSON prediction log to stdout.

Build and run the same service in Docker.

```sh
docker build -t mp209-api:1.0 .
docker run --rm -p 8000:8000 mp209-api:1.0
```

The Kubernetes manifests are in `k8s/`. The cluster must have access to the
`mp209-api:1.0` image for the Deployment to start.

## Monitor, retrain, and predict the holdout

From the project root, with v1 registered and the three input CSVs in
`data/raw/`, run:

```sh
python -m src.mp209.stage4
```

The script uses ten equal-width PSI bins from the cleaned training range.
The end bins include values outside that range. It floors empty bin shares
before taking logarithms. The script also measures v1's MAE per zone across
all of `later.csv`.

The first 70% of later records by date are added to the cleaned training data
and used to refit the v1 pipeline as v2. Both versions are scored on the same
remaining 30%. V2 is registered in MLflow and becomes champion only if its MAE
is at least 12% lower than v1's. The holdout is scored with the champion.

Results go to `reports/findings.yaml` and
`predictions/holdout_predictions.csv`. The script also updates the service
model in `models/model.joblib` to match the MLflow `champion` alias.
