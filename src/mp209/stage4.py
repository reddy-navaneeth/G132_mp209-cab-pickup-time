import fcntl
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow import MlflowClient
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error

from .clean_data import clean_training_data, prepare_training_data


def population_stability_index(reference, observed, bins, min_proportion):
    """Compare equal-width reference bins, including new values beyond either end."""
    reference = np.asarray(reference, dtype=float)
    observed = np.asarray(observed, dtype=float)
    if not (reference.size and observed.size):
        raise ValueError("PSI requires both a reference sample and an observed sample.")
    if not (np.isfinite(reference).all() and np.isfinite(observed).all()):
        raise ValueError("PSI requires finite numeric values.")

    low, high = reference.min(), reference.max()
    if low == high:
        low, high = low - 0.5, high + 0.5
    cutoffs = np.linspace(low, high, bins + 1)[1:-1]
    edges = np.r_[-np.inf, cutoffs, np.inf]

    reference_counts = np.histogram(reference, edges)[0]
    observed_counts = np.histogram(observed, edges)[0]
    reference_share = np.maximum(reference_counts / reference.size, min_proportion)
    observed_share = np.maximum(observed_counts / observed.size, min_proportion)
    reference_share /= reference_share.sum()
    observed_share /= observed_share.sum()
    return float(np.sum((observed_share - reference_share) * np.log(observed_share / reference_share)))


def split_later_data(later, training_fraction):
    ordered = later.sort_values(["date", "record_id"])
    cutoff = int(len(ordered) * training_fraction)
    if not 0 < cutoff < len(ordered):
        raise ValueError("The later data must have rows for both training and evaluation.")
    return ordered.iloc[:cutoff], ordered.iloc[cutoff:]


def should_promote(mae_v1, mae_v2, minimum_improvement):
    return mae_v1 > 0 and mae_v2 <= mae_v1 * (1 - minimum_improvement)


def load_registered_pipeline(model_name, version):
    return mlflow.sklearn.load_model(f"models:/{model_name}/{version.version}")


def train_or_load_v2(client, tracking, existing, v1, fitting, check, features, target, run_params):
    model_name = tracking["registered_model_name"]
    if existing:
        recorded = client.get_run(existing.run_id).data.params
        if any(recorded.get(key) != str(value) for key, value in run_params.items()):
            raise ValueError("Registered v2 was trained with different inputs or settings.")
        return existing, load_registered_pipeline(model_name, existing)

    pipeline = clone(v1).fit(fitting[features], fitting[target])
    mlflow.set_experiment(tracking["experiment_name"])
    with mlflow.start_run(run_name="stage-4-retrain-v2"):
        mlflow.log_params(run_params)
        mlflow.log_metrics(
            {
                "mae_v1_on_check": mean_absolute_error(check[target], v1.predict(check[features])),
                "mae_v2_on_check": mean_absolute_error(
                    check[target], pipeline.predict(check[features])
                ),
            }
        )
        logged = mlflow.sklearn.log_model(
            pipeline,
            name="model",
            input_example=fitting[features].head(3),
            serialization_format="cloudpickle",
        )
        version = mlflow.register_model(logged.model_uri, model_name)
    return version, pipeline


def run_stage4(config):
    data = config["data"]
    tracking = config["tracking"]
    monitoring = config["monitoring"]
    numeric = config["features"]["numerical"]
    features = numeric + config["features"]["categorical"]
    target = data["target"]
    model_name = tracking["registered_model_name"]

    raw_train_path = Path(data["train_path"])
    later_path = Path(data["later_path"])
    original_hash = hashlib.sha256(raw_train_path.read_bytes()).hexdigest()
    later_hash = hashlib.sha256(later_path.read_bytes()).hexdigest()
    prepared = prepare_training_data(pd.read_csv(raw_train_path), config["cleaning"])
    cleaned = clean_training_data(prepared, config["cleaning"])
    later = pd.read_csv(later_path, parse_dates=["date"])
    later_training, check = split_later_data(later, monitoring["later_training_fraction"])
    fitting = pd.concat([cleaned, later_training], ignore_index=True)
    holdout = pd.read_csv(data["holdout_path"], dtype={"record_id": str})
    if holdout["record_id"].isna().any() or not holdout["record_id"].is_unique:
        raise ValueError("The holdout must have one nonempty, unique ID per record.")

    uri = "sqlite:///mlflow.db"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = MlflowClient()
    versions = {
        int(version.version): version
        for version in client.search_model_versions(f"name = '{model_name}'")
    }
    if 1 not in versions or versions.keys() - {1, 2}:
        raise ValueError("Stage 4 requires the registered v1 and may reuse a registered v2.")
    v1_version = versions[1]
    if client.get_run(v1_version.run_id).data.params.get("data_sha256") != original_hash:
        raise ValueError("Registered v1 was trained on a different original training file.")
    v1 = load_registered_pipeline(model_name, v1_version)

    psi = {
        column: population_stability_index(
            cleaned[column], later[column], monitoring["psi_bins"], monitoring["psi_min_proportion"]
        )
        for column in numeric
    }
    absolute_errors = np.abs(later[target].to_numpy() - v1.predict(later[features]))
    group_mae = later.assign(absolute_error=absolute_errors).groupby("zone")["absolute_error"].mean()

    v2_version, v2 = train_or_load_v2(
        client,
        tracking,
        versions.get(2),
        v1,
        fitting,
        check,
        features,
        target,
        {
            "data_sha256": original_hash,
            "later_sha256": later_hash,
            "v1_run_id": v1_version.run_id,
            "model_type": type(v1.named_steps["regressor"]).__name__,
            "cleaned_training_rows": len(cleaned),
            "later_training_rows": len(later_training),
            "check_rows": len(check),
            "check_start": check["date"].iloc[0].date().isoformat(),
        },
    )
    mae_v1 = float(mean_absolute_error(check[target], v1.predict(check[features])))
    mae_v2 = float(mean_absolute_error(check[target], v2.predict(check[features])))
    promote = should_promote(mae_v1, mae_v2, monitoring["minimum_mae_improvement"])
    champion_version, champion = (v2_version, v2) if promote else (v1_version, v1)

    findings_path = Path(tracking["findings_path"])
    findings = yaml.safe_load(findings_path.read_text())
    findings["tracking"]["champion_version"] = int(champion_version.version)
    findings["monitoring"] = {
        "psi": psi,
        "most_drifted_feature": max(psi, key=psi.get),
        "mae_by_group": {zone: float(mae) for zone, mae in group_mae.items()},
        "worst_served_group": str(group_mae.idxmax()),
        "mae_v1_on_check": mae_v1,
        "mae_v2_on_check": mae_v2,
        "decision": "promote" if promote else "keep",
    }
    predictions = pd.DataFrame(
        {"record_id": holdout["record_id"], "prediction": champion.predict(holdout[features])}
    )
    model_path = Path(tracking["model_path"])
    predictions_path = Path(monitoring["predictions_path"])
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".stage4-", dir=".") as temporary_directory:
        work = Path(temporary_directory)
        joblib.dump(champion, work / "model.joblib")
        predictions.to_csv(work / "holdout_predictions.csv", index=False)
        (work / "findings.yaml").write_text(yaml.safe_dump(findings, sort_keys=False))
        (work / "model.joblib").replace(model_path)
        (work / "holdout_predictions.csv").replace(predictions_path)
        (work / "findings.yaml").replace(findings_path)
    client.set_registered_model_alias(model_name, "champion", champion_version.version)

    improvement = 1 - mae_v2 / mae_v1 if mae_v1 else 0.0
    print(f"Check MAE: v1={mae_v1:.4f}, v2={mae_v2:.4f} minutes ({improvement:.2%} improvement).")
    print(f"{model_name}@champion is version {champion_version.version}.")
    print(f"Wrote {len(predictions)} holdout predictions to {predictions_path}.")


def main():
    config = yaml.safe_load(Path("params.yaml").read_text())
    artifact_directory = Path("mlruns")
    artifact_directory.mkdir(exist_ok=True)
    # Keep overlapping local invocations from registering v2 or writing outputs twice.
    with (artifact_directory / ".stage4.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run_stage4(config)


if __name__ == "__main__":
    main()
