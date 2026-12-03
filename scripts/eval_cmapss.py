"""One frozen FD001 predictive benchmark; see docs/cmapss-protocol.md.

NASA simulated degradation, external to this project's simulator. No intervention
outcomes or causal ground truth are present. Does not load .env or call LLM APIs.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import platform
import urllib.request
import warnings
import zipfile

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
SETTINGS = [f"setting_{i}" for i in range(1, 4)]
SENSORS = [f"sensor_{i}" for i in range(1, 22)]
COLUMNS = ["engine_id", "cycle"] + SETTINGS + SENSORS
REFERENCE_CYCLES = 20
WINDOW = 5
HORIZON = 30
SOURCES = {
    "nasa_catalog": "https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data",
    "nasa_pcoe": "https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/",
    "nasa_download": "https://data.nasa.gov/docs/legacy/CMAPSSData.zip?download=1",
    "nasa_linked_phm_download": "https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip",
}
EXPECTED_SHA256 = {
    "CMAPSSData.zip": "74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f",
    "train_FD001.txt": "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
    "test_FD001.txt": "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
    "RUL_FD001.txt": "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
    "readme.txt": "4f5270554b775c67e73aff383c5436fd329d6e4cc3d3a116913276fae511269b",
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def download_dataset(directory):
    """Fetch only the official NASA archive and extract explicitly named members."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / "CMAPSSData.zip"
    # Accept a previously fetched, byte-identical NASA archive without redownload.
    prior = directory / "download.zip"
    if not archive.exists() and prior.exists() and sha256(prior) == EXPECTED_SHA256[archive.name]:
        archive.write_bytes(prior.read_bytes())
    if not archive.exists():
        request = urllib.request.Request(SOURCES["nasa_download"], headers={"User-Agent": "CausalTwin external validation"})
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != EXPECTED_SHA256[archive.name]:
            raise ValueError("NASA archive SHA256 does not match the frozen source")
        archive.write_bytes(payload)
    if sha256(archive) != EXPECTED_SHA256[archive.name]:
        raise ValueError("NASA archive SHA256 mismatch")
    with zipfile.ZipFile(io.BytesIO(archive.read_bytes())) as zipped:
        for name in EXPECTED_SHA256:
            if name != archive.name:
                content = zipped.read(name)
                if hashlib.sha256(content).hexdigest() != EXPECTED_SHA256[name]:
                    raise ValueError(f"Dataset member SHA256 mismatch: {name}")
                (directory / name).write_bytes(content)


def validate_trajectories(data):
    if list(data.columns) != COLUMNS or not np.isfinite(data.to_numpy(dtype=float)).all():
        raise ValueError("Expected 26 finite FD001 columns")
    if data.empty:
        raise ValueError("Empty trajectory data")
    for field in ["engine_id", "cycle"]:
        values = data[field].to_numpy()
        if np.any(values < 1) or np.any(values != values.astype(int)):
            raise ValueError("Engine IDs and cycles must be positive integers")
    for _, group in data.groupby("engine_id", sort=True):
        cycles = np.sort(group.cycle.to_numpy(dtype=int))
        if not np.array_equal(cycles, np.arange(1, len(group) + 1)):
            raise ValueError("Engine cycles must start at 1 and be contiguous without duplicates")
        if len(group) < REFERENCE_CYCLES:
            raise ValueError("Every engine must have at least 20 cycles")


def make_endpoints(data, split, official_rul=None):
    validate_trajectories(data)
    ordered = data.sort_values(["engine_id", "cycle"])
    if split == "train":
        points = ordered.loc[ordered.cycle >= REFERENCE_CYCLES, ["engine_id", "cycle"]].copy()
        lifetimes = ordered.groupby("engine_id").cycle.max()
        points["rul"] = points.engine_id.map(lifetimes) - points.cycle
    elif split == "test":
        points = ordered.groupby("engine_id", sort=True).tail(1)[["engine_id", "cycle"]].copy()
        labels = np.asarray(official_rul, dtype=float).reshape(-1)
        expected_ids = np.arange(1, len(points) + 1)
        if not np.array_equal(points.engine_id.to_numpy(), expected_ids):
            raise ValueError("Test engine IDs must align to official RUL vector (1..n)")
        if len(labels) != len(points) or not np.isfinite(labels).all() or np.any(labels < 0) or np.any(labels != labels.astype(int)):
            raise ValueError("Official RUL vector must provide one nonnegative integer per test engine")
        points["rul"] = labels.astype(int)
    else:
        raise ValueError("Split must be train or test")
    points["target"] = (points.rul <= HORIZON).astype(int)
    points["engine_key"] = [f"FD001/{split}/{int(engine)}" for engine in points.engine_id]
    return points.reset_index(drop=True)


def assert_engine_disjoint(train_keys, test_keys):
    if set(train_keys).intersection(test_keys):
        raise ValueError("Training and test engine identities overlap")


def early_reference(train):
    validate_trajectories(train)
    return train.loc[train.cycle <= REFERENCE_CYCLES].copy()


class SensorResiduals:
    """Leave-one-sensor-out ridge relationships fitted on early training data."""

    def fit(self, train):
        reference = early_reference(train)
        self.scaler = StandardScaler().fit(reference[SETTINGS + SENSORS])
        standardized = self.scaler.transform(reference[SETTINGS + SENSORS])
        self.models = []
        self.parents = []
        for sensor in range(len(SENSORS)):
            target = len(SETTINGS) + sensor
            parents = [i for i in range(standardized.shape[1]) if i != target]
            self.parents.append(parents)
            self.models.append(Ridge(alpha=1.0, fit_intercept=True).fit(standardized[:, parents], standardized[:, target]))
        return self

    def transform(self, data):
        standardized = self.scaler.transform(data[SETTINGS + SENSORS])
        return np.column_stack([
            standardized[:, len(SETTINGS) + sensor] - model.predict(standardized[:, parents])
            for sensor, (model, parents) in enumerate(zip(self.models, self.parents))
        ])


def endpoint_features(data, endpoints, sensor_values):
    """Causal five-cycle summaries; only observed age/settings/sensors enter X."""
    if np.asarray(sensor_values).shape != (len(data), len(SENSORS)):
        raise ValueError("Sensor values must match trajectory rows and 21 channels")
    frame = data[["engine_id", "cycle"] + SETTINGS].reset_index(drop=True).copy()
    frame[SENSORS] = sensor_values
    frame = frame.sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    rolling = frame.groupby("engine_id", sort=False)[SENSORS + SETTINGS].rolling(WINDOW, min_periods=WINDOW).mean()
    rolling = rolling.reset_index(level=0, drop=True).sort_index()
    summary = pd.concat([frame[["engine_id", "cycle"]], rolling], axis=1).set_index(["engine_id", "cycle"])
    keys = pd.MultiIndex.from_frame(endpoints[["engine_id", "cycle"]])
    result = np.column_stack([endpoints.cycle.to_numpy(), summary.loc[keys, SENSORS + SETTINGS].to_numpy()])
    if not np.isfinite(result).all():
        raise ValueError("Endpoint has insufficient or invalid historical features")
    return result


def binary_metrics(target, probability):
    target = np.asarray(target, dtype=int)
    probability = np.asarray(probability, dtype=float)
    prediction = (probability >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(target, prediction, labels=[0, 1]).ravel()
    return {
        "n": len(target),
        "class_counts": {str(label): int(np.sum(target == label)) for label in [0, 1]},
        "positive_prevalence": float(np.mean(target)),
        "auroc": float(roc_auc_score(target, probability)) if len(np.unique(target)) == 2 else None,
        "balanced_accuracy": float(balanced_accuracy_score(target, prediction)),
        "brier_score": float(brier_score_loss(target, probability)),
        "threshold": 0.5,
        "confusion": dict(zip(["tn", "fp", "fn", "tp"], map(int, [tn, fp, fn, tp]))),
    }


def evaluate(directory, output):
    directory, output = Path(directory), Path(output)
    if output.exists():
        raise FileExistsError("Refusing to overwrite a prior held-out run; declare an amended protocol and new output")
    hashes = {}
    for name, expected in EXPECTED_SHA256.items():
        hashes[name] = sha256(directory / name)
        if hashes[name] != expected:
            raise ValueError(f"Frozen NASA source SHA256 mismatch: {name}")
    if hashes["train_FD001.txt"] == hashes["test_FD001.txt"]:
        raise ValueError("Training and test files are identical")
    train = pd.read_csv(directory / "train_FD001.txt", sep=r"\s+", header=None, names=COLUMNS)
    test = pd.read_csv(directory / "test_FD001.txt", sep=r"\s+", header=None, names=COLUMNS)
    official_rul = np.loadtxt(directory / "RUL_FD001.txt", dtype=float)
    training = make_endpoints(train, "train")
    heldout = make_endpoints(test, "test", official_rul)
    assert_engine_disjoint(training.engine_key, heldout.engine_key)
    if train.engine_id.nunique() != 100 or test.engine_id.nunique() != 100:
        raise ValueError("Official FD001 requires 100 training and 100 test engines")
    report = {
        "status": "completed",
        "dataset": "NASA C-MAPSS FD001 simulated turbofan degradation",
        "evidence_scope": "External simulator predictive validation, not field measurements or counterfactual intervention evidence",
        "run_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "docs/cmapss-protocol.md",
        "protocol_sha256": sha256(ROOT / "docs/cmapss-protocol.md"),
        "implementation_sha256": sha256(__file__),
        "source_urls": SOURCES,
        "dataset_sha256": hashes,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__},
        "configuration": {"horizon_cycles": HORIZON, "history_window_cycles": WINDOW, "early_reference_cycles": REFERENCE_CYCLES,
                          "ridge_alpha": 1.0, "logistic_C": 1.0, "class_weight": "balanced", "threshold": 0.5,
                          "solver": "lbfgs", "max_iter": 2000, "random_state": 0, "test_tuning": False},
        "samples": {"train_engines": int(train.engine_id.nunique()), "test_engines": int(test.engine_id.nunique()),
                    "train_cycles": len(train), "test_cycles": len(test), "train_endpoints": len(training),
                    "test_endpoints": len(heldout), "early_reference_rows": len(early_reference(train)),
                    "train_class_counts": {str(label): int(np.sum(training.target == label)) for label in [0, 1]},
                    "test_class_counts": {str(label): int(np.sum(heldout.target == label)) for label in [0, 1]},
                    "train_positive_prevalence": float(training.target.mean()), "test_positive_prevalence": float(heldout.target.mean()),
                    "engine_overlap": 0},
        "boundaries": ["NASA simulation, not field measurements", "Prediction only; no intervention outcomes",
                       "One operating condition and HPC degradation only", "Early-life training reference is not verified healthy",
                       "Observational ridge relationships are not identified causal mechanisms",
                       "100 independent test endpoints; correlated training endpoints and unequal engine weights",
                       "All training endpoints differ in distribution from official truncated test endpoints",
                       "Balanced class weights can distort probability calibration", "No hyperparameter or threshold tuning on test"],
        "warnings": [], "models": {},
    }
    prediction_table = heldout[["engine_key", "cycle", "rul", "target"]].copy()
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        residual = SensorResiduals().fit(train)
        raw_train = endpoint_features(train, training, train[SENSORS].to_numpy())
        raw_test = endpoint_features(test, heldout, test[SENSORS].to_numpy())
        residual_train = endpoint_features(train, training, residual.transform(train))
        residual_test = endpoint_features(test, heldout, residual.transform(test))
        feature_sets = {
            "age_only": (raw_train[:, :1], raw_test[:, :1]),
            "raw_sensor": (raw_train, raw_test),
            "mechanism_residual": (residual_train, residual_test),
        }
        for name, (train_x, test_x) in feature_sets.items():
            classifier = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs", max_iter=2000, random_state=0))
            classifier.fit(train_x, training.target.to_numpy())
            probability = classifier.predict_proba(test_x)[:, 1]
            report["models"][name] = {"feature_count": train_x.shape[1], **binary_metrics(heldout.target.to_numpy(), probability)}
            prediction_table[name] = probability
        report["warnings"] = [f"{w.category.__name__}: {w.message}" for w in captured]
    output.parent.mkdir(parents=True, exist_ok=True)
    predictions_path = output.with_name(output.stem + "_predictions.csv")
    prediction_table.to_csv(predictions_path, index=False, float_format="%.12g")
    report["predictions"] = {"file": str(predictions_path.relative_to(ROOT)) if predictions_path.is_relative_to(ROOT) else str(predictions_path),
                             "sha256": sha256(predictions_path)}
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "real" / "cmapss")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "cmapss_external.json")
    parser.add_argument("--download", action="store_true", help="Download original NASA archive; raw data remain local")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; a new held-out run requires an amended protocol and a different output")
    if args.download:
        download_dataset(args.data_dir)
    report = evaluate(args.data_dir, args.output)
    print(json.dumps({"samples": report["samples"], "models": report["models"], "warnings": report["warnings"]}, indent=2))


if __name__ == "__main__":
    main()
