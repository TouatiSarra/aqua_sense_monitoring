"""Compare percentile-based anomaly thresholds on validation data.

Run from the project root:
    python -m aquasense.monitoring.threshold_experiment

The test split is not used.
"""

import hashlib
import json
import pickle

import keras
import numpy as np
import pandas as pd

from aquasense.data.load_data import ROOT, load_config, load_raw
from aquasense.data.preprocess import (
    split_data,
    fill_short_gaps,
    make_windows,
)
from aquasense.models.evaluate import reconstruction_errors
from aquasense.monitoring.anomaly_detection import (
    calibrate_threshold,
    evaluate_threshold,
)


SELECTED = ROOT / "models" / "selected"
OUTPUT = ROOT / "models" / "threshold_analysis"

PERCENTILES = [95, 97, 98, 99]


def load_selected_artifacts():
    """Load and verify the selected model and its preprocessing artifact."""

    config = load_config(SELECTED / "config.yaml")

    metadata = json.loads(
        (SELECTED / "selected.json").read_text(encoding="utf-8")
    )

    model_path = SELECTED / "model.keras"

    # Verify that the model file matches the recorded fingerprint.
    actual_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()

    if actual_hash != metadata["model_sha256"]:
        raise ValueError("Selected model hash does not match selected.json.")

    if metadata.get("config_name") != "window_15":
        raise ValueError("Expected the selected window_15 configuration.")

    if metadata.get("saved_seed") != 42:
        raise ValueError("Expected the selected seed-42 model.")

    if config["preprocessing"]["window_size"] != 15:
        raise ValueError("Expected a 15-minute window.")

    with open(SELECTED / "preprocessing.pkl", "rb") as f:
        preprocessing_info = pickle.load(f)

    # Check that the saved preprocessing artifact matches the config.
    if preprocessing_info["sensors"] != config["sensors"]:
        raise ValueError("Sensor configuration differs from saved preprocessing.")

    if preprocessing_info["window_size"] != config["preprocessing"]["window_size"]:
        raise ValueError("Window size differs from saved preprocessing.")

    if preprocessing_info["max_fill_minutes"] != config["preprocessing"]["max_fill_minutes"]:
        raise ValueError("Gap-filling configuration differs from saved preprocessing.")

    model = keras.models.load_model(model_path, compile=False)

    return config, metadata, preprocessing_info, model


def prepare_validation(config, preprocessing_info):
    """Build validation windows using the exact saved scaler."""

    raw = load_config()
    raw_data = load_raw(config)

    parts = split_data(raw_data, config)

    # We deliberately construct only the validation windows.
    validation = fill_short_gaps(
        parts["val"],
        config["sensors"],
        config["preprocessing"]["max_fill_minutes"],
    )

    windows = make_windows(
        validation,
        config["sensors"],
        preprocessing_info["scaler"],
        config["preprocessing"]["window_size"],
    )

    # Recover the largest window size used in the original experiment sweep.
    window_sizes = [
        raw["preprocessing"]["window_size"]
    ]

    for run in raw["experiments"]["runs"]:
        window_sizes.append(
            run.get("preprocessing", {}).get(
                "window_size",
                raw["preprocessing"]["window_size"],
            )
        )

    max_window = max(window_sizes)
    size = config["preprocessing"]["window_size"]

    # Keep exactly the same endpoint alignment as the original experiments.
    common = windows["end"] >= (
        windows["end"].min()
        + np.timedelta64(max_window - size, "m")
    )

    return {
        "X": windows["X"][common],
        "y": windows["y"][common],
        "clean": windows["clean"][common],
        "end": windows["end"][common],
    }


def main():
    config, metadata, preprocessing_info, model = load_selected_artifacts()

    print("Selected model:", metadata["run_name"])
    print("Window size:", config["preprocessing"]["window_size"])
    print("Sensors:", ", ".join(config["sensors"]))

    val = prepare_validation(config, preprocessing_info)

    print("\nScoring validation windows...")

    scores = reconstruction_errors(model, val["X"])

    # Only completely event-free windows define the normal score distribution.
    normal_scores = scores[val["clean"]]

    print(f"Total aligned validation windows: {len(scores)}")
    print(f"Clean windows for calibration: {len(normal_scores)}")
    print(f"Event-positive windows: {int(val['y'].sum())}")
    print(f"Transition windows: {int((~val['clean'] & ~val['y']).sum())}")

    if len(normal_scores) == 0:
        raise ValueError("No clean validation windows available.")

    results = []
    event_results = []

    for percentile in PERCENTILES:
        threshold = calibrate_threshold(normal_scores, percentile)

        metrics, events = evaluate_threshold(
            scores=scores,
            y=val["y"],
            clean=val["clean"],
            end=val["end"],
            threshold=threshold,
        )

        metrics["percentile"] = percentile
        results.append(metrics)

        if not events.empty:
            events["percentile"] = percentile
            event_results.append(events)

    results_df = pd.DataFrame(results)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(
        OUTPUT / "threshold_results.csv",
        index=False,
    )

    if event_results:
        pd.concat(event_results, ignore_index=True).to_csv(
            OUTPUT / "event_detection.csv",
            index=False,
        )

    columns = [
        "percentile",
        "threshold",
        "normal_false_positive_rate",
        "precision",
        "recall",
        "f1",
        "event_recall",
        "n_flagged_windows",
    ]

    print("\n--- THRESHOLD COMPARISON ---")
    print(
        results_df[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print(f"\nResults saved in: {OUTPUT}")


if __name__ == "__main__":
    main()