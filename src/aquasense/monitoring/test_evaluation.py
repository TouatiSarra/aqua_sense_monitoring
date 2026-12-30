
"""Final evaluation on the untouched test set.

Run from the project root:
    python -m aquasense.monitoring.test_evaluation
"""

import json
import pickle

import keras
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from aquasense.data.load_data import ROOT, load_config, load_raw
from aquasense.data.preprocess import (
    split_data,
    fill_short_gaps,
    make_windows,
)
from aquasense.models.evaluate import reconstruction_errors
from aquasense.monitoring.anomaly_detection import (
    load_threshold,
    evaluate_threshold,
)

SELECTED = ROOT / "models" / "selected"
OUTPUT = ROOT / "models" / "test_evaluation"


def main():
    # 1. Load frozen configuration and artifacts.
    config = load_config(SELECTED / "config.yaml")

    metadata = json.loads(
        (SELECTED / "selected.json").read_text(encoding="utf-8")
    )

    threshold_config = json.loads(
        (SELECTED / "threshold.json").read_text(encoding="utf-8")
    )

    if threshold_config["model"] != metadata["run_name"]:
        raise ValueError("Threshold and selected model do not match.")

    threshold = load_threshold(SELECTED / "threshold.json")

    with open(SELECTED / "preprocessing.pkl", "rb") as f:
        preprocessing_info = pickle.load(f)

    model = keras.models.load_model(
        SELECTED / "model.keras",
        compile=False,
    )

    print("Selected model:", metadata["run_name"])
    print("Frozen threshold:", threshold)
    print("Threshold percentile:", threshold_config["percentile"])

    # 2. Prepare ONLY the test split, using the saved scaler.
    raw = load_raw(config)
    parts = split_data(raw, config)

    test_part = fill_short_gaps(
        parts["test"],
        config["sensors"],
        config["preprocessing"]["max_fill_minutes"],
    )

    test = make_windows(
        test_part,
        config["sensors"],
        preprocessing_info["scaler"],
        config["preprocessing"]["window_size"],
    )

    if len(test["X"]) == 0:
        raise ValueError("No valid test windows were generated.")

    print("\nScoring test windows...")

    # 3. Score test windows.
    scores = reconstruction_errors(model, test["X"])

    # 4. Evaluate using the already-frozen threshold.
    metrics, events = evaluate_threshold(
        scores=scores,
        y=test["y"],
        clean=test["clean"],
        end=test["end"],
        threshold=threshold,
    )

    eligible = test["clean"] | test["y"]

    metrics["test_average_precision"] = float(
        average_precision_score(test["y"][eligible], scores[eligible])
    )

    metrics["test_prevalence"] = float(test["y"][eligible].mean())

    # 5. Save results.
    OUTPUT.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([metrics]).to_csv(
        OUTPUT / "test_metrics.csv",
        index=False,
    )

    events.to_csv(
        OUTPUT / "test_events.csv",
        index=False,
    )

    print("\n--- FINAL TEST RESULTS ---")

    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\n--- EVENT DETECTION ---")
    if not events.empty:
        print(events.to_string(index=False))
    else:
        print("No labelled events in the test set.")

    print(f"\nResults saved in: {OUTPUT}")


if __name__ == "__main__":
    main()
