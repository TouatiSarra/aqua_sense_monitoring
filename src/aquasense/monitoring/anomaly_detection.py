"""Threshold calibration and anomaly detection utilities."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score

from aquasense.models.evaluate import event_ids


def calibrate_threshold(normal_scores, percentile):
    """Calculate a threshold from normal-window reconstruction errors."""
    normal_scores = np.asarray(normal_scores)

    if len(normal_scores) == 0:
        raise ValueError("No normal windows available for calibration.")

    if not 0 < percentile < 100:
        raise ValueError("Percentile must be between 0 and 100.")

    return float(np.percentile(normal_scores, percentile))


def flag_anomalies(scores, threshold):
    """Flag windows whose reconstruction error exceeds the threshold."""
    return np.asarray(scores) > threshold


def evaluate_threshold(scores, y, clean, end, threshold):
    """Evaluate window-level and event-level detection performance.

    clean: windows containing no event at any minute.
    y: event label of the final minute of each window.
    """

    scores = np.asarray(scores)
    y = np.asarray(y, dtype=bool)
    clean = np.asarray(clean, dtype=bool)
    end = np.asarray(end)

    predictions = flag_anomalies(scores, threshold)

    # Exclude transitional windows from binary precision/recall/F1.
    eligible = clean | y

    precision = precision_score(
        y[eligible], predictions[eligible], zero_division=0
    )
    recall = recall_score(
        y[eligible], predictions[eligible], zero_division=0
    )
    f1 = f1_score(
        y[eligible], predictions[eligible], zero_division=0
    )

    false_positive_rate = (
        float(predictions[clean].mean()) if clean.any() else float("nan")
    )

    # Event-level detection: an event is detected if at least one
    # of its positive windows is flagged.
    ids = event_ids(y, end)
    event_rows = []

    for event_id in range(1, int(ids.max()) + 1):
        mask = ids == event_id
        detected = bool(predictions[mask].any())
        detected_windows = int(predictions[mask].sum())

        event_rows.append({
            "event": event_id,
            "start_utc": str(end[mask][0]),
            "windows": int(mask.sum()),
            "detected_windows": detected_windows,
            "detection_rate": float(detected_windows / mask.sum()),
            "detected": detected,
        })

    events = pd.DataFrame(event_rows)

    event_recall = (
        float(events["detected"].mean())
        if not events.empty else float("nan")
    )

    metrics = {
        "threshold": float(threshold),
        "n_clean_windows": int(clean.sum()),
        "n_event_windows": int(y.sum()),
        "n_transition_windows": int((~clean & ~y).sum()),
        "n_flagged_windows": int(predictions.sum()),
        "normal_false_positive_rate": false_positive_rate,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "event_recall": event_recall,
    }

    return metrics, events

def load_threshold(threshold_path):
    """Load the frozen anomaly threshold from a JSON file."""
    with open(threshold_path, encoding="utf-8") as f:
        config = json.load(f)

    threshold = float(config["threshold"])

    if not np.isfinite(threshold):
        raise ValueError("Threshold must be a finite number.")

    return threshold