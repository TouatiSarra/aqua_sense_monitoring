"""Window scores and threshold-free validation metrics."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

MINUTE = np.timedelta64(1, "m")


def reconstruction_errors(model, x):
    """Mean squared error of each window, over all minutes and sensors."""
    reconstructed = model.predict(x, batch_size=1024, verbose=0)
    return np.mean(np.square(x - reconstructed), axis=(1, 2))


def event_ids(y, end):
    """Number the contiguous events. Non-event windows get 0."""
    ids = np.zeros(len(y), dtype=int)
    pos = np.flatnonzero(y)
    if len(pos):
        new_event = np.r_[True, np.diff(end[pos]) > MINUTE]
        ids[pos] = np.cumsum(new_event)
    return ids


def repeated_family(ids, min_events=5):
    """Events of identical length occurring at least min_events times.

    This is a proxy for a repeated pattern: the dataset has no event types.
    """
    lengths = pd.Series(ids[ids > 0]).value_counts()
    counts = lengths.value_counts()
    repeated = lengths[lengths.map(counts) >= min_events]
    return np.isin(ids, repeated.index)


def validation_report(scores, y, end):
    """Overall AP, diagnostic APs and one row per event."""
    ids = event_ids(y, end)
    family = repeated_family(ids)
    normal = ~y

    def ap(keep):
        return (float(average_precision_score(y[keep], scores[keep]))
                if y[keep].any() else float("nan"))

    # Event-balanced AP: every event carries the same total positive weight.
    sizes = np.bincount(ids)
    n_events = ids.max()
    weights = np.ones(len(y))
    weights[y] = y.sum() / n_events / sizes[ids[y]]

    metrics = {
        "val_ap": ap(np.ones(len(y), dtype=bool)),
        "val_ap_without_repeated": ap(~family),
        "val_ap_repeated_only": ap(normal | family),
        "val_ap_event_balanced": float(
            average_precision_score(y, scores, sample_weight=weights)),
        "val_prevalence": float(y.mean()),
    }
    normal_scores = np.sort(scores[normal])
    events = pd.DataFrame([{
        "event": i,
        "start_utc": str(end[ids == i][0]),
        "windows": int((ids == i).sum()),
        "repeated_family": bool(family[ids == i][0]),
        # Share of normal windows scoring below this event's median score.
        "median_percentile": float(100 * np.searchsorted(
            normal_scores, np.median(scores[ids == i])) / len(normal_scores)),
    } for i in range(1, n_events + 1)])
    return metrics, events
