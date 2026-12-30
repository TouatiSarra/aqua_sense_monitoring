"""Split, fill short gaps, scale and window the sensor data.

Run from the project root:  python -m aquasense.data.preprocess
"""
import pickle

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.preprocessing import StandardScaler

from aquasense.data.load_data import ROOT, load_config, load_raw


def split_data(df, config):
    """Chronological split. Each part is processed on its own afterwards."""
    val_start = np.datetime64(config["split"]["validation_start"])
    test_start = np.datetime64(config["split"]["test_start"])
    time = df["local_time"]
    return {
        "train": df[time < val_start].copy(),
        "val": df[(time >= val_start) & (time < test_start)].copy(),
        "test": df[time >= test_start].copy(),
    }


def fill_short_gaps(part, sensors, max_length):
    """Forward-fill gaps of at most max_length rows; longer gaps stay empty."""
    part = part.copy()
    for col in sensors:
        is_missing = part[col].isna()
        run_id = (is_missing != is_missing.shift()).cumsum()
        run_length = is_missing.groupby(run_id).transform("sum")
        fill = is_missing & (run_length <= max_length)
        part.loc[fill, col] = part[col].ffill()[fill]
    return part


def fit_scaler(train, sensors):
    """Fit on complete, non-event training rows only."""
    normal = train.loc[~train["event"], sensors].dropna()
    return StandardScaler().fit(normal.to_numpy())


def make_windows(part, sensors, scaler, size):
    """Build stride-1 windows of shape (windows, size, sensors).

    y:     label of the last minute of each window
    clean: True if the window contains no event at all
    end:   UTC timestamp of the last minute
    """
    values = scaler.transform(part[sensors].to_numpy()).astype("float32")
    windows = sliding_window_view(values, size, axis=0).transpose(0, 2, 1)
    events = sliding_window_view(part["event"].to_numpy(), size)
    valid = ~np.isnan(windows).any(axis=(1, 2))
    end = part["timestamp"].dt.tz_localize(None).to_numpy()[size - 1:]
    return {
        "X": windows[valid],
        "y": events[valid, -1].copy(),
        "clean": ~events[valid].any(axis=1),
        "end": end[valid],
    }


def prepare(config):
    """Return the windows of every part and the scaler, without saving anything."""
    sensors = config["sensors"]
    size = config["preprocessing"]["window_size"]
    max_fill = config["preprocessing"]["max_fill_minutes"]

    parts = split_data(load_raw(config), config)
    parts = {k: fill_short_gaps(v, sensors, max_fill) for k, v in parts.items()}
    scaler = fit_scaler(parts["train"], sensors)
    windows = {k: make_windows(v, sensors, scaler, size) for k, v in parts.items()}
    info = {"scaler": scaler, "sensors": sensors,
            "window_size": size, "max_fill_minutes": max_fill}
    return windows, info


def main():
    config = load_config()
    windows, info = prepare(config)

    arrays = {}
    for name, result in windows.items():
        arrays.update({f"{key}_{name}": value for key, value in result.items()})
        print(f"{name:5s} windows={len(result['X']):6d} "
              f"clean={result['clean'].sum():6d} event_labels={result['y'].sum():4d} "
              f"shape={result['X'].shape[1:]}")

    processed = ROOT / config["data"]["processed_path"]
    processed.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(processed, **arrays)

    info_path = ROOT / config["data"]["preprocessing_path"]
    info_path.parent.mkdir(parents=True, exist_ok=True)
    with open(info_path, "wb") as f:
        pickle.dump(info, f)
    print("Saved:", processed.name, "and", info_path.name)


if __name__ == "__main__":
    main()
