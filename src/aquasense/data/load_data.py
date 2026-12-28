"""Load the project configuration and the raw GECCO 2018 CSV."""
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]


def load_config(path=ROOT / "configs" / "config.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_raw(config):
    """Return a chronologically sorted table.

    Columns: timestamp (UTC), local_time (as written in the file),
    the selected sensors and the boolean event label.
    """
    data = config["data"]
    sensors = config["sensors"]
    time_col, label_col = data["time_column"], data["label_column"]

    raw = pd.read_csv(ROOT / data["raw_path"])
    missing = [c for c in [time_col, label_col, *sensors] if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing columns in CSV: {missing}")

    labels = raw[label_col].astype(str).str.lower()
    if not labels.isin(["true", "false"]).all():
        raise ValueError(f"Unexpected label values: {labels.unique()}")

    local = pd.to_datetime(raw[time_col])
    # In the repeated autumn hour, the first occurrence in the file is summer time.
    first_occurrence = ~local.duplicated()
    utc = local.dt.tz_localize(
        data["timezone"], ambiguous=first_occurrence.to_numpy()
    ).dt.tz_convert("UTC")

    df = raw[sensors].astype(float)
    df.insert(0, "timestamp", utc)
    df.insert(1, "local_time", local)
    df["event"] = labels.eq("true")
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)

    if not (df["timestamp"].diff().dropna() == pd.Timedelta("1min")).all():
        raise ValueError("Timestamps are not a regular 1-minute series.")
    return df
