"""FOLLOW-UP validation experiment: seed stability of the two leading candidates.

Proposed AFTER seeing the initial 19-run results; it is not part of the original
selection protocol. Validation data only: the test set is never scored.

Run from the project root:  python -m aquasense.models.seed_check
"""
import json
import pickle
import shutil

import mlflow
import numpy as np
import pandas as pd
import yaml

from aquasense.data.load_data import ROOT, load_config
from aquasense.data.preprocess import prepare
from aquasense.models import experiments

FINALISTS = ["latent_4", "window_15"]
SEEDS = [42, 1, 2]
SAVED_SEED = 42  # fixed in advance, so the best-scoring seed is never picked
FOLLOWUP = experiments.EXPERIMENT + "_followup_seeds"
NOTE = ("Follow-up validation experiment proposed after the initial 19 runs. "
        "Rule: highest mean validation AP; within tolerance, lower mean normal MSE.")

ORIGINAL = ROOT / "models" / "experiments"
FOLDER = ROOT / "models" / "seed_check"
SELECTED = ROOT / "models" / "selected"
BACKUP = ROOT / "models" / "selected_initial"
METRICS = ["val_ap", "val_ap_without_repeated", "val_ap_repeated_only",
           "val_ap_event_balanced", "val_mse_normal"]


def check_same_setup(name, config, info):
    """Stop if config or scaler differ from the original run."""
    old_config = yaml.safe_load((ORIGINAL / name / "config.yaml").read_text("utf-8"))
    for key in ("sensors", "split", "preprocessing", "model", "training", "data"):
        if old_config[key] != config[key]:
            raise ValueError(f"{name}: '{key}' differs from the original run")
    with open(ORIGINAL / name / "preprocessing.pkl", "rb") as f:
        old = pickle.load(f)["scaler"]
    if not (np.allclose(old.mean_, info["scaler"].mean_)
            and np.allclose(old.scale_, info["scaler"].scale_)):
        raise ValueError(f"{name}: scaler differs, so the data has changed")


def main():
    base = load_config()
    plan = base["experiments"]
    by_name = {r["name"]: r for r in plan["runs"]}
    # Same scored validation minutes as in the initial sweep.
    max_window = max(experiments.run_config(base, r)["preprocessing"]["window_size"]
                     for r in plan["runs"])

    # New runs go to their own folder; the initial results are not overwritten.
    experiments.OUT = FOLDER
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name(FOLLOWUP) is None:
        mlflow.create_experiment(FOLLOWUP,
                                 artifact_location=(ROOT / "mlruns").as_uri())
    mlflow.set_experiment(FOLLOWUP)

    rows, event_tables = [], []
    for name in FINALISTS:
        config = experiments.run_config(base, by_name[name])
        windows, info = prepare(config)
        del windows["test"]
        check_same_setup(name, config, info)
        for seed in SEEDS:
            config["training"]["seed"] = seed
            run_name = f"{name}_seed_{seed}"
            print(f"\n=== {run_name} ===")
            # Any failure stops here, before models/selected is touched.
            with mlflow.start_run(run_name=run_name) as run:
                mlflow.set_tag("stage", "follow_up_validation")
                mlflow.set_tag("note", NOTE)
                metrics = experiments.run_one(run_name, config, windows, info,
                                              max_window)
            rows.append({"config": name, "seed": seed, "name": run_name,
                         "run_id": run.info.run_id, **metrics})
            events = pd.read_csv(FOLDER / run_name / "val_events.csv")
            event_tables.append(events.assign(config=name, seed=seed))

    results = pd.DataFrame(rows)
    summary = results.groupby("config")[METRICS].agg(["mean", "std"])
    events = pd.concat(event_tables)
    per_event = events.pivot_table(
        index=["event", "windows", "repeated_family"], columns="config",
        values="median_percentile", aggfunc=["mean", "std"])

    mean_ap = summary[("val_ap", "mean")]
    tied = mean_ap[mean_ap >= mean_ap.max() - plan["ap_tie_tolerance"]].index
    winner = summary.loc[tied, ("val_mse_normal", "mean")].idxmin()
    gap = abs(mean_ap[FINALISTS[0]] - mean_ap[FINALISTS[1]])
    spread = summary[("val_ap", "std")].max()

    results.to_csv(FOLDER / "runs.csv", index=False)
    summary.to_csv(FOLDER / "summary.csv")
    per_event.to_csv(FOLDER / "events.csv")

    # Keep the initial selection, then save the winner's pre-declared seed.
    if SELECTED.exists() and not BACKUP.exists():
        shutil.copytree(SELECTED, BACKUP)
    chosen = results[(results["config"] == winner)
                     & (results["seed"] == SAVED_SEED)].iloc[0]
    experiments.freeze(chosen)
    record = json.loads((SELECTED / "selected.json").read_text())
    record.update({"config_name": winner, "saved_seed": SAVED_SEED, "seeds": SEEDS,
                   "mean_val_ap": float(mean_ap[winner]),
                   "std_val_ap": float(summary.loc[winner, ("val_ap", "std")]),
                   "protocol": NOTE})
    (SELECTED / "selected.json").write_text(json.dumps(record, indent=2))

    with mlflow.start_run(run_name="followup_summary"):
        mlflow.set_tag("note", NOTE)
        mlflow.log_params({"winner": winner, "saved_seed": SAVED_SEED,
                           "seeds": str(SEEDS)})
        for name in FINALISTS:
            for metric in METRICS:
                for stat in ("mean", "std"):
                    mlflow.log_metric(f"{name}_{metric}_{stat}",
                                      float(summary.loc[name, (metric, stat)]))
        for path in (FOLDER / "runs.csv", FOLDER / "summary.csv",
                     FOLDER / "events.csv", SELECTED / "selected.json"):
            mlflow.log_artifact(str(path))

    pd.set_option("display.width", 200)
    print("\n--- RUNS ---")
    print(results[["name", *METRICS]].to_string(index=False, float_format="%.4f"))
    print("\n--- MEAN AND STD OVER SEEDS ---")
    print(summary.T.to_string(float_format="%.4f"))
    print("\n--- EVENTS (median error percentile among normal windows) ---")
    print(per_event.to_string(float_format="%.2f"))
    print("\n--- ORIGINAL SEED-42 AP (reproducibility) ---")
    original = pd.read_csv(ORIGINAL / "summary.csv").set_index("name")["val_ap"]
    for name in FINALISTS:
        rerun = results.loc[results["name"] == f"{name}_seed_42", "val_ap"].iloc[0]
        print(f"{name}: original {original[name]:.4f} | rerun {rerun:.4f}")
    print(f"\nMean AP gap {gap:.4f} | largest AP std {spread:.4f}"
          + ("  -> NOT conclusive" if gap < spread else ""))
    print(f"Selected: {winner} (seed {SAVED_SEED} model saved to models/selected)")


if __name__ == "__main__":
    main()
