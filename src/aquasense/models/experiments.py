"""Controlled experiment loop with MLflow tracking, then model selection.

Run from the project root:  python -m aquasense.models.experiments
"""
import copy
import hashlib
import json
import pickle
import shutil
import traceback

import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import precision_recall_curve

from aquasense.data.load_data import ROOT, load_config
from aquasense.data.preprocess import prepare
from aquasense.models.evaluate import reconstruction_errors, validation_report
from aquasense.models.train import fit_model

EXPERIMENT = "AquaSense_Denoising_Autoencoder"
OUT = ROOT / "models" / "experiments"


def run_config(base, override):
    config = copy.deepcopy(base)
    for section in ("model", "training", "preprocessing"):
        config[section].update(override.get(section, {}))
    config["sensors"] = override.get("sensors", config["sensors"])
    return config


def save_plots(folder, losses, y, scores):
    plt.figure()
    plt.plot(losses["loss"], label="train (noisy input)")
    plt.plot(losses["val_loss"], label="validation (clean input)")
    plt.xlabel("epoch")
    plt.ylabel("MSE")
    plt.yscale("log")
    plt.legend()
    plt.savefig(folder / "loss.png", dpi=120)
    plt.close()

    precision, recall, _ = precision_recall_curve(y, scores)
    plt.figure()
    plt.plot(recall, precision)
    plt.xlabel("recall")
    plt.ylabel("precision")
    plt.title("Validation precision-recall")
    plt.savefig(folder / "pr_curve.png", dpi=120)
    plt.close()


def run_one(name, config, windows, info, max_window):
    folder = OUT / name
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    size = config["preprocessing"]["window_size"]

    mlflow.log_params({**config["model"], **config["training"],
                       "window_size": size,
                       "n_sensors": len(config["sensors"]),
                       "sensors": ",".join(config["sensors"])})

    train, val = windows["train"], windows["val"]
    x_train = train["X"][train["clean"]]
    x_clean = val["X"][val["clean"]]
    keras.backend.clear_session()
    model, losses, duration = fit_model(config["model"], config["training"],
                                        x_train, x_clean, folder / "model.keras")
    for key, mlflow_name in (("loss", "train_loss"), ("val_loss", "val_loss")):
        for epoch, value in enumerate(losses[key], start=1):
            mlflow.log_metric(mlflow_name, value, step=epoch)

    # Score the same validation minutes whatever the window size.
    common = val["end"] >= val["end"].min() + np.timedelta64(max_window - size, "m")
    scores = reconstruction_errors(model, val["X"][common])
    y, end = val["y"][common], val["end"][common]
    metrics, events = validation_report(scores, y, end)
    metrics["val_mse_normal"] = float(
        reconstruction_errors(model, x_clean).mean())
    metrics["training_seconds"] = duration
    metrics["best_epoch"] = int(np.argmin(losses["val_loss"])) + 1
    mlflow.log_metrics(metrics)

    save_plots(folder, losses, y, scores)
    events.to_csv(folder / "val_events.csv", index=False)
    with open(folder / "preprocessing.pkl", "wb") as f:
        pickle.dump(info, f)
    (folder / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    mlflow.log_artifacts(str(folder))
    return metrics


def select(results, tolerance):
    """Highest validation AP; near-ties go to the lower normal MSE."""
    candidates = results[results["candidate"] & (results["status"] == "FINISHED")]
    best_ap = candidates["val_ap"].max()
    tied = candidates[candidates["val_ap"] >= best_ap - tolerance]
    return tied.sort_values("val_mse_normal").iloc[0]


def freeze(row):
    """Copy the selected model and record its fingerprint."""
    target = ROOT / "models" / "selected"
    shutil.rmtree(target, ignore_errors=True)
    shutil.copytree(OUT / row["name"], target)
    record = {"run_name": row["name"], "run_id": row["run_id"],
              "val_ap": row["val_ap"], "val_mse_normal": row["val_mse_normal"],
              "model_sha256": hashlib.sha256(
                  (target / "model.keras").read_bytes()).hexdigest()}
    (target / "selected.json").write_text(json.dumps(record, indent=2))


def main():
    base = load_config()
    plan = base["experiments"]
    runs = plan["runs"]
    max_window = max(run_config(base, r)["preprocessing"]["window_size"] for r in runs)

    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT,
                                 artifact_location=(ROOT / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENT)

    cache, results = {}, []
    for number, override in enumerate(runs, start=1):
        name = override["name"]
        candidate = override.get("candidate", True)
        print(f"\n=== [{number}/{len(runs)}] {name} ===")
        row = {"name": name, "candidate": candidate}
        try:
            with mlflow.start_run(run_name=name) as run:
                row["run_id"] = run.info.run_id
                mlflow.set_tag("candidate", str(candidate))
                config = run_config(base, override)
                key = (config["preprocessing"]["window_size"], tuple(config["sensors"]))
                if key not in cache:
                    windows, info = prepare(config)
                    del windows["test"]  # not available to the experiments
                    cache[key] = windows, info
                row.update(run_one(name, config, *cache[key], max_window))
            row["status"] = "FINISHED"
        except Exception:
            traceback.print_exc()
            row["status"] = "FAILED"
        results.append(row)

    results = pd.DataFrame(results)
    OUT.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUT / "summary.csv", index=False)
    columns = ["name", "candidate", "status", "val_ap", "val_ap_without_repeated",
               "val_ap_repeated_only", "val_ap_event_balanced", "val_mse_normal"]
    print("\n" + results.reindex(columns=columns).sort_values(
        "val_ap", ascending=False).to_string(index=False, float_format="%.4f"))

    chosen = select(results, plan["ap_tie_tolerance"])
    freeze(chosen)
    print(f"\nSelected: {chosen['name']} (val AP {chosen['val_ap']:.4f})")
    print((ROOT / "models" / "selected" / "val_events.csv").read_text())


if __name__ == "__main__":
    main()
