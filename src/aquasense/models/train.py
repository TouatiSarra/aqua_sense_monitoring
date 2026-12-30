"""Train the baseline autoencoder.

Run from the project root:  python -m aquasense.models.train
"""
import json
import time

import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from aquasense.data.load_data import ROOT, load_config
from aquasense.models.autoencoder import build_autoencoder


def fit_model(model_cfg, train_cfg, x_train, x_val, model_path):
    """Build and train one autoencoder. Returns (model, losses, seconds)."""
    keras.utils.set_random_seed(train_cfg["seed"])
    model = build_autoencoder(*x_train.shape[1:],
                              learning_rate=train_cfg["learning_rate"],
                              **model_cfg)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        keras.callbacks.EarlyStopping(patience=train_cfg["patience"],
                                      restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(model_path, save_best_only=True),
    ]
    start = time.time()
    history = model.fit(x_train, x_train,
                        validation_data=(x_val, x_val),
                        epochs=train_cfg["epochs"],
                        batch_size=train_cfg["batch_size"],
                        callbacks=callbacks, verbose=2)
    duration = time.time() - start
    losses = {k: [float(v) for v in history.history[k]] for k in ("loss", "val_loss")}
    return model, losses, duration


def main():
    config = load_config()
    data = np.load(ROOT / config["data"]["processed_path"])
    # Only windows without any event are used to train and to stop training.
    x_train = data["X_train"][data["clean_train"]]
    x_val = data["X_val"][data["clean_val"]]

    model_path = ROOT / config["training"]["model_path"]
    model, losses, duration = fit_model(config["model"], config["training"],
                                        x_train, x_val, model_path)
    model.summary()

    losses = {k: [float(v) for v in history.history[k]] for k in ("loss", "val_loss")}
    (model_path.parent / "training_history.json").write_text(json.dumps(losses))
    plt.plot(losses["loss"], label="train (noisy input)")
    plt.plot(losses["val_loss"], label="validation (clean input)")
    plt.xlabel("epoch")
    plt.ylabel("MSE")
    plt.yscale("log")
    plt.legend()
    plt.savefig(model_path.parent / "loss.png", dpi=120)

    best = int(np.argmin(losses["val_loss"]))
    print(f"Best epoch: {best + 1}/{len(losses['loss'])}")
    print(f"Train MSE: {losses['loss'][best]:.4f} | Val MSE: {losses['val_loss'][best]:.4f}")
    # Reference: always predicting the training mean (zero after scaling).
    print(f"Val MSE of a zero predictor: {np.mean(np.square(x_val)):.4f}")
    print(f"Training time: {duration:.0f} s")


if __name__ == "__main__":
    main()
