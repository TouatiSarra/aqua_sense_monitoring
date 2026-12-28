"""Dense Denoising Autoencoder for sensor windows."""
import keras
from keras import layers


def build_autoencoder(window_size, n_sensors, hidden_units, latent_dim,
                      noise_std, learning_rate):
    """Noisy window in, clean window out.

    GaussianNoise is active only during training, so validation and
    anomaly scoring use the input as it is.
    """
    inputs = keras.Input(shape=(window_size, n_sensors))
    x = layers.GaussianNoise(noise_std)(inputs)
    x = layers.Flatten()(x)
    for units in hidden_units:
        x = layers.Dense(units, activation="relu")(x)
    x = layers.Dense(latent_dim, name="latent")(x)
    for units in reversed(hidden_units):
        x = layers.Dense(units, activation="relu")(x)
    x = layers.Dense(window_size * n_sensors)(x)  # linear: data is standardised
    outputs = layers.Reshape((window_size, n_sensors))(x)

    model = keras.Model(inputs, outputs, name="denoising_autoencoder")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss="mse")
    return model
