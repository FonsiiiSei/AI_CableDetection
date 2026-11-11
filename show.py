from tensorflow import keras

modell = keras.models.load_model("kabel_modell.keras")

modell.summary()