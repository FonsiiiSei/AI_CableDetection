"""Aufbau des gespeicherten Modells anzeigen."""
from tensorflow import keras

from config import MODELLDATEI

modell = keras.models.load_model(str(MODELLDATEI))
modell.summary()
