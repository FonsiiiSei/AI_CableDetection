from pathlib import Path
import json
import numpy as np
from tensorflow import keras

PROJEKTORDNER = Path(__file__).resolve().parent

# 1. Trainiertes Modell und Klassennamen laden
modell = keras.models.load_model(
    str(PROJEKTORDNER / "kabel_modell.keras")
)

klassen = json.loads(
    (PROJEKTORDNER / "klassen.json").read_text(encoding="utf-8")
)

# 2. Testfoto auf dieselbe Größe wie beim Training bringen
bild = keras.utils.load_img(
    str(PROJEKTORDNER / "testfoto.png"),
    target_size=(160, 160),
    color_mode="rgb",
)

bild_array = keras.utils.img_to_array(bild)

# Das Modell erwartet einen Stapel von Bildern.
# Aus einem Bild wird ein Stapel mit genau einem Bild.
bild_array = np.expand_dims(bild_array, axis=0)

# 3. Vorhersage berechnen
vorhersage = modell.predict(bild_array, verbose=0)[0]

# 4. Klasse mit dem höchsten Wert bestimmen
index = int(np.argmax(vorhersage))

print(f"\nErkannter Anschluss: {klassen[index]}")
print(f"Modellwert: {vorhersage[index]:.1%}")

print("\nAlle Klassen:")
for klasse, wert in zip(klassen, vorhersage):
    print(f"{klasse}: {wert:.1%}")