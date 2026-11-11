from pathlib import Path
import json

from tensorflow import keras
from tensorflow.keras import layers

# Pfade relativ zum Speicherort dieses Skripts
PROJEKTORDNER = Path(__file__).resolve().parent
BILDERORDNER = PROJEKTORDNER / "bilder"

BILDGROESSE = (160, 160)
BATCHGROESSE = 16
EPOCHEN = 30

# 1. Bilder laden:
# 80 % zum Trainieren, 20 % zur Validierung
training, validierung = keras.utils.image_dataset_from_directory(
    str(BILDERORDNER),
    validation_split=0.2,
    subset="both",
    seed=123,
    image_size=BILDGROESSE,
    batch_size=BATCHGROESSE,
    label_mode="int",
)

klassen = training.class_names
print("Erkannte Klassen:", klassen)

# Klassennamen für die spätere Erkennung speichern
(PROJEKTORDNER / "klassen.json").write_text(
    json.dumps(klassen, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

# 2. Neuronales Netz aufbauen
modell = keras.Sequential([
    keras.Input(shape=(*BILDGROESSE, 3)),

    # Pixelwerte von 0–255 auf 0–1 umrechnen
    layers.Rescaling(1.0 / 255),

    # Trainingsbilder zufällig leicht verändern
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.1),

    # Bildmerkmale lernen
    layers.Conv2D(16, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(32, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(64, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(),

    # Merkmale für die Klassifizierung verarbeiten
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.4),

    # Ein Ausgabewert pro Kabeltyp
    layers.Dense(len(klassen), activation="softmax"),
])

# 3. Lernverfahren und Bewertung festlegen
modell.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

# Stoppen, wenn der Validierungsfehler nicht mehr besser wird
frueh_stoppen = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
)

# 4. Modell trainieren
modell.fit(
    training,
    validation_data=validierung,
    epochs=EPOCHEN,
    callbacks=[frueh_stoppen],
)

# 5. Trainiertes Modell speichern
modell.save(str(PROJEKTORDNER / "kabel_modell.keras"))

print("Fertig! Modell und Klassennamen wurden gespeichert.")