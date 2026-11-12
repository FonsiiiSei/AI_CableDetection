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

keras.utils.set_random_seed(123)

# 1. Trainingsbilder laden
training = keras.utils.image_dataset_from_directory(
    str(BILDERORDNER / "train"),
    image_size=BILDGROESSE,
    batch_size=BATCHGROESSE,
    label_mode="int",
    shuffle=True,
    seed=123,
)

klassen = training.class_names
print("Erkannte Klassen:", klassen)

# Gleiche Klassenreihenfolge für alle drei Datensätze verwenden
validierung = keras.utils.image_dataset_from_directory(
    str(BILDERORDNER / "validate"),
    class_names=klassen,
    image_size=BILDGROESSE,
    batch_size=BATCHGROESSE,
    label_mode="int",
    shuffle=False,
)

testdaten = keras.utils.image_dataset_from_directory(
    str(BILDERORDNER / "test"),
    class_names=klassen,
    image_size=BILDGROESSE,
    batch_size=BATCHGROESSE,
    label_mode="int",
    shuffle=False,
)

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

    # Diese Veränderungen werden nur beim Training angewendet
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

modell.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

frueh_stoppen = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
)

# 3. Trainieren und nach jeder Epoche validieren
modell.fit(
    training,
    validation_data=validierung,
    epochs=EPOCHEN,
    callbacks=[frueh_stoppen],
)

# 4. Abschließend auf bisher ungenutzten Testbildern bewerten
print("\nModell mit Testbildern bewerten:")

test_fehler, test_genauigkeit = modell.evaluate(testdaten)

print(f"Testfehler: {test_fehler:.4f}")
print(f"Testgenauigkeit: {test_genauigkeit:.2%}")

# 5. Modell und Testergebnis speichern
modell.save(str(PROJEKTORDNER / "kabel_modell.keras"))

(PROJEKTORDNER / "testergebnis.json").write_text(
    json.dumps(
        {
            "test_loss": float(test_fehler),
            "test_accuracy": float(test_genauigkeit),
        },
        indent=2,
    ),
    encoding="utf-8",
)

print("\nFertig! Modell, Klassennamen und Testergebnis gespeichert.")