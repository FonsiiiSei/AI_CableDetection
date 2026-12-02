"""Trainiert das Modell für CableScout mit den Bildern aus 02_datensatz/.

Transfer Learning: MobileNetV2 (vortrainiert auf ImageNet) erkennt bereits
Kanten, Formen und Gegenstände. Wir trainieren nur einen neuen "Kopf" für
unsere Steckerklassen und passen danach die obersten Schichten fein an.
Data Augmentation (Drehen, Zoomen, Helligkeit, Farbe ...) sorgt dafür, dass
das Modell auf die Steckerform achtet statt auf Farbe oder Hintergrund.

Vorher ausführen:  python bilder_aufteilen.py   (Roboflow-Bilder aus bilder/)
            oder:  python daten_vorbereiten.py  (eigene Fotos, Drehbuch)
Ergebnis:  modell/kabel_modell.keras, modell/klassen.json,
           modell/schwellenwert.json, modell/trainingsverlauf.png
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")  # Diagramm nur als Datei speichern
import matplotlib.pyplot as plt
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

from config import (
    BATCHGROESSE, BILDGROESSE, DATENSATZ, EPOCHEN, EPOCHEN_ALLE, EPOCHEN_FEIN,
    FARBE_ALS_MERKMAL, FEIN_SCHICHTEN, KLASSEN, KLASSENDATEI, MODELLDATEI, MODELLORDNER,
    SCHWELLENDATEI, STANDARD_SCHWELLENWERT, TEILMENGEN,
)

BILDENDUNGEN = {".jpg", ".jpeg", ".png"}


def klassen_finden():
    """Klassen = Unterordner von train/, die Bilder enthalten.

    Reihenfolge: erst wie in config.KLASSEN, dann weitere alphabetisch.
    So funktioniert train.py mit bilder_aufteilen.py (4 Klassen) und mit
    daten_vorbereiten.py (Klassen aus config.py).
    """
    ordner = DATENSATZ / "train"
    if not ordner.exists():
        return []
    vorhanden = {d.name for d in ordner.iterdir() if d.is_dir() and any(
        p.suffix.lower() in BILDENDUNGEN for p in d.iterdir())}
    return ([k for k in KLASSEN if k in vorhanden]
            + sorted(vorhanden - set(KLASSEN)))


def bilder_laden(teilmenge, klassen, mischen):
    ordner = DATENSATZ / teilmenge
    for k in klassen:
        (ordner / k).mkdir(parents=True, exist_ok=True)
    return keras.utils.image_dataset_from_directory(
        str(ordner),
        class_names=klassen,      # feste Reihenfolge der Klassen
        image_size=BILDGROESSE,
        batch_size=BATCHGROESSE,
        label_mode="int",
        shuffle=mischen,
        seed=123,
        crop_to_aspect_ratio=True,   # Bildmitte quadratisch, nicht quetschen
    )


def augmentierung():
    """Zufällige Veränderungen – nur beim Training aktiv.

    Damit das Modell nicht Lage oder Helligkeit auswendig lernt, wird jedes
    Bild in jeder Epoche anders verändert. Ob auch die Farbe verändert wird,
    steuert FARBE_ALS_MERKMAL in config.py.
    """
    schichten = [
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.5),                   # beliebig drehen
        # Webcam-Fotos sind schon auf den Zielrahmen zugeschnitten
        layers.RandomZoom((-0.2, 0.3)),
        layers.RandomTranslation(0.15, 0.15),
        layers.RandomBrightness(0.3, value_range=(0, 255)),
        layers.RandomContrast(0.4),
    ]
    if FARBE_ALS_MERKMAL:
        # Farbe bleibt erkennbar, nur leicht kräftiger/blasser (Kamera, Licht)
        schichten.append(layers.RandomSaturation((0.4, 0.6),
                                                 value_range=(0, 255)))
    else:
        schichten += [
            layers.RandomSaturation((0.3, 1.0), value_range=(0, 255)),
            layers.RandomHue(0.5, value_range=(0, 255)),  # Kabelfarbe egal
        ]
    schichten.append(layers.RandomGaussianBlur(
        0.3, sigma=(0.1, 1.5), value_range=(0, 255)))
    return keras.Sequential(schichten, name="augmentierung")


def modell_bauen(anzahl_klassen):
    """MobileNetV2 (vortrainiert) + neuer Klassifikations-Kopf.

    Eingabe: Bilder mit Werten 0–255 (wie bisher in bildverarbeitung.py).
    """
    basis = keras.applications.MobileNetV2(
        input_shape=(*BILDGROESSE, 3), include_top=False, weights="imagenet",
    )
    basis.trainable = False

    eingabe = keras.Input(shape=(*BILDGROESSE, 3))
    x = augmentierung()(eingabe)
    x = layers.Rescaling(1.0 / 127.5, offset=-1)(x)   # 0–255 -> -1…1
    # training=False: BatchNorm-Statistiken der Basis bleiben unverändert,
    # auch während der Feinabstimmung
    x = basis(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    ausgabe = layers.Dense(anzahl_klassen, activation="softmax")(x)
    return keras.Model(eingabe, ausgabe), basis


def klassengewichte(training, anzahl_klassen):
    """Seltene Klassen stärker gewichten, damit keine Klasse bevorzugt wird."""
    zaehler = np.zeros(anzahl_klassen)
    for _, labels in training:
        zaehler += np.bincount(labels.numpy(), minlength=anzahl_klassen)
    return {i: zaehler.sum() / (anzahl_klassen * n)
            for i, n in enumerate(zaehler) if n}


def schwellenwert_bestimmen(modell, validierung):
    """Kleinster Schwellenwert, ab dem >= 95 % der angenommenen
    Validierungsvorhersagen richtig sind (Lastenheft Abschnitt 7)."""
    werte, richtig = [], []
    for bilder, labels in validierung:
        vorhersage = modell.predict(bilder, verbose=0)
        werte.extend(vorhersage.max(axis=1))
        richtig.extend(vorhersage.argmax(axis=1) == labels.numpy())
    werte, richtig = np.array(werte), np.array(richtig)

    for schwelle in np.arange(0.70, 0.96, 0.05):   # mindestens 70 %
        angenommen = werte >= schwelle
        if angenommen.sum() >= 5 and richtig[angenommen].mean() >= 0.95:
            return float(round(schwelle, 2)), float(richtig.mean())
    return STANDARD_SCHWELLENWERT, float(richtig.mean())


def verlauf_zeichnen(verlauf):
    h = verlauf.history
    fig, (links, rechts) = plt.subplots(1, 2, figsize=(10, 4))
    links.plot(h["accuracy"], label="Training")
    links.plot(h["val_accuracy"], label="Validierung")
    links.set_title("Genauigkeit")
    rechts.plot(h["loss"], label="Training")
    rechts.plot(h["val_loss"], label="Validierung")
    rechts.set_title("Fehler (Loss)")
    for achse in (links, rechts):
        achse.set_xlabel("Epoche")
        achse.legend()
    fig.tight_layout()
    fig.savefig(MODELLORDNER / "trainingsverlauf.png", dpi=120)


def endmodell_trainieren(klassen):
    """python train.py --alle: Endmodell für die App mit ALLEN Fotos
    (train + val + test). Bei wenigen Fotoserien pro Klasse lernt das Modell
    so jede Szene kennen. Es gibt dann keine Validierung mehr – die Anzahl
    der Epochen stammt aus den normalen Trainingsläufen, der Schwellenwert
    wird nicht neu berechnet."""
    teile = [bilder_laden(t, klassen, mischen=True) for t in TEILMENGEN]
    training = teile[0]
    for teil in teile[1:]:
        training = training.concatenate(teil)
    training = training.shuffle(64, seed=123).prefetch(2)
    gewichte = klassengewichte(training, len(klassen))

    modell, _ = modell_bauen(len(klassen))
    modell.compile(optimizer=keras.optimizers.Adam(1e-3),
                   loss="sparse_categorical_crossentropy",
                   metrics=["accuracy"])
    print(f"\n=== Endmodell: alle Fotos, {EPOCHEN_ALLE} Epochen ===")
    modell.fit(training, epochs=EPOCHEN_ALLE, class_weight=gewichte)

    modell.save(str(MODELLDATEI))
    KLASSENDATEI.write_text(json.dumps(klassen, indent=2), encoding="utf-8")
    schwelle = STANDARD_SCHWELLENWERT
    if SCHWELLENDATEI.exists():
        schwelle = json.loads(SCHWELLENDATEI.read_text(
            encoding="utf-8")).get("schwellenwert", schwelle)
    SCHWELLENDATEI.write_text(json.dumps(
        {"schwellenwert": schwelle,
         "hinweis": "Endmodell (alle Fotos), Schwellenwert übernommen"},
        indent=2), encoding="utf-8")
    print(f"\nEndmodell gespeichert in {MODELLORDNER} "
          f"(Schwellenwert {schwelle:.0%}).")


def main():
    klassen = klassen_finden()
    if len(klassen) < 2:
        sys.exit(f"Keine (oder zu wenige) Klassen in {DATENSATZ / 'train'}. "
                 "Zuerst bilder_aufteilen.py oder daten_vorbereiten.py "
                 "ausführen.")
    print("Klassen:", ", ".join(klassen))
    if "--alle" in sys.argv:
        MODELLORDNER.mkdir(exist_ok=True)
        endmodell_trainieren(klassen)
        return

    MODELLORDNER.mkdir(exist_ok=True)
    training = bilder_laden("train", klassen, mischen=True)
    validierung = bilder_laden("val", klassen, mischen=False)
    training = training.prefetch(2)
    gewichte = klassengewichte(training, len(klassen))

    modell, basis = modell_bauen(len(klassen))

    def rueckrufe():
        return [keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=6, restore_best_weights=True)]

    # Phase 1: nur den neuen Kopf trainieren
    print("\n=== Phase 1: neuer Kopf (Basis eingefroren) ===")
    modell.compile(optimizer=keras.optimizers.Adam(1e-3),
                   loss="sparse_categorical_crossentropy",
                   metrics=["accuracy"])
    verlauf = modell.fit(training, validation_data=validierung,
                         epochs=EPOCHEN, class_weight=gewichte,
                         callbacks=rueckrufe())

    # Phase 2: oberste Schichten der Basis vorsichtig mittrainieren
    print("\n=== Phase 2: Feinabstimmung ===")
    basis.trainable = True
    for schicht in basis.layers[:-FEIN_SCHICHTEN]:
        schicht.trainable = False
    modell.compile(optimizer=keras.optimizers.Adam(1e-5),
                   loss="sparse_categorical_crossentropy",
                   metrics=["accuracy"])
    verlauf_fein = modell.fit(training, validation_data=validierung,
                              epochs=EPOCHEN_FEIN, class_weight=gewichte,
                              callbacks=rueckrufe())
    for schluessel, werte in verlauf_fein.history.items():
        verlauf.history.setdefault(schluessel, []).extend(werte)

    schwelle, val_genauigkeit = schwellenwert_bestimmen(modell, validierung)

    modell.save(str(MODELLDATEI))
    KLASSENDATEI.write_text(json.dumps(klassen, indent=2), encoding="utf-8")
    SCHWELLENDATEI.write_text(
        json.dumps({"schwellenwert": schwelle,
                    "validierungsgenauigkeit": round(val_genauigkeit, 4)},
                   indent=2),
        encoding="utf-8",
    )
    verlauf_zeichnen(verlauf)

    print(f"\nValidierungsgenauigkeit: {val_genauigkeit:.1%}")
    print(f"Schwellenwert für sichere Vorhersagen: {schwelle:.0%}")
    print(f"Gespeichert in {MODELLORDNER}")
    print("Abschlusstest: python test.py")


if __name__ == "__main__":
    main()
