"""Abschließende Bewertung mit den Testdaten – oder ein einzelnes Foto testen.

python test.py              -> alle Bilder aus 02_datensatz/test bewerten
python test.py foto.jpg     -> ein einzelnes Foto klassifizieren
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from tensorflow import keras

from bildverarbeitung import fuer_modell_vorbereiten
from config import (
    BATCHGROESSE, BILDGROESSE, DATENSATZ, KLASSENDATEI, MODELLDATEI,
)


def laden():
    if not MODELLDATEI.exists():
        sys.exit("Kein Modell gefunden. Zuerst train.py ausführen.")
    modell = keras.models.load_model(str(MODELLDATEI))
    klassen = json.loads(KLASSENDATEI.read_text(encoding="utf-8"))
    return modell, klassen


def einzelbild(pfad, modell, klassen):
    with Image.open(pfad) as bild:
        eingabe = fuer_modell_vorbereiten(
            bild, groesse=modell.input_shape[1:3])
        vorhersage = modell.predict(eingabe, verbose=0)[0]
    index = int(np.argmax(vorhersage))
    print(f"\nErkannter Anschluss: {klassen[index]} ({vorhersage[index]:.1%})")
    for klasse, wert in zip(klassen, vorhersage):
        print(f"  {klasse:<10} {wert:6.1%}")


def testdaten_bewerten(modell, klassen):
    test = keras.utils.image_dataset_from_directory(
        str(DATENSATZ / "test"), class_names=klassen,
        image_size=modell.input_shape[1:3],   # Größe passend zum Modell
        batch_size=BATCHGROESSE, label_mode="int", shuffle=False,
        crop_to_aspect_ratio=True,
    )
    wahr, vorhergesagt = [], []
    for bilder, labels in test:
        vorhergesagt.extend(modell.predict(bilder, verbose=0).argmax(axis=1))
        wahr.extend(labels.numpy())
    wahr, vorhergesagt = np.array(wahr), np.array(vorhergesagt)

    n = len(klassen)
    matrix = np.zeros((n, n), dtype=int)
    for w, v in zip(wahr, vorhergesagt):
        matrix[w, v] += 1

    print(f"\nTestgenauigkeit: {(wahr == vorhergesagt).mean():.1%} "
          f"({len(wahr)} Bilder)\n")
    print("Verwechslungsmatrix (Zeile = richtig, Spalte = erkannt):")
    print(" " * 11 + "".join(f"{k[:8]:>9}" for k in klassen))
    for i, k in enumerate(klassen):
        print(f"{k:<11}" + "".join(f"{x:>9}" for x in matrix[i]))

    print("\nGenauigkeit pro Klasse:")
    for i, k in enumerate(klassen):
        gesamt = matrix[i].sum()
        if gesamt:
            print(f"  {k:<10} {matrix[i, i] / gesamt:6.1%}")

    # Besonders wichtig laut Lastenheft: ähnliche Stecker
    for a, b in [("usb_a", "usb_c"), ("usb_c", "lightning")]:
        if a in klassen and b in klassen:
            ia, ib = klassen.index(a), klassen.index(b)
            print(f"Verwechslungen {a} <-> {b}: "
                  f"{matrix[ia, ib] + matrix[ib, ia]}")


def main():
    modell, klassen = laden()
    if len(sys.argv) > 1:
        einzelbild(Path(sys.argv[1]), modell, klassen)
    else:
        testdaten_bewerten(modell, klassen)


if __name__ == "__main__":
    main()
