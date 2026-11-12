from pathlib import Path
import json
import sys
import tkinter as tk
from tkinter import filedialog

import numpy as np
from PIL import Image, ImageOps
from tensorflow import keras

PROJEKTORDNER = Path(__file__).resolve().parent
NAMEN = {
    "hdmi-cable": "HDMI",
    "usb-cable": "USB",
    "vga-cable": "VGA",
    "internet-cable": "Netzwerkkabel",
    "kein_kabel": "Kein Kabel",
}


def bild_auswaehlen():
    fenster = tk.Tk()
    fenster.withdraw()
    try:
        fenster.attributes("-topmost", True)
        return filedialog.askopenfilename(
            parent=fenster,
            title="Kabelbild auswaehlen",
            filetypes=[
                ("Bilder", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("Alle Dateien", "*.*"),
            ],
        )
    finally:
        fenster.destroy()


def main():
    bildpfad = sys.argv[1] if len(sys.argv) > 1 else bild_auswaehlen()
    if not bildpfad:
        print("Keine Datei ausgewaehlt.")
        return

    modell = keras.models.load_model(PROJEKTORDNER / "kabel_modell.keras")
    klassen = json.loads(
        (PROJEKTORDNER / "klassen.json").read_text(encoding="utf-8")
    )
    if modell.output_shape[-1] != len(klassen):
        raise ValueError("Modell und klassen.json passen nicht zusammen.")
    hoehe, breite = modell.input_shape[1:3]
    if hoehe is None or breite is None:
        raise ValueError("Das Modell muss eine feste Bildgroesse verwenden.")

    with Image.open(bildpfad) as quelle:
        bild = ImageOps.exif_transpose(quelle).convert("RGB")
        # Wie beim Training: gesamtes Bild auf die Eingabegroesse skalieren.
        bild = bild.resize((breite, hoehe), Image.Resampling.NEAREST)
        eingabe = np.expand_dims(np.asarray(bild, dtype=np.float32), axis=0)

    # Pixelwerte bleiben bei 0 bis 255: Rescaling steckt bereits im Modell.
    werte = modell(eingabe, training=False).numpy()[0]
    reihenfolge = np.argsort(werte)[::-1]
    bester = int(reihenfolge[0])

    print(f"\nBild: {Path(bildpfad).name}")
    print(f"Ergebnis: {NAMEN.get(klassen[bester], klassen[bester])}")
    print("\nModellwerte fuer alle Klassen:")
    for index in reihenfolge:
        name = NAMEN.get(klassen[index], klassen[index])
        print(f"  {name:<20} {float(werte[index]):>7.2%}")
    print("\nDie Werte sind keine Garantie fuer eine richtige Erkennung.")
    print("Das Modell bewertet das ganze Bild. Der Stecker sollte gut sichtbar sein.")


if __name__ == "__main__":
    main()
