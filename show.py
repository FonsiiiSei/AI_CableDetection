"""Live-Kabelerkennung. Neben kabel_modell.keras und klassen.json speichern.
Installation: pip install tensorflow opencv-python numpy
Start: python webcam.py
Beenden: Q oder Escape
"""
from pathlib import Path
import json
import cv2
import numpy as np
from tensorflow import keras

PROJEKTORDNER = Path(__file__).resolve().parent
KAMERA_INDEX = 1
SCHWELLE = 0.70  # Nur eine Anzeigeschwelle, keine sichere Unbekannt-Erkennung


def main():
    modell = keras.models.load_model(PROJEKTORDNER / "kabel_modell.keras")
    klassen = json.loads(
        (PROJEKTORDNER / "klassen.json").read_text(encoding="utf-8")
    )
    if modell.output_shape[-1] != len(klassen):
        raise ValueError("Modell und klassen.json passen nicht zusammen.")

    hoehe, breite = modell.input_shape[1:3]
    if hoehe is None or breite is None:
        raise ValueError("Das Modell benoetigt eine feste Bildgroesse.")

    namen = {
        "hdmi-cable": "HDMI",
        "usb-cable": "USB",
        "vga-cable": "VGA",
        "internet-cable": "Netzwerkkabel",
    }
    kamera = cv2.VideoCapture(KAMERA_INDEX)
    try:
        if not kamera.isOpened():
            raise RuntimeError(
                "Webcam nicht erreichbar. Kameraberechtigung pruefen, andere "
                "Kamera-Apps schliessen oder KAMERA_INDEX auf 1 setzen."
            )

        print("Stecker in den Rahmen halten. Q oder Escape zum Beenden.")
        while True:
            erfolgreich, bild = kamera.read()
            if not erfolgreich:
                raise RuntimeError("Es konnte kein Kamerabild gelesen werden.")

            # Quadratischer Ausschnitt: entspricht den ausgeschnittenen Trainingsbildern.
            h, w = bild.shape[:2]
            seite = int(min(h, w) * 0.7)
            x, y = (w - seite) // 2, (h - seite) // 2
            ausschnitt = bild[y:y + seite, x:x + seite]

            # OpenCV liefert BGR; das Training verwendet RGB.
            rgb = cv2.cvtColor(ausschnitt, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, (breite, hoehe), interpolation=cv2.INTER_LINEAR)
            eingabe = np.expand_dims(rgb.astype(np.float32), axis=0)
            # Nicht durch 255 teilen: Rescaling steckt bereits im Modell.
            wahrscheinlichkeiten = modell(eingabe, training=False).numpy()[0]
            index = int(np.argmax(wahrscheinlichkeiten))
            wert = float(wahrscheinlichkeiten[index])
            name = namen.get(klassen[index], klassen[index])
            farbe = (0, 200, 0) if wert >= SCHWELLE else (0, 180, 255)
            text = f"{name}: {wert:.0%}"
            if wert < SCHWELLE:
                text += " (unsicher)"

            cv2.rectangle(bild, (x, y), (x + seite, y + seite), farbe, 2)
            cv2.rectangle(bild, (0, 0), (w, 85), (25, 25, 25), -1)
            cv2.putText(bild, text, (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, farbe, 2)
            cv2.putText(
                bild, "Stecker in den Rahmen | Q / Esc: Ende", (15, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
            )
            cv2.imshow("CableScout - Webcam", bild)
            taste = cv2.waitKey(1) & 0xFF
            if taste in (ord("q"), ord("Q"), 27):
                break
            if cv2.getWindowProperty("CableScout - Webcam", cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        kamera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
