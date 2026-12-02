"""Webcam-Fotos für den Datensatz aufnehmen (Situationen D und E).

Beispiel:  python aufnahme.py usb_c K03 D js
  Leertaste = Foto speichern, Q oder Esc = beenden

Die Fotos landen mit fertigem Dateinamen in 00_rohdaten/<datum>_<kürzel>/.
Nach dem Sichten werden die guten Bilder nach 01_originale/<klasse>/
verschoben.
"""
import argparse
import re
import sys
from datetime import date

import cv2

from config import KAMERA_INDEX, KLASSEN, ORIGINALE, ROHDATEN, SITUATIONEN


def naechste_nummer(praefix):
    """Höchste vorhandene Nummer (Rohdaten und Originale) + 1."""
    muster = re.compile(re.escape(praefix) + r"_(\d{4})\.")
    nummern = [int(m[1]) for ordner in (ROHDATEN, ORIGINALE)
               for p in ordner.rglob(praefix + "_*")
               if (m := muster.match(p.name))]
    return max(nummern, default=0) + 1


def main():
    p = argparse.ArgumentParser(description="Webcam-Fotos aufnehmen")
    p.add_argument("klasse", choices=KLASSEN)
    p.add_argument("exemplar", help="Kabelnummer, z. B. K03")
    p.add_argument("situation", choices=list(SITUATIONEN))
    p.add_argument("kuerzel", help="Kürzel der fotografierenden Person, "
                                   "z. B. js")
    a = p.parse_args()
    if not re.fullmatch(r"K\d{2}", a.exemplar):
        sys.exit("Exemplar muss so aussehen: K01, K02, …")
    if not re.fullmatch(r"[a-z]{2,3}", a.kuerzel):
        sys.exit("Kürzel: 2–3 Kleinbuchstaben, z. B. js")

    praefix = f"{a.klasse}_{a.exemplar}_{a.situation}_{a.kuerzel}"
    zielordner = ROHDATEN / f"{date.today().isoformat()}_{a.kuerzel}"
    zielordner.mkdir(parents=True, exist_ok=True)
    nummer = naechste_nummer(praefix)

    kamera = cv2.VideoCapture(KAMERA_INDEX, cv2.CAP_DSHOW)
    if not kamera.isOpened():
        kamera = cv2.VideoCapture(KAMERA_INDEX)
    if not kamera.isOpened():
        sys.exit("Webcam konnte nicht geöffnet werden.")

    gespeichert = 0
    print("Leertaste = Foto, Q/Esc = Ende")
    while True:
        ok, bild = kamera.read()
        if not ok:
            print("Kein Kamerabild.")
            break
        anzeige = bild.copy()
        cv2.putText(anzeige, f"{praefix}  Nr. {nummer:04d}  "
                    f"({gespeichert} gespeichert)", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow("CableScout Aufnahme", anzeige)
        taste = cv2.waitKey(1) & 0xFF
        if taste == ord(" "):
            datei = zielordner / f"{praefix}_{nummer:04d}.jpg"
            cv2.imwrite(str(datei), bild)
            print("Gespeichert:", datei.name)
            nummer += 1
            gespeichert += 1
        elif taste in (ord("q"), 27):
            break
    kamera.release()
    cv2.destroyAllWindows()
    print(f"{gespeichert} Fotos in {zielordner}")


if __name__ == "__main__":
    main()
