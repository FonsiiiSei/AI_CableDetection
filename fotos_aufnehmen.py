"""Webcam-Fotos für das Training aufnehmen – genau wie die App sie sieht.

Aufruf:  python fotos_aufnehmen.py usb_a
         python fotos_aufnehmen.py vga
         python fotos_aufnehmen.py sonstiges
         python fotos_aufnehmen.py           (fragt nach der Klasse –
                                              auch per Ausführen-Knopf)

Tasten:  Leertaste = ein Foto
         A         = Serienaufnahme an/aus (alle 0,5 Sekunden ein Foto –
                     dabei den Stecker langsam drehen und bewegen)
         Q / Esc   = beenden

Die Fotos landen in bilder/<klasse>/webcam/ (volle Auflösung 1920x1080).
Der grüne Rahmen ist derselbe wie in der App: Stecker so hineinhalten,
dass er ihn gut ausfüllt.   
"""
import sys
import time
from datetime import datetime

import cv2

from bildverarbeitung import rahmen
from config import (
    KAMERA_BREITE, KAMERA_HOEHE, KAMERA_INDEX, PROJEKTORDNER, ZIELRAHMEN,
)

SERIE_ALLE_SEKUNDEN = 0.5
ANZEIGE_BREITE = 960


def klasse_abfragen():
    """Ohne Angabe beim Start (z. B. Ausführen-Knopf): Klasse auswählen."""
    klassen = sorted(d.name.lower() for d in (PROJEKTORDNER / "bilder")
                     .iterdir() if d.is_dir())
    print("Welche Klasse willst du fotografieren?")
    for nr, k in enumerate(klassen, 1):
        print(f"  {nr}) {k}")
    eingabe = input("Nummer oder Name eingeben und Enter drücken: ").strip()
    if eingabe.isdigit() and 1 <= int(eingabe) <= len(klassen):
        return klassen[int(eingabe) - 1]
    return eingabe.lower()


def main():
    if len(sys.argv) > 2:
        sys.exit(__doc__)
    klasse = sys.argv[1].lower() if len(sys.argv) == 2 else klasse_abfragen()
    if not klasse:
        sys.exit("Keine Klasse angegeben.")
    klasse = klasse.replace("-", "_")   # "usb-a" -> "usb_a"
    # Ordnername wie vorhanden übernehmen ("vga" -> bilder/VGA/)
    ordner = {d.name.lower(): d.name for d in (PROJEKTORDNER / "bilder")
              .iterdir() if d.is_dir()}
    vorhandene = set(ordner)
    if klasse not in vorhandene:
        antwort = input(f"Die Klasse '{klasse}' gibt es noch nicht "
                        f"(vorhanden: {', '.join(sorted(vorhandene))}).\n"
                        "Wirklich neu anlegen? (j/n): ").strip().lower()
        if antwort != "j":
            sys.exit("Abgebrochen.")
    ordnername = ordner.get(klasse, klasse)
    ziel = PROJEKTORDNER / "bilder" / ordnername / "webcam"
    ziel.mkdir(parents=True, exist_ok=True)
    vorhanden = sum(1 for _ in (PROJEKTORDNER / "bilder" / ordnername)
                    .rglob("*.*"))

    kamera = cv2.VideoCapture(KAMERA_INDEX, cv2.CAP_DSHOW)
    if not kamera.isOpened():
        kamera = cv2.VideoCapture(KAMERA_INDEX)
    if not kamera.isOpened():
        sys.exit("Webcam konnte nicht geöffnet werden "
                 "(läuft die App noch?).")
    kamera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    kamera.set(cv2.CAP_PROP_FRAME_WIDTH, KAMERA_BREITE)
    kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, KAMERA_HOEHE)

    gespeichert, serie, letzte = 0, False, 0.0
    print(f"Klasse '{klasse}' – bisher {vorhanden} Fotos.\n"
          "Das Kamerafenster ist offen. Dort (Fenster anklicken!) gilt:\n"
          "Leertaste = Foto, A = Serie an/aus, Q = Ende", flush=True)
    fenstername = "CableScout - Fotos aufnehmen"
    cv2.namedWindow(fenstername)
    cv2.setWindowProperty(fenstername, cv2.WND_PROP_TOPMOST, 1)  # nach vorn
    while True:
        ok, bild = kamera.read()
        if not ok:
            print("Kein Kamerabild.")
            break

        jetzt = time.monotonic()
        taste = cv2.waitKey(1) & 0xFF
        if taste in (ord("a"), ord("A")):
            serie = not serie
        if taste == ord(" ") or (serie and jetzt - letzte
                                 >= SERIE_ALLE_SEKUNDEN):
            name = datetime.now().strftime("WEBCAM_%Y%m%d_%H%M%S_%f")[:-3]
            cv2.imwrite(str(ziel / f"{name}.jpg"), bild)
            gespeichert += 1
            letzte = jetzt
        elif taste in (ord("q"), ord("Q"), 27):
            break

        # Anzeige: verkleinert, mit Zielrahmen und Zähler
        hoehe = int(bild.shape[0] * ANZEIGE_BREITE / bild.shape[1])
        anzeige = cv2.resize(bild, (ANZEIGE_BREITE, hoehe))
        oben, links, seite = rahmen(hoehe, ANZEIGE_BREITE, ZIELRAHMEN)
        cv2.rectangle(anzeige, (links, oben), (links + seite, oben + seite),
                      (0, 220, 0), 3)
        text = f"{klasse}: {gespeichert} neu"
        if serie:
            text += "   SERIE LAEUFT (A = stopp)"
        cv2.putText(anzeige, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (0, 0, 255) if serie else (0, 220, 0), 2)
        cv2.imshow(fenstername, anzeige)
        # Fenster mit dem X geschlossen -> beenden
        if cv2.getWindowProperty(fenstername, cv2.WND_PROP_VISIBLE) < 1:
            break

    kamera.release()
    cv2.destroyAllWindows()
    print(f"{gespeichert} Fotos gespeichert in {ziel}")


if __name__ == "__main__":
    main()
