"""Gemeinsame Einstellungen für alle CableScout-Skripte."""
from pathlib import Path

PROJEKTORDNER = Path(__file__).resolve().parent

# --- Klassen (Reihenfolge = Ausgabe des Modells) ---------------------------
KLASSEN = ["hdmi", "vga", "rj45", "usb_a", "usb_c", "lightning"]

# Situationen aus dem Drehbuch; D und E werden mit der Webcam aufgenommen
SITUATIONEN = "ABCDEFGHI"
WEBCAM_SITUATIONEN = "DE"

# --- Bilddaten (Ordnerstruktur laut Drehbuch) ------------------------------
DATENORDNER = PROJEKTORDNER / "cablescout_daten"
ROHDATEN = DATENORDNER / "00_rohdaten"
ORIGINALE = DATENORDNER / "01_originale"
DATENSATZ = DATENORDNER / "02_datensatz"
AUSSORTIERT = DATENORDNER / "03_aussortiert"
METADATEN = DATENORDNER / "metadaten.csv"

TEILMENGEN = ["train", "val", "test"]
# Anteil der Bilder pro Klasse: 110 / 20 / 20 von 150
ANTEIL_VAL = 20 / 150
ANTEIL_TEST = 20 / 150

# --- Modell ----------------------------------------------------------------
BILDGROESSE = (224, 224)   # Eingabegröße von MobileNetV2 (448 getestet: schlechter)
BATCHGROESSE = 16
EPOCHEN = 25           # Phase 1: nur der neue Kopf
EPOCHEN_FEIN = 25      # Phase 2: Feinabstimmung
EPOCHEN_ALLE = 12      # Endmodell mit allen Fotos (python train.py --alle)
FEIN_SCHICHTEN = 40    # so viele oberste MobileNetV2-Schichten werden angepasst
# True: Kabelfarbe darf ein Merkmal sein (ein bestimmtes Kabel pro Klasse,
#       z. B. rotes LAN, weißes Lightning). False: Farben beim Training
#       zufällig verändern, damit nur die Steckerform zählt (viele Kabel).
FARBE_ALS_MERKMAL = True

MODELLORDNER = PROJEKTORDNER / "modell"
MODELLDATEI = MODELLORDNER / "kabel_modell.keras"
KLASSENDATEI = MODELLORDNER / "klassen.json"
SCHWELLENDATEI = MODELLORDNER / "schwellenwert.json"
STANDARD_SCHWELLENWERT = 0.70

# --- Datenbank und Kamera --------------------------------------------------
DATENBANKDATEI = PROJEKTORDNER / "datenbank" / "cablescout.db"
KAMERA_INDEX = 0
# Gleiche Auflösung wie die Webcam-Trainingsfotos (Windows-Kamera-App)
KAMERA_BREITE = 1920
KAMERA_HOEHE = 1080
# Zielrahmen in der App: Anteil der Bildhöhe, der ans Modell geht.
# 1.0 = ganzes mittleres Quadrat, 0.5 = halb so groß (Stecker 2x größer).
ZIELRAHMEN = 0.5
