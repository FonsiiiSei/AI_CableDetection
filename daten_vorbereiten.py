"""Bilddaten prüfen und in Training, Validierung und Test aufteilen.

Ablauf (laut Drehbuch):
1. Alle Bilder in 01_originale/<klasse>/ prüfen (Dateiname, Klasse, Format).
2. Fehlende Bilder in metadaten.csv eintragen.
3. Jedes Kabelexemplar genau einer Teilmenge zuordnen (ca. 110 / 20 / 20).
   Bereits in metadaten.csv eingetragene Teilmengen werden beibehalten.
4. Doppelte oder fast gleiche Fotos in verschiedenen Teilmengen melden.
5. 02_datensatz/ komplett neu erzeugen (Kopien der Originale).

Aufruf:  python daten_vorbereiten.py           (prüfen + aufteilen + kopieren)
         python daten_vorbereiten.py --pruefen (nur prüfen, nichts verändern)
"""
import argparse
import csv
import hashlib
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from datetime import date

from PIL import Image

from config import (
    ANTEIL_TEST, ANTEIL_VAL, DATENSATZ, KLASSEN, METADATEN, ORIGINALE,
    SITUATIONEN, TEILMENGEN, WEBCAM_SITUATIONEN,
)

SPALTEN = ["Dateiname", "Klasse", "Kabelexemplar", "Situation", "Geraet",
           "Fotografiert_von", "Datum", "Teilmenge"]

# <klasse>_<exemplar>_<situation>_<kürzel>_<nummer>.jpg
# Beispiel: usb_c_K03_D_js_0012.jpg
DATEINAME = re.compile(
    r"^(?P<klasse>" + "|".join(KLASSEN) + r")_(?P<exemplar>K\d{2})_"
    r"(?P<situation>[" + SITUATIONEN + r"])_(?P<kuerzel>[a-z]{2,3})_"
    r"(?P<nummer>\d{4})\.(jpg|jpeg|png)$"
)
BILDENDUNGEN = {".jpg", ".jpeg", ".png"}
# Höchstens so viele von 256 Bits Unterschied = "fast gleiches Foto".
# Gemessen: verschiedene Fotos ca. 100, leicht veränderte Kopien 18–30.
AEHNLICHKEIT = 32


def metadaten_laden():
    if not METADATEN.exists():
        return {}
    with METADATEN.open(encoding="utf-8-sig", newline="") as f:
        return {z["Dateiname"]: z for z in csv.DictReader(f, delimiter=";")}


def metadaten_speichern(zeilen):
    with METADATEN.open("w", encoding="utf-8-sig", newline="") as f:
        schreiber = csv.DictWriter(f, fieldnames=SPALTEN, delimiter=";")
        schreiber.writeheader()
        for name in sorted(zeilen):
            schreiber.writerow({s: zeilen[name].get(s, "") for s in SPALTEN})


def bilder_pruefen():
    """Gibt (gültige Bilder, Fehlerliste) zurück."""
    bilder, fehler = {}, []
    for klasse in KLASSEN:
        ordner = ORIGINALE / klasse
        ordner.mkdir(parents=True, exist_ok=True)
        for pfad in sorted(ordner.iterdir()):
            if pfad.name.startswith(".") or pfad.is_dir():
                continue
            if pfad.suffix.lower() not in BILDENDUNGEN:
                fehler.append(f"{pfad.name}: kein Bildformat (jpg/png)")
                continue
            treffer = DATEINAME.match(pfad.name)
            if not treffer:
                fehler.append(f"{klasse}/{pfad.name}: Dateiname passt nicht "
                              "zum Schema klasse_K01_A_js_0001.jpg")
                continue
            if treffer["klasse"] != klasse:
                fehler.append(f"{klasse}/{pfad.name}: liegt im falschen "
                              f"Klassenordner (laut Name: {treffer['klasse']})")
                continue
            try:
                with Image.open(pfad) as bild:
                    bild.verify()
            except Exception:
                fehler.append(f"{klasse}/{pfad.name}: Bild ist beschädigt")
                continue
            bilder[pfad.name] = (pfad, treffer.groupdict())
    return bilder, fehler


def neue_zeile(name, pfad, teile):
    return {
        "Dateiname": name,
        "Klasse": teile["klasse"],
        "Kabelexemplar": teile["exemplar"],
        "Situation": teile["situation"],
        "Geraet": "Webcam" if teile["situation"] in WEBCAM_SITUATIONEN
                  else "Smartphone",
        "Fotografiert_von": teile["kuerzel"],
        "Datum": date.fromtimestamp(pfad.stat().st_mtime).isoformat(),
        "Teilmenge": "",
    }


def exemplare_zuordnen(zeilen):
    """Ordnet jedes noch nicht zugeordnete Kabelexemplar einer Teilmenge zu.

    Ein Kabel landet immer komplett in genau einer Teilmenge.
    """
    hinweise = []
    for klasse in KLASSEN:
        exemplare = defaultdict(list)
        for z in zeilen.values():
            if z["Klasse"] == klasse:
                exemplare[z["Kabelexemplar"]].append(z)

        # Bereits feste Zuordnungen übernehmen
        zuordnung, anzahl = {}, Counter()
        for ex, liste in exemplare.items():
            teilmengen = {z["Teilmenge"] for z in liste if z["Teilmenge"]}
            if len(teilmengen) > 1:
                hinweise.append(f"{klasse} {ex}: Bilder in mehreren "
                                f"Teilmengen {sorted(teilmengen)} – bitte "
                                "in metadaten.csv korrigieren!")
            if teilmengen:
                zuordnung[ex] = sorted(teilmengen)[0]
                anzahl[zuordnung[ex]] += len(liste)

        offen = [ex for ex in sorted(exemplare) if ex not in zuordnung]
        random.Random(f"cablescout-{klasse}").shuffle(offen)
        gesamt = sum(len(l) for l in exemplare.values())
        ziel = {"test": gesamt * ANTEIL_TEST, "val": gesamt * ANTEIL_VAL}
        def passt(teil, n):
            # Mindestens ein Kabel; weitere nur, wenn das Ziel dadurch
            # näher rückt (nicht deutlich überschritten wird)
            return anzahl[teil] == 0 or anzahl[teil] + n / 2 <= ziel[teil]

        for ex in offen:
            n = len(exemplare[ex])
            # Erst Test, dann Validierung auffüllen, Rest ins Training
            if len(exemplare) >= 3 and passt("test", n):
                teil = "test"
            elif len(exemplare) >= 3 and passt("val", n):
                teil = "val"
            else:
                teil = "train"
            zuordnung[ex] = teil
            anzahl[teil] += len(exemplare[ex])

        for ex, liste in exemplare.items():
            for z in liste:
                z["Teilmenge"] = zuordnung[ex]

        if exemplare and len(exemplare) < 3:
            hinweise.append(f"{klasse}: nur {len(exemplare)} Kabelexemplar(e) "
                            "– mindestens 3 nötig, sonst alles im Training")
    return hinweise


def bildhash(pfad):
    """Bild-Fingerabdruck (Helligkeitsverlauf 16x16 = 256 Bit).

    Fast gleiche Fotos (z. B. Serienbilder) haben fast gleiche Fingerabdrücke.
    """
    with Image.open(pfad) as bild:
        klein = bild.convert("L").resize((17, 16), Image.Resampling.BILINEAR)
        pixel = klein.tobytes()
    bits = 0
    for zeile in range(16):
        for spalte in range(16):
            links = pixel[zeile * 17 + spalte]
            rechts = pixel[zeile * 17 + spalte + 1]
            bits = (bits << 1) | (links > rechts)
    return bits


def dubletten_pruefen(bilder, zeilen):
    """Meldet identische Dateien und fast gleiche Fotos derselben Klasse,
    die in verschiedenen Teilmengen liegen (Datenleck)."""
    warnungen = []
    md5 = defaultdict(list)
    pro_klasse = defaultdict(list)
    for name, (pfad, teile) in bilder.items():
        md5[hashlib.md5(pfad.read_bytes()).hexdigest()].append(name)
        pro_klasse[teile["klasse"]].append((name, bildhash(pfad)))
    for namen in md5.values():
        if len(namen) > 1:
            warnungen.append("Identische Dateien: " + ", ".join(namen))
    for hashes in pro_klasse.values():
        for i, (a, ha) in enumerate(hashes):
            for b, hb in hashes[i + 1:]:
                if zeilen[a]["Teilmenge"] != zeilen[b]["Teilmenge"] \
                        and (ha ^ hb).bit_count() <= AEHNLICHKEIT:
                    warnungen.append(f"Fast gleiche Fotos in verschiedenen "
                                     f"Teilmengen: {a} / {b}")
    return warnungen


def datensatz_erzeugen(bilder, zeilen):
    """Erzeugt 02_datensatz/ neu (nur Kopien, Originale bleiben unberührt)."""
    if DATENSATZ.exists():
        shutil.rmtree(DATENSATZ)
    for teil in TEILMENGEN:
        for klasse in KLASSEN:
            (DATENSATZ / teil / klasse).mkdir(parents=True, exist_ok=True)
    for name, (pfad, teile) in bilder.items():
        ziel = DATENSATZ / zeilen[name]["Teilmenge"] / teile["klasse"] / name
        shutil.copy2(pfad, ziel)


def uebersicht(zeilen, namen):
    print(f"\n{'Klasse':<11}" + "".join(f"{t:>8}" for t in TEILMENGEN)
          + f"{'gesamt':>8}{'Kabel':>7}")
    for klasse in KLASSEN:
        auswahl = [zeilen[n] for n in namen if zeilen[n]["Klasse"] == klasse]
        zaehler = Counter(z["Teilmenge"] for z in auswahl)
        kabel = len({z["Kabelexemplar"] for z in auswahl})
        print(f"{klasse:<11}" + "".join(f"{zaehler[t]:>8}" for t in TEILMENGEN)
              + f"{len(auswahl):>8}{kabel:>7}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pruefen", action="store_true",
                        help="nur prüfen, keine Dateien verändern")
    args = parser.parse_args()

    bilder, fehler = bilder_pruefen()
    for f in fehler:
        print("FEHLER:", f)
    if not bilder:
        print("Keine gültigen Bilder in", ORIGINALE)
        return 1

    zeilen = metadaten_laden()
    for name, (pfad, teile) in bilder.items():
        if name not in zeilen:
            zeilen[name] = neue_zeile(name, pfad, teile)
    verwaist = sorted(set(zeilen) - set(bilder))
    for name in verwaist:
        print("HINWEIS: in metadaten.csv, aber Datei fehlt:", name)

    for h in exemplare_zuordnen(zeilen):
        print("HINWEIS:", h)
    warnungen = dubletten_pruefen(bilder, zeilen)
    for w in warnungen[:20]:
        print("WARNUNG:", w)
    if len(warnungen) > 20:
        print(f"WARNUNG: … und {len(warnungen) - 20} weitere")

    uebersicht(zeilen, bilder.keys())

    if args.pruefen:
        print("\nNur geprüft – nichts gespeichert.")
        return 1 if fehler else 0

    metadaten_speichern(zeilen)
    datensatz_erzeugen(bilder, zeilen)
    print(f"\n{len(bilder)} Bilder nach {DATENSATZ} kopiert, "
          f"metadaten.csv aktualisiert.")
    if fehler:
        print(f"{len(fehler)} Datei(en) wurden wegen Fehlern übersprungen.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
