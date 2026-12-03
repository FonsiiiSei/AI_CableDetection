"""Bilder aus dem Roboflow-Export (bilder/<klasse>/) in train/val/test aufteilen.

Roboflow erzeugt aus jedem Originalfoto mehrere Varianten (gespiegelt,
gedreht, ...). Würden die Varianten zufällig verteilt, läge dasselbe Foto in
Training UND Validierung – die Validierung sähe dann viel zu gut aus.
Deshalb werden alle Varianten eines Originalfotos zu einer Gruppe
zusammengefasst und jede Gruppe kommt komplett in genau eine Teilmenge.

Gruppiert wird
  1. nach dem Dateinamen vor ".rf." (ohne "ccw_"/"cw_" für Drehungen) und
  2. zusätzlich nach Bildähnlichkeit (auch gespiegelt/gedreht), falls
     dasselbe Foto unter verschiedenen Namen hochgeladen wurde.

Aufruf:  python bilder_aufteilen.py
         python bilder_aufteilen.py --ohne hdmi   (Klasse(n) weglassen)
Danach:  python train.py

Achtung: 02_datensatz/ wird komplett neu erzeugt (auch daten_vorbereiten.py
schreibt dorthin – es gilt immer das zuletzt ausgeführte Skript).
"""
import random
import re
import shutil
import sys
from collections import defaultdict

from PIL import Image, ImageOps

from config import DATENSATZ, PROJEKTORDNER, TEILMENGEN, ZIELRAHMEN

# Webcam-Fotos werden etwas größer als der Zielrahmen ausgeschnitten (+20 %)
RAHMEN_RAND = 1.2

BILDERORDNER = PROJEKTORDNER / "bilder"
BILDENDUNGEN = {".jpg", ".jpeg", ".png"}
ANTEIL_VAL = 0.15
ANTEIL_TEST = 0.15
# Höchstens so viele von 256 Bit Unterschied = "dasselbe Foto"
AEHNLICHKEIT = 10
# Eigene Fotos (Handy/Webcam): so viele aufeinanderfolgende bilden eine Serie
SERIE = 6


def zielrahmen_ausschneiden(quelle, ziel):
    """Fotos aus fotos_aufnehmen.py: nur den Bereich um den grünen Rahmen
    speichern (etwas größer als der Rahmen, damit der Stecker sicher drin
    ist). So sieht das Training dasselbe wie die App – Stecker groß,
    kaum Hintergrund. Das Original in bilder/ bleibt unverändert."""
    with Image.open(quelle) as bild:
        bild = bild.convert("RGB")
        seite = int(min(bild.size) * min(1.0, ZIELRAHMEN * RAHMEN_RAND))
        links = (bild.width - seite) // 2
        oben = (bild.height - seite) // 2
        bild.crop((links, oben, links + seite, oben + seite)).save(
            ziel, quality=95)


def natuerlich(dateiname):
    """Sortierschlüssel: "Bild (2)" vor "Bild (10)"."""
    return [int(t) if t.isdigit() else t.lower()
            for t in re.split(r"(\d+)", dateiname)]


def gruppenname(dateiname):
    stamm = dateiname.split(".rf.")[0]
    stamm = re.sub(r"_(jpg|jpeg|png|webp)$", "", stamm, flags=re.I)
    return re.sub(r"^(ccw_|cw_)+", "", stamm)


def bildhash(bild):
    klein = bild.convert("L").resize((17, 16), Image.Resampling.BILINEAR)
    p = klein.tobytes()
    bits = 0
    for z in range(16):
        for s in range(16):
            bits = (bits << 1) | (p[z * 17 + s] > p[z * 17 + s + 1])
    return bits


def alle_hashes(pfad):
    """Hashes des Bildes in allen Drehungen und gespiegelt."""
    with Image.open(pfad) as bild:
        bild = bild.convert("RGB")
        varianten = []
        for b in (bild, ImageOps.mirror(bild)):
            for winkel in (0, 90, 180, 270):
                varianten.append(bildhash(b.rotate(winkel, expand=True)))
    return varianten


def gruppen_bilden(dateien):
    """Union-Find über Namensgruppe + Bildähnlichkeit."""
    eltern = list(range(len(dateien)))

    def wurzel(i):
        while eltern[i] != i:
            eltern[i] = eltern[eltern[i]]
            i = eltern[i]
        return i

    def verbinden(a, b):
        eltern[wurzel(a)] = wurzel(b)

    # Roboflow-Varianten: gleicher Name vor ".rf."
    nach_name = {}
    for i, pfad in enumerate(dateien):
        if ".rf." not in pfad.name:
            continue
        name = gruppenname(pfad.name)
        if name in nach_name:
            verbinden(i, nach_name[name])
        else:
            nach_name[name] = i

    # Eigene Fotos: direkt nacheinander aufgenommene Bilder zeigen fast
    # dieselbe Szene -> je SERIE aufeinanderfolgende Fotos bilden eine Gruppe
    eigene = sorted((i for i, p in enumerate(dateien)
                     if ".rf." not in p.name
                     and not p.name.startswith("WEBCAM_")),
                    key=lambda i: natuerlich(dateien[i].name))
    for n in range(1, len(eigene)):
        if n % SERIE:
            verbinden(eigene[n], eigene[n - 1])

    # Fotos aus fotos_aufnehmen.py (WEBCAM_JJJJMMTT_HHMMSS_ms): Serienbilder
    # sind fast gleich -> alle Fotos derselben Minute bilden eine Gruppe
    nach_minute = {}
    for i, pfad in enumerate(dateien):
        if pfad.name.startswith("WEBCAM_"):
            minute = pfad.name[:20]   # "WEBCAM_20261130_1432"
            if minute in nach_minute:
                verbinden(i, nach_minute[minute])
            else:
                nach_minute[minute] = i

    hashes = [alle_hashes(p) for p in dateien]
    for i in range(len(dateien)):
        basis = hashes[i][0]
        for j in range(i + 1, len(dateien)):
            if wurzel(i) == wurzel(j):
                continue
            if min((basis ^ h).bit_count() for h in hashes[j]) <= AEHNLICHKEIT:
                verbinden(i, j)

    gruppen = defaultdict(list)
    for i, pfad in enumerate(dateien):
        gruppen[wurzel(i)].append(pfad)
    return list(gruppen.values())


def aufteilen(gruppen, klasse):
    """Webcam-Serien (fotos_aufnehmen.py) und andere Fotos getrennt
    aufteilen – so bekommt das Training immer auch Webcam-Serien."""
    webcam = [g for g in gruppen if g[0].name.startswith("WEBCAM_")]
    andere = [g for g in gruppen if not g[0].name.startswith("WEBCAM_")]
    return (teilmengen_zuordnen(andere, klasse)
            + teilmengen_zuordnen(webcam, klasse + "-webcam"))


def teilmengen_zuordnen(gruppen, schluessel):
    gruppen = sorted(gruppen, key=lambda g: sorted(p.name for p in g)[0])
    random.Random(f"bilder-{schluessel}").shuffle(gruppen)
    if len(gruppen) < 4:
        # Sehr wenige Serien: die meisten ins Training, höchstens eine in
        # den Test, keine in die Validierung
        return [("test" if i == 0 and len(gruppen) > 1 else "train", g)
                for i, g in enumerate(gruppen)]
    gesamt = sum(len(g) for g in gruppen)
    ziel = {"test": gesamt * ANTEIL_TEST, "val": gesamt * ANTEIL_VAL}
    anzahl = defaultdict(int)
    zuordnung = []
    for g in gruppen:
        for teil in ("test", "val"):
            if anzahl[teil] == 0 or anzahl[teil] + len(g) / 2 <= ziel[teil]:
                break
        else:
            teil = "train"
        anzahl[teil] += len(g)
        zuordnung.append((teil, g))
    return zuordnung


def datensatz_leeren():
    """Alle Dateien in 02_datensatz/ löschen. Leere Ordner, die OneDrive
    oder der Explorer gerade festhält, bleiben einfach stehen."""
    for datei in DATENSATZ.rglob("*"):
        if datei.is_file():
            datei.unlink()
    for ordner in sorted(DATENSATZ.rglob("*"), reverse=True):
        try:
            ordner.rmdir()
        except OSError:
            pass


def main():
    if not BILDERORDNER.exists():
        sys.exit(f"Ordner {BILDERORDNER} nicht gefunden.")
    # Klassen vorübergehend weglassen:  python bilder_aufteilen.py --ohne hdmi
    ohne = set()
    if "--ohne" in sys.argv:
        ohne = {k.lower() for k in sys.argv[sys.argv.index("--ohne") + 1:]}
    klassen = sorted(d.name for d in BILDERORDNER.iterdir()
                     if d.is_dir() and d.name.lower() not in ohne)
    if ohne:
        print("Weggelassen:", ", ".join(sorted(ohne)))

    if DATENSATZ.exists():
        datensatz_leeren()

    print(f"{'Klasse':<8}{'Fotos':>7}{'Gruppen':>9}"
          + "".join(f"{t:>12}" for t in TEILMENGEN))
    for klasse in klassen:
        # auch Unterordner (z. B. train/validate/test) – es wird neu aufgeteilt
        dateien = sorted(p for p in (BILDERORDNER / klasse).rglob("*")
                         if p.is_file() and p.suffix.lower() in BILDENDUNGEN)
        if not dateien:
            continue
        gruppen = gruppen_bilden(dateien)
        zaehler = defaultdict(lambda: [0, 0])  # [Bilder, Gruppen]
        for teil, g in aufteilen(gruppen, klasse):
            ziel = DATENSATZ / teil / klasse.lower()   # "HDMI" -> "hdmi"
            ziel.mkdir(parents=True, exist_ok=True)
            for pfad in g:
                if pfad.name.startswith("WEBCAM_"):
                    zielrahmen_ausschneiden(pfad, ziel / pfad.name)
                else:
                    shutil.copy2(pfad, ziel / pfad.name)
            zaehler[teil][0] += len(g)
            zaehler[teil][1] += 1
        print(f"{klasse.lower():<10}{len(dateien):>7}{len(gruppen):>9}"
              + "".join(f"{f'{zaehler[t][0]} ({zaehler[t][1]})':>12}"
                        for t in TEILMENGEN))

    print("\nIn Klammern: Anzahl Gruppen (Originalfoto mit Varianten "
          "bzw. Fotoserie).")
    print(f"Datensatz erzeugt in {DATENSATZ}. Weiter mit: python train.py")


if __name__ == "__main__":
    main()
