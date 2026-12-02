# CableScout (AI_CableDetection)

Lokale Python-Anwendung, die Kabelanschlüsse per Webcam erkennt und Infos sowie
eigene Tags zum Anschlusstyp anzeigt. Erkannt werden sechs Klassen:
`hdmi`, `vga`, `rj45`, `usb_a`, `usb_c`, `lightning`.

## Installation

```
python -m pip install -r requirements.txt
```

## Ablauf

1. **Fotos aufnehmen** (siehe Drehbuch): Smartphone-Fotos und Webcam-Fotos.
   Webcam-Fotos mit fertigem Dateinamen:
   `python aufnahme.py usb_c K03 D js` (Leertaste = Foto, Q = Ende)
2. **Sichten**: gute Fotos aus `00_rohdaten/` nach `01_originale/<klasse>/`
   verschieben, schlechte nach `03_aussortiert/`.
3. **Aufteilen**: `python daten_vorbereiten.py`
   prüft die Dateinamen, ergänzt `metadaten.csv`, ordnet jedes Kabel genau
   einer Teilmenge zu (ca. 110 / 20 / 20 pro Klasse) und erzeugt
   `02_datensatz/` neu. Nur prüfen: `python daten_vorbereiten.py --pruefen`
4. **Trainieren**: `python train.py`
   speichert Modell, Klassenreihenfolge, Schwellenwert und Trainingsverlauf in `modell/`.
5. **Testen**: `python test.py` (Testdaten, Verwechslungsmatrix) oder
   `python test.py foto.jpg` (einzelnes Foto).
6. **Anwendung starten**: `python app.py`

## Dateinamen

`<klasse>_<exemplar>_<situation>_<kürzel>_<nummer>.jpg`,
z. B. `usb_c_K03_D_js_0012.jpg` (USB-C, Kabel 3, Situation D, Jonas Seidl, Bild 12).

## Ordnerstruktur

```
cablescout_daten/
├── 00_rohdaten/      unbearbeitete Fotos
├── 01_originale/     geprüfte Fotos, ein Ordner pro Klasse
├── 02_datensatz/     train/ val/ test/ – wird per Skript erzeugt (nicht in Git)
├── 03_aussortiert/
└── metadaten.csv     Dateiname;Klasse;Kabelexemplar;Situation;Geraet;Fotografiert_von;Datum;Teilmenge
modell/               kabel_modell.keras, klassen.json, schwellenwert.json
datenbank/            cablescout.db (wird beim ersten Start angelegt)
```

| Datei | Aufgabe |
| --- | --- |
| `config.py` | Klassen, Pfade, Bildgröße – an einer Stelle |
| `daten_vorbereiten.py` | Prüfen, Metadaten, Aufteilung nach Kabelexemplar |
| `train.py` | Transfer Learning (MobileNetV2 + Data Augmentation), Schwellenwert bestimmen |
| `bilder_aufteilen.py` | Roboflow-Bilder aus `bilder/` nach Originalfoto gruppiert aufteilen |
| `test.py` | Abschlussbewertung mit Testdaten |
| `datenbank.py` | SQLite: Anschlusstypen, Beschreibungen, Tags |
| `app.py` | Tkinter-Oberfläche mit Webcam, Erkennung und Tag-Verwaltung |
| `aufnahme.py` | Webcam-Fotos für den Datensatz aufnehmen |

## Schnellstart mit den Roboflow-Bildern (`bilder/`)

Solange noch keine eigenen Fotos in `01_originale/` liegen:

```
python bilder_aufteilen.py   # 4 Klassen: hdmi, rj45, usb, vga
python train.py
python test.py
```

`bilder_aufteilen.py` fasst alle Roboflow-Varianten (gespiegelt/gedreht) eines
Originalfotos zusammen, damit dasselbe Foto nie in Training und Test liegt.
Beide Skripte (`bilder_aufteilen.py`, `daten_vorbereiten.py`) erzeugen
`02_datensatz/` neu – es gilt das zuletzt ausgeführte. `train.py` nimmt als
Klassen die Ordner in `02_datensatz/train/`, die Bilder enthalten.

Hinweis: Die Bilder in `bilder/` sind fast nur Produktfotos auf weißem
Hintergrund. Für eine gute Erkennung mit der Webcam unbedingt eigene
Webcam-Fotos ergänzen (z. B. mit `aufnahme.py`).
