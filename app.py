"""CableScout – Kabelanschlüsse per Webcam erkennen (Dauererkennung).

Start:  python app.py
"""
import json
import threading
import time
import tkinter as tk
from collections import deque
from tkinter import messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from config import (
    KAMERA_BREITE, KAMERA_HOEHE, KAMERA_INDEX, KLASSENDATEI, MODELLDATEI,
    SCHWELLENDATEI, STANDARD_SCHWELLENWERT, ZIELRAHMEN,
)
from bildverarbeitung import fuer_modell_vorbereiten, rahmen
from datenbank import Datenbank, DatenbankFehler

VORSCHAU_BREITE = 640
ERKENNUNG_ALLE_SEKUNDEN = 0.1    # Pause zwischen zwei Erkennungen
GLAETTUNG = 3                    # Mittelwert über die letzten n Ergebnisse


class CableScoutApp:
    def __init__(self, fenster: tk.Tk):
        self.fenster = fenster
        fenster.title("CableScout")
        fenster.protocol("WM_DELETE_WINDOW", self.beenden)

        self.kamera = None
        self.modell = None
        self.datenbank = None
        self.erkennung_aktiv = True  # False = Ergebnis eingefroren (Pause)
        self.letztes_bild = None     # aktuelles Kamerabild (RGB, numpy)
        self.klasse = None           # aktuell erkannte Klasse (None = unsicher)
        self.angezeigt = ""          # Zustand, dessen Infos gerade sichtbar sind
        self.verlauf = deque(maxlen=GLAETTUNG)
        self.naechste_erkennung = 0.0
        self._rechnet = False          # läuft gerade eine Erkennung?
        self._neues_ergebnis = None    # (durchlauf, modellwerte) vom Thread
        self._durchlauf = 0            # erhöht sich bei jedem Neustart
        self.tags = []
        self.ungespeichert = False

        self._oberflaeche_bauen()
        fenster.after(50, self._starten)

    # ---------- Aufbau ---------------------------------------------------
    def _oberflaeche_bauen(self):
        haupt = ttk.Frame(self.fenster, padding=10)
        haupt.grid(sticky="nsew")

        # Links: Webcam-Vorschau und Schaltflächen
        links = ttk.Frame(haupt)
        links.grid(row=0, column=0, sticky="n")
        self.vorschau = ttk.Label(links, text="Kamera wird gestartet …",
                                  width=60, anchor="center")
        self.vorschau.pack()
        knoepfe = ttk.Frame(links)
        knoepfe.pack(pady=8)
        self.knopf_pause = ttk.Button(knoepfe, text="Erkennung pausieren",
                                      command=self.pause_umschalten,
                                      state="disabled")
        self.knopf_pause.pack(side="left", padx=4)
        ttk.Label(links, text="Halte einen einzelnen Stecker so in den grünen "
                              "Rahmen, dass er ihn gut ausfüllt.").pack()

        # Rechts: Ergebnisbereich
        rechts = ttk.Frame(haupt, padding=(15, 0, 0, 0), width=360)
        rechts.grid(row=0, column=1, sticky="nsew")
        self.ergebnis = ttk.Label(rechts, text="Warte auf Kamerabild …",
                                  font=("Segoe UI", 16, "bold"))
        self.ergebnis.pack(anchor="w")
        self.modellwert = ttk.Label(rechts, text="")
        self.modellwert.pack(anchor="w", pady=(0, 8))

        ttk.Label(rechts, text="Beschreibung",
                  font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.beschreibung = ttk.Label(rechts, text="–", wraplength=340,
                                      justify="left")
        self.beschreibung.pack(anchor="w", pady=(0, 8))
        ttk.Label(rechts, text="Typische Verwendung",
                  font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.verwendung = ttk.Label(rechts, text="–", wraplength=340,
                                    justify="left")
        self.verwendung.pack(anchor="w", pady=(0, 8))

        ttk.Label(rechts, text="Tags",
                  font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.tag_liste = tk.Listbox(rechts, height=6)
        self.tag_liste.pack(fill="x")
        tag_zeile = ttk.Frame(rechts)
        tag_zeile.pack(fill="x", pady=4)
        self.tag_eingabe = ttk.Entry(tag_zeile)
        self.tag_eingabe.pack(side="left", fill="x", expand=True)
        self.tag_eingabe.bind("<Return>", lambda _e: self.tag_hinzufuegen())
        self.knopf_tag_neu = ttk.Button(tag_zeile, text="Hinzufügen",
                                        command=self.tag_hinzufuegen)
        self.knopf_tag_neu.pack(side="left", padx=(4, 0))
        tag_knoepfe = ttk.Frame(rechts)
        tag_knoepfe.pack(fill="x")
        self.knopf_tag_weg = ttk.Button(tag_knoepfe, text="Markierten Tag "
                                        "entfernen", command=self.tag_entfernen)
        self.knopf_tag_weg.pack(side="left")
        self.knopf_speichern = ttk.Button(tag_knoepfe, text="Speichern",
                                          command=self.tags_speichern)
        self.knopf_speichern.pack(side="right")
        self.status = ttk.Label(rechts, text="", foreground="gray")
        self.status.pack(anchor="w", pady=(6, 0))
        self._tag_bereich_aktiv(False)

    def _tag_bereich_aktiv(self, aktiv):
        zustand = "normal" if aktiv else "disabled"
        for element in (self.tag_eingabe, self.knopf_tag_neu,
                        self.knopf_tag_weg, self.knopf_speichern):
            element.configure(state=zustand)
        self.tag_liste.configure(state=zustand)

    # ---------- Start: Modell, Datenbank, Kamera -------------------------
    def _starten(self):
        try:
            self.datenbank = Datenbank()
        except DatenbankFehler as fehler:
            messagebox.showerror("Datenbankfehler", str(fehler))

        if not MODELLDATEI.exists():
            messagebox.showerror("Kein Modell", "Es wurde kein trainiertes "
                                 "Modell gefunden.\nBitte zuerst train.py "
                                 "ausführen.")
        else:
            self.status.configure(text="KI-Modell wird geladen …")
            self.fenster.update_idletasks()
            import keras  # erst hier: Start bleibt schnell
            self.modell = keras.models.load_model(str(MODELLDATEI))
            self.klassen = json.loads(KLASSENDATEI.read_text(encoding="utf-8"))
            self.schwelle = STANDARD_SCHWELLENWERT
            if SCHWELLENDATEI.exists():
                self.schwelle = json.loads(SCHWELLENDATEI.read_text(
                    encoding="utf-8"))["schwellenwert"]
            self.status.configure(text="")

        self.kamera = cv2.VideoCapture(KAMERA_INDEX, cv2.CAP_DSHOW)
        if not self.kamera.isOpened():
            self.kamera = cv2.VideoCapture(KAMERA_INDEX)
        if not self.kamera.isOpened():
            self.vorschau.configure(text="Keine Kamera gefunden")
            messagebox.showerror("Kamera nicht verfügbar", "Die Webcam konnte "
                                 "nicht geöffnet werden.\nIst sie "
                                 "angeschlossen und nicht von einem anderen "
                                 "Programm belegt?")
            return
        # MJPG: bei Full-HD sonst oft nur wenige Bilder pro Sekunde
        self.kamera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.kamera.set(cv2.CAP_PROP_FRAME_WIDTH, KAMERA_BREITE)
        self.kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, KAMERA_HOEHE)
        if self.modell is not None:
            self.knopf_pause.configure(state="normal")
        self._vorschau_aktualisieren()

    def _vorschau_aktualisieren(self):
        if self.kamera is None:
            return
        ok, bild_bgr = self.kamera.read()
        if ok:
            self.letztes_bild = cv2.cvtColor(bild_bgr, cv2.COLOR_BGR2RGB)
            self._bild_anzeigen(self.letztes_bild)
            # Fertiges Ergebnis aus dem Hintergrund übernehmen
            ergebnis, self._neues_ergebnis = self._neues_ergebnis, None
            if (ergebnis is not None and self.erkennung_aktiv
                    and ergebnis[0] == self._durchlauf):
                self._ergebnis_anzeigen(ergebnis[1])
            # Neue Erkennung im Hintergrund starten – die Vorschau läuft
            # währenddessen flüssig weiter
            if (self.erkennung_aktiv and self.modell is not None
                    and not self._rechnet
                    and time.monotonic() >= self.naechste_erkennung):
                self._rechnet = True
                threading.Thread(target=self._erkennen, daemon=True,
                                 args=(self.letztes_bild.copy(),
                                       self._durchlauf)).start()
        else:
            self.vorschau.configure(image="", text="Kein Kamerabild – "
                                    "Verbindung zur Webcam unterbrochen")
        self.fenster.after(30, self._vorschau_aktualisieren)

    def _bild_anzeigen(self, bild_rgb):
        hoehe = int(bild_rgb.shape[0] * VORSCHAU_BREITE / bild_rgb.shape[1])
        klein = cv2.resize(bild_rgb, (VORSCHAU_BREITE, hoehe),
                           interpolation=cv2.INTER_AREA)
        # Zielrahmen: genau dieser Ausschnitt geht ans Modell
        oben, links, seite = rahmen(hoehe, VORSCHAU_BREITE, ZIELRAHMEN)
        cv2.rectangle(klein, (links, oben), (links + seite, oben + seite),
                      (0, 220, 0), 3)
        self._foto = ImageTk.PhotoImage(Image.fromarray(klein))  # Referenz
        self.vorschau.configure(image=self._foto, text="", width=0)

    # ---------- Dauererkennung -------------------------------------------
    def _erkennen(self, bild_rgb, durchlauf):
        """Läuft im Hintergrund-Thread: nur rechnen, nichts an der
        Oberfläche ändern (das darf nur der Haupt-Thread)."""
        try:
            eingabe = fuer_modell_vorbereiten(
                Image.fromarray(bild_rgb), ausschnitt=ZIELRAHMEN,
                groesse=self.modell.input_shape[1:3])  # 224 oder 448
            # direkter Modellaufruf ist für Einzelbilder schneller als predict()
            werte = self.modell(eingabe, training=False).numpy()[0]
            self._neues_ergebnis = (durchlauf, werte)
        finally:
            self.naechste_erkennung = (time.monotonic()
                                       + ERKENNUNG_ALLE_SEKUNDEN)
            self._rechnet = False

    def _ergebnis_anzeigen(self, modellwerte):
        self.verlauf.append(modellwerte)
        werte = np.mean(self.verlauf, axis=0)
        index = int(np.argmax(werte))
        wert = float(werte[index])

        if wert < self.schwelle:
            self.klasse = None
            self.modellwert.configure(
                text=f"Höchster Modellwert: {wert:.0%} "
                     f"({self.klassen[index]}) – unter {self.schwelle:.0%}.\n"
                     "Bitte den Stecker näher und deutlicher zeigen.")
            if self.angezeigt != "?":
                self.angezeigt = "?"
                self.ergebnis.configure(text="Unsichere Erkennung")
                self._infos_leeren()
            return

        self.klasse = self.klassen[index]
        self.modellwert.configure(text=f"Modellwert: {wert:.1%}")
        if self.angezeigt != self.klasse:   # Infos nur bei Wechsel neu laden
            self.angezeigt = self.klasse
            self._infos_anzeigen()

    def pause_umschalten(self):
        if self.erkennung_aktiv:
            self._pausieren()
            return
        if self.ungespeichert and not self._verwerfen_ok():
            return
        self.ungespeichert = False
        self.erkennung_aktiv = True
        self.verlauf.clear()
        self._durchlauf += 1  # alte Ergebnisse aus dem Hintergrund verwerfen
        self.angezeigt = ""   # Infos beim nächsten Ergebnis neu laden
        self.knopf_pause.configure(text="Erkennung pausieren")
        self.status.configure(text="")

    def _pausieren(self, hinweis="Erkennung pausiert."):
        self.erkennung_aktiv = False
        self.knopf_pause.configure(text="Erkennung fortsetzen")
        self.status.configure(text=hinweis)

    def _infos_leeren(self):
        self.beschreibung.configure(text="–")
        self.verwendung.configure(text="–")
        self.tags = []
        self._tags_zeigen()
        self._tag_bereich_aktiv(False)

    def _infos_anzeigen(self):
        if self.datenbank is None:
            self.ergebnis.configure(text=self.klasse)
            self._infos_leeren()
            self.status.configure(text="Keine Datenbank – Infos nicht "
                                       "verfügbar.")
            return
        try:
            info = self.datenbank.anschluss(self.klasse)
            self.tags = self.datenbank.tags(self.klasse)
        except DatenbankFehler as fehler:
            messagebox.showerror("Datenbankfehler", str(fehler))
            self.ergebnis.configure(text=self.klasse)
            self._infos_leeren()
            return
        self.ergebnis.configure(text=info["name"])
        self.beschreibung.configure(text=info["beschreibung"])
        self.verwendung.configure(text=info["verwendung"])
        self._tag_bereich_aktiv(True)
        self._tags_zeigen()
        self.ungespeichert = False
        self.status.configure(text="")

    # ---------- Tags -----------------------------------------------------
    def _tags_zeigen(self):
        zustand = self.tag_liste.cget("state")
        self.tag_liste.configure(state="normal")
        self.tag_liste.delete(0, "end")
        for tag in self.tags:
            self.tag_liste.insert("end", tag)
        self.tag_liste.configure(state=zustand)

    def tag_hinzufuegen(self):
        tag = self.tag_eingabe.get().strip()
        if not tag:
            return
        if tag.lower() in (t.lower() for t in self.tags):
            self.status.configure(text=f"Tag „{tag}“ ist schon vorhanden.")
            return
        self.tags.append(tag)
        self.tag_eingabe.delete(0, "end")
        self._geaendert()

    def tag_entfernen(self):
        auswahl = self.tag_liste.curselection()
        if not auswahl:
            self.status.configure(text="Bitte zuerst einen Tag markieren.")
            return
        del self.tags[auswahl[0]]
        self._geaendert()

    def _geaendert(self):
        self.ungespeichert = True
        self._tags_zeigen()
        if self.erkennung_aktiv:  # Ergebnis festhalten, solange Tags offen sind
            self._pausieren()
        self.status.configure(text="Erkennung pausiert – Änderungen noch "
                                   "nicht gespeichert.")

    def tags_speichern(self):
        if self.klasse is None or self.datenbank is None:
            return
        try:
            self.datenbank.tags_speichern(self.klasse, self.tags)
            self.tags = self.datenbank.tags(self.klasse)
        except DatenbankFehler as fehler:
            messagebox.showerror("Datenbankfehler", str(fehler))
            return
        self.ungespeichert = False
        self._tags_zeigen()
        if not self.erkennung_aktiv:
            self.pause_umschalten()  # nach dem Speichern weiter erkennen
        self.status.configure(text="Tags gespeichert.")

    def _verwerfen_ok(self):
        return messagebox.askyesno("Nicht gespeichert", "Die Tag-Änderungen "
                                   "sind noch nicht gespeichert. Verwerfen?")

    # ---------- Ende -----------------------------------------------------
    def beenden(self):
        if self.ungespeichert and not self._verwerfen_ok():
            return
        if self.kamera is not None:
            self.kamera.release()
        if self.datenbank is not None:
            self.datenbank.schliessen()
        self.fenster.destroy()


if __name__ == "__main__":
    try:  # scharfe Schrift bei Windows-Bildschirmskalierung
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass
    fenster = tk.Tk()
    CableScoutApp(fenster)
    fenster.mainloop()
