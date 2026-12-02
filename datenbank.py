"""Lokale SQLite-Datenbank: Anschlusstypen, Beschreibungen, Verwendung, Tags.

Tags gehören zum Anschlusstyp (z. B. USB-C allgemein), nicht zu einem
einzelnen Kabel. Sie verändern weder die Klassen noch das KI-Modell.
"""
import sqlite3
from pathlib import Path

from config import DATENBANKDATEI

# Startdaten, die vor der ersten Nutzung hinterlegt werden
ANSCHLUSSTYPEN = [
    ("hdmi", "HDMI",
     "Digitaler Anschluss für Bild und Ton in einem Kabel. Der flache "
     "Stecker hat eine Trapezform mit 19 Kontakten.",
     "Verbindet Computer, Spielkonsolen oder Receiver mit Bildschirm, "
     "Fernseher oder Beamer.",
     ["Bildschirm", "Beamer", "Ton"]),
    ("vga", "VGA",
     "Älterer analoger Bildanschluss (D-Sub, 15-polig) mit drei Pin-Reihen "
     "und zwei Schrauben. Überträgt nur Bild, keinen Ton.",
     "Verbindet ältere Computer mit Bildschirmen oder Beamern, oft noch in "
     "Schulen und Besprechungsräumen.",
     ["Bildschirm", "Beamer", "analog"]),
    ("rj45", "Netzwerkkabel (RJ45)",
     "Stecker eines Netzwerkkabels (Ethernet) mit 8 Kontakten und "
     "Rasthebel.",
     "Stellt eine kabelgebundene Netzwerk- oder Internetverbindung her, "
     "z. B. zwischen Computer und Router oder Netzwerkdose.",
     ["Netzwerk", "Internet"]),
    ("usb_a", "USB-A",
     "Rechteckiger USB-Stecker, der nur in einer Richtung passt. Welche "
     "USB-Version oder Ladeleistung unterstützt wird, ist an der Form "
     "allein nicht erkennbar.",
     "Anschluss von USB-Geräten wie Maus, Tastatur, USB-Stick oder "
     "Ladekabeln an Computer und Netzteile.",
     ["USB-Geräte", "Laden"]),
    ("usb_c", "USB-C",
     "Kleiner, ovaler und symmetrischer Stecker, der in beide Richtungen "
     "passt. Ob ein Kabel schnell lädt, Daten schnell überträgt oder ein "
     "Bild ausgibt, hängt vom Kabel und Gerät ab, nicht von der Form.",
     "Laden und Datenübertragung bei Smartphones, Tablets und Laptops; "
     "je nach Gerät auch für Bildschirme.",
     ["Laden", "Daten", "USB-Geräte"]),
    ("usb", "USB",
     "USB-Kabel (Universal Serial Bus). Je nach Ende USB-A (rechteckig), "
     "USB-B, Micro-USB oder USB-C. Die Variante wird von diesem Modell "
     "nicht unterschieden.",
     "Anschluss und Laden von USB-Geräten wie Maus, Tastatur, Drucker, "
     "Smartphone oder externer Festplatte.",
     ["USB-Geräte", "Laden", "Daten"]),
    ("lightning", "Lightning",
     "Flacher Stecker von Apple mit 8 außenliegenden Kontakten, der in "
     "beide Richtungen passt.",
     "Laden und Datenübertragung bei älteren iPhones, iPads und Apple-"
     "Zubehör.",
     ["Apple", "Laden"]),
    ("lan", "Netzwerkkabel (LAN)",
     "Stecker eines Netzwerkkabels (Ethernet, RJ45) mit 8 Kontakten und "
     "Rasthebel.",
     "Stellt eine kabelgebundene Netzwerk- oder Internetverbindung her, "
     "z. B. zwischen Computer und Router oder Netzwerkdose.",
     ["Netzwerk", "Internet"]),
    ("sonstiges", "Sonstiges",
     "Kein bekannter Anschlusstyp erkannt – z. B. ein anderer Stecker oder "
     "gar kein Kabel im Bild.",
     "Bitte einen der bekannten Stecker (LAN, USB-A oder HDMI) deutlich "
     "vor die "
     "Kamera halten.",
     []),
]


class DatenbankFehler(Exception):
    """Verständliche Fehlermeldung für die Benutzeroberfläche."""


class Datenbank:
    def __init__(self, pfad: Path = DATENBANKDATEI):
        try:
            pfad.parent.mkdir(parents=True, exist_ok=True)
            self.verbindung = sqlite3.connect(str(pfad))
            self.verbindung.execute("PRAGMA foreign_keys = ON")
            self._anlegen()
        except (sqlite3.Error, OSError) as fehler:
            raise DatenbankFehler(
                f"Datenbank konnte nicht geöffnet werden: {fehler}"
            ) from fehler

    def _anlegen(self):
        with self.verbindung:
            self.verbindung.executescript("""
                CREATE TABLE IF NOT EXISTS anschlusstyp (
                    id INTEGER PRIMARY KEY,
                    klasse TEXT NOT NULL UNIQUE,
                    name TEXT NOT NULL,
                    beschreibung TEXT NOT NULL,
                    verwendung TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tag (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE COLLATE NOCASE
                );
                CREATE TABLE IF NOT EXISTS anschluss_tag (
                    anschluss_id INTEGER NOT NULL
                        REFERENCES anschlusstyp(id) ON DELETE CASCADE,
                    tag_id INTEGER NOT NULL
                        REFERENCES tag(id) ON DELETE CASCADE,
                    PRIMARY KEY (anschluss_id, tag_id)
                );
            """)
            for klasse, name, beschreibung, verwendung, tags in ANSCHLUSSTYPEN:
                neu = self.verbindung.execute(
                    "INSERT OR IGNORE INTO anschlusstyp "
                    "(klasse, name, beschreibung, verwendung) "
                    "VALUES (?, ?, ?, ?)",
                    (klasse, name, beschreibung, verwendung),
                ).rowcount
                if neu:  # Start-Tags nur beim ersten Anlegen
                    self._tags_schreiben(klasse, tags)

    def anschluss(self, klasse: str) -> dict:
        try:
            zeile = self.verbindung.execute(
                "SELECT name, beschreibung, verwendung FROM anschlusstyp "
                "WHERE klasse = ?", (klasse,),
            ).fetchone()
        except sqlite3.Error as fehler:
            raise DatenbankFehler(f"Lesefehler: {fehler}") from fehler
        if zeile is None:
            raise DatenbankFehler(f"Anschlusstyp '{klasse}' fehlt in der "
                                  "Datenbank.")
        return dict(zip(("name", "beschreibung", "verwendung"), zeile))

    def tags(self, klasse: str) -> list[str]:
        try:
            zeilen = self.verbindung.execute(
                "SELECT t.name FROM tag t "
                "JOIN anschluss_tag at ON at.tag_id = t.id "
                "JOIN anschlusstyp a ON a.id = at.anschluss_id "
                "WHERE a.klasse = ? ORDER BY t.name COLLATE NOCASE",
                (klasse,),
            ).fetchall()
        except sqlite3.Error as fehler:
            raise DatenbankFehler(f"Lesefehler: {fehler}") from fehler
        return [z[0] for z in zeilen]

    def tags_speichern(self, klasse: str, tags: list[str]):
        """Ersetzt alle Tags des Anschlusstyps durch die übergebene Liste."""
        try:
            with self.verbindung:  # alles oder nichts
                self._tags_schreiben(klasse, tags)
        except sqlite3.Error as fehler:
            raise DatenbankFehler(f"Speichern fehlgeschlagen: {fehler}") \
                from fehler

    def _tags_schreiben(self, klasse, tags):
        v = self.verbindung
        anschluss_id = v.execute("SELECT id FROM anschlusstyp WHERE klasse=?",
                                 (klasse,)).fetchone()[0]
        v.execute("DELETE FROM anschluss_tag WHERE anschluss_id = ?",
                  (anschluss_id,))
        for tag in {t.strip() for t in tags if t.strip()}:
            v.execute("INSERT OR IGNORE INTO tag (name) VALUES (?)", (tag,))
            tag_id = v.execute("SELECT id FROM tag WHERE name = ?",
                               (tag,)).fetchone()[0]
            v.execute("INSERT OR IGNORE INTO anschluss_tag VALUES (?, ?)",
                      (anschluss_id, tag_id))
        # Tags, die keinem Anschluss mehr zugeordnet sind, entfernen
        v.execute("DELETE FROM tag WHERE id NOT IN "
                  "(SELECT tag_id FROM anschluss_tag)")

    def schliessen(self):
        self.verbindung.close()
