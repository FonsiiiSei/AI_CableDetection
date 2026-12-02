"""Bild für das Modell aufbereiten – identisch beim Testen und in der App."""
import numpy as np
from PIL import Image

from config import BILDGROESSE


def rahmen(hoehe: int, breite: int, ausschnitt: float = 1.0):
    """Quadrat in der Bildmitte: (oben, links, seite) in Pixeln.

    ausschnitt = 1.0: größtmögliches Quadrat (wie beim Training).
    ausschnitt = 0.5: nur das mittlere Quadrat mit halber Seitenlänge
    (Zielrahmen in der App – der Stecker wird für das Modell doppelt so groß).
    """
    seite = int(min(hoehe, breite) * ausschnitt)
    return (hoehe - seite) // 2, (breite - seite) // 2, seite


def fuer_modell_vorbereiten(bild: Image.Image, ausschnitt: float = 1.0,
                            groesse=None) -> np.ndarray:
    """PIL-Bild -> Stapel mit einem Bild (1, Höhe, Breite, 3), Werte 0–255.

    Genau wie beim Training (image_dataset_from_directory mit
    crop_to_aspect_ratio=True) wird die Bildmitte quadratisch ausgeschnitten
    und dann bilinear auf die Eingabegröße gebracht. So wird ein Stecker im
    Hochformat-Handyfoto und im Querformat-Webcambild gleich (unverzerrt)
    dargestellt. Das Umrechnen der Pixelwerte übernimmt das Modell.

    groesse: Eingabegröße (Höhe, Breite) des Modells, z. B.
    modell.input_shape[1:3]. Ohne Angabe: BILDGROESSE aus config.py.
    """
    import tensorflow as tf  # erst hier: App-Fenster startet schneller

    werte = np.asarray(bild.convert("RGB"), dtype=np.float32)
    oben, links, seite = rahmen(*werte.shape[:2], ausschnitt)
    werte = werte[oben:oben + seite, links:links + seite]
    werte = tf.image.resize(werte, tuple(groesse or BILDGROESSE),
                            method="bilinear").numpy()
    return np.expand_dims(werte, axis=0)
