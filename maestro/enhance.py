"""Correction de l'image en faible lumière, AVANT la détection de la main.

Lors du test en direct, l'éclairage faible a doublé les fausses activations (26 / min contre 12) :
l'image sombre et bruitée rend les points de la main moins stables.
Correction en deux temps, appliquée seulement quand l'image est sombre (mode « auto ») :
1. correction gamma : éclaircit les tons sombres sans brûler les zones claires ;
2. CLAHE (égalisation adaptative de l'histogramme, limitée en contraste) sur la luminance
   (canal L de l'espace Lab) : remonte le contraste localement sans changer les couleurs.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import config


def brightness(bgr: np.ndarray) -> float:
    """Luminosité moyenne (0-255), calculée sur une image réduite (rapide)."""
    small = cv2.resize(bgr, (64, 36), interpolation=cv2.INTER_AREA)
    return float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean())


def gamma_for(mean: float, target: float) -> float:
    """Gamma qui amène la luminosité moyenne `mean` vers `target` (borné pour rester naturel)."""
    mean = min(max(mean, 1.0), 254.0)
    g = np.log(target / 255.0) / np.log(mean / 255.0)
    return float(np.clip(g, 0.35, 1.0))


class LightCorrector:
    def __init__(self, mode=config.LOW_LIGHT_MODE, threshold=config.LOW_LIGHT_THRESHOLD,
                 target=config.LOW_LIGHT_TARGET, clip=config.CLAHE_CLIP):
        self.mode = mode
        self.threshold = threshold
        self.target = target
        self.clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
        self.last_brightness = None
        self.active = False
        self._lut_gamma = None
        self._lut = None

    def _gamma_lut(self, g: float) -> np.ndarray:
        g = round(g, 2)                    # table recalculée seulement si le gamma change
        if g != self._lut_gamma:
            self._lut_gamma = g
            self._lut = (255.0 * (np.arange(256) / 255.0) ** g).clip(0, 255).astype(np.uint8)
        return self._lut

    def apply(self, bgr: np.ndarray) -> np.ndarray:
        """Image corrigée (ou l'image d'origine si aucune correction n'est nécessaire)."""
        self.last_brightness = b = brightness(bgr)
        self.active = self.mode == "on" or (self.mode == "auto" and b < self.threshold)
        if not self.active:
            return bgr
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        L, a, bb = cv2.split(lab)
        if b < self.target:
            L = cv2.LUT(L, self._gamma_lut(gamma_for(b, self.target)))
        L = self.clahe.apply(L)
        return cv2.cvtColor(cv2.merge((L, a, bb)), cv2.COLOR_LAB2BGR)

    def apply_rgb(self, rgb: np.ndarray) -> np.ndarray:
        return self.apply(rgb[..., ::-1].copy())[..., ::-1].copy()
