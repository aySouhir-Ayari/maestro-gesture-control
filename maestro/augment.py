"""Augmentation des données sur les points clés : crée de nouveaux exemples réalistes
à partir des exemples enregistrés, pour que le classifieur (approche A2) généralise mieux.

Transformations (sur le vecteur normalisé, poignet à l'origine) :
- petite rotation dans le plan de l'image (main un peu penchée) ;
- léger changement d'échelle (proportions de mains différentes) ;
- bruit sur chaque point (imprécision de la détection, surtout en faible lumière).
Pas de miroir gauche/droite : « index à gauche » deviendrait « index à droite ».
"""
from __future__ import annotations

import numpy as np


def augment_vectors(X: np.ndarray, y: np.ndarray, copies: int = 3, max_angle_deg: float = 15.0,
                    scale_range: float = 0.10, noise: float = 0.02, seed: int = 0):
    """Renvoie (X, y) avec, en plus des originaux, `copies` variantes de chaque exemple."""
    if copies <= 0:
        return X, y
    rng = np.random.default_rng(seed)
    pts = X.reshape(len(X), 21, 3)
    out_X, out_y = [X], [y]
    for _ in range(copies):
        a = np.radians(rng.uniform(-max_angle_deg, max_angle_deg, len(X)))
        c, s = np.cos(a), np.sin(a)
        rot = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)      # (N, 2, 2)
        new = pts.copy()
        new[:, :, :2] = np.einsum("nij,nkj->nki", rot, pts[:, :, :2])
        new *= rng.uniform(1 - scale_range, 1 + scale_range, (len(X), 1, 1))
        new += rng.normal(0, noise, new.shape)
        new[:, 0, :] = 0.0                                                      # poignet reste à l'origine
        out_X.append(new.reshape(len(X), -1))
        out_y.append(y)
    return np.concatenate(out_X), np.concatenate(out_y)
