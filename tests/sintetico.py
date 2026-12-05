"""Fotos sintéticas del tablero ChArUco con una cámara de ojo de pez conocida (solo para las pruebas).

Se fija una cámara y la pose del tablero, se traza el rayo de cada subpíxel, se
corta con el plano del tablero y se lee la textura del tablero en ese punto. Así
las fotos tienen «verdad» conocida: la calibración debe recuperar la cámara.
"""
from __future__ import annotations

import cv2
import numpy as np

from calibracion_camara import CamaraOjoDePez, TableroCharuco
from calibracion_camara.calibracion import rotacion

TABLERO = TableroCharuco(7, 5, 32.0, 24.0)


def camara_hikvision(ancho: int = 640, alto: int = 480) -> CamaraOjoDePez:
    """Cámara parecida a la Hikvision DS-2CD2143G2-I (2.8 mm) en el subflujo de 640 x 480.

    El sensor es 16:9 y el subflujo 4:3, así que los píxeles no son cuadrados (fx < fy).
    """
    return CamaraOjoDePez(372.0, 490.0, (ancho - 1) / 2 + 3.0, (alto - 1) / 2 - 2.0,
                          (0.02, -0.01, 0.004, -0.001), ancho, alto)


def _rayos(camara: CamaraOjoDePez, s: int) -> np.ndarray:
    u = (np.arange(camara.ancho * s) + 0.5) / s - 0.5
    v = (np.arange(camara.alto * s) + 0.5) / s - 0.5
    uu, vv = np.meshgrid(u, v)
    return camara.pixeles_a_normalizadas(np.stack([uu, vv], axis=-1))


def foto(camara, R, t, tablero=TABLERO, rng=None, tapar_px: float = 0.0, tapar_en=None, espejo: bool = False,
         supermuestreo: int = 2, px_por_mm: float = 8.0, ruido: float = 2.0) -> np.ndarray:
    """Foto (BGR, uint8) del tablero con la pose ``(R, t)``.

    ``tapar_px``: radio de un disco gris (la «boquilla») centrado en el píxel ``tapar_en``
    (por defecto, el centro de la imagen).
    ``espejo``: devuelve la imagen reflejada de izquierda a derecha, como la Hikvision.
    """
    rng = rng or np.random.default_rng(0)
    tex = tablero.imagen(px_por_mm).astype(np.float32)
    xy = _rayos(camara, supermuestreo)
    G = np.column_stack([R[:, 0], R[:, 1], t])
    q = np.c_[np.nan_to_num(xy.reshape(-1, 2), nan=1e6), np.ones(xy.size // 2)] @ np.linalg.inv(G).T
    ok = (q[:, 2] > 1e-12) & np.all(np.isfinite(xy.reshape(-1, 2)), axis=1)
    w = np.where(ok, q[:, 2], 1.0)
    X = np.where(ok, q[:, 0] / w, -1e6).reshape(xy.shape[:2])
    Y = np.where(ok, q[:, 1] / w, -1e6).reshape(xy.shape[:2])
    img = cv2.remap(tex, (X * px_por_mm).astype(np.float32), (Y * px_por_mm).astype(np.float32),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=235.0)
    mg = 0.6 * tablero.lado_mm
    fuera = (X < -mg) | (Y < -mg) | (X > tablero.casillas_x * tablero.lado_mm + mg) | \
        (Y > tablero.casillas_y * tablero.lado_mm + mg)
    img[fuera] = 120.0
    img = cv2.resize(img, (camara.ancho, camara.alto), interpolation=cv2.INTER_AREA)
    img = cv2.GaussianBlur(img, (0, 0), 0.7) + rng.normal(0, ruido, img.shape).astype(np.float32)
    if tapar_px > 0:
        cu, cv_ = tapar_en if tapar_en is not None else (camara.ancho / 2, camara.alto / 2)
        cv2.circle(img, (int(round(cu)), int(round(cv_))), int(tapar_px), 90.0, -1)
    img = np.clip(np.round(img), 0, 255).astype(np.uint8)
    if espejo:
        img = np.ascontiguousarray(img[:, ::-1])
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def poses(camara, n: int, rng, tablero=TABLERO, distancia=(230.0, 380.0), inclinacion_grados: float = 40.0,
          margen_px: float = 10.0):
    """``n`` poses del tablero repartidas por la imagen (rejilla de 3 x 3), todo el tablero dentro de la imagen."""
    M = tablero.puntos()
    esquinas_tablero = np.array([[0, 0], [tablero.casillas_x, 0], [0, tablero.casillas_y],
                                 [tablero.casillas_x, tablero.casillas_y]], float) * tablero.lado_mm
    centro = np.r_[M.mean(axis=0), 0.0]
    inc = np.radians(inclinacion_grados)
    celdas = [((i + 0.5) / 3, (j + 0.5) / 3) for j in range(3) for i in range(3)]
    out, intentos = [], 0
    while len(out) < n:
        intentos += 1
        if intentos > 50000:
            raise RuntimeError("no se encontraron poses con el tablero dentro de la imagen")
        cu, cv_ = celdas[len(out) % len(celdas)]
        u = (cu + rng.uniform(-0.1, 0.1)) * camara.ancho
        v = (cv_ + rng.uniform(-0.1, 0.1)) * camara.alto
        d = np.r_[camara.pixeles_a_normalizadas(np.array([u, v])), 1.0]
        d /= np.linalg.norm(d)
        z = d                                         # el eje Z del tablero se aleja de la cámara
        x = np.cross([0.0, 1.0, 0.0], z)
        x /= np.linalg.norm(x)
        R = np.column_stack([x, np.cross(z, x), z]) @ rotacion(np.r_[rng.uniform(-inc, inc, 2),
                                                                     rng.uniform(-0.4, 0.4)])
        t = d * rng.uniform(*distancia) - R @ centro
        uv = camara.proyectar(R, t, esquinas_tablero)
        if (np.all(np.isfinite(uv)) and uv[:, 0].min() > margen_px and uv[:, 0].max() < camara.ancho - margen_px
                and uv[:, 1].min() > margen_px and uv[:, 1].max() < camara.alto - margen_px):
            out.append((R, t))
    return out


def esquinas(camara, poses_, tablero=TABLERO, rng=None, ruido_px: float = 0.0):
    """Listas ``M``, ``m`` de las esquinas exactas (más ruido gaussiano opcional) de cada pose."""
    rng = rng or np.random.default_rng(0)
    M = tablero.puntos()
    Ms, ms = [], []
    for R, t in poses_:
        Ms.append(M.copy())
        ms.append(camara.proyectar(R, t, M) + rng.normal(0, ruido_px, (len(M), 2)))
    return Ms, ms
