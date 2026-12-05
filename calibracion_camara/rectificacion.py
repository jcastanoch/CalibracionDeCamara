"""Rectificación: quitar el efecto de ojo de pez de una imagen.

La imagen rectificada es la que habría tomado una cámara **estenopeica ideal**
(sin distorsión) con el mismo centro óptico y la misma orientación, con
intrínsecos ``K'`` (píxeles cuadrados, focal ``f'``, punto principal ``c'``). En
ella las rectas del mundo salen rectas.

Para cada píxel ``(u', v')`` de la imagen nueva:

1. su rayo es ``x = (u' - c'x) / f'``, ``y = (v' - c'y) / f'``;
2. ese rayo se proyecta con la cámara de ojo de pez calibrada, lo que da el
   píxel ``(u, v)`` de la foto original;
3. se toma el color de la foto original en ``(u, v)`` (interpolación bilineal).

El mapa ``(u', v') -> (u, v)`` se calcula una vez (:func:`mapa_rectificacion`) y
se aplica a cada fotograma con ``cv2.remap`` (:meth:`Rectificador.aplicar`).

Una cámara estenopeica no ve rayos de 90 grados o más, y cerca de ese ángulo
estira la imagen (un rayo a ``theta`` del eje cae a ``f' tan(theta)`` del centro).
Por eso hay que elegir entre conservar todo el campo (centro pequeño, orillas
estiradas) o recortar las orillas: lo decide ``balance`` (ver :func:`camara_ideal`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .camara import CamaraOjoDePez

__all__ = ["camara_ideal", "Rectificador", "rectitud"]


def _borde_normalizado(camara: CamaraOjoDePez, n: int = 200) -> np.ndarray:
    """Rayos (coordenadas normalizadas ideales) del contorno de la imagen original."""
    w, h = camara.ancho, camara.alto
    s = np.linspace(0.0, 1.0, n)
    borde = np.concatenate([np.c_[s * (w - 1), np.zeros(n)], np.c_[np.full(n, w - 1), s * (h - 1)],
                            np.c_[s * (w - 1), np.full(n, h - 1)], np.c_[np.zeros(n), s * (h - 1)]])
    xy = camara.pixeles_a_normalizadas(borde)
    return xy[np.all(np.isfinite(xy), axis=1)]


def camara_ideal(camara: CamaraOjoDePez, balance: float = 0.0, ancho: int | None = None):
    """Intrínsecos ``(f', c'x, c'y, ancho', alto')`` de la cámara ideal de la imagen rectificada.

    En coordenadas normalizadas, el contorno de la imagen original de un ojo de pez
    tiene forma de cojín: las esquinas se van lejos (``tan theta`` crece rápido) y
    los puntos medios de los lados quedan cerca del centro.

    * ``balance = 0``: la imagen rectificada es el mayor rectángulo que cabe dentro de
      ese contorno: no hay zonas negras, pero se recortan las esquinas.
    * ``balance = 1``: el menor rectángulo que contiene todo el contorno: se ve todo lo
      que vio la cámara, con zonas negras a los lados y el centro más pequeño.
    * Valores intermedios: un punto medio (interpolación geométrica).

    La proporción alto / ancho es la del campo de visión real (por el centro de la
    imagen), así que también se corrigen los píxeles no cuadrados. ``ancho`` es el
    ancho de la imagen nueva; por defecto se elige para que en el centro la imagen
    rectificada tenga la misma resolución horizontal que la original (``f' = fx``).
    """
    if not 0.0 <= balance <= 1.0:
        raise ValueError("balance debe estar entre 0 y 1")
    c = camara.pixeles_a_normalizadas(np.array([camara.cx, camara.cy]))
    xy = _borde_normalizado(camara) - c
    eje_h = camara.pixeles_a_normalizadas(np.array([[0.0, camara.cy], [camara.ancho - 1.0, camara.cy]])) - c
    eje_v = camara.pixeles_a_normalizadas(np.array([[camara.cx, 0.0], [camara.cx, camara.alto - 1.0]])) - c
    proporcion = float(np.min(np.abs(eje_v[:, 1])) / np.min(np.abs(eje_h[:, 0])))
    medida = np.maximum(np.abs(xy[:, 0]), np.abs(xy[:, 1]) / proporcion)
    a = float(medida.min()) ** (1.0 - balance) * float(medida.max()) ** balance   # medio ancho (normalizado)
    W = int(ancho) if ancho else int(round(2.0 * a * camara.fx))
    H = int(round(W * proporcion))
    f = (W / 2.0) / a
    return f, (W - 1) / 2.0 - f * c[0], (H - 1) / 2.0 - f * c[1], W, H


@dataclass
class Rectificador:
    """Mapa de rectificación de una cámara calibrada; :meth:`aplicar` rectifica imágenes."""

    camara: CamaraOjoDePez
    f: float
    cx: float
    cy: float
    ancho: int
    alto: int

    @classmethod
    def desde_camara(cls, camara: CamaraOjoDePez, balance: float = 0.0, ancho: int | None = None) -> "Rectificador":
        return cls(camara, *camara_ideal(camara, balance, ancho))

    def __post_init__(self):
        u, v = np.meshgrid(np.arange(self.ancho, dtype=float), np.arange(self.alto, dtype=float))
        P = np.stack([(u - self.cx) / self.f, (v - self.cy) / self.f, np.ones_like(u)], axis=-1)
        uv = self.camara.proyectar_camara(P)
        # solo rayos dentro de la zona donde el modelo es invertible
        dentro = np.degrees(np.arctan(np.hypot(P[..., 0], P[..., 1]))) <= np.degrees(self.camara.theta_max())
        uv[~dentro] = -1e4
        self._mx = uv[..., 0].astype(np.float32)
        self._my = uv[..., 1].astype(np.float32)

    @property
    def K(self) -> np.ndarray:
        """Intrínsecos de la cámara ideal de la imagen rectificada."""
        return np.array([[self.f, 0.0, self.cx], [0.0, self.f, self.cy], [0.0, 0.0, 1.0]])

    def aplicar(self, imagen: np.ndarray) -> np.ndarray:
        """Imagen original (del tamaño de la calibración) -> imagen rectificada."""
        import cv2

        if imagen.shape[:2] != (self.camara.alto, self.camara.ancho):
            raise ValueError(f"la imagen es de {imagen.shape[1]} x {imagen.shape[0]} px y la calibración de "
                             f"{self.camara.ancho} x {self.camara.alto}")
        return cv2.remap(imagen, self._mx, self._my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                         borderValue=0)

    def puntos(self, uv: np.ndarray) -> np.ndarray:
        """Píxeles de la imagen original -> píxeles de la imagen rectificada (exacto, sin interpolar)."""
        xy = self.camara.pixeles_a_normalizadas(np.asarray(uv, float))
        return np.stack([self.cx + self.f * xy[..., 0], self.cy + self.f * xy[..., 1]], axis=-1)


def rectitud(ids: np.ndarray, m: np.ndarray, casillas_x: int, casillas_y: int, minimo: int = 3) -> dict:
    """¿Qué tan rectas salen las filas y columnas de esquinas del tablero en la imagen?

    Las esquinas interiores de una misma fila (o columna) del tablero están sobre una
    recta del mundo. Por cada fila y columna con al menos ``minimo`` esquinas se ajusta
    la recta por mínimos cuadrados totales y se mide la distancia de cada esquina a
    ella (px). Con lente de ojo de pez las filas salen curvas; en la imagen bien
    rectificada deben quedar rectas, salvo el error de detección (unas décimas de px).

    Devuelve ``rms_px`` y ``max_px`` de esas distancias, ``n_lineas`` y las
    ``lineas`` (índices de las esquinas de cada una, en orden), para dibujarlas.
    """
    ids = np.asarray(ids, int)
    m = np.asarray(m, float)
    nx = casillas_x - 1
    fila, col = ids // nx, ids % nx
    dist, lineas = [], []
    for clave, otra in ((fila, col), (col, fila)):
        for k in np.unique(clave):
            sel = np.flatnonzero(clave == k)
            if len(sel) < minimo:
                continue
            sel = sel[np.argsort(otra[sel])]
            p = m[sel]
            q = p - p.mean(axis=0)
            normal = np.linalg.svd(q, full_matrices=False)[2][-1]
            dist.append(np.abs(q @ normal))
            lineas.append(sel)
    if not dist:
        return dict(rms_px=float("nan"), max_px=float("nan"), n_lineas=0, lineas=[])
    d = np.concatenate(dist)
    return dict(rms_px=float(np.sqrt(np.mean(d ** 2))), max_px=float(d.max()), n_lineas=len(lineas), lineas=lineas)
