"""El plano de trabajo (la cama o una capa impresa) visto por la cámara calibrada.

Con la cámara calibrada, una foto del tablero apoyado sobre la superficie de trabajo
da la pose ``(R, t)`` de ese plano respecto a la cámara (:meth:`PlanoTrabajo.desde_foto`).
Con ella se pasa de píxeles a milímetros sobre el plano y al revés.
"""

from __future__ import annotations

import json
import datetime as _dt
from dataclasses import dataclass

import numpy as np

from .calibracion import estimar_pose, rodrigues, rotacion

__all__ = ["PlanoTrabajo"]


@dataclass
class PlanoTrabajo:
    """Plano donde se mide, dado por la pose de un plano de referencia y una altura.

    ``(R, t)`` es la pose, respecto a la cámara, del sistema del tablero apoyado sobre
    la superficie: su plano ``Z = 0`` es la cara del tablero. ``altura_mm`` es la
    distancia del plano medido a ese plano, positiva hacia la cámara; por ejemplo,
    la altura de una capa impresa menos el grosor del tablero.

    Un punto del plano medido con coordenadas ``(X, Y)`` (mm) es, en el sistema de la
    cámara, ``P = X r1 + Y r2 + z r3 + t``, con ``z = ±altura`` (el signo que acerca a
    la cámara) y ``r1, r2, r3`` las columnas de ``R``.
    """

    R: np.ndarray
    t: np.ndarray
    altura_mm: float = 0.0
    rms_px: float = float("nan")

    def __post_init__(self):
        self.R = np.asarray(self.R, dtype=float).reshape(3, 3)
        self.t = np.asarray(self.t, dtype=float).reshape(3)

    @classmethod
    def desde_foto(cls, camara, M, m, altura_mm: float = 0.0) -> "PlanoTrabajo":
        """Pose del plano a partir de las esquinas del tablero apoyado sobre él (cámara fija)."""
        R, t, rms = estimar_pose(camara, M, m)
        return cls(R, t, float(altura_mm), rms)

    # -- geometría -----------------------------------------------------------
    @property
    def centro_camara(self) -> np.ndarray:
        """Centro óptico en el sistema del plano: ``C = -R^T t``."""
        return -self.R.T @ self.t

    @property
    def z_plano(self) -> float:
        """Coordenada Z, en el sistema del plano de referencia, del plano medido."""
        s = 1.0 if self.centro_camara[2] >= 0 else -1.0
        return s * self.altura_mm

    @property
    def distancia_camara_mm(self) -> float:
        """Distancia del centro óptico al plano medido (mm)."""
        return float(abs(self.centro_camara[2] - self.z_plano))

    @property
    def inclinacion_grados(self) -> float:
        """Ángulo entre el eje óptico y la normal del plano (0: la cámara mira de frente)."""
        return float(np.degrees(np.arccos(min(1.0, abs(self.R[2, 2])))))

    def con_altura(self, altura_mm: float) -> "PlanoTrabajo":
        return PlanoTrabajo(self.R.copy(), self.t.copy(), float(altura_mm), self.rms_px)

    def matriz(self) -> np.ndarray:
        """``G = [r1 r2 z r3 + t]``: lleva ``(X, Y, 1)`` al punto ``P`` en la cámara."""
        return np.column_stack([self.R[:, 0], self.R[:, 1], self.z_plano * self.R[:, 2] + self.t])

    def plano_a_imagen(self, camara, XY: np.ndarray) -> np.ndarray:
        """Puntos del plano (mm) -> píxeles de la imagen (con la distorsión del lente)."""
        XY = np.asarray(XY, dtype=float)
        q = XY.reshape(-1, 2)
        P = np.c_[q, np.ones(len(q))] @ self.matriz().T
        return camara.proyectar_camara(P).reshape(XY.shape)

    def imagen_a_plano(self, camara, uv: np.ndarray) -> np.ndarray:
        """Píxeles -> puntos del plano (mm): quita la distorsión y corta el rayo con el plano."""
        uv = np.asarray(uv, dtype=float)
        xy = camara.pixeles_a_normalizadas(uv.reshape(-1, 2))
        q = np.c_[xy, np.ones(len(xy))] @ np.linalg.inv(self.matriz()).T
        return (q[:, :2] / q[:, 2:3]).reshape(uv.shape)

    def mm_por_pixel(self, camara, uv: np.ndarray) -> np.ndarray:
        """Escala local (mm por px, media de los dos ejes) en cada píxel ``uv``: cambia con la distancia."""
        uv = np.asarray(uv, dtype=float).reshape(-1, 2)
        a = self.imagen_a_plano(camara, uv)
        bx = self.imagen_a_plano(camara, uv + [1.0, 0.0])
        by = self.imagen_a_plano(camara, uv + [0.0, 1.0])
        return 0.5 * (np.linalg.norm(bx - a, axis=1) + np.linalg.norm(by - a, axis=1))

    # -- archivo -------------------------------------------------------------
    def a_dict(self) -> dict:
        return dict(rvec=rodrigues(self.R).tolist(), t_mm=self.t.tolist(), altura_mm=float(self.altura_mm),
                    rms_px=float(self.rms_px), distancia_camara_mm=self.distancia_camara_mm,
                    inclinacion_grados=self.inclinacion_grados)

    @classmethod
    def desde_dict(cls, d: dict) -> "PlanoTrabajo":
        return cls(rotacion(d["rvec"]), np.array(d["t_mm"], float), float(d.get("altura_mm", 0.0)),
                   float(d.get("rms_px", float("nan"))))

    def guardar(self, ruta: str, **extra) -> None:
        d = dict(formato="calibracion_camara.plano/2", fecha=_dt.datetime.now().isoformat(timespec="seconds"))
        d.update(self.a_dict())
        d.update(extra)
        with open(ruta, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=2, ensure_ascii=False)

    @classmethod
    def cargar(cls, ruta: str) -> "PlanoTrabajo":
        with open(ruta, encoding="utf-8") as f:
            return cls.desde_dict(json.load(f))
