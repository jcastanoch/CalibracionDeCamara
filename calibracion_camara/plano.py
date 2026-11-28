"""Pose de un plano respecto a la cámara ya calibrada.

Con la cámara calibrada, una foto del tablero apoyado sobre la superficie de
trabajo (por ejemplo, la cama de una impresora) da la pose ``(R, t)`` de ese plano
respecto a la cámara. Con ella se pasa de píxeles a milímetros sobre el plano y al
revés (:meth:`PlanoReferencia.imagen_a_plano`, :meth:`PlanoReferencia.plano_a_imagen`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from .modelo_camara import Camara, log_so3, exp_so3

__all__ = ["PlanoReferencia"]


@dataclass
class PlanoReferencia:
    """Plano que se mide, dado por la pose de un plano de referencia y una altura.

    ``(R, t)`` es la pose, respecto a la cámara, de un sistema de referencia cuyo
    plano ``Z = 0`` es el del tablero de calibración apoyado sobre la superficie de
    trabajo (:func:`calibracion_camara.calibracion.estimar_pose`). ``altura_mm`` es
    la distancia del plano medido al plano de referencia, positiva hacia la cámara;
    por ejemplo, la altura de un objeto plano apoyado sobre esa superficie, menos el
    grosor del tablero.

    Un punto del plano medido con coordenadas ``(X, Y)`` en mm es, en el sistema de
    la cámara, ``P = X r1 + Y r2 + z r3 + t``, con ``z = ±altura`` (el signo que
    acerca a la cámara).
    """

    R: np.ndarray
    t: np.ndarray
    altura_mm: float = 0.0

    def __post_init__(self):
        self.R = np.asarray(self.R, dtype=float).reshape(3, 3)
        self.t = np.asarray(self.t, dtype=float).reshape(3)

    @classmethod
    def frontal(cls, distancia_mm: float) -> "PlanoReferencia":
        """Plano paralelo al plano imagen a distancia ``d`` (supuesto S7 de la entrega 1).

        Origen en el eje óptico; los ejes X e Y del plano coinciden con los de la imagen.
        """
        return cls(np.eye(3), np.array([0.0, 0.0, float(distancia_mm)]), 0.0)

    # -- geometría ----------------------------------------------------------
    @property
    def centro_camara_ref(self) -> np.ndarray:
        """Centro óptico en el sistema de referencia: ``C = -R^T t``."""
        return -self.R.T @ self.t

    @property
    def z_plano(self) -> float:
        """Coordenada Z (sistema de referencia) del plano medido."""
        s = 1.0 if self.centro_camara_ref[2] >= 0 else -1.0
        return s * self.altura_mm

    @property
    def altura_camara_mm(self) -> float:
        """Distancia del centro óptico al plano medido (mm)."""
        return abs(self.centro_camara_ref[2] - self.z_plano)

    @property
    def pie_camara(self) -> np.ndarray:
        """Coordenadas ``(X, Y)`` del punto del plano que está justo bajo el centro óptico."""
        return self.centro_camara_ref[:2].copy()

    def con_altura(self, altura_mm: float) -> "PlanoReferencia":
        return PlanoReferencia(self.R.copy(), self.t.copy(), float(altura_mm))

    def matriz_plano(self) -> np.ndarray:
        """``G = [r1 r2 z r3 + t]``: lleva ``(X, Y, 1)`` al punto ``P`` en la cámara."""
        return np.column_stack([self.R[:, 0], self.R[:, 1], self.z_plano * self.R[:, 2] + self.t])

    def homografia(self, camara: Camara) -> np.ndarray:
        """Homografía ``H = A G`` del plano (mm) a la imagen sin distorsión (px)."""
        return camara.A @ self.matriz_plano()

    def plano_a_imagen(self, camara: Camara, XY: np.ndarray) -> np.ndarray:
        """Proyecta puntos del plano (mm) a píxeles de la imagen real (con distorsión)."""
        XY = np.asarray(XY, dtype=float)
        P = np.c_[XY.reshape(-1, 2), np.ones(XY.reshape(-1, 2).shape[0])] @ self.matriz_plano().T
        return camara.proyectar_camara(P).reshape(XY.shape)

    def imagen_a_plano(self, camara: Camara, uv: np.ndarray) -> np.ndarray:
        """Lleva píxeles de la imagen real al plano (mm): quita la distorsión e invierte ``G``."""
        uv = np.asarray(uv, dtype=float)
        xy = camara.pixeles_a_normalizadas(uv.reshape(-1, 2))
        q = np.c_[xy, np.ones(len(xy))] @ np.linalg.inv(self.matriz_plano()).T
        return (q[:, :2] / q[:, 2:3]).reshape(uv.shape)

    # -- archivo ------------------------------------------------------------
    def a_dict(self) -> dict:
        return dict(rvec=log_so3(self.R).tolist(), t=self.t.tolist(), altura_mm=float(self.altura_mm))

    @classmethod
    def desde_dict(cls, d: dict) -> "PlanoReferencia":
        return cls(exp_so3(np.array(d["rvec"], dtype=float)), np.array(d["t"], dtype=float),
                   float(d.get("altura_mm", 0.0)))

    def guardar(self, ruta: str) -> None:
        with open(ruta, "w", encoding="utf-8") as f:
            json.dump(dict(formato="calibracion_camara.plano/1", **self.a_dict()), f, indent=2)

    @classmethod
    def cargar(cls, ruta: str) -> "PlanoReferencia":
        with open(ruta, encoding="utf-8") as f:
            return cls.desde_dict(json.load(f))
