"""Modelo de cámara con lente de ojo de pez (Kannala–Brandt).

Un punto ``P = (X, Y, Z)`` dado en el sistema de la cámara (``Z > 0``, delante de
ella) llega a la imagen en cuatro pasos:

1. Coordenadas normalizadas de una cámara estenopeica («pinhole») ideal:
   ``(x, y) = (X / Z, Y / Z)`` y ``r = sqrt(x^2 + y^2)``.
2. Ángulo entre el rayo y el eje óptico: ``theta = arctan r``.
3. Distorsión del lente, un polinomio impar en el ángulo::

       theta_d = theta (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8)

4. El punto se lleva, en la misma dirección, a la distancia ``theta_d`` del centro,
   ``(x_d, y_d) = (theta_d / r) (x, y)``, y de ahí a píxeles con
   ``u = fx x_d + cx``, ``v = fy y_d + cy``.

Es el modelo de ``cv2.fisheye`` (Kannala y Brandt, 2006, parte radial simétrica).
Como el polinomio actúa sobre el ángulo, que nunca pasa de 90 grados, sirve para
lentes gran angular aunque los rayos lleguen muy inclinados, donde ``r = tan theta``
crece sin control.

La proyección y su inversa se calculan aquí con NumPy, para que den lo mismo con
cualquier versión de OpenCV; OpenCV solo se usa para el ajuste
(:mod:`calibracion_camara.calibracion`).
"""

from __future__ import annotations

import json
import datetime as _dt
from dataclasses import dataclass

import numpy as np

__all__ = ["CamaraOjoDePez", "cargar_camara"]

FORMATO = "calibracion_camara.ojo_de_pez/2"


@dataclass
class CamaraOjoDePez:
    """Intrínsecos ``fx, fy, cx, cy`` (px), distorsión ``k = (k1, k2, k3, k4)`` y tamaño de imagen.

    ``fx`` y ``fy`` son la distancia focal en píxeles de los ejes u y v (distintas si
    los píxeles no son cuadrados, por ejemplo en un flujo de video que comprime 16:9
    a 4:3); ``(cx, cy)`` es el punto principal, con el centro del píxel j en j.
    """

    fx: float
    fy: float
    cx: float
    cy: float
    k: tuple = (0.0, 0.0, 0.0, 0.0)
    ancho: int = 0
    alto: int = 0

    def __post_init__(self):
        k = [float(x) for x in np.asarray(self.k, dtype=float).ravel()]
        if len(k) > 4:
            raise ValueError(f"el modelo de ojo de pez tiene 4 coeficientes; se dieron {len(k)}")
        self.k = tuple(k + [0.0] * (4 - len(k)))
        self.fx, self.fy, self.cx, self.cy = (float(v) for v in (self.fx, self.fy, self.cx, self.cy))
        self.ancho, self.alto = int(self.ancho), int(self.alto)

    # -- matriz de intrínsecos ------------------------------------------------
    @property
    def K(self) -> np.ndarray:
        """Matriz de intrínsecos de 3 x 3 (sin sesgo)."""
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    @property
    def vector(self) -> np.ndarray:
        """``(fx, fy, cx, cy, k1, k2, k3, k4)``."""
        return np.r_[self.fx, self.fy, self.cx, self.cy, self.k]

    NOMBRES = ("fx", "fy", "cx", "cy", "k1", "k2", "k3", "k4")

    def parametros(self) -> dict:
        return dict(zip(self.NOMBRES, (float(v) for v in self.vector)))

    # -- el lente ---------------------------------------------------------------
    def _theta_d(self, th: np.ndarray) -> np.ndarray:
        k1, k2, k3, k4 = self.k
        t2 = th * th
        return th * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))

    def _dtheta_d(self, th: np.ndarray) -> np.ndarray:
        k1, k2, k3, k4 = self.k
        t2 = th * th
        return 1.0 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4)))

    def theta_max(self) -> float:
        """Mayor ángulo (rad, menor que 90 grados) hasta el que ``theta_d`` es creciente.

        Más allá, dos rayos distintos irían al mismo píxel: el modelo no se puede
        invertir y no sirve para medir.
        """
        th = np.linspace(0.0, np.pi / 2 - 1e-6, 20001)
        malos = np.flatnonzero(self._dtheta_d(th) <= 0)
        return float(th[malos[0] - 1]) if len(malos) else float(th[-1])

    def distorsionar(self, xy: np.ndarray) -> np.ndarray:
        """Normalizadas ideales ``(x, y)`` -> desplazadas por el lente ``(x_d, y_d)``."""
        xy = np.asarray(xy, dtype=float)
        r = np.sqrt(np.sum(xy * xy, axis=-1))
        thd = self._theta_d(np.arctan(r))
        esc = np.where(r > 1e-12, thd / np.where(r > 1e-12, r, 1.0), 1.0)
        return xy * esc[..., None]

    def quitar_distorsion(self, xy_d: np.ndarray, iteraciones: int = 50) -> np.ndarray:
        """Inversa de :meth:`distorsionar`.

        La distorsión es radial, así que basta resolver la ecuación escalar
        ``theta_d(theta) = ||(x_d, y_d)||`` por el método de Newton, en
        ``[0, theta_max]``, y tomar ``r = tan theta``. Donde no hay solución en ese
        intervalo (fuera de la zona invertible) el resultado es ``nan``.
        """
        xy_d = np.asarray(xy_d, dtype=float)
        forma = xy_d.shape
        q = xy_d.reshape(-1, 2)
        thd = np.sqrt(np.sum(q * q, axis=1))
        tmax = self.theta_max()
        th = np.clip(thd, 0.0, tmax)
        for _ in range(iteraciones):
            f = self._theta_d(th) - thd
            df = self._dtheta_d(th)
            paso = f / np.where(np.abs(df) < 1e-12, 1e-12, df)
            th = np.clip(th - paso, 0.0, tmax)
            if np.nanmax(np.abs(paso), initial=0.0) < 1e-14:
                break
        resto = np.abs(self._theta_d(th) - thd)
        esc = np.where(thd > 1e-12, np.tan(th) / np.where(thd > 1e-12, thd, 1.0), 1.0)
        out = q * esc[:, None]
        out[~(resto < 1e-9)] = np.nan
        return out.reshape(forma)

    # -- proyección -------------------------------------------------------------
    def normalizadas_a_pixeles(self, xy_d: np.ndarray) -> np.ndarray:
        xy_d = np.asarray(xy_d, dtype=float)
        return np.stack([self.cx + self.fx * xy_d[..., 0], self.cy + self.fy * xy_d[..., 1]], axis=-1)

    def proyectar_camara(self, P: np.ndarray) -> np.ndarray:
        """Proyecta puntos ``P`` (..., 3) dados en el sistema de la cámara (``Z > 0``)."""
        P = np.asarray(P, dtype=float)
        return self.normalizadas_a_pixeles(self.distorsionar(P[..., :2] / P[..., 2:3]))

    def proyectar(self, R: np.ndarray, t: np.ndarray, M: np.ndarray) -> np.ndarray:
        """Proyecta puntos del mundo ``M``: (N, 2) sobre el plano ``Z = 0``, o (N, 3)."""
        M = np.asarray(M, dtype=float)
        R = np.asarray(R, dtype=float)
        t = np.asarray(t, dtype=float).ravel()
        P = M[..., 0:1] * R[:, 0] + M[..., 1:2] * R[:, 1] + t if M.shape[-1] == 2 else M @ R.T + t
        return self.proyectar_camara(P)

    def pixeles_a_normalizadas(self, uv: np.ndarray) -> np.ndarray:
        """Píxeles -> coordenadas normalizadas ideales ``(x, y) = (X/Z, Y/Z)`` del rayo."""
        uv = np.asarray(uv, dtype=float)
        xy_d = np.stack([(uv[..., 0] - self.cx) / self.fx, (uv[..., 1] - self.cy) / self.fy], axis=-1)
        return self.quitar_distorsion(xy_d)

    def angulo_rayo(self, uv: np.ndarray) -> np.ndarray:
        """Ángulo (grados) entre el rayo de cada píxel y el eje óptico."""
        xy = self.pixeles_a_normalizadas(uv)
        return np.degrees(np.arctan(np.linalg.norm(xy, axis=-1)))

    def campos_de_vision(self) -> dict:
        """Campos de visión horizontal, vertical y diagonal (grados), de borde a borde de la imagen."""
        w, h = self.ancho, self.alto
        a = lambda p: float(np.sum(self.angulo_rayo(np.array(p, float))))  # noqa: E731
        return dict(horizontal=a([[-0.5, self.cy], [w - 0.5, self.cy]]),
                    vertical=a([[self.cx, -0.5], [self.cx, h - 0.5]]),
                    diagonal=a([[-0.5, -0.5], [w - 0.5, h - 0.5]]))

    # -- archivo ----------------------------------------------------------------
    def a_dict(self) -> dict:
        return dict(fx=self.fx, fy=self.fy, cx=self.cx, cy=self.cy, k=list(self.k), ancho=self.ancho, alto=self.alto)

    @classmethod
    def desde_dict(cls, d: dict) -> "CamaraOjoDePez":
        return cls(d["fx"], d["fy"], d["cx"], d["cy"], tuple(d.get("k", ())), d.get("ancho", 0), d.get("alto", 0))

    def guardar(self, ruta: str, **extra) -> None:
        d = dict(formato=FORMATO, fecha=_dt.datetime.now().isoformat(timespec="seconds"), camara=self.a_dict())
        d.update(extra)
        with open(ruta, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=2, ensure_ascii=False)

    def escalada(self, sx: float, sy: float | None = None) -> "CamaraOjoDePez":
        """Cámara equivalente para la misma imagen reescalada por ``(sx, sy)``."""
        sy = sx if sy is None else sy
        return CamaraOjoDePez(self.fx * sx, self.fy * sy, (self.cx + 0.5) * sx - 0.5, (self.cy + 0.5) * sy - 0.5,
                              self.k, round(self.ancho * sx), round(self.alto * sy))


def cargar_camara(ruta: str) -> CamaraOjoDePez:
    """Lee la cámara de un archivo escrito por :meth:`CamaraOjoDePez.guardar` o por la calibración."""
    with open(ruta, encoding="utf-8") as f:
        d = json.load(f)
    return CamaraOjoDePez.desde_dict(d["camara"] if "camara" in d else d)
