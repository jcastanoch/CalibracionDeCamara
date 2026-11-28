"""Modelo de la cámara: el mismo de la entrega 1 (sección «Objetos matemáticos»).

Un punto ``M = (X, Y)`` del plano del patrón se proyecta en la imagen con la
composición de cuatro aplicaciones:

1. movimiento rígido      ``P = X r1 + Y r2 + t``           (del patrón a la cámara),
2. proyección central     ``(x, y) = (P1/P3, P2/P3)``       (coordenadas normalizadas),
3. distorsión radial      ``D = 1 + k1 rho^2 + k2 rho^4``,  ``rho^2 = x^2 + y^2``,
4. paso a píxeles         ``u = u0 + D (alpha x + gamma y)``, ``v = v0 + D beta y``.

Aquí están esas cuatro aplicaciones, sus derivadas exactas (que usa el
optimizador de :mod:`calibracion_camara.calibracion`) y las operaciones del grupo de
rotaciones SO(3) que hacen falta para moverse sin salir de él.

Solo depende de NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

__all__ = [
    "Camara",
    "antisimetrica",
    "exp_so3",
    "log_so3",
    "rotacion_mas_cercana",
]


# ---------------------------------------------------------------------------
# Rotaciones
# ---------------------------------------------------------------------------

def antisimetrica(w: np.ndarray) -> np.ndarray:
    """Matriz antisimétrica ``[w]x`` tal que ``[w]x v = w x v`` (producto vectorial)."""
    wx, wy, wz = np.asarray(w, dtype=float).ravel()
    return np.array([[0.0, -wz, wy], [wz, 0.0, -wx], [-wy, wx, 0.0]])


def exp_so3(w: np.ndarray) -> np.ndarray:
    """Aplicación exponencial de SO(3) (fórmula de Rodrigues).

    Dado ``w`` en R^3, devuelve la rotación de ángulo ``||w||`` alrededor del eje
    ``w/||w||``:  ``exp([w]x) = I + sen(a)/a [w]x + (1 - cos a)/a^2 [w]x^2``.
    El resultado es siempre una rotación exacta (ortogonal y de determinante 1).
    """
    w = np.asarray(w, dtype=float).ravel()
    a = float(np.linalg.norm(w))
    K = antisimetrica(w)
    if a < 1e-8:  # desarrollo de Taylor: evita 0/0
        return np.eye(3) + K + 0.5 * (K @ K)
    return np.eye(3) + (np.sin(a) / a) * K + ((1.0 - np.cos(a)) / a**2) * (K @ K)


def log_so3(R: np.ndarray) -> np.ndarray:
    """Inversa de :func:`exp_so3`: vector ``w`` con ``exp_so3(w) = R`` y ``||w|| <= pi``."""
    R = np.asarray(R, dtype=float)
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    a = float(np.arccos(c))
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if a < 1e-8:
        return 0.5 * v
    if np.pi - a < 1e-4:  # cerca de 180 grados sen(a) ~ 0: el eje sale de la parte simétrica
        # (R + R^T)/2 = cos(a) I + (1 - cos a) n n^T
        N = ((R + R.T) / 2.0 - c * np.eye(3)) / (1.0 - c)
        i = int(np.argmax(np.diag(N)))
        eje = N[:, i] / np.sqrt(max(N[i, i], 1e-300))
        eje /= np.linalg.norm(eje)
        if v @ eje < 0:
            eje = -eje
        return a * eje
    return (a / (2.0 * np.sin(a))) * v


def rotacion_mas_cercana(Q: np.ndarray) -> np.ndarray:
    """Rotación más cercana a ``Q`` en norma de Frobenius.

    Si ``Q = U S V^T`` es una descomposición en valores singulares, el minimizador
    de ``||R - Q||_F`` sobre SO(3) es ``R = U diag(1, 1, det(U V^T)) V^T``
    (Zhang, apéndice C, con la corrección de signo para excluir reflexiones).
    """
    U, _, Vt = np.linalg.svd(np.asarray(Q, dtype=float))
    d = np.sign(np.linalg.det(U @ Vt))
    return U @ np.diag([1.0, 1.0, d if d != 0 else 1.0]) @ Vt


# ---------------------------------------------------------------------------
# Cámara
# ---------------------------------------------------------------------------

@dataclass
class Camara:
    """Parámetros intrínsecos ``a = (alpha, beta, gamma, u0, v0)`` y distorsión ``k = (k1, k2)``.

    * ``alpha``, ``beta``: distancia focal en píxeles de los ejes u y v.
    * ``gamma``: sesgo entre los ejes de la imagen (px).
    * ``u0``, ``v0``: punto principal (px).
    * ``k1``, ``k2``: coeficientes de distorsión radial (adimensionales).
    * ``ancho``, ``alto``: tamaño de la imagen para la que valen (px).
    """

    alpha: float
    beta: float
    gamma: float
    u0: float
    v0: float
    k1: float = 0.0
    k2: float = 0.0
    ancho: int = 0
    alto: int = 0

    # -- utilidades ---------------------------------------------------------
    @property
    def A(self) -> np.ndarray:
        """Matriz de intrínsecos ``A`` de 3x3."""
        return np.array(
            [[self.alpha, self.gamma, self.u0], [0.0, self.beta, self.v0], [0.0, 0.0, 1.0]]
        )

    @property
    def vector(self) -> np.ndarray:
        """``(alpha, beta, gamma, u0, v0, k1, k2)``, en el orden que usa el optimizador."""
        return np.array([self.alpha, self.beta, self.gamma, self.u0, self.v0, self.k1, self.k2])

    @classmethod
    def desde_vector(cls, v, ancho: int = 0, alto: int = 0) -> "Camara":
        v = np.asarray(v, dtype=float)
        return cls(*[float(x) for x in v[:7]], ancho=int(ancho), alto=int(alto))

    def a_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def desde_dict(cls, d: dict) -> "Camara":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})

    def escalada(self, sx: float, sy: float | None = None) -> "Camara":
        """Cámara equivalente para la misma imagen reescalada por ``(sx, sy)``.

        Reescalar la imagen multiplica u por ``sx`` y v por ``sy``; la distorsión,
        que actúa sobre coordenadas normalizadas, no cambia.
        """
        sy = sx if sy is None else sy
        return Camara(
            self.alpha * sx, self.beta * sy, self.gamma * sx, self.u0 * sx, self.v0 * sy,
            self.k1, self.k2, int(round(self.ancho * sx)), int(round(self.alto * sy)),
        )

    # -- proyección ---------------------------------------------------------
    def distorsionar(self, xy: np.ndarray) -> np.ndarray:
        """Coordenadas normalizadas ideales ``(x, y)`` -> distorsionadas ``D (x, y)``."""
        xy = np.asarray(xy, dtype=float)
        r2 = np.sum(xy**2, axis=-1, keepdims=True)
        return xy * (1.0 + self.k1 * r2 + self.k2 * r2**2)

    def normalizadas_a_pixeles(self, xy_dist: np.ndarray) -> np.ndarray:
        xy_dist = np.asarray(xy_dist, dtype=float)
        u = self.u0 + self.alpha * xy_dist[..., 0] + self.gamma * xy_dist[..., 1]
        v = self.v0 + self.beta * xy_dist[..., 1]
        return np.stack([u, v], axis=-1)

    def proyectar_camara(self, P: np.ndarray) -> np.ndarray:
        """Proyecta puntos ``P`` (N, 3) dados en el sistema de la cámara. Exige ``P3 > 0``."""
        P = np.asarray(P, dtype=float)
        xy = P[..., :2] / P[..., 2:3]
        return self.normalizadas_a_pixeles(self.distorsionar(xy))

    def proyectar(self, R: np.ndarray, t: np.ndarray, M: np.ndarray) -> np.ndarray:
        """Proyecta puntos del mundo ``M``: (N, 2) en el plano Z = 0, o (N, 3)."""
        M = np.asarray(M, dtype=float)
        R = np.asarray(R, dtype=float)
        t = np.asarray(t, dtype=float).ravel()
        if M.shape[-1] == 2:
            P = M[..., 0:1] * R[:, 0] + M[..., 1:2] * R[:, 1] + t
        else:
            P = M @ R.T + t
        return self.proyectar_camara(P)

    # -- inversa ------------------------------------------------------------
    def radio_maximo_invertible(self) -> float:
        """Mayor radio ideal ``rho`` hasta el cual ``rho -> rho D(rho)`` es creciente.

        La distorsión radial solo se puede invertir donde es monótona. Devuelve
        ``inf`` si lo es en toda la semirrecta.
        """
        # d/drho [rho + k1 rho^3 + k2 rho^5] = 1 + 3 k1 s + 5 k2 s^2, con s = rho^2
        a, b, c = 5.0 * self.k2, 3.0 * self.k1, 1.0
        if abs(a) < 1e-14:
            return float(np.sqrt(-c / b)) if b < 0 else float("inf")
        disc = b * b - 4 * a * c
        if disc < 0:
            return float("inf")
        raices = [(-b - np.sqrt(disc)) / (2 * a), (-b + np.sqrt(disc)) / (2 * a)]
        pos = [s for s in raices if s > 0]
        return float(np.sqrt(min(pos))) if pos else float("inf")

    def quitar_distorsion(self, xy_dist: np.ndarray, iteraciones: int = 20) -> np.ndarray:
        """Coordenadas normalizadas distorsionadas -> ideales.

        Resuelve ``rho (1 + k1 rho^2 + k2 rho^4) = rho_d`` para el radio ``rho`` con
        el método de Newton (la distorsión es radial, así que basta una ecuación
        escalar por punto) y reescala el punto por ``rho / rho_d``.
        """
        xy_dist = np.asarray(xy_dist, dtype=float)
        rd = np.sqrt(np.sum(xy_dist**2, axis=-1))
        r = rd.copy()
        rmax = self.radio_maximo_invertible()
        if self.k1 == 0.0 and self.k2 == 0.0:
            return xy_dist.copy()
        for _ in range(iteraciones):
            r2 = r * r
            f = r * (1.0 + self.k1 * r2 + self.k2 * r2 * r2) - rd
            df = 1.0 + 3.0 * self.k1 * r2 + 5.0 * self.k2 * r2 * r2
            df = np.where(np.abs(df) < 1e-9, 1e-9, df)
            paso = f / df
            r = np.clip(r - paso, 0.0, rmax * 0.999 if np.isfinite(rmax) else None)
            if np.max(np.abs(paso)) < 1e-13:
                break
        escala = np.where(rd > 1e-12, r / np.where(rd > 1e-12, rd, 1.0), 1.0)
        return xy_dist * escala[..., None]

    def pixeles_a_normalizadas(self, uv: np.ndarray, quitar_distorsion: bool = True) -> np.ndarray:
        """Píxeles -> coordenadas normalizadas (ideales si ``quitar_distorsion``)."""
        uv = np.asarray(uv, dtype=float)
        y = (uv[..., 1] - self.v0) / self.beta
        x = (uv[..., 0] - self.u0 - self.gamma * y) / self.alpha
        xy = np.stack([x, y], axis=-1)
        return self.quitar_distorsion(xy) if quitar_distorsion else xy

    # -- derivadas ----------------------------------------------------------
    def proyectar_con_jacobianos(self, R, t, M):
        """Proyección de puntos del plano Z = 0 y sus derivadas exactas.

        Devuelve ``(m, Ja, Jw, Jt)`` con

        * ``m``  (N, 2): proyecciones en píxeles;
        * ``Ja`` (N, 2, 7): derivada respecto a ``(alpha, beta, gamma, u0, v0, k1, k2)``;
        * ``Jw`` (N, 2, 3): derivada respecto a una rotación pequeña ``w`` aplicada
          por la izquierda, ``R <- exp([w]x) R``, evaluada en ``w = 0``;
        * ``Jt`` (N, 2, 3): derivada respecto a ``t``.

        Regla de la cadena: m depende de (x, y); (x, y) de P; P de (w, t).
        """
        M = np.asarray(M, dtype=float)
        R = np.asarray(R, dtype=float)
        t = np.asarray(t, dtype=float).ravel()
        N = M.shape[0]
        RM = M[:, 0:1] * R[:, 0] + M[:, 1:2] * R[:, 1]  # R (X, Y, 0)
        P = RM + t
        iz = 1.0 / P[:, 2]
        x, y = P[:, 0] * iz, P[:, 1] * iz
        r2 = x * x + y * y
        D = 1.0 + self.k1 * r2 + self.k2 * r2 * r2
        g = 2.0 * self.k1 + 4.0 * self.k2 * r2  # dD/d(rho^2) * 2
        q = self.alpha * x + self.gamma * y
        m = np.stack([self.u0 + D * q, self.v0 + D * self.beta * y], axis=1)

        Ja = np.zeros((N, 2, 7))
        Ja[:, 0, 0] = D * x          # du/dalpha
        Ja[:, 1, 1] = D * y          # dv/dbeta
        Ja[:, 0, 2] = D * y          # du/dgamma
        Ja[:, 0, 3] = 1.0            # du/du0
        Ja[:, 1, 4] = 1.0            # dv/dv0
        Ja[:, 0, 5] = q * r2         # du/dk1
        Ja[:, 1, 5] = self.beta * y * r2
        Ja[:, 0, 6] = q * r2 * r2    # du/dk2
        Ja[:, 1, 6] = self.beta * y * r2 * r2

        # d(u, v)/d(x, y)
        Jxy = np.empty((N, 2, 2))
        Jxy[:, 0, 0] = D * self.alpha + q * g * x
        Jxy[:, 0, 1] = D * self.gamma + q * g * y
        Jxy[:, 1, 0] = self.beta * y * g * x
        Jxy[:, 1, 1] = D * self.beta + self.beta * y * g * y
        # d(x, y)/dP
        JP = np.zeros((N, 2, 3))
        JP[:, 0, 0] = iz
        JP[:, 0, 2] = -x * iz
        JP[:, 1, 1] = iz
        JP[:, 1, 2] = -y * iz
        Jt = np.einsum("nij,njk->nik", Jxy, JP)
        # dP/dw = -[R M]x   (porque exp([w]x) R M ~ R M + w x R M)
        dPdw = np.zeros((N, 3, 3))
        dPdw[:, 0, 1] = RM[:, 2]
        dPdw[:, 0, 2] = -RM[:, 1]
        dPdw[:, 1, 0] = -RM[:, 2]
        dPdw[:, 1, 2] = RM[:, 0]
        dPdw[:, 2, 0] = RM[:, 1]
        dPdw[:, 2, 1] = -RM[:, 0]
        Jw = np.einsum("nij,njk->nik", Jt, dPdw)
        return m, Ja, Jw, Jt
