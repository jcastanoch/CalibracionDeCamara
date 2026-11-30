"""Tres modelos de lente para la misma calibración: estándar, racional y ojo de pez.

El tablero solo aporta parejas de datos: la posición de cada esquina sobre el
tablero (mm) y su posición en la imagen (px). Qué modelo de lente se ajusta a
esas parejas es una decisión del programa, no del tablero. Este módulo ajusta
tres modelos, los mismos de OpenCV, con las mismas fotos.

En los tres, un punto ``P = (P1, P2, P3)`` dado en el sistema de la cámara
(``P3 > 0``, delante de ella) se lleva primero a coordenadas normalizadas
ideales ``(x, y) = (P1/P3, P2/P3)``, que son las de una cámara estenopeica
(«pinhole») sin lente; ``r^2 = x^2 + y^2``. Luego el lente las desplaza a
``(x_d, y_d)``, y al final se pasa a píxeles con ``u = fx x_d + cx``,
``v = fy y_d + cy``.

1. **Estándar** (Brown-Conrady; ``cv2.calibrateCamera`` sin opciones), 5 coeficientes
   ``(k1, k2, p1, p2, k3)``::

       radial = 1 + k1 r^2 + k2 r^4 + k3 r^6
       x_d = x radial + 2 p1 x y + p2 (r^2 + 2 x^2)
       y_d = y radial + p1 (r^2 + 2 y^2) + 2 p2 x y

   ``k1, k2, k3`` son la distorsión radial (el «barril» de un gran angular) y
   ``p1, p2`` la tangencial (lente un poco inclinado respecto al sensor).

2. **Racional** (``cv2.CALIB_RATIONAL_MODEL``), 8 coeficientes ``(k1, k2, p1, p2, k3, k4, k5, k6)``.
   Igual que el estándar, pero el factor radial es un cociente::

       radial = (1 + k1 r^2 + k2 r^4 + k3 r^6) / (1 + k4 r^2 + k5 r^4 + k6 r^6)

   El denominador le permite seguir distorsiones fuertes hacia las orillas sin
   crecer sin control como un polinomio.

3. **Ojo de pez** (Kannala-Brandt; ``cv2.fisheye``), 4 coeficientes ``(k1, k2, k3, k4)``.
   No usa la distancia ``r`` sino el ángulo ``theta = arctan r`` entre el rayo y
   el eje óptico::

       theta_d = theta (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8)
       (x_d, y_d) = (theta_d / r) (x, y)

   Sirve aunque los rayos lleguen cerca de 90 grados del eje, donde ``r`` se
   dispara.

La proyección y su inversa (quitar la distorsión) están escritas aquí con NumPy,
para que den lo mismo con cualquier versión de OpenCV; OpenCV solo se usa para el
ajuste (``cv2.calibrateCamera`` y ``cv2.fisheye.calibrate``). La clase
:class:`CamaraLente` tiene la misma interfaz que :class:`calibracion_camara.Camara`
(``A``, ``proyectar``, ``pixeles_a_normalizadas``...), así que sirve tal cual con
:class:`calibracion_camara.PlanoReferencia` para medir en milímetros sobre un plano.
"""

from __future__ import annotations

import json
import datetime as _dt
from dataclasses import dataclass, field

import numpy as np

from .modelo_camara import Camara, exp_so3, log_so3

__all__ = [
    "MODELOS",
    "CamaraLente",
    "ResultadoModelo",
    "calibrar_modelo",
    "estimar_pose_modelo",
    "cargar_modelo",
]

#: nombre -> (número de coeficientes de distorsión, descripción corta)
MODELOS = {
    "estandar": (5, "estándar (Brown-Conrady): k1, k2, p1, p2, k3"),
    "racional": (8, "racional: k1, k2, p1, p2, k3, k4, k5, k6"),
    "ojo_de_pez": (4, "ojo de pez (Kannala-Brandt): k1, k2, k3, k4"),
    "p1": (2, "Zhang (P1) de este paquete: k1, k2"),
}


# ---------------------------------------------------------------------------
# La cámara
# ---------------------------------------------------------------------------

@dataclass
class CamaraLente:
    """Cámara con uno de los modelos de lente ``estandar``, ``racional`` u ``ojo_de_pez``.

    * ``fx``, ``fy``: distancia focal en píxeles de los ejes u y v.
    * ``cx``, ``cy``: punto principal (px).
    * ``dist``: coeficientes de distorsión, en el orden de OpenCV para cada modelo.
    * ``ancho``, ``alto``: tamaño de la imagen para la que valen (px).
    """

    modelo: str
    fx: float
    fy: float
    cx: float
    cy: float
    dist: tuple = ()
    ancho: int = 0
    alto: int = 0

    def __post_init__(self):
        if self.modelo not in ("estandar", "racional", "ojo_de_pez"):
            raise ValueError(f"modelo desconocido: {self.modelo!r}")
        n = MODELOS[self.modelo][0]
        d = [float(x) for x in np.asarray(self.dist, dtype=float).ravel()]
        if len(d) > n:
            if any(abs(x) > 0 for x in d[n:]):
                raise ValueError(f"el modelo {self.modelo} tiene {n} coeficientes; se dieron {len(d)}")
            d = d[:n]
        self.dist = tuple(d + [0.0] * (n - len(d)))

    # -- misma interfaz que Camara -----------------------------------------
    @property
    def A(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    K = A

    @property
    def alpha(self) -> float:
        return self.fx

    @property
    def beta(self) -> float:
        return self.fy

    @property
    def u0(self) -> float:
        return self.cx

    @property
    def v0(self) -> float:
        return self.cy

    gamma = 0.0

    @property
    def vector(self) -> np.ndarray:
        return np.r_[self.fx, self.fy, self.cx, self.cy, self.dist]

    @property
    def n_parametros(self) -> int:
        """Parámetros internos libres: 4 de la matriz ``A`` más los de distorsión."""
        return 4 + len(self.dist)

    # -- el lente -----------------------------------------------------------
    def distorsionar(self, xy: np.ndarray) -> np.ndarray:
        """Coordenadas normalizadas ideales ``(x, y)`` -> desplazadas por el lente ``(x_d, y_d)``."""
        xy = np.asarray(xy, dtype=float)
        x, y = xy[..., 0], xy[..., 1]
        r2 = x * x + y * y
        if self.modelo == "ojo_de_pez":
            k1, k2, k3, k4 = self.dist
            r = np.sqrt(r2)
            th = np.arctan(r)
            t2 = th * th
            thd = th * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
            esc = np.where(r > 1e-12, thd / np.where(r > 1e-12, r, 1.0), 1.0)
            return xy * esc[..., None]
        k1, k2, p1, p2, k3 = self.dist[:5]
        num = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
        if self.modelo == "racional":
            k4, k5, k6 = self.dist[5:8]
            den = 1.0 + r2 * (k4 + r2 * (k5 + r2 * k6))
        else:
            den = 1.0
        rad = num / den
        xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        return np.stack([xd, yd], axis=-1)

    def quitar_distorsion(self, xy_d: np.ndarray, iteraciones: int = 40) -> np.ndarray:
        """Inversa de :meth:`distorsionar`: ``(x_d, y_d)`` -> ``(x, y)``.

        * Ojo de pez: la distorsión es radial, así que basta resolver la ecuación
          escalar ``theta (1 + k1 theta^2 + ...) = theta_d`` por el método de Newton
          y tomar ``r = tan(theta)``.
        * Estándar y racional: el método de Newton en dos variables, con la matriz
          jacobiana calculada por diferencias centrales.

        Fuera de la zona donde el modelo es invertible (lejos de los datos de la
        calibración) el resultado no tiene sentido; esos puntos quedan como ``nan``.
        """
        xy_d = np.asarray(xy_d, dtype=float)
        forma = xy_d.shape
        q = xy_d.reshape(-1, 2)
        if self.modelo == "ojo_de_pez":
            k1, k2, k3, k4 = self.dist
            thd = np.sqrt(np.sum(q * q, axis=1))
            th = thd.copy()
            for _ in range(iteraciones):
                t2 = th * th
                f = th * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) - thd
                df = 1.0 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4)))
                paso = f / np.where(np.abs(df) < 1e-12, 1e-12, df)
                th = np.clip(th - paso, 0.0, np.pi / 2 - 1e-6)
                if np.max(np.abs(paso)) < 1e-14:
                    break
            t2 = th * th
            res_ = th * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) - thd
            esc = np.where(thd > 1e-12, np.tan(th) / np.where(thd > 1e-12, thd, 1.0), 1.0)
            out = q * esc[:, None]
            out[np.abs(res_) > 1e-8] = np.nan
            return out.reshape(forma)
        if not any(self.dist):
            return xy_d.copy()
        xy = q.copy()
        h = 1e-7
        for _ in range(iteraciones):
            f = self.distorsionar(xy) - q
            jx = (self.distorsionar(xy + [h, 0.0]) - self.distorsionar(xy - [h, 0.0])) / (2 * h)
            jy = (self.distorsionar(xy + [0.0, h]) - self.distorsionar(xy - [0.0, h])) / (2 * h)
            a, b, c, d = jx[:, 0], jy[:, 0], jx[:, 1], jy[:, 1]
            det = a * d - b * c
            det = np.where(np.abs(det) < 1e-12, 1e-12, det)
            dx = (d * f[:, 0] - b * f[:, 1]) / det
            dy = (-c * f[:, 0] + a * f[:, 1]) / det
            xy = xy - np.stack([dx, dy], axis=1)
            if np.nanmax(np.abs(np.r_[dx, dy])) < 1e-14:
                break
        malo = ~np.all(np.isfinite(xy), axis=1) | (np.linalg.norm(self.distorsionar(xy) - q, axis=1) > 1e-8)
        xy[malo] = np.nan
        return xy.reshape(forma)

    # -- proyección ---------------------------------------------------------
    def normalizadas_a_pixeles(self, xy_d: np.ndarray) -> np.ndarray:
        xy_d = np.asarray(xy_d, dtype=float)
        return np.stack([self.cx + self.fx * xy_d[..., 0], self.cy + self.fy * xy_d[..., 1]], axis=-1)

    def proyectar_camara(self, P: np.ndarray) -> np.ndarray:
        """Proyecta puntos ``P`` (N, 3) dados en el sistema de la cámara. Exige ``P3 > 0``."""
        P = np.asarray(P, dtype=float)
        return self.normalizadas_a_pixeles(self.distorsionar(P[..., :2] / P[..., 2:3]))

    def proyectar(self, R: np.ndarray, t: np.ndarray, M: np.ndarray) -> np.ndarray:
        """Proyecta puntos del mundo ``M``: (N, 2) en el plano Z = 0, o (N, 3)."""
        M = np.asarray(M, dtype=float)
        R = np.asarray(R, dtype=float)
        t = np.asarray(t, dtype=float).ravel()
        P = M[..., 0:1] * R[:, 0] + M[..., 1:2] * R[:, 1] + t if M.shape[-1] == 2 else M @ R.T + t
        return self.proyectar_camara(P)

    def pixeles_a_normalizadas(self, uv: np.ndarray, quitar_distorsion: bool = True) -> np.ndarray:
        """Píxeles -> coordenadas normalizadas (ideales si ``quitar_distorsion``)."""
        uv = np.asarray(uv, dtype=float)
        xy = np.stack([(uv[..., 0] - self.cx) / self.fx, (uv[..., 1] - self.cy) / self.fy], axis=-1)
        return self.quitar_distorsion(xy) if quitar_distorsion else xy

    # -- archivo ------------------------------------------------------------
    def a_dict(self) -> dict:
        return dict(modelo=self.modelo, fx=self.fx, fy=self.fy, cx=self.cx, cy=self.cy,
                    dist=list(self.dist), ancho=int(self.ancho), alto=int(self.alto))

    @classmethod
    def desde_dict(cls, d: dict) -> "CamaraLente":
        return cls(d["modelo"], float(d["fx"]), float(d["fy"]), float(d["cx"]), float(d["cy"]),
                   tuple(d.get("dist", ())), int(d.get("ancho", 0)), int(d.get("alto", 0)))

    def escalada(self, sx: float, sy: float | None = None) -> "CamaraLente":
        """Cámara equivalente para la misma imagen reescalada por ``(sx, sy)``."""
        sy = sx if sy is None else sy
        return CamaraLente(self.modelo, self.fx * sx, self.fy * sy, self.cx * sx, self.cy * sy, self.dist,
                           int(round(self.ancho * sx)), int(round(self.alto * sy)))


def cargar_modelo(ruta: str):
    """Lee la cámara de un archivo de calibración: :class:`CamaraLente` o :class:`Camara` (P1)."""
    with open(ruta, encoding="utf-8") as f:
        d = json.load(f)
    c = d.get("camara", d)
    if c.get("modelo") in ("estandar", "racional", "ojo_de_pez"):
        return CamaraLente.desde_dict(c)
    return Camara.desde_dict(c)


# ---------------------------------------------------------------------------
# Pose de un tablero con la cámara ya calibrada (cualquier modelo)
# ---------------------------------------------------------------------------

def _rms(r: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum(r.reshape(-1, 2) ** 2, axis=1)))) if r.size else float("nan")


def estimar_pose_modelo(camara, M: np.ndarray, m: np.ndarray, max_iter: int = 50):
    """Pose ``(R, t)`` del plano del tablero, con la cámara (cualquier modelo) fija.

    1. Se quita la distorsión de las esquinas y se resuelve la pose de una cámara
       estenopeica ideal (``cv2.solvePnP`` con el método IPPE para objetos planos).
    2. Se refina minimizando el error de reproyección en píxeles con
       Levenberg-Marquardt sobre seis incógnitas (rotación pequeña ``w`` aplicada
       como ``exp([w]x) R`` y traslación ``t``), con jacobiano por diferencias.

    Devuelve ``(R, t, rms_px)``.
    """
    import cv2

    M = np.asarray(M, dtype=float)
    m = np.asarray(m, dtype=float)
    xy = camara.pixeles_a_normalizadas(m)
    ok = np.all(np.isfinite(xy), axis=1)
    if ok.sum() < 4:
        raise ValueError("menos de 4 esquinas quedan dentro de la zona válida del modelo")
    obj = np.c_[M[ok], np.zeros(ok.sum())].astype(np.float64)
    exito, rv, tv = cv2.solvePnP(obj, xy[ok].astype(np.float64).reshape(-1, 1, 2), np.eye(3), None,
                                 flags=cv2.SOLVEPNP_IPPE)
    if not exito:
        exito, rv, tv = cv2.solvePnP(obj, xy[ok].astype(np.float64).reshape(-1, 1, 2), np.eye(3), None)
    R, t = exp_so3(np.ravel(rv)), np.ravel(tv).astype(float)

    def residuos(R, t):
        return (camara.proyectar(R, t, M) - m).ravel()

    r = residuos(R, t)
    costo = float(r @ r)
    lam = 1e-3
    for _ in range(max_iter):
        J = np.empty((r.size, 6))
        h = 1e-6
        for k in range(3):
            d = np.zeros(3)
            d[k] = h
            J[:, k] = (residuos(exp_so3(d) @ R, t) - residuos(exp_so3(-d) @ R, t)) / (2 * h)
            dt = np.zeros(3)
            dt[k] = h * max(1.0, np.linalg.norm(t))
            J[:, 3 + k] = (residuos(R, t + dt) - residuos(R, t - dt)) / (2 * dt[k])
        g = J.T @ r
        H = J.T @ J
        mejoro = False
        for _ in range(10):
            paso = -np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-12), g)
            Rn, tn = exp_so3(paso[:3]) @ R, t + paso[3:]
            rn = residuos(Rn, tn)
            cn = float(rn @ rn)
            if np.isfinite(cn) and cn < costo:
                R, t, r, lam, mejoro = Rn, tn, rn, max(lam / 10, 1e-9), True
                cambio = costo - cn
                costo = cn
                break
            lam *= 10
        if not mejoro or cambio < 1e-12 * max(costo, 1e-12):
            break
    return R, t, _rms(r)


# ---------------------------------------------------------------------------
# Calibración con cada modelo
# ---------------------------------------------------------------------------

@dataclass
class ResultadoModelo:
    """Resultado de :func:`calibrar_modelo`.

    * ``camara``: :class:`CamaraLente` (o :class:`Camara` para ``p1``).
    * ``poses``: ``(R_i, t_i)`` de cada vista usada.
    * ``rms``: error de reproyección RMS por punto (px) en las vistas usadas para ajustar.
    * ``rms_por_imagen``: el mismo error, vista por vista.
    * ``vistas``: índices (en las listas de entrada) de las vistas usadas.
    * ``avisos``: advertencias (vistas descartadas, ajuste que falló...).
    """
    modelo: str
    camara: object
    poses: list
    rms: float
    rms_por_imagen: list
    vistas: list
    avisos: list = field(default_factory=list)

    @property
    def n_parametros(self) -> int:
        c = self.camara
        return c.n_parametros if isinstance(c, CamaraLente) else 5 + 2

    def a_dict(self) -> dict:
        return dict(
            formato="calibracion_camara.modelo_lente/1",
            fecha=_dt.datetime.now().isoformat(timespec="seconds"),
            modelo=self.modelo,
            descripcion=MODELOS[self.modelo][1],
            camara=self.camara.a_dict(),
            rms_px=self.rms,
            rms_por_imagen_px=[float(x) for x in self.rms_por_imagen],
            vistas=[int(i) for i in self.vistas],
            poses=[dict(rvec=log_so3(R).tolist(), t=np.asarray(t).tolist()) for R, t in self.poses],
            avisos=self.avisos,
        )

    def guardar(self, ruta: str, **extra) -> None:
        d = self.a_dict()
        d.update(extra)
        with open(ruta, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=2, ensure_ascii=False)


def _bandera(nombre: str) -> int:
    """Constante de OpenCV para ``cv2.fisheye``: en OpenCV 4 está en ``cv2.fisheye``, en OpenCV 5 en ``cv2``."""
    import cv2
    return int(getattr(cv2.fisheye, nombre, getattr(cv2, nombre)))


def _calibrar_opencv(modelo, M_lista, m_lista, ancho, alto):
    import cv2

    # forma (1, n, 3) y (1, n, 2): la única que aceptan a la vez OpenCV 4 y OpenCV 5 en cv2.fisheye
    obj = [np.c_[M, np.zeros(len(M))].astype(np.float64).reshape(1, -1, 3) for M in M_lista]
    img = [np.asarray(m, np.float64).reshape(1, -1, 2) for m in m_lista]
    criterio = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 200, 1e-12)
    if modelo == "ojo_de_pez":
        banderas = _bandera("CALIB_RECOMPUTE_EXTRINSIC") | _bandera("CALIB_FIX_SKEW")
        _, K, D, rv, tv = cv2.fisheye.calibrate(obj, img, (ancho, alto), np.eye(3), np.zeros(4),
                                                flags=banderas, criteria=criterio)
        dist = np.ravel(D)[:4]
    else:
        banderas = cv2.CALIB_RATIONAL_MODEL if modelo == "racional" else 0
        _, K, D, rv, tv = cv2.calibrateCamera([o.reshape(-1, 3).astype(np.float32) for o in obj],
                                              [i.reshape(-1, 2).astype(np.float32) for i in img],
                                              (ancho, alto), None, None, flags=banderas, criteria=criterio)
        dist = np.ravel(D)[:MODELOS[modelo][0]]
    cam = CamaraLente(modelo, K[0, 0], K[1, 1], K[0, 2], K[1, 2], tuple(dist), ancho, alto)
    poses = [(exp_so3(np.ravel(r)), np.ravel(t).astype(float)) for r, t in zip(rv, tv)]
    return cam, poses


def calibrar_modelo(M_lista, m_lista, ancho: int, alto: int, modelo: str, *,
                    rechazar_imagenes: bool = True, factor_rechazo: float = 3.0) -> ResultadoModelo:
    """Calibra con el modelo de lente ``modelo`` las mismas esquinas que usa :func:`calibrar`.

    ``M_lista`` y ``m_lista`` son, por cada vista, las coordenadas del tablero
    (mm, (n, 2)) y de la imagen (px, (n, 2)) de las esquinas detectadas.

    Como en :func:`calibracion_camara.calibrar`, si alguna vista tiene un error
    de reproyección mayor que ``factor_rechazo`` veces la mediana (y 1 px), se
    descarta y se vuelve a ajustar. Si el ajuste del ojo de pez falla por una
    vista mal condicionada, esa vista se identifica y se descarta.
    """
    if modelo not in MODELOS:
        raise ValueError(f"modelo desconocido: {modelo!r}; opciones: {list(MODELOS)}")
    M_lista = [np.asarray(M, float) for M in M_lista]
    m_lista = [np.asarray(m, float) for m in m_lista]
    usadas = list(range(len(M_lista)))
    avisos = []
    if modelo == "p1":
        from .calibracion import calibrar
        res = calibrar(M_lista, m_lista, ancho, alto, estimar_gamma=False,
                       rechazar_imagenes=rechazar_imagenes, factor_rechazo=factor_rechazo)
        vistas = [usadas[i] for i in res.imagenes_usadas]
        return ResultadoModelo("p1", res.camara, list(res.poses), res.rms, list(res.rms_por_imagen), vistas,
                               list(res.avisos))
    minimo = 3
    cam = None
    for _ in range(6):
        cam = None
        if len(usadas) < minimo:
            raise ValueError(f"{modelo}: quedan menos de {minimo} vistas utilizables")
        try:
            cam, poses = _calibrar_opencv(modelo, [M_lista[i] for i in usadas], [m_lista[i] for i in usadas],
                                          ancho, alto)
        except Exception as e:  # noqa: BLE001  (cv2.error y similares)
            if modelo != "ojo_de_pez":
                raise ValueError(f"{modelo}: OpenCV no pudo calibrar ({e})") from e
            mala = _vista_mal_condicionada([M_lista[i] for i in usadas], [m_lista[i] for i in usadas], ancho, alto)
            if mala is None:
                raise ValueError(f"{modelo}: OpenCV no pudo calibrar ({e})") from e
            avisos.append(f"se descartó la vista {usadas[mala]}: mal condicionada para el ojo de pez")
            usadas = [v for j, v in enumerate(usadas) if j != mala]
            continue
        rms_i = [_rms(cam.proyectar(R, t, M_lista[i]) - m_lista[i]) for i, (R, t) in zip(usadas, poses)]
        if not rechazar_imagenes:
            break
        umbral = max(factor_rechazo * float(np.median(rms_i)), 1.0)
        malas = [usadas[j] for j in np.flatnonzero(np.array(rms_i) > umbral)]
        if not malas or len(usadas) - len(malas) < minimo:
            break
        avisos.append(f"se descartaron las vistas {malas} por error de reproyección alto (> {umbral:.2f} px)")
        usadas = [v for v in usadas if v not in malas]
    if cam is None:
        raise ValueError(f"{modelo}: OpenCV no pudo calibrar tras descartar varias vistas")
    r = np.concatenate([(cam.proyectar(R, t, M_lista[i]) - m_lista[i]).ravel() for i, (R, t) in zip(usadas, poses)])
    if not np.all(np.isfinite(r)):
        avisos.append("hay proyecciones no finitas: el ajuste no es fiable")
    return ResultadoModelo(modelo, cam, poses, _rms(r), rms_i, usadas, avisos)


def _vista_mal_condicionada(M_lista, m_lista, ancho, alto):
    """Índice de la vista que hace fallar a ``cv2.fisheye.calibrate`` con ``CALIB_CHECK_COND``, o None."""
    import re
    import cv2

    # forma (1, n, 3) y (1, n, 2): la única que aceptan a la vez OpenCV 4 y OpenCV 5 en cv2.fisheye
    obj = [np.c_[M, np.zeros(len(M))].astype(np.float64).reshape(1, -1, 3) for M in M_lista]
    img = [np.asarray(m, np.float64).reshape(1, -1, 2) for m in m_lista]
    banderas = _bandera("CALIB_RECOMPUTE_EXTRINSIC") | _bandera("CALIB_FIX_SKEW") | _bandera("CALIB_CHECK_COND")
    try:
        cv2.fisheye.calibrate(obj, img, (ancho, alto), np.eye(3), np.zeros(4), flags=banderas,
                              criteria=(cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-10))
    except cv2.error as e:
        g = re.search(r"input array (\d+)", str(e))
        if g:
            return int(g.group(1))
        # sin índice en el mensaje: la vista con menos esquinas es la sospechosa
        return int(np.argmin([len(M) for M in M_lista]))
    return None
