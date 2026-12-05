"""Calibración de la cámara de ojo de pez y pose del tablero con la cámara fija.

:func:`calibrar` estima ``fx, fy, cx, cy, k1..k4`` y la pose de cada foto
minimizando el error de reproyección

    F = sum_i sum_j || m_ij - proyectar(K, k, R_i, t_i; M_j) ||^2

por Levenberg–Marquardt (``cv2.fisheye.calibrate``). Con ruido de detección
gaussiano, independiente e isótropo, ese mínimo es el estimador de máxima
verosimilitud. Alrededor añade lo que la función de OpenCV no hace sola: descarta
las fotos con error atípico y las que dejan el problema mal condicionado, y vuelve
a ajustar.

:func:`estimar_pose` resuelve el mismo problema con la cámara fija y solo la pose
libre (seis incógnitas): es lo que se usa para medir el error en fotos que la
calibración no vio y para ubicar el plano de trabajo.
"""

from __future__ import annotations

import json
import re
import datetime as _dt
from dataclasses import dataclass, field

import numpy as np

from .camara import CamaraOjoDePez, FORMATO

__all__ = ["Calibracion", "calibrar", "estimar_pose", "rodrigues", "rotacion"]


def rotacion(rvec) -> np.ndarray:
    """Vector de rotación (eje por ángulo, rad) -> matriz de rotación."""
    import cv2
    return cv2.Rodrigues(np.asarray(rvec, float).reshape(3, 1))[0]


def rodrigues(R) -> np.ndarray:
    """Matriz de rotación -> vector de rotación (eje por ángulo, rad)."""
    import cv2
    return cv2.Rodrigues(np.asarray(R, float))[0].ravel()


def _rms(r: np.ndarray) -> float:
    r = np.asarray(r, float).reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum(r * r, axis=1)))) if len(r) else float("nan")


def _bandera(nombre: str) -> int:
    """Constante de ``cv2.fisheye``: en OpenCV 4 está en ``cv2.fisheye``; en OpenCV 5, en ``cv2``."""
    import cv2
    return int(getattr(cv2.fisheye, nombre, getattr(cv2, nombre)))


def _formas(M_lista, m_lista):
    # forma (1, n, 3) y (1, n, 2): la única que aceptan a la vez OpenCV 4 y OpenCV 5 en cv2.fisheye
    obj = [np.c_[M, np.zeros(len(M))].astype(np.float64).reshape(1, -1, 3) for M in M_lista]
    img = [np.asarray(m, np.float64).reshape(1, -1, 2) for m in m_lista]
    return obj, img


def _ajuste_opencv(M_lista, m_lista, ancho, alto):
    import cv2

    obj, img = _formas(M_lista, m_lista)
    banderas = _bandera("CALIB_RECOMPUTE_EXTRINSIC") | _bandera("CALIB_FIX_SKEW")
    criterio = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 200, 1e-12)
    _, K, D, rv, tv = cv2.fisheye.calibrate(obj, img, (ancho, alto), np.eye(3), np.zeros(4),
                                            flags=banderas, criteria=criterio)
    cam = CamaraOjoDePez(K[0, 0], K[1, 1], K[0, 2], K[1, 2], tuple(np.ravel(D)[:4]), ancho, alto)
    poses = [(rotacion(r), np.ravel(t).astype(float)) for r, t in zip(rv, tv)]
    return cam, poses


def _vista_mal_condicionada(M_lista, m_lista, ancho, alto):
    """Índice de la foto que hace fallar a ``cv2.fisheye.calibrate`` con ``CALIB_CHECK_COND``, o None."""
    import cv2

    obj, img = _formas(M_lista, m_lista)
    banderas = _bandera("CALIB_RECOMPUTE_EXTRINSIC") | _bandera("CALIB_FIX_SKEW") | _bandera("CALIB_CHECK_COND")
    try:
        cv2.fisheye.calibrate(obj, img, (ancho, alto), np.eye(3), np.zeros(4), flags=banderas,
                              criteria=(cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-10))
    except cv2.error as e:
        g = re.search(r"input array (\d+)", str(e))
        if g:
            return int(g.group(1))
        return int(np.argmin([len(M) for M in M_lista]))   # sin índice en el mensaje: la de menos esquinas
    return None


@dataclass
class Calibracion:
    """Resultado de :func:`calibrar`.

    * ``camara``: la :class:`CamaraOjoDePez` estimada.
    * ``poses``: ``(R_i, t_i)`` del tablero en cada foto usada (t en mm).
    * ``usadas``: índices, en la lista de entrada, de las fotos usadas.
    * ``rms``: error de reproyección RMS por esquina (px) en las fotos usadas.
    * ``rms_por_foto``: el mismo error, foto por foto (en el orden de ``usadas``).
    * ``n_esquinas``: total de esquinas usadas.
    * ``avisos``: fotos descartadas y otras advertencias.
    """

    camara: CamaraOjoDePez
    poses: list
    usadas: list
    rms: float
    rms_por_foto: list
    n_esquinas: int
    avisos: list = field(default_factory=list)

    def a_dict(self, nombres=None) -> dict:
        nombres = nombres or [str(i) for i in range(max(self.usadas, default=-1) + 1)]
        return dict(
            camara=self.camara.a_dict(),
            rms_px=self.rms,
            n_esquinas=self.n_esquinas,
            campos_de_vision_grados=self.camara.campos_de_vision(),
            fotos=[dict(foto=nombres[i], rms_px=float(r), rvec=rodrigues(R).tolist(), t_mm=np.asarray(t).tolist())
                   for i, r, (R, t) in zip(self.usadas, self.rms_por_foto, self.poses)],
            avisos=list(self.avisos),
        )

    def guardar(self, ruta: str, nombres=None, **extra) -> None:
        d = dict(formato=FORMATO, fecha=_dt.datetime.now().isoformat(timespec="seconds"))
        d.update(self.a_dict(nombres))
        d.update(extra)
        with open(ruta, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=2, ensure_ascii=False)


def calibrar(M_lista, m_lista, ancho: int, alto: int, *, rechazar_fotos: bool = True,
             factor_rechazo: float = 3.0, minimo: int = 3) -> Calibracion:
    """Calibra la cámara con las esquinas de varias fotos del tablero.

    ``M_lista`` y ``m_lista`` dan, por cada foto, las coordenadas de las esquinas
    en el tablero (mm, (n, 2)) y en la imagen (px, (n, 2)).

    * Si ``cv2.fisheye.calibrate`` falla porque una foto deja el sistema mal
      condicionado (por ejemplo, muy pocas esquinas o casi de frente y lejos),
      esa foto se identifica, se descarta y se vuelve a ajustar.
    * Con ``rechazar_fotos``, las fotos cuyo RMS supera ``factor_rechazo`` veces la
      mediana (y 1 px) se descartan y se vuelve a ajustar: suelen ser esquinas mal
      detectadas (tablero movido o reflejos).
    """
    M_lista = [np.asarray(M, float) for M in M_lista]
    m_lista = [np.asarray(m, float) for m in m_lista]
    if len(M_lista) != len(m_lista):
        raise ValueError("M_lista y m_lista deben tener la misma longitud")
    for i, (M, m) in enumerate(zip(M_lista, m_lista)):
        if M.ndim != 2 or M.shape[1] != 2 or m.shape != M.shape or len(M) < 4:
            raise ValueError(f"foto {i}: se esperaban al menos 4 esquinas en arreglos (n, 2) del mismo tamaño")
    usadas = list(range(len(M_lista)))
    avisos = []
    cam = poses = None
    for _ in range(10):
        if len(usadas) < minimo:
            raise ValueError(f"quedan menos de {minimo} fotos utilizables")
        Ms, ms = [M_lista[i] for i in usadas], [m_lista[i] for i in usadas]
        try:
            cam, poses = _ajuste_opencv(Ms, ms, ancho, alto)
        except Exception as e:  # noqa: BLE001  (cv2.error)
            mala = _vista_mal_condicionada(Ms, ms, ancho, alto)
            if mala is None:
                raise ValueError(f"OpenCV no pudo calibrar ({e})") from e
            avisos.append(f"se descartó la foto {usadas[mala]}: deja el problema mal condicionado")
            usadas = [v for j, v in enumerate(usadas) if j != mala]
            cam = None
            continue
        rms_i = [_rms(cam.proyectar(R, t, M_lista[i]) - m_lista[i]) for i, (R, t) in zip(usadas, poses)]
        if not rechazar_fotos:
            break
        umbral = max(factor_rechazo * float(np.median(rms_i)), 1.0)
        malas = [usadas[j] for j in np.flatnonzero(np.array(rms_i) > umbral)]
        if not malas or len(usadas) - len(malas) < minimo:
            break
        avisos.append(f"se descartaron las fotos {malas} por error de reproyección alto (> {umbral:.2f} px)")
        usadas = [v for v in usadas if v not in malas]
    if cam is None:
        raise ValueError("OpenCV no pudo calibrar tras descartar varias fotos")
    r = np.concatenate([cam.proyectar(R, t, M_lista[i]) - m_lista[i] for i, (R, t) in zip(usadas, poses)])
    if not np.all(np.isfinite(r)):
        avisos.append("hay proyecciones no finitas: el ajuste no es fiable")
    return Calibracion(cam, poses, usadas, _rms(r), rms_i, int(len(r)), avisos)


def estimar_pose(camara: CamaraOjoDePez, M: np.ndarray, m: np.ndarray, max_iter: int = 50):
    """Pose ``(R, t)`` del tablero en una foto, con la cámara fija. Devuelve ``(R, t, rms_px)``.

    1. Se quita la distorsión de las esquinas y se resuelve la pose de una cámara
       estenopeica ideal (``cv2.solvePnP`` con el método IPPE, para objetos planos).
    2. Se refina minimizando el error de reproyección en píxeles con
       Levenberg–Marquardt sobre seis incógnitas: una rotación pequeña ``w``
       aplicada como ``R <- rotacion(w) R`` y la traslación ``t``.
    """
    import cv2

    M = np.asarray(M, dtype=float)
    m = np.asarray(m, dtype=float)
    xy = camara.pixeles_a_normalizadas(m)
    ok = np.all(np.isfinite(xy), axis=1)
    if ok.sum() < 4:
        raise ValueError("menos de 4 esquinas quedan dentro de la zona válida del modelo")
    obj = np.c_[M[ok], np.zeros(ok.sum())].astype(np.float64)
    ima = xy[ok].astype(np.float64).reshape(-1, 1, 2)
    exito, rv, tv = cv2.solvePnP(obj, ima, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
    if not exito:
        exito, rv, tv = cv2.solvePnP(obj, ima, np.eye(3), None)
    R, t = rotacion(rv), np.ravel(tv).astype(float)

    def residuos(R, t):
        return (camara.proyectar(R, t, M) - m).ravel()

    r = residuos(R, t)
    costo, lam, h = float(r @ r), 1e-3, 1e-6
    for _ in range(max_iter):
        J = np.empty((r.size, 6))
        for k in range(3):
            d = np.zeros(3)
            d[k] = h
            J[:, k] = (residuos(rotacion(d) @ R, t) - residuos(rotacion(-d) @ R, t)) / (2 * h)
            dt = np.zeros(3)
            dt[k] = h * max(1.0, np.linalg.norm(t))
            J[:, 3 + k] = (residuos(R, t + dt) - residuos(R, t - dt)) / (2 * dt[k])
        g, H = J.T @ r, J.T @ J
        mejoro, cambio = False, 0.0
        for _ in range(10):
            paso = -np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-12), g)
            Rn, tn = rotacion(paso[:3]) @ R, t + paso[3:]
            rn = residuos(Rn, tn)
            cn = float(rn @ rn)
            if np.isfinite(cn) and cn < costo:
                cambio = costo - cn
                R, t, r, costo, lam, mejoro = Rn, tn, rn, cn, max(lam / 10, 1e-9), True
                break
            lam *= 10
        if not mejoro or cambio < 1e-12 * max(costo, 1e-12):
            break
    return R, t, _rms(r)
