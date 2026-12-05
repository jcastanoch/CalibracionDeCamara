"""¿Mide bien la calibración? Pruebas con datos que el ajuste no usó.

El error de reproyección de la calibración se calcula sobre las mismas fotos con
las que se ajustaron los parámetros: es una nota de «tarea», no de examen. Aquí
están los exámenes:

1. **Validación cruzada en K grupos** (:func:`validacion_cruzada`). Las fotos se
   reparten en K grupos. Por turnos, cada grupo queda fuera: se calibra con los
   demás y, con la cámara ya fija, se estima solo la pose del tablero en las fotos
   apartadas (seis incógnitas) y se mide su error de reproyección. Cada foto se
   examina una vez, siempre con una cámara que no la vio.
2. **Longitud conocida sobre el plano de trabajo** (:func:`errores_longitud`,
   :func:`errores_longitudes_csv`). Una foto del tablero sobre el plano fija su
   pose; en otras fotos sobre el mismo plano se llevan píxeles a milímetros y se
   comparan distancias medidas con las reales. Es la prueba más parecida al uso real.
"""

from __future__ import annotations

import csv

import numpy as np

from .calibracion import calibrar, estimar_pose
from .plano import PlanoTrabajo

__all__ = ["ZONAS", "zona_imagen", "cobertura", "reproyeccion_retenida", "validacion_cruzada",
           "estabilidad_mapa", "errores_longitud", "leer_longitudes_csv", "errores_longitudes_csv", "resumir"]

ZONAS = ("centro", "medio", "orilla")


def zona_imagen(uv: np.ndarray, ancho: int, alto: int) -> np.ndarray:
    """Zona de cada píxel según su distancia al centro, en fracción de la media diagonal.

    ``centro``: menos de 1/3; ``medio``: de 1/3 a 2/3; ``orilla``: más de 2/3.
    """
    uv = np.asarray(uv, float).reshape(-1, 2)
    c = np.array([(ancho - 1) / 2.0, (alto - 1) / 2.0])
    f = np.linalg.norm(uv - c, axis=1) / np.linalg.norm(c)
    return np.where(f < 1 / 3, "centro", np.where(f < 2 / 3, "medio", "orilla"))


def cobertura(m: np.ndarray, ancho: int, alto: int, nx: int = 8, ny: int = 6):
    """Fracción de las ``nx x ny`` celdas de la imagen con al menos una esquina, y la matriz de conteos."""
    H = np.zeros((ny, nx), int)
    m = np.asarray(m, float).reshape(-1, 2)
    if len(m):
        ix = np.clip((m[:, 0] / ancho * nx).astype(int), 0, nx - 1)
        iy = np.clip((m[:, 1] / alto * ny).astype(int), 0, ny - 1)
        np.add.at(H, (iy, ix), 1)
    return float(np.mean(H > 0)), H


def reproyeccion_retenida(camara, M_lista, m_lista):
    """Error de reproyección en fotos no usadas al calibrar, con la cámara fija y solo la pose libre.

    Devuelve ``(rms_por_foto, residuos, uv)``: la lista de RMS (``nan`` si la pose no
    se pudo estimar) y, concatenados, los residuos ``(du, dv)`` = predicho - detectado
    y la posición ``uv`` de cada esquina.
    """
    rms, res, uv = [], [], []
    for M, m in zip(M_lista, m_lista):
        try:
            R, t, r = estimar_pose(camara, M, m)
        except ValueError:
            rms.append(float("nan"))
            continue
        rms.append(r)
        res.append(camara.proyectar(R, t, M) - m)
        uv.append(np.asarray(m, float))
    if not res:
        return rms, np.zeros((0, 2)), np.zeros((0, 2))
    return rms, np.concatenate(res), np.concatenate(uv)


def estabilidad_mapa(cam_a, cam_b, uv: np.ndarray, peso: np.ndarray | None = None) -> np.ndarray:
    """Diferencia (px) entre los mapas píxel -> rayo de dos cámaras, salvo una homografía.

    Dos cámaras que difieren solo en ``fx, fy, cx, cy`` o en una rotación pequeña
    asignan a cada píxel rayos relacionados por una homografía ``H`` del plano
    normalizado; esa parte la absorbe la pose y no cambia las medidas. Se ajusta la
    mejor ``H`` que lleva los rayos de ``cam_a`` a los de ``cam_b`` (con los puntos de
    ``peso``, si se da) y, para cada píxel ``uv``, se devuelve la distancia en píxeles
    entre ``uv`` y la proyección con ``cam_b`` de su rayo de ``cam_a`` transformado por
    ``H``: la diferencia real en la forma de la lente. Donde alguna cámara no se puede
    invertir, ``nan``.
    """

    uv = np.asarray(uv, float).reshape(-1, 2)
    a = cam_a.pixeles_a_normalizadas(uv)
    b = cam_b.pixeles_a_normalizadas(uv)
    ok = np.all(np.isfinite(a), axis=1) & np.all(np.isfinite(b), axis=1)
    sel = ok if peso is None else ok & np.asarray(peso, bool)
    out = np.full(len(uv), np.nan)
    if sel.sum() < 8:
        return out
    # cerca de la orilla de un ojo de pez x = tan(theta) crece rápido: se pesa cada punto
    # por cos^2(theta) (dividiendo sus coordenadas homogéneas por 1 + |b|^2) para que
    # el ajuste no lo dominen las esquinas de la imagen
    w = 1.0 / (1.0 + np.sum(b[sel] ** 2, axis=1))
    A = []
    for (x, y), (xp, yp), wi in zip(a[sel], b[sel], w):
        A.append(wi * np.array([x, y, 1, 0, 0, 0, -xp * x, -xp * y, -xp]))
        A.append(wi * np.array([0, 0, 0, x, y, 1, -yp * x, -yp * y, -yp]))
    H = np.linalg.svd(np.asarray(A))[2][-1].reshape(3, 3)
    ah = np.c_[a[ok], np.ones(ok.sum())] @ H.T
    if np.any(ah[:, 2] * H[2, 2] <= 0):
        ah[:, 2] = np.where(ah[:, 2] * H[2, 2] <= 0, np.nan, ah[:, 2])
    ah = ah * np.sign(H[2, 2])
    out[ok] = np.linalg.norm(cam_b.proyectar_camara(ah) - uv[ok], axis=1)
    return out


def _malla(ancho: int, alto: int, n: int = 24) -> np.ndarray:
    us = np.linspace(0, ancho - 1, n)
    vs = np.linspace(0, alto - 1, max(2, int(round(n * alto / ancho))))
    U, V = np.meshgrid(us, vs)
    return np.c_[U.ravel(), V.ravel()]


def _resumen(v: np.ndarray):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return None if not len(v) else dict(mediana=float(np.median(v)), p95=float(np.percentile(v, 95)),
                                        maximo=float(v.max()))


def validacion_cruzada(M_lista, m_lista, ancho: int, alto: int, grupos: int = 5, camara_total=None,
                       nombres=None) -> dict:
    """Validación cruzada en ``grupos`` grupos intercalados (la foto i va al grupo ``i mod K``).

    Devuelve un diccionario con:

    * ``rms_px``, ``mediana_px``, ``p95_px``, ``max_px``: del error de todas las
      esquinas examinadas.
    * ``rms_por_grupo_px``; ``rms_por_zona_px`` (centro, medio, orilla).
    * ``por_distancia``: en diez anillos según la distancia al centro, el RMS y el
      **sesgo radial** medio (componente del residuo hacia afuera, px). Un sesgo que
      crece hacia la orilla indica que el modelo de la lente no alcanza allí.
    * ``parametros_por_grupo`` y su media ± desviación (``parametros_media``,
      ``parametros_desv``): parámetros mal determinados varían mucho entre grupos.
    * ``estabilidad_mapa_px``: :func:`estabilidad_mapa` entre la cámara de cada grupo
      y ``camara_total`` (la de todas las fotos), el peor grupo, en las celdas de la
      imagen con esquinas y sin ellas (extrapolación).
    * ``por_foto``: grupo y RMS de cada foto examinada.
    * ``residuos``, ``uv``: los residuos y su píxel (arreglos, para gráficas).
    """
    n = len(M_lista)
    K = int(min(grupos, n))
    if K < 2:
        raise ValueError("hacen falta al menos 2 grupos")
    nombres = nombres or [str(i) for i in range(n)]
    grupo = np.arange(n) % K
    malla = _malla(ancho, alto)
    _, celdas = cobertura(np.concatenate(m_lista), ancho, alto)
    cy_ = np.clip((malla[:, 1] / alto * celdas.shape[0]).astype(int), 0, celdas.shape[0] - 1)
    cx_ = np.clip((malla[:, 0] / ancho * celdas.shape[1]).astype(int), 0, celdas.shape[1] - 1)
    con_esq = celdas[cy_, cx_] > 0

    res, uv, rms_g, pars, mapas, por_foto, fallos = [], [], [], [], [], [], []
    for k in range(K):
        ent = np.flatnonzero(grupo != k)
        ret = np.flatnonzero(grupo == k)
        try:
            ck = calibrar([M_lista[i] for i in ent], [m_lista[i] for i in ent], ancho, alto)
        except ValueError as e:
            fallos.append(f"grupo {k + 1}: {e}")
            continue
        rv, rk, uk = reproyeccion_retenida(ck.camara, [M_lista[i] for i in ret], [m_lista[i] for i in ret])
        res.append(rk)
        uv.append(uk)
        nk = np.linalg.norm(rk, axis=1)
        rms_g.append(float(np.sqrt(np.mean(nk ** 2))) if len(nk) else float("nan"))
        pars.append(ck.camara.parametros())
        por_foto += [dict(foto=nombres[i], grupo=k + 1, rms_px=float(x)) for i, x in zip(ret, rv)]
        if camara_total is not None:
            mapas.append(estabilidad_mapa(ck.camara, camara_total, malla, con_esq))
    if not res:
        raise ValueError("la validación cruzada falló en todos los grupos: " + "; ".join(fallos))
    res, uv = np.concatenate(res), np.concatenate(uv)
    norma = np.linalg.norm(res, axis=1)
    zonas = zona_imagen(uv, ancho, alto)
    c = np.array([(ancho - 1) / 2.0, (alto - 1) / 2.0])
    dc = uv - c
    rad = np.linalg.norm(dc, axis=1)
    frac = rad / np.linalg.norm(c)
    radial = np.sum(res * dc, axis=1) / np.maximum(rad, 1e-9)
    anillos = []
    for j in range(10):
        s = (frac >= j / 10) & (frac < (j + 1) / 10)
        if s.sum() >= 5:
            anillos.append(dict(desde=j / 10, hasta=(j + 1) / 10, n=int(s.sum()),
                                rms_px=float(np.sqrt(np.mean(norma[s] ** 2))),
                                sesgo_radial_px=float(np.mean(radial[s]))))
    nombres_p = list(pars[0])
    out = dict(
        grupos=K, esquinas=int(len(norma)), fallos=fallos,
        rms_px=float(np.sqrt(np.mean(norma ** 2))), mediana_px=float(np.median(norma)),
        p95_px=float(np.percentile(norma, 95)), max_px=float(norma.max()),
        rms_por_grupo_px=rms_g,
        rms_por_zona_px={z: float(np.sqrt(np.mean(norma[zonas == z] ** 2))) for z in ZONAS if np.any(zonas == z)},
        por_distancia=anillos,
        parametros_por_grupo=pars,
        parametros_media={p: float(np.mean([q[p] for q in pars])) for p in nombres_p},
        parametros_desv={p: float(np.std([q[p] for q in pars], ddof=1)) if len(pars) > 1 else 0.0
                         for p in nombres_p},
        por_foto=por_foto, residuos=res, uv=uv,
    )
    if mapas:
        D = np.stack(mapas)
        D = np.where(np.isfinite(D), D, -np.inf).max(axis=0)
        D[~np.isfinite(D)] = np.nan
        out["estabilidad_mapa_px"] = dict(con_esquinas=_resumen(D[con_esq]), sin_esquinas=_resumen(D[~con_esq]))
    return out


# ---------------------------------------------------------------------------
# Longitudes conocidas sobre el plano de trabajo
# ---------------------------------------------------------------------------

def _pares(M: np.ndarray, min_sep_mm: float, max_pares: int = 400):
    """Pares ``(i, j)`` de esquinas separadas al menos ``min_sep_mm`` (muestra fija si hay demasiados)."""
    i, j = np.triu_indices(len(M), k=1)
    sel = np.linalg.norm(M[i] - M[j], axis=1) >= min_sep_mm
    i, j = i[sel], j[sel]
    if len(i) > max_pares:
        k = np.sort(np.random.default_rng(0).choice(len(i), max_pares, replace=False))
        i, j = i[k], j[k]
    return i, j


def errores_longitud(camara, plano: PlanoTrabajo, M: np.ndarray, m: np.ndarray, min_sep_mm: float) -> dict:
    """Distancias entre esquinas de un tablero apoyado sobre el plano: medidas (mm) contra reales.

    Cada esquina (px) se lleva al plano (mm); la distancia entre dos de ellas se
    compara con la real, que da la geometría del tablero. No importa dónde ni cómo
    esté girado el tablero: las distancias no cambian con un movimiento rígido.
    """
    M = np.asarray(M, float)
    m = np.asarray(m, float)
    XY = plano.imagen_a_plano(camara, m)
    i, j = _pares(M, min_sep_mm)
    return dict(real=np.linalg.norm(M[i] - M[j], axis=1), medida=np.linalg.norm(XY[i] - XY[j], axis=1),
                uv_medio=(m[i] + m[j]) / 2.0)


def leer_longitudes_csv(ruta: str) -> list:
    """Lee longitudes medidas a mano: columnas ``imagen,u1,v1,u2,v2,mm`` (separador ``,`` o ``;``).

    Cada fila es un objeto de longitud conocida apoyado sobre el plano (una regla, el
    calibrador abierto): los píxeles de sus dos extremos en la foto y su longitud real.
    """
    with open(ruta, encoding="utf-8-sig", newline="") as f:
        texto = f.read()
    dialecto = csv.Sniffer().sniff(texto.splitlines()[0], delimiters=",;\t")
    filas = list(csv.DictReader(texto.splitlines(), dialect=dialecto))
    faltan = [c for c in ("u1", "v1", "u2", "v2", "mm") if filas and c not in filas[0]]
    if faltan:
        raise ValueError(f"{ruta}: faltan las columnas {faltan} (se esperan imagen,u1,v1,u2,v2,mm)")
    out = []
    for k, f_ in enumerate(filas, start=2):
        try:
            out.append(dict(imagen=f_.get("imagen", ""), p1=(float(f_["u1"]), float(f_["v1"])),
                            p2=(float(f_["u2"]), float(f_["v2"])), mm=float(f_["mm"])))
        except (TypeError, ValueError) as e:
            raise ValueError(f"{ruta}, línea {k}: valor no numérico ({e})") from e
    return out


def errores_longitudes_csv(camara, plano: PlanoTrabajo, filas: list) -> dict:
    """Como :func:`errores_longitud`, para las filas de :func:`leer_longitudes_csv`."""
    p1 = np.array([f["p1"] for f in filas], float).reshape(-1, 2)
    p2 = np.array([f["p2"] for f in filas], float).reshape(-1, 2)
    X1, X2 = plano.imagen_a_plano(camara, p1), plano.imagen_a_plano(camara, p2)
    return dict(real=np.array([f["mm"] for f in filas], float), medida=np.linalg.norm(X1 - X2, axis=1),
                uv_medio=(p1 + p2) / 2.0)


def resumir(real, medida, zonas=None) -> dict:
    """Resumen de los errores ``e = medida - real`` (mm).

    ``sesgo_mm`` (promedio de e: distinto de cero si se mide sistemáticamente de más o
    de menos, típico de un lado de casilla mal medido), ``desv_mm`` (la precisión),
    ``max_abs_mm``, ``rel_pct`` (promedio de |e|/real) y, con ``zonas``, lo mismo
    por zona de la imagen.
    """
    real, medida = np.asarray(real, float), np.asarray(medida, float)
    e = medida - real
    ok = np.isfinite(e)
    out = dict(n=int(ok.sum()), n_invalidas=int((~ok).sum()))
    if not ok.any():
        return dict(out, sesgo_mm=float("nan"), desv_mm=float("nan"), max_abs_mm=float("nan"), rel_pct=float("nan"))
    eo = e[ok]
    out.update(sesgo_mm=float(eo.mean()), desv_mm=float(eo.std(ddof=1)) if len(eo) > 1 else 0.0,
               max_abs_mm=float(np.abs(eo).max()), rel_pct=float(100 * np.mean(np.abs(eo) / real[ok])))
    if zonas is not None:
        zonas = np.asarray(zonas)
        out["por_zona"] = {z: dict(n=int((ok & (zonas == z)).sum()), sesgo_mm=float(e[ok & (zonas == z)].mean()),
                                   desv_mm=float(e[ok & (zonas == z)].std(ddof=1)) if (ok & (zonas == z)).sum() > 1
                                   else 0.0)
                           for z in ZONAS if (ok & (zonas == z)).any()}
    return out
