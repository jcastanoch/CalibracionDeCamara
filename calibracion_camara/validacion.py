"""Pruebas para saber si una calibración mide bien, con fotos que no se usaron para calibrarla.

El error de reproyección de la calibración se calcula sobre las mismas fotos con
las que se ajustaron los parámetros: es una nota de «tarea», no de examen. Puede
salir pequeño y aun así medir mal (tablero impreso a otra escala, fotos que no
cubrieron la zona donde se mide, modelo de lente que extrapola mal). Aquí están
las dos notas de «examen»:

1. **Reproyección en vistas retenidas** (:func:`reproyeccion_retenida`). Se
   apartan algunas fotos antes de calibrar. Con la cámara ya calibrada y fija, se
   estima solo la pose del tablero en cada una (seis incógnitas) y se mide cuánto
   se separan las esquinas predichas de las detectadas. Si el modelo de lente es
   bueno, este error es casi igual al de calibración; si sobreajusta o extrapola
   mal, crece.

2. **Longitud conocida sobre el plano de medida** (:func:`errores_longitud`,
   :func:`errores_longitudes_csv`). Una foto del tablero apoyado sobre el plano
   donde se va a medir fija la pose de ese plano (:class:`PlanoReferencia`).
   Luego, en otras fotos con el tablero movido sobre el mismo plano (o con una
   regla o un calibrador apoyado allí), cada píxel se lleva a milímetros sobre el
   plano y se comparan las distancias medidas con las reales. La pose del plano
   sale de una foto y las longitudes de otras, así que la prueba no se califica a
   sí misma. Es la prueba que más se parece al uso real.

Con cada error ``e = L_medida - L_real`` se resumen: el sesgo (promedio de ``e``),
la desviación estándar, el máximo de ``|e|``, el error relativo y cómo cambia
según la zona de la imagen (centro, medio, orilla).
"""

from __future__ import annotations

import csv

import numpy as np

from .plano import PlanoReferencia

__all__ = [
    "reproyeccion_retenida",
    "pares_de_esquinas",
    "errores_longitud",
    "leer_longitudes_csv",
    "errores_longitudes_csv",
    "zona_imagen",
    "resumir",
]

ZONAS = ("centro", "medio", "orilla")


def zona_imagen(uv: np.ndarray, ancho: int, alto: int) -> np.ndarray:
    """Zona de cada píxel según su distancia al centro, en fracción de la media diagonal.

    ``centro``: menos de 1/3; ``medio``: de 1/3 a 2/3; ``orilla``: más de 2/3.
    """
    uv = np.asarray(uv, float).reshape(-1, 2)
    c = np.array([(ancho - 1) / 2.0, (alto - 1) / 2.0])
    f = np.linalg.norm(uv - c, axis=1) / np.linalg.norm(c)
    return np.where(f < 1 / 3, "centro", np.where(f < 2 / 3, "medio", "orilla"))


def reproyeccion_retenida(camara, M_lista, m_lista):
    """RMS de reproyección (px) de cada vista retenida, con la cámara fija y solo la pose libre.

    Devuelve ``(rms_por_vista, residuos)``: la lista de RMS y, concatenados, los
    vectores de error ``(du, dv)`` de todas las esquinas, junto con su zona.
    """
    from .modelos_lente import estimar_pose_modelo

    rms, res, zonas = [], [], []
    for M, m in zip(M_lista, m_lista):
        try:
            R, t, r = estimar_pose_modelo(camara, M, m)
        except ValueError:
            rms.append(float("nan"))
            continue
        d = camara.proyectar(R, t, M) - m
        rms.append(r)
        res.append(d)
        zonas.append(zona_imagen(m, camara.ancho, camara.alto))
    if res:
        return rms, np.concatenate(res), np.concatenate(zonas)
    return rms, np.zeros((0, 2)), np.zeros(0, dtype=str)


def pares_de_esquinas(M: np.ndarray, min_sep_mm: float, max_pares: int | None = 400, rng=None):
    """Pares ``(i, j)`` de esquinas del tablero separadas al menos ``min_sep_mm``.

    Si hay más de ``max_pares``, se toma una muestra fija (semilla 0) para que
    una foto con muchas esquinas no pese más que las demás.
    """
    M = np.asarray(M, float)
    i, j = np.triu_indices(len(M), k=1)
    d = np.linalg.norm(M[i] - M[j], axis=1)
    sel = d >= min_sep_mm
    i, j = i[sel], j[sel]
    if max_pares is not None and len(i) > max_pares:
        rng = rng or np.random.default_rng(0)
        k = np.sort(rng.choice(len(i), max_pares, replace=False))
        i, j = i[k], j[k]
    return i, j


def errores_longitud(camara, plano: PlanoReferencia, M: np.ndarray, m: np.ndarray,
                     min_sep_mm: float, max_pares: int | None = 400) -> dict:
    """Longitudes entre esquinas de un tablero apoyado sobre el plano de medida.

    Cada esquina detectada (px) se lleva al plano (mm) con la cámara y el plano;
    la distancia entre dos de ellas se compara con la real, que se conoce por la
    geometría del tablero. No importa dónde ni cómo esté girado el tablero sobre
    el plano: las distancias no cambian con un movimiento rígido.

    Devuelve un diccionario con ``real``, ``medida`` (mm) y ``uv_medio`` (px, el
    punto medio en la imagen de cada par).
    """
    M = np.asarray(M, float)
    m = np.asarray(m, float)
    XY = plano.imagen_a_plano(camara, m)
    i, j = pares_de_esquinas(M, min_sep_mm, max_pares)
    real = np.linalg.norm(M[i] - M[j], axis=1)
    medida = np.linalg.norm(XY[i] - XY[j], axis=1)
    return dict(real=real, medida=medida, uv_medio=(m[i] + m[j]) / 2.0)


def leer_longitudes_csv(ruta: str) -> list[dict]:
    """Lee un CSV de longitudes medidas a mano.

    Columnas (con encabezado): ``imagen,u1,v1,u2,v2,mm``. Cada fila es un objeto
    de longitud conocida apoyado sobre el plano de medida (una regla, el
    calibrador abierto, el ancho real de un cordón medido con calibrador): los
    píxeles de sus dos extremos en la foto y su longitud real en mm. La columna
    ``imagen`` es solo informativa. Se aceptan ``;`` o ``,`` como separador.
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


def errores_longitudes_csv(camara, plano: PlanoReferencia, filas: list[dict]) -> dict:
    """Como :func:`errores_longitud`, para las longitudes de :func:`leer_longitudes_csv`."""
    p1 = np.array([f["p1"] for f in filas], float).reshape(-1, 2)
    p2 = np.array([f["p2"] for f in filas], float).reshape(-1, 2)
    X1, X2 = plano.imagen_a_plano(camara, p1), plano.imagen_a_plano(camara, p2)
    return dict(real=np.array([f["mm"] for f in filas], float),
                medida=np.linalg.norm(X1 - X2, axis=1), uv_medio=(p1 + p2) / 2.0,
                imagen=[f["imagen"] for f in filas])


def resumir(real: np.ndarray, medida: np.ndarray, zonas=None) -> dict:
    """Resumen de los errores ``e = medida - real`` (mm).

    * ``n``: número de longitudes (las no finitas se cuentan aparte en ``n_invalidas``).
    * ``sesgo_mm``: promedio de ``e``. Distinto de cero: mide sistemáticamente de más
      o de menos (típico de un lado de casilla mal medido).
    * ``desv_mm``: desviación estándar de ``e`` (la precisión).
    * ``max_abs_mm``: el peor caso.
    * ``rel_pct``: promedio de ``|e| / real``, en porcentaje.
    * ``por_zona``: ``sesgo_mm``, ``desv_mm`` y ``n`` en el centro, el medio y la
      orilla de la imagen. Si el error crece hacia la orilla, la distorsión quedó
      mal modelada allí.
    """
    real = np.asarray(real, float)
    medida = np.asarray(medida, float)
    e = medida - real
    ok = np.isfinite(e)
    out = dict(n=int(ok.sum()), n_invalidas=int((~ok).sum()))
    if ok.sum() == 0:
        out.update(sesgo_mm=float("nan"), desv_mm=float("nan"), max_abs_mm=float("nan"), rel_pct=float("nan"),
                   por_zona={})
        return out
    eo = e[ok]
    out.update(sesgo_mm=float(eo.mean()), desv_mm=float(eo.std(ddof=1)) if len(eo) > 1 else 0.0,
               max_abs_mm=float(np.abs(eo).max()), rel_pct=float(100 * np.mean(np.abs(eo) / real[ok])))
    if zonas is not None:
        zonas = np.asarray(zonas)
        pz = {}
        for z in ZONAS:
            s = ok & (zonas == z)
            if s.sum():
                pz[z] = dict(n=int(s.sum()), sesgo_mm=float(e[s].mean()),
                             desv_mm=float(e[s].std(ddof=1)) if s.sum() > 1 else 0.0)
        out["por_zona"] = pz
    return out
