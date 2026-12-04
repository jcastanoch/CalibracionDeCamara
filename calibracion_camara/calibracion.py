"""Calibración de la cámara por el método de Zhang, como problema de optimización.

Implementa el procedimiento de la entrega 1 (sección «El procedimiento de
Zhang») y resuelve su problema (P1), la calibración por máxima verosimilitud:

    minimizar  F(theta) = sum_i sum_j || m_ij - m^(a, k, R_i, t_i; M_j) ||^2

sobre ``theta = (a, k, R_1, t_1, ..., R_n, t_n)``, con las restricciones

* (R1) ``R_i^T R_i = I``  y  (R2) ``det R_i > 0``   (cada ``R_i`` es una rotación),
* (R3) profundidad de cada punto ``>= z_min``        (el tablero está delante),
* (R4) cotas de caja de los intrínsecos ``a = (alpha, beta, gamma, u0, v0)``,
* (R5) cotas de caja de la distorsión ``k = (k1, k2)``,
* (R6) ``||t_i|| <= t_max``                           (alcance de la cámara).

Pasos (numeración de Zhang, informe MSR-TR-98-71, sección 3.4):

3. detectar las esquinas del tablero en cada fotografía       -> :func:`detectar_esquinas`
4. solución cerrada de intrínsecos y extrínsecos              -> :func:`estimar_homografia`,
                                                                 :func:`intrinsecos_forma_cerrada`,
                                                                 :func:`extrinsecos_desde_homografia`
5. distorsión radial por mínimos cuadrados lineales           -> :func:`distorsion_lineal`
6. refinamiento de todo por máxima verosimilitud (P1)         -> :func:`refinar`

La función :func:`calibrar` encadena los pasos 4 a 6 y :func:`calibrar_imagenes`
añade el paso 3.

Cómo se tratan las restricciones en el paso 6 (método de punto factible):

* (R1)-(R2): cada ``R_i`` se actualiza con ``R_i <- exp([w]x) R_i``, con ``w`` en
  R^3. El resultado es una rotación exacta, así que las dos restricciones se
  cumplen en todas las iteraciones y el número de incógnitas por imagen baja de
  12 a 6, que son los grados de libertad reales.
* (R4)-(R5): cotas de caja, por conjunto activo dentro de cada paso.
* (R3) y (R6): un paso que las viole se rechaza y se acorta.

Solo el paso 3 usa OpenCV; el resto es NumPy.
"""

from __future__ import annotations

import json
import datetime as _dt
from dataclasses import dataclass, field

import numpy as np

from .modelo_camara import Camara, exp_so3, log_so3, rotacion_mas_cercana
from .optimizacion import levenberg_marquardt, ResultadoLM

__all__ = [
    "puntos_tablero",
    "detectar_esquinas",
    "TableroCharuco",
    "detectar_charuco",
    "estimar_homografia",
    "intrinsecos_forma_cerrada",
    "intrinsecos_respaldo",
    "extrinsecos_desde_homografia",
    "distorsion_lineal",
    "Cotas",
    "refinar",
    "calibrar",
    "calibrar_imagenes",
    "estimar_pose",
    "cargar_camara",
    "inicializar",
    "ResultadoCalibracion",
]


# ---------------------------------------------------------------------------
# Paso 3: el patrón y sus esquinas
# ---------------------------------------------------------------------------

def puntos_tablero(columnas: int, filas: int, lado_mm: float) -> np.ndarray:
    """Coordenadas ``M_j = (X_j, Y_j)`` en mm de las esquinas interiores del tablero.

    ``columnas`` y ``filas`` cuentan esquinas interiores (donde se tocan cuatro
    casillas), no casillas. El orden es por filas, el mismo de OpenCV.
    """
    xs, ys = np.meshgrid(np.arange(columnas), np.arange(filas))
    return np.stack([xs.ravel(), ys.ravel()], axis=1).astype(float) * float(lado_mm)


def detectar_esquinas(imagen: np.ndarray, patron: tuple[int, int]) -> np.ndarray | None:
    """Detecta las esquinas interiores de un tablero de ajedrez con precisión subpíxel.

    ``patron = (columnas, filas)`` de esquinas interiores. Devuelve un arreglo
    (columnas*filas, 2) en píxeles o ``None`` si no encuentra el tablero completo.

    Trabaja en dos etapas para no gastar segundos en las imágenes sin tablero:

    1. **Búsqueda rápida** en una copia reducida (lado mayor de unos 960 px), con
       el detector por sectores de OpenCV (``findChessboardCornersSB``) sin
       búsqueda exhaustiva, sobre la imagen tal cual, con el contraste igualado por
       zonas (CLAHE) y suavizada (para borrar los bloques de la compresión), y por
       último con el detector clásico. Si ninguna encuentra el tablero completo, la
       imagen se descarta.
    2. **Precisión** a tamaño completo: el detector por sectores con
       ``CALIB_CB_ACCURACY`` en la versión que funcionó; si a tamaño completo no
       encuentra el tablero, se refinan con ``cornerSubPix`` las esquinas halladas
       en la copia reducida.

    Una detección equivocada no pasa inadvertida: la calibración descarta las
    imágenes cuyo error de reproyección es atípico.
    """
    import cv2

    from ._imagen import a_gris

    gris = a_gris(imagen)
    if gris.dtype != np.uint8:
        gris = cv2.normalize(gris, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    patron = (int(patron[0]), int(patron[1]))
    tiene_sb = hasattr(cv2, "findChessboardCornersSB")

    def variante(img, k):
        if k == 1:
            return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
        if k == 2:
            return cv2.GaussianBlur(img, (5, 5), 1.0)
        return img

    def sb(img, banderas):
        try:
            ok, e = cv2.findChessboardCornersSB(img, patron, flags=banderas)
        except cv2.error:
            return None
        return e.reshape(-1, 2).astype(float) if ok else None

    # 1. búsqueda rápida en una copia reducida
    f = min(1.0, 960.0 / max(gris.shape))
    peq = gris if f == 1.0 else cv2.resize(gris, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    hallado = None
    if tiene_sb:
        for k in range(3):
            e = sb(variante(peq, k), cv2.CALIB_CB_NORMALIZE_IMAGE)
            if e is not None:
                hallado = (k, e)
                break
    if hallado is None:
        ok, e = cv2.findChessboardCorners(peq, patron, flags=cv2.CALIB_CB_ADAPTIVE_THRESH |
                                          cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK)
        if not ok:
            return None
        hallado = (None, e.reshape(-1, 2).astype(float))

    # 2. precisión a tamaño completo
    k, e_peq = hallado
    if tiene_sb:
        e = sb(variante(gris, k or 0), cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_ACCURACY)
        if e is not None:
            return e
    # centro del píxel j en j: x = (x' + 0.5) / f - 0.5
    e = ((e_peq + 0.5) / f - 0.5).astype(np.float32)
    ventana = max(3, int(round(2.0 / f)) + 2)
    criterio = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3)
    e = cv2.cornerSubPix(gris, e.reshape(-1, 1, 2), (ventana, ventana), (-1, -1), criterio)
    return e.reshape(-1, 2).astype(float)


# ---------------------------------------------------------------------------
# Tablero ChArUco: sirve aunque el tablero se vea solo en parte
# ---------------------------------------------------------------------------

@dataclass
class TableroCharuco:
    """Tablero ChArUco: un tablero de ajedrez con un marcador ArUco en cada casilla blanca.

    Cada esquina interior queda identificada por los marcadores vecinos, así que
    una imagen sirve aunque parte del tablero esté tapada (por la boquilla, una
    mano o el texto de la cámara) o fuera del encuadre. ``casillas_x`` y
    ``casillas_y`` cuentan casillas, no esquinas; las esquinas interiores son
    ``(casillas_x - 1) x (casillas_y - 1)``.
    """
    casillas_x: int = 7
    casillas_y: int = 5
    lado_mm: float = 32.0
    marcador_mm: float = 24.0
    diccionario: str = "DICT_4X4_50"

    def tablero_cv(self):
        import cv2
        dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.diccionario))
        return cv2.aruco.CharucoBoard((int(self.casillas_x), int(self.casillas_y)), float(self.lado_mm),
                                      float(self.marcador_mm), dic)

    def puntos(self) -> np.ndarray:
        """Coordenadas (mm) de todas las esquinas interiores en el plano del tablero, (N, 2)."""
        return np.asarray(self.tablero_cv().getChessboardCorners(), float).reshape(-1, 3)[:, :2]

    def como_dict(self) -> dict:
        return dict(tipo="charuco", casillas_x=self.casillas_x, casillas_y=self.casillas_y,
                    lado_mm=self.lado_mm, marcador_mm=self.marcador_mm, diccionario=self.diccionario)


def _es_esquina_limpia(gris: np.ndarray, p: np.ndarray, lado_px: float) -> bool:
    """Comprueba que alrededor de ``p`` se vea una esquina de tablero completa (una «X»).

    Se leen las intensidades en dos círculos de radio 0.08 y 0.14 veces el lado de la
    casilla en la imagen (menos de 0.177, para no entrar en el marcador de las casillas
    blancas). En una esquina de tablero limpia cada círculo cruza cuatro
    arcos que alternan claro y oscuro, de amplitud parecida (de 45 a 135 grados con la
    perspectiva). Si algo tapa parte de la esquina (una mano, la boquilla) o el borde
    de la imagen la corta, el patrón no tiene cuatro arcos alternos y la esquina se
    descarta, porque su posición refinada no sería fiable.
    """
    import cv2

    h, w = gris.shape
    ang = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)
    for f in (0.08, 0.14):
        r = max(2.5, f * lado_px)
        xs = (p[0] + r * np.cos(ang)).astype(np.float32)
        ys = (p[1] + r * np.sin(ang)).astype(np.float32)
        if xs.min() < 0 or ys.min() < 0 or xs.max() > w - 1 or ys.max() > h - 1:
            return False
        v = cv2.remap(gris, xs.reshape(1, -1), ys.reshape(1, -1), cv2.INTER_LINEAR).ravel().astype(float)
        lo, hi = np.percentile(v, 10), np.percentile(v, 90)
        if hi - lo < 25.0:
            return False
        b = v > (lo + hi) / 2.0
        cambios = np.flatnonzero(b != np.roll(b, 1))
        if len(cambios) != 4:
            return False
        arcos = np.diff(np.r_[cambios, cambios[0] + len(b)]) * (360.0 / len(b))
        if arcos.min() < 40.0 or arcos.max() > 140.0:
            return False
    return True


def _charuco_crudo(gris: np.ndarray, tablero: TableroCharuco, min_esquinas: int):
    """Esquinas ChArUco de ``gris`` (ids, px), con la mejor de varias versiones de la imagen, o None."""
    import cv2

    tab = tablero.tablero_cv()
    # minMarkers = 1: una esquina se acepta con un solo marcador vecino visible (con 2,
    # el valor por defecto, se pierden casi todas las esquinas junto a una mano o a la
    # boquilla); cornerSubPix la refina después y las imágenes con errores atípicos se
    # descartan en la calibración.
    param = cv2.aruco.CharucoParameters()
    param.minMarkers = 1
    param.tryRefineMarkers = True
    det = cv2.aruco.CharucoDetector(tab, param, cv2.aruco.DetectorParameters())
    variantes = [(gris, 1.0), (cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gris), 1.0)]
    if max(gris.shape) <= 2000:
        variantes.append((cv2.resize(gris, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC), 2.0))
    mejor = None
    for img, escala in variantes:
        try:
            esq, ids, _, _ = det.detectBoard(img)
        except cv2.error:
            continue
        if ids is None or esq is None or len(ids) < min_esquinas:
            continue
        if mejor is None or len(ids) > len(mejor[0]):
            m = (esq.reshape(-1, 2).astype(float) - (escala - 1.0) / 2.0) / escala
            mejor = (ids.ravel().astype(int), m)
    return mejor


def detectar_charuco(imagen: np.ndarray, tablero: TableroCharuco, min_esquinas: int = 8,
                     espejo: bool | str = "auto", info: dict | None = None):
    """Detecta las esquinas visibles de un tablero ChArUco.

    Devuelve ``(M, m)``: las coordenadas en el tablero (mm) y en la imagen (px)
    de las esquinas encontradas, o ``None`` si hay menos de ``min_esquinas`` o si
    están casi alineadas (con puntos alineados la homografía no queda determinada).
    Prueba la imagen tal cual, con el contraste igualado por zonas y ampliada al
    doble, y se queda con la versión que da más esquinas.

    **Imagen en espejo.** Si la cámara entrega la imagen reflejada (la opción
    «espejo» de las cámaras IP) o el tablero se imprimió reflejado, los marcadores
    ArUco se leen al revés y casi no se detectan. Con ``espejo="auto"`` se prueba
    también la imagen reflejada de izquierda a derecha y se usa la que dé más
    esquinas; con ``True`` solo la reflejada y con ``False`` solo la original. Las
    esquinas se devuelven siempre en píxeles de la imagen original, y las
    coordenadas del tablero se reflejan (``X -> casillas_x * lado - X``): una cámara
    que refleja la imagen equivale a una cámara normal que mira el mundo
    reflejado, en el que el tablero está reflejado. Las distancias sobre el plano no
    cambian con la reflexión, así que las medidas en milímetros siguen siendo
    correctas. Si se pasa un diccionario ``info``, se guarda en ``info["espejo"]``
    si se usó la imagen reflejada.
    """
    import cv2

    from ._imagen import a_gris

    gris = a_gris(imagen)
    if gris.dtype != np.uint8:
        gris = cv2.normalize(gris, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    h, w = gris.shape
    total = (tablero.casillas_x - 1) * (tablero.casillas_y - 1)
    mejor, reflejada = None, False
    if espejo is not True:
        mejor = _charuco_crudo(gris, tablero, min_esquinas)
    if espejo is True or (espejo == "auto" and (mejor is None or len(mejor[0]) < 0.75 * total)):
        r = _charuco_crudo(np.ascontiguousarray(gris[:, ::-1]), tablero, min_esquinas)
        if r is not None and (mejor is None or len(r[0]) > len(mejor[0])):
            ids, m = r
            m = m.copy()
            m[:, 0] = (w - 1) - m[:, 0]          # centro del píxel j en j: j -> w - 1 - j
            mejor, reflejada = (ids, m), True
    if info is not None:
        info["espejo"] = reflejada
    if mejor is None:
        return None
    ids, m = mejor
    # descarta las esquinas tapadas en parte o cortadas por el borde de la imagen
    if len(m) >= 2:
        d = np.linalg.norm(m[:, None, :] - m[None, :, :], axis=2)
        np.fill_diagonal(d, np.inf)
        lado_px = float(np.median(d.min(axis=1)))
        limpia = np.array([_es_esquina_limpia(gris, q, lado_px) for q in m])
        ids, m = ids[limpia], m[limpia]
    if len(ids) < min_esquinas:
        return None
    M = tablero.puntos()[ids].copy()
    if reflejada:
        M[:, 0] = tablero.casillas_x * tablero.lado_mm - M[:, 0]
    sv = np.linalg.svd(M - M.mean(axis=0), compute_uv=False)
    if sv[1] < 0.15 * sv[0]:
        return None
    return M, m


# ---------------------------------------------------------------------------
# Paso 4a: homografía entre el plano del patrón y cada imagen
# ---------------------------------------------------------------------------

def _normalizacion(p: np.ndarray) -> np.ndarray:
    """Similitud que centra los puntos y deja su distancia media al origen en sqrt(2)."""
    c = p.mean(axis=0)
    d = np.mean(np.sqrt(np.sum((p - c) ** 2, axis=1)))
    s = np.sqrt(2.0) / max(d, 1e-12)
    return np.array([[s, 0.0, -s * c[0]], [0.0, s, -s * c[1]], [0.0, 0.0, 1.0]])


def _aplicar_h(H: np.ndarray, p: np.ndarray) -> np.ndarray:
    q = np.c_[p, np.ones(len(p))] @ H.T
    return q[:, :2] / q[:, 2:3]


def estimar_homografia(M: np.ndarray, m: np.ndarray, refinar_lm: bool = True) -> np.ndarray:
    """Homografía ``H`` (3x3) con ``m ~ H (X, Y, 1)^T`` a partir de N >= 4 pares.

    1. Transformación lineal directa (DLT) con los datos normalizados: cada par
       da dos ecuaciones lineales en las nueve entradas de ``H``; la solución es
       el vector singular derecho de menor valor singular.
    2. Refinamiento por Levenberg-Marquardt de ``sum ||m_j - H(M_j)||^2``, el
       criterio de máxima verosimilitud del apéndice A de Zhang.
    """
    M = np.asarray(M, dtype=float)
    m = np.asarray(m, dtype=float)
    if len(M) < 4 or len(M) != len(m):
        raise ValueError("hacen falta al menos 4 pares de puntos para una homografía")
    TM, Tm = _normalizacion(M), _normalizacion(m)
    Mn, mn = _aplicar_h(TM, M), _aplicar_h(Tm, m)
    N = len(M)
    L = np.zeros((2 * N, 9))
    L[0::2, 0:2], L[0::2, 2] = Mn, 1.0
    L[0::2, 6:8], L[0::2, 8] = -mn[:, 0:1] * Mn, -mn[:, 0]
    L[1::2, 3:5], L[1::2, 5] = Mn, 1.0
    L[1::2, 6:8], L[1::2, 8] = -mn[:, 1:2] * Mn, -mn[:, 1]
    h = np.linalg.svd(L)[2][-1]
    Hn = h.reshape(3, 3)

    if refinar_lm:
        Mh = np.c_[Mn, np.ones(N)]

        def evaluar(h):
            Hc = h.reshape(3, 3)
            q = Mh @ Hc.T
            iw = 1.0 / q[:, 2]
            pred = q[:, :2] * iw[:, None]
            r = (mn - pred).ravel()
            J = np.zeros((2 * N, 9))
            J[0::2, 0:3] = -Mh * iw[:, None]
            J[0::2, 6:9] = Mh * (pred[:, 0] * iw)[:, None]
            J[1::2, 3:6] = -Mh * iw[:, None]
            J[1::2, 6:9] = Mh * (pred[:, 1] * iw)[:, None]
            return r, J

        def retraer(h, d):
            hn = h + d
            return hn / np.linalg.norm(hn)  # H está definida salvo escala

        def factible(h):
            q = Mh @ h.reshape(3, 3).T
            return bool(np.all(q[:, 2] > 0) or np.all(q[:, 2] < 0))

        h0 = Hn.ravel() / np.linalg.norm(Hn)
        if factible(h0):
            res = levenberg_marquardt(h0, evaluar, retraer, factible=factible, tam_bloque=2, max_iter=50)
            Hn = res.estado.reshape(3, 3)

    H = np.linalg.inv(Tm) @ Hn @ TM
    # signo: profundidad positiva para los puntos del patrón
    if np.mean(np.c_[M, np.ones(N)] @ H[2]) < 0:
        H = -H
    return H / np.linalg.norm(H)


# ---------------------------------------------------------------------------
# Paso 4b: intrínsecos en forma cerrada
# ---------------------------------------------------------------------------

def _v(H, i, j):
    hi, hj = H[:, i], H[:, j]
    return np.array([
        hi[0] * hj[0],
        hi[0] * hj[1] + hi[1] * hj[0],
        hi[1] * hj[1],
        hi[2] * hj[0] + hi[0] * hj[2],
        hi[2] * hj[1] + hi[1] * hj[2],
        hi[2] * hj[2],
    ])


def intrinsecos_forma_cerrada(homografias, gamma_cero: bool = False):
    """Solución cerrada de Zhang (sección 3.1 y apéndice B).

    Como ``r1`` y ``r2`` son ortonormales, cada homografía ``H = [h1 h2 h3]`` da
    dos ecuaciones lineales en ``B = A^-T A^-1`` (simétrica, 6 incógnitas):

        h1^T B h2 = 0,        h1^T B h1 = h2^T B h2.

    Con n >= 3 imágenes (n >= 2 si se impone ``gamma = 0``) se resuelve ``V b = 0``
    por valores singulares y se despejan los cinco intrínsecos.

    Devuelve ``(alpha, beta, gamma, u0, v0)`` o ``None`` si la solución no es
    una cámara válida (por ruido o por vistas degeneradas).
    """
    filas = []
    for H in homografias:
        # normalizar columnas mejora el condicionamiento sin cambiar las ecuaciones
        filas.append(_v(H, 0, 1))
        filas.append(_v(H, 0, 0) - _v(H, 1, 1))
    if gamma_cero:
        filas.append(np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]))
    V = np.array(filas)
    if V.shape[0] < 5:
        return None
    # equilibrado de columnas: las entradas de B difieren en varios órdenes de magnitud
    esc = np.linalg.norm(V, axis=0)
    esc[esc == 0] = 1.0
    b = np.linalg.svd(V / esc)[2][-1] / esc
    B11, B12, B22, B13, B23, B33 = b
    if B11 < 0:
        B11, B12, B22, B13, B23, B33 = -b
    den = B11 * B22 - B12 * B12
    if B11 <= 0 or den <= 0:
        return None
    v0 = (B12 * B13 - B11 * B23) / den
    lam = B33 - (B13 * B13 + v0 * (B12 * B13 - B11 * B23)) / B11
    if lam <= 0:
        return None
    alpha = np.sqrt(lam / B11)
    beta = np.sqrt(lam * B11 / den)
    gamma = -B12 * alpha * alpha * beta / lam
    u0 = gamma * v0 / beta - B13 * alpha * alpha / lam
    vals = np.array([alpha, beta, gamma, u0, v0])
    return vals if np.all(np.isfinite(vals)) else None


def intrinsecos_respaldo(homografias, ancho: int, alto: int) -> np.ndarray:
    """Estimación de respaldo: punto principal en el centro, ``gamma = 0``.

    Con el punto principal conocido, las dos ecuaciones de cada homografía son
    lineales en ``(1/alpha^2, 1/beta^2)`` y se resuelven por mínimos cuadrados.
    Se usa cuando la forma cerrada completa falla.
    """
    u0, v0 = (ancho - 1) / 2.0, (alto - 1) / 2.0
    T = np.array([[1.0, 0.0, -u0], [0.0, 1.0, -v0], [0.0, 0.0, 1.0]])
    Arows, brows = [], []
    for H in homografias:
        Hc = T @ H
        h1, h2 = Hc[:, 0], Hc[:, 1]
        Arows.append([h1[0] * h2[0], h1[1] * h2[1]])
        brows.append(-h1[2] * h2[2])
        Arows.append([h1[0] ** 2 - h2[0] ** 2, h1[1] ** 2 - h2[1] ** 2])
        brows.append(-(h1[2] ** 2 - h2[2] ** 2))
    Am, bv = np.array(Arows), np.array(brows)
    sol = np.linalg.lstsq(Am, bv, rcond=None)[0]
    if np.all(sol > 0):
        return np.array([1 / np.sqrt(sol[0]), 1 / np.sqrt(sol[1]), 0.0, u0, v0])
    s = np.linalg.lstsq(Am.sum(axis=1, keepdims=True), bv, rcond=None)[0][0]  # una sola focal
    f = 1 / np.sqrt(s) if s > 0 else float(max(ancho, alto))
    return np.array([f, f, 0.0, u0, v0])


def extrinsecos_desde_homografia(A: np.ndarray, H: np.ndarray):
    """Pose ``(R, t)`` del patrón a partir de ``H`` y de los intrínsecos ``A``.

    ``r1 = l A^-1 h1``, ``r2 = l A^-1 h2``, ``r3 = r1 x r2``, ``t = l A^-1 h3``,
    con ``l`` tal que ``r1`` y ``r2`` tengan norma 1. Por el ruido, ``[r1 r2 r3]``
    no es exactamente ortogonal y se reemplaza por la rotación más cercana.
    """
    Ai = np.linalg.inv(A)
    b1, b2, b3 = Ai @ H[:, 0], Ai @ H[:, 1], Ai @ H[:, 2]
    lam = 2.0 / (np.linalg.norm(b1) + np.linalg.norm(b2))
    if lam * b3[2] < 0:  # el patrón debe quedar delante de la cámara
        lam = -lam
    r1, r2, t = lam * b1, lam * b2, lam * b3
    R = rotacion_mas_cercana(np.column_stack([r1, r2, np.cross(r1, r2)]))
    return R, t


# ---------------------------------------------------------------------------
# Paso 5: distorsión radial lineal
# ---------------------------------------------------------------------------

def distorsion_lineal(a, poses, M_lista, m_lista, n_coef: int = 2) -> np.ndarray:
    """Coeficientes ``(k1, k2)`` por mínimos cuadrados lineales (Zhang, sección 3.3).

    Con los demás parámetros fijos, la proyección es afín en ``k``:
    ``m_obs - m_ideal = [(m_ideal - c) rho^2, (m_ideal - c) rho^4] k``,
    donde ``c = (u0, v0)`` y ``m_ideal`` es la proyección sin distorsión.
    """
    cam = Camara(*a, 0.0, 0.0)
    filas, rhs = [], []
    for (R, t), M, m in zip(poses, M_lista, m_lista):
        P = M[:, 0:1] * R[:, 0] + M[:, 1:2] * R[:, 1] + t
        xy = P[:, :2] / P[:, 2:3]
        r2 = np.sum(xy**2, axis=1)
        ideal = cam.normalizadas_a_pixeles(xy)
        d = ideal - np.array([cam.u0, cam.v0])
        cols = [d * r2[:, None], d * (r2**2)[:, None]][:n_coef]
        filas.append(np.stack([c.ravel() for c in cols], axis=1))
        rhs.append((m - ideal).ravel())
    if n_coef == 0:
        return np.zeros(2)
    k = np.linalg.lstsq(np.vstack(filas), np.concatenate(rhs), rcond=None)[0]
    return np.r_[k, np.zeros(2 - n_coef)]


# ---------------------------------------------------------------------------
# Paso 6: refinamiento por máxima verosimilitud, problema (P1)
# ---------------------------------------------------------------------------

@dataclass
class Cotas:
    """Cotas de (P1): la caja (R4)-(R5), la profundidad mínima (R3) y el alcance (R6).

    ``None`` significa «usar el valor por defecto», que se fija con el tamaño de la
    imagen y del tablero en :meth:`completar`. Son cotas holgadas (supuesto S6 de
    la entrega): deben contener los valores verdaderos con margen.
    """

    alpha: tuple[float, float] | None = None
    beta: tuple[float, float] | None = None
    gamma_max: float = 1.0     # px (ejemplo de la entrega: 1 px)
    k_max: float = 1.0         # ejemplo de la entrega: 1
    z_min: float | None = None  # mm
    t_max: float | None = None  # mm

    def completar(self, ancho: int, alto: int, M_lista) -> "Cotas":
        lado = float(max(ancho, alto))
        diag = max(float(np.linalg.norm(M.max(axis=0) - M.min(axis=0))) for M in M_lista)
        return Cotas(
            alpha=self.alpha or (0.05 * lado, 50.0 * lado),
            beta=self.beta or (0.05 * lado, 50.0 * lado),
            gamma_max=self.gamma_max,
            k_max=self.k_max,
            z_min=self.z_min if self.z_min is not None else 1e-3 * diag,
            t_max=self.t_max if self.t_max is not None else 1e3 * diag,
        )


@dataclass
class _Estado:
    a: np.ndarray        # (7,)  alpha, beta, gamma, u0, v0, k1, k2
    R: np.ndarray        # (n, 3, 3)
    t: np.ndarray        # (n, 3)


class _ProblemaP1:
    """Residuos, jacobiano, retracción y restricciones de (P1)."""

    def __init__(self, M_lista, m_lista, ancho, alto, cotas: Cotas,
                 estimar_gamma=True, n_coef_dist=2, fijar_camara=False):
        self.M = [np.asarray(M, dtype=float) for M in M_lista]
        self.m = [np.asarray(m, dtype=float) for m in m_lista]
        self.n = len(self.M)
        self.ancho, self.alto = ancho, alto
        self.cotas = cotas
        libres = np.ones(7, dtype=bool)
        if not estimar_gamma:
            libres[2] = False
        if n_coef_dist < 2:
            libres[6] = False
        if n_coef_dist < 1:
            libres[5] = False
        if fijar_camara:
            libres[:] = False
        self.libres_a = libres
        self.idx_a = np.flatnonzero(libres)
        self.na = len(self.idx_a)
        self.p = self.na + 6 * self.n
        self.N = sum(len(M) for M in self.M)
        self.lo_a = np.array([cotas.alpha[0], cotas.beta[0], -cotas.gamma_max, 0.0, 0.0, -cotas.k_max, -cotas.k_max])
        self.hi_a = np.array([cotas.alpha[1], cotas.beta[1], cotas.gamma_max, float(ancho), float(alto), cotas.k_max, cotas.k_max])

    # residuos r = m_obs - m_modelo, y J = dr/d(delta)
    def evaluar(self, e: _Estado):
        cam = Camara.desde_vector(e.a)
        r = np.empty(2 * self.N)
        J = np.zeros((2 * self.N, self.p))
        f = 0
        for i in range(self.n):
            Mi, mi = self.M[i], self.m[i]
            k = len(Mi)
            pred, Ja, Jw, Jt = cam.proyectar_con_jacobianos(e.R[i], e.t[i], Mi)
            r[f:f + 2 * k] = (mi - pred).ravel()
            J[f:f + 2 * k, : self.na] = -Ja[:, :, self.idx_a].reshape(2 * k, self.na)
            c = self.na + 6 * i
            J[f:f + 2 * k, c:c + 3] = -Jw.reshape(2 * k, 3)
            J[f:f + 2 * k, c + 3:c + 6] = -Jt.reshape(2 * k, 3)
            f += 2 * k
        return r, J

    def solo_residuos(self, e: _Estado):
        cam = Camara.desde_vector(e.a)
        return np.concatenate([
            (self.m[i] - cam.proyectar(e.R[i], e.t[i], self.M[i])).ravel() for i in range(self.n)
        ])

    def retraer(self, e: _Estado, d: np.ndarray) -> _Estado:
        a = e.a.copy()
        a[self.idx_a] += d[: self.na]
        a[self.idx_a] = np.clip(a[self.idx_a], self.lo_a[self.idx_a], self.hi_a[self.idx_a])
        R = np.empty_like(e.R)
        t = np.empty_like(e.t)
        for i in range(self.n):
            c = self.na + 6 * i
            R[i] = exp_so3(d[c:c + 3]) @ e.R[i]      # sigue en SO(3): (R1) y (R2)
            t[i] = e.t[i] + d[c + 3:c + 6]
        return _Estado(a, R, t)

    def cotas_paso(self, e: _Estado):
        lo = np.full(self.p, -np.inf)
        hi = np.full(self.p, np.inf)
        lo[: self.na] = np.minimum(self.lo_a[self.idx_a] - e.a[self.idx_a], 0.0)
        hi[: self.na] = np.maximum(self.hi_a[self.idx_a] - e.a[self.idx_a], 0.0)
        return lo, hi

    def profundidades(self, e: _Estado):
        return [self.M[i][:, 0] * e.R[i][2, 0] + self.M[i][:, 1] * e.R[i][2, 1] + e.t[i][2]
                for i in range(self.n)]

    def factible(self, e: _Estado) -> bool:
        if any(np.min(z) < self.cotas.z_min for z in self.profundidades(e)):   # (R3)
            return False
        if np.any(np.linalg.norm(e.t, axis=1) > self.cotas.t_max):             # (R6)
            return False
        return True


@dataclass
class ResultadoCalibracion:
    """Resultado de :func:`calibrar`.

    * ``camara``: intrínsecos y distorsión estimados.
    * ``poses``: lista de ``(R_i, t_i)`` del tablero en cada imagen usada.
    * ``rms``: raíz del error cuadrático medio de reproyección por punto (px),
      ``sqrt(F / (n m))``; ``rms_por_imagen`` lo desglosa.
    * ``sigma``: estimación de la desviación del ruido por coordenada (px),
      ``sqrt(F / (2 n m - p))`` con ``p`` el número de parámetros libres.
    * ``error_estandar``: desviación típica aproximada de
      ``(alpha, beta, gamma, u0, v0, k1, k2)``, de ``sigma^2 (J^T J)^-1``.
    * ``costo``: valor final de ``F`` (px^2). ``costo_inicial``: tras los pasos 4-5.
    * ``historial``: una entrada por iteración (costo, lambda, gradiente, paso).
    * ``restricciones``: holguras y cotas activas en la solución.
    * ``imagenes_usadas``: índices de las imágenes que entraron en el ajuste final.
    * ``avisos``: advertencias sobre la calidad de los datos.
    * ``fiable``: falso si algún aviso es grave (vistas casi paralelas, focal mal
      determinada, problema mal condicionado, error de reproyección alto, punto
      inicial de respaldo o convergencia no confirmada). Una calibración no fiable
      no debe usarse para medir.
    """

    camara: Camara
    poses: list
    rms: float
    rms_por_imagen: list
    sigma: float
    error_estandar: dict
    costo: float
    costo_inicial: float
    iteraciones: int
    convergio: bool
    motivo: str
    historial: list
    restricciones: dict
    imagenes_usadas: list
    avisos: list = field(default_factory=list)
    patron: dict = field(default_factory=dict)

    @property
    def fiable(self) -> bool:
        return not any(clave in a for a in self.avisos for clave in _AVISOS_GRAVES)

    def a_dict(self) -> dict:
        return dict(
            formato="calibracion_camara.calibracion/1",
            fecha=_dt.datetime.now().isoformat(timespec="seconds"),
            camara=self.camara.a_dict(),
            rms_px=self.rms,
            sigma_px=self.sigma,
            rms_por_imagen_px=[float(x) for x in self.rms_por_imagen],
            error_estandar=self.error_estandar,
            costo_px2=self.costo,
            costo_inicial_px2=self.costo_inicial,
            iteraciones=self.iteraciones,
            convergio=self.convergio,
            motivo=self.motivo,
            restricciones=self.restricciones,
            imagenes_usadas=[int(i) for i in self.imagenes_usadas],
            poses=[dict(rvec=log_so3(R).tolist(), t=np.asarray(t).tolist()) for R, t in self.poses],
            patron=self.patron,
            avisos=self.avisos,
            fiable=self.fiable,
        )

    def guardar(self, ruta: str) -> None:
        with open(ruta, "w", encoding="utf-8") as f:
            json.dump(self.a_dict(), f, indent=2, ensure_ascii=False)

    def resumen(self) -> str:
        c, e = self.camara, self.error_estandar
        lin = [
            f"Calibración: {len(self.imagenes_usadas)} imágenes, RMS = {self.rms:.4f} px, "
            f"sigma = {self.sigma:.4f} px, {self.iteraciones} iteraciones ({self.motivo})",
            f"  alpha = {c.alpha:10.3f} ± {e.get('alpha', float('nan')):.3f} px",
            f"  beta  = {c.beta:10.3f} ± {e.get('beta', float('nan')):.3f} px",
            f"  gamma = {c.gamma:10.4f} ± {e.get('gamma', float('nan')):.4f} px",
            f"  u0    = {c.u0:10.3f} ± {e.get('u0', float('nan')):.3f} px",
            f"  v0    = {c.v0:10.3f} ± {e.get('v0', float('nan')):.3f} px",
            f"  k1    = {c.k1:10.5f} ± {e.get('k1', float('nan')):.5f}",
            f"  k2    = {c.k2:10.5f} ± {e.get('k2', float('nan')):.5f}",
        ]
        lin += [f"  AVISO: {a}" for a in self.avisos]
        if not self.fiable:
            lin.append("  CALIBRACIÓN NO FIABLE: corrija los avisos anteriores antes de usarla para medir.")
        return "\n".join(lin)


def cargar_camara(ruta: str) -> Camara:
    """Lee la cámara de un archivo guardado con :meth:`ResultadoCalibracion.guardar`."""
    with open(ruta, encoding="utf-8") as f:
        d = json.load(f)
    c = d["camara"] if "camara" in d else d
    faltan = [k for k in ("alpha", "beta", "u0", "v0") if k not in c]
    if faltan:
        raise ValueError(f"{ruta} no parece un archivo de calibración: faltan {faltan}")
    if d.get("fiable", True) is False:
        import warnings
        warnings.warn(f"{ruta}: la calibración se marcó como NO FIABLE al hacerla; repítala antes de medir",
                      stacklevel=2)
    return Camara.desde_dict(c)


def refinar(a0, poses0, M_lista, m_lista, ancho, alto, *, cotas: Cotas | None = None,
            estimar_gamma=True, n_coef_dist=2, fijar_camara=False,
            perdida="cuadratica", escala_huber=1.0, max_iter=200) -> tuple[_Estado, ResultadoLM, _ProblemaP1]:
    """Paso 6: resuelve (P1) por Levenberg-Marquardt desde ``(a0, poses0)``.

    ``a0`` son los siete parámetros de la cámara; ``poses0``, la lista de
    ``(R_i, t_i)``. Devuelve el estado final, el informe del optimizador y el
    objeto del problema (para evaluar restricciones y covarianzas).
    """
    cotas = (cotas or Cotas()).completar(ancho, alto, M_lista)
    prob = _ProblemaP1(M_lista, m_lista, ancho, alto, cotas, estimar_gamma, n_coef_dist, fijar_camara)
    a = np.asarray(a0, dtype=float).copy()
    if not fijar_camara:
        a = np.clip(a, prob.lo_a, prob.hi_a)   # el punto inicial debe cumplir (R4)-(R5)
        if not estimar_gamma:
            a[2] = 0.0
        if n_coef_dist < 2:
            a[6] = 0.0
        if n_coef_dist < 1:
            a[5] = 0.0
    e0 = _Estado(a, np.array([rotacion_mas_cercana(R) for R, _ in poses0]),
                 np.array([np.asarray(t, dtype=float) for _, t in poses0]))
    res = levenberg_marquardt(
        e0, prob.evaluar, prob.retraer, solo_residuos=prob.solo_residuos,
        cotas_paso=prob.cotas_paso, factible=prob.factible,
        perdida=perdida, escala_huber=escala_huber, tam_bloque=2, max_iter=max_iter,
    )
    return res.estado, res, prob


def _empaquetar(e: _Estado, res: ResultadoLM, prob: _ProblemaP1, costo_inicial, usadas, avisos, patron):
    cam = Camara.desde_vector(e.a, prob.ancho, prob.alto)
    r = res.residuos
    F = float(r @ r)
    nm = prob.N
    rms = float(np.sqrt(F / nm))
    rms_i, f = [], 0
    for M in prob.M:
        k = len(M)
        rms_i.append(float(np.sqrt(np.sum(r[f:f + 2 * k] ** 2) / k)))
        f += 2 * k
    gl = max(2 * nm - prob.p, 1)
    sigma = float(np.sqrt(F / gl))
    # covarianza aproximada: sigma^2 (J^T J)^-1, con las cotas activas fuera
    nombres = ["alpha", "beta", "gamma", "u0", "v0", "k1", "k2"]
    err = {}
    try:
        libres = ~res.cotas_activas
        JtJ = res.jacobiano[:, libres].T @ res.jacobiano[:, libres]
        cov = sigma**2 * np.linalg.pinv(JtJ)
        d = np.full(prob.p, 0.0)
        d[libres] = np.sqrt(np.clip(np.diag(cov), 0, None))
        for j, ia in enumerate(prob.idx_a):
            err[nombres[ia]] = float(d[j])
        sv = np.linalg.svd(res.jacobiano[:, libres] / np.maximum(np.linalg.norm(res.jacobiano[:, libres], axis=0), 1e-300), compute_uv=False)
        cond = float(sv[0] / max(sv[-1], 1e-300))
    except np.linalg.LinAlgError:
        cond = float("inf")
    for nmb in nombres:
        err.setdefault(nmb, 0.0)
    z = np.concatenate(prob.profundidades(e))
    activas_a = {}
    for ia in prob.idx_a:
        if abs(e.a[ia] - prob.lo_a[ia]) < 1e-9 * max(1, abs(prob.lo_a[ia])):
            activas_a[nombres[ia]] = "cota inferior"
        elif abs(e.a[ia] - prob.hi_a[ia]) < 1e-9 * max(1, abs(prob.hi_a[ia])):
            activas_a[nombres[ia]] = "cota superior"
    restr = dict(
        R1_ortogonalidad_max=float(max(np.abs(R.T @ R - np.eye(3)).max() for R in e.R)),
        R2_det_min=float(min(np.linalg.det(R) for R in e.R)),
        R3_profundidad_min_mm=float(z.min()), R3_z_min_mm=float(prob.cotas.z_min),
        R4_R5_cotas_activas=activas_a,
        R6_norma_t_max_mm=float(np.linalg.norm(e.t, axis=1).max()), R6_t_max_mm=float(prob.cotas.t_max),
        condicion_jacobiano_escalado=cond,
    )
    if activas_a:
        avisos = avisos + [f"cotas activas en la solución: {activas_a}; revise si las cotas son demasiado estrechas"]
    if not res.convergio:
        avisos = avisos + [f"el optimizador no confirmó la convergencia: {res.motivo}"]
    return ResultadoCalibracion(
        camara=cam, poses=[(e.R[i].copy(), e.t[i].copy()) for i in range(prob.n)],
        rms=rms, rms_por_imagen=rms_i, sigma=sigma, error_estandar=err,
        costo=F, costo_inicial=float(costo_inicial), iteraciones=res.iteraciones,
        convergio=res.convergio, motivo=res.motivo, historial=res.historial,
        restricciones=restr, imagenes_usadas=list(usadas), avisos=avisos, patron=patron,
    )


# fragmentos de los avisos que hacen que una calibración no sea fiable (ver ResultadoCalibracion.fiable)
_AVISOS_GRAVES = (
    "orientaciones del tablero difieren",
    "focal queda poco determinada",
    "mal condicionado",
    "error de reproyección es alto",
    "forma cerrada de Zhang no dio",
    "no confirmó la convergencia",
)


def _avisos_geometria(poses) -> list:
    """Comprueba el supuesto S5 (vistas no degeneradas): orientaciones distintas."""
    normales = np.array([R[:, 2] for R, _ in poses])
    cosenos = np.clip(normales @ normales.T, -1, 1)
    ang = np.degrees(np.arccos(cosenos))
    avisos = []
    if ang.max() < 10.0:
        avisos.append(
            f"las orientaciones del tablero difieren como máximo {ang.max():.1f} grados; "
            "con planos casi paralelos el problema está mal condicionado (incline más el tablero, hasta unos 45 grados)"
        )
    return avisos


def _avisos_calidad(res: "ResultadoCalibracion", m_lista, ancho, alto, n_coef_dist) -> list:
    """Advertencias sobre datos que dejan algún parámetro mal determinado."""
    avisos = []
    todos = np.vstack(m_lista)
    # cobertura: sin esquinas cerca de los bordes de la imagen, la distorsión queda sin datos
    celdas = np.zeros((4, 4), bool)
    ix = np.clip((todos[:, 0] / ancho * 4).astype(int), 0, 3)
    iy = np.clip((todos[:, 1] / alto * 4).astype(int), 0, 3)
    celdas[iy, ix] = True
    if celdas.mean() < 0.75:
        avisos.append(f"las esquinas detectadas cubren solo {int(celdas.sum())} de las 16 zonas de la imagen; "
                      "tome fotos con el tablero también cerca de los bordes y las esquinas")
    e, c = res.error_estandar, res.camara
    if n_coef_dist == 2 and e.get("k2", 0) > 0 and abs(c.k2) < 2.0 * e["k2"]:
        avisos.append(f"k2 no se distingue de cero (k2 = {c.k2:.4f} ± {e['k2']:.4f}); "
                      "puede calibrar con un solo coeficiente de distorsión")
    if e.get("alpha", 0) > 0.02 * c.alpha:
        avisos.append(f"la focal queda poco determinada (alpha = {c.alpha:.1f} ± {e['alpha']:.1f} px); "
                      "añada fotos con el tablero más inclinado")
    if res.restricciones.get("condicion_jacobiano_escalado", 0) > 1e7:
        avisos.append("el problema está mal condicionado (vistas casi degeneradas)")
    if res.rms > 1.0:
        avisos.append(f"el error de reproyección es alto (RMS = {res.rms:.2f} px); revise el enfoque, "
                      "que el tablero sea plano y el número de esquinas indicado")
    return avisos


def inicializar(M_lista, m_lista, ancho, alto, estimar_gamma=True, n_coef_dist=2):
    """Pasos 4 y 5 de Zhang: punto inicial ``(a0, poses0)`` para el paso 6."""
    Hs = [estimar_homografia(M, m) for M, m in zip(M_lista, m_lista)]
    a5 = None
    if len(Hs) >= 3 or (len(Hs) == 2 and not estimar_gamma):
        a5 = intrinsecos_forma_cerrada(Hs, gamma_cero=not estimar_gamma)
    avisos = []
    lado = float(max(ancho, alto))
    valido = (
        a5 is not None
        and 0.05 * lado < a5[0] < 50 * lado and 0.05 * lado < a5[1] < 50 * lado
        and -0.5 * ancho < a5[3] < 1.5 * ancho and -0.5 * alto < a5[4] < 1.5 * alto
        and abs(a5[2]) < 0.2 * a5[0]
    )
    if not valido:
        a5 = intrinsecos_respaldo(Hs, ancho, alto)
        avisos.append("la forma cerrada de Zhang no dio una cámara válida; se partió de la estimación de respaldo "
                      "(punto principal en el centro)")
    A = Camara(*a5).A
    poses = [extrinsecos_desde_homografia(A, H) for H in Hs]
    k = distorsion_lineal(a5, poses, M_lista, m_lista, n_coef_dist)
    if np.any(np.abs(k) > 1.0):   # una estimación lineal disparatada es peor que partir de cero
        k = np.zeros(2)
    return np.r_[a5, k], poses, avisos


def calibrar(M_lista, m_lista, ancho: int, alto: int, *, cotas: Cotas | None = None,
             estimar_gamma: bool = True, n_coef_dist: int = 2,
             perdida: str = "cuadratica", escala_huber: float = 1.0,
             rechazar_imagenes: bool = True, factor_rechazo: float = 3.0,
             max_iter: int = 200, patron: dict | None = None) -> ResultadoCalibracion:
    """Calibra la cámara a partir de las esquinas detectadas (pasos 4 a 6 de Zhang).

    Parámetros
    ----------
    M_lista, m_lista
        Por cada imagen, las coordenadas ``M_j`` (m, 2) de los puntos del patrón en
        mm y sus posiciones detectadas ``m_ij`` (m, 2) en píxeles.
    ancho, alto
        Tamaño de la imagen en píxeles.
    cotas
        Cotas de (P1); por defecto, holgadas.
    estimar_gamma
        Si es ``False`` se fija ``gamma = 0`` (píxeles rectangulares).
    n_coef_dist
        Número de coeficientes de distorsión radial que se estiman (0, 1 o 2).
    perdida
        ``"cuadratica"`` (máxima verosimilitud con ruido gaussiano) o ``"huber"``
        (robusta a esquinas mal detectadas); ``escala_huber`` en píxeles.
    rechazar_imagenes
        Descarta las imágenes cuyo RMS supera ``factor_rechazo`` veces la mediana
        (y 1 px) y vuelve a resolver, siempre que queden al menos tres.
    """
    M_lista = [np.asarray(M, dtype=float) for M in M_lista]
    m_lista = [np.asarray(m, dtype=float) for m in m_lista]
    n = len(M_lista)
    minimo = 3 if estimar_gamma else 2
    if n < minimo:
        raise ValueError(f"hacen falta al menos {minimo} imágenes del patrón (hay {n})")
    if len(m_lista) != n:
        raise ValueError("M_lista y m_lista deben tener la misma longitud")
    if ancho <= 0 or alto <= 0:
        raise ValueError("el tamaño de la imagen debe ser positivo")
    if n_coef_dist not in (0, 1, 2):
        raise ValueError("n_coef_dist debe ser 0, 1 o 2")
    for i, (M, m) in enumerate(zip(M_lista, m_lista)):
        if M.ndim != 2 or M.shape[1] != 2 or m.shape != M.shape:
            raise ValueError(f"imagen {i}: se esperaban arreglos (m, 2) del mismo tamaño para el patrón y la imagen")
        if len(M) < 4:
            raise ValueError(f"imagen {i}: hacen falta al menos 4 puntos (hay {len(M)})")
        if not (np.all(np.isfinite(M)) and np.all(np.isfinite(m))):
            raise ValueError(f"imagen {i}: hay coordenadas no finitas")
        if np.linalg.matrix_rank(np.c_[M - M.mean(axis=0)], tol=1e-9 * max(np.abs(M).max(), 1.0)) < 2:
            raise ValueError(f"imagen {i}: los puntos del patrón están alineados; deben cubrir un área")
    usadas = list(range(n))
    avisos_rechazo = []
    for _ in range(3):
        Mu, mu = [M_lista[i] for i in usadas], [m_lista[i] for i in usadas]
        a0, poses0, avisos = inicializar(Mu, mu, ancho, alto, estimar_gamma, n_coef_dist)
        e, res, prob = refinar(a0, poses0, Mu, mu, ancho, alto, cotas=cotas,
                               estimar_gamma=estimar_gamma, n_coef_dist=n_coef_dist,
                               perdida=perdida, escala_huber=escala_huber, max_iter=max_iter)
        e_ini = _Estado(np.clip(a0, prob.lo_a, prob.hi_a), np.array([R for R, _ in poses0]),
                        np.array([t for _, t in poses0]))
        r0 = prob.solo_residuos(e_ini)
        costo0 = float(r0 @ r0)
        out = _empaquetar(e, res, prob, costo0, usadas, avisos + avisos_rechazo + _avisos_geometria(
            [(e.R[i], e.t[i]) for i in range(prob.n)]), patron or {})
        out.avisos = out.avisos + _avisos_calidad(out, mu, ancho, alto, n_coef_dist)
        if not rechazar_imagenes:
            break
        rms_i = np.array(out.rms_por_imagen)
        umbral = max(factor_rechazo * float(np.median(rms_i)), 1.0)
        malas = [usadas[j] for j in np.flatnonzero(rms_i > umbral)]
        if not malas or len(usadas) - len(malas) < max(minimo, 3):
            break
        avisos_rechazo = avisos_rechazo + [
            f"se descartaron las imágenes {malas} por error de reproyección alto (> {umbral:.2f} px)"]
        usadas = [i for i in usadas if i not in malas]
    return out


def calibrar_imagenes(imagenes, patron: tuple[int, int] | None, lado_mm: float | None,
                      charuco: TableroCharuco | None = None, progreso=None, **kw):
    """Paso 3 + :func:`calibrar`. ``imagenes`` es una lista de arreglos (BGR o gris).

    Con un tablero de ajedrez se pasa ``patron = (columnas, filas)`` de esquinas
    interiores y ``lado_mm``; con un tablero ChArUco, ``charuco`` (y entonces
    ``patron`` y ``lado_mm`` se ignoran). Con ChArUco cada imagen aporta solo las
    esquinas que se ven.

    Devuelve ``(resultado, indices_detectados)``; ``resultado.imagenes_usadas``
    indexa sobre las imágenes en las que se detectó el tablero.
    """
    if charuco is None:
        M = puntos_tablero(patron[0], patron[1], lado_mm)
    M_lista, m_lista, indices = [], [], []
    alto = ancho = None
    for i, img in enumerate(imagenes):
        if alto is None:
            alto, ancho = img.shape[:2]
        elif img.shape[:2] != (alto, ancho):
            raise ValueError("todas las imágenes de calibración deben tener el mismo tamaño")
        if charuco is None:
            esq = detectar_esquinas(img, patron)
            if progreso is not None:
                progreso(i, len(imagenes), esq is not None)
            if esq is not None:
                M_lista.append(M)
                m_lista.append(esq)
                indices.append(i)
        else:
            d = detectar_charuco(img, charuco)
            if progreso is not None:
                progreso(i, len(imagenes), d is not None)
            if d is not None:
                M_lista.append(d[0])
                m_lista.append(d[1])
                indices.append(i)
    if not indices:
        raise ValueError("no se detectó el tablero en ninguna imagen; revise el tipo y las medidas del tablero")
    desc = charuco.como_dict() if charuco is not None else dict(columnas=patron[0], filas=patron[1], lado_mm=lado_mm)
    res = calibrar(M_lista, m_lista, ancho, alto, patron=desc, **kw)
    return res, indices


def estimar_pose(camara: Camara, M: np.ndarray, m: np.ndarray, *, perdida="cuadratica", escala_huber=1.0):
    """Pose ``(R, t)`` de un plano con la cámara ya calibrada.

    Es (P1) con los intrínsecos y la distorsión fijos y una sola imagen: seis
    incógnitas. Sirve para medir, con una foto del tablero apoyado sobre la cama
    de impresión, dónde está ese plano respecto a la cámara.

    Devuelve ``(R, t, rms_px)``.
    """
    M = np.asarray(M, dtype=float)
    m = np.asarray(m, dtype=float)
    xy = camara.pixeles_a_normalizadas(m)           # sin distorsión, A = I
    H = estimar_homografia(M, xy)
    R0, t0 = extrinsecos_desde_homografia(np.eye(3), H)
    ancho = camara.ancho or int(np.ceil(m[:, 0].max() + 1))
    alto = camara.alto or int(np.ceil(m[:, 1].max() + 1))
    e, res, prob = refinar(camara.vector, [(R0, t0)], [M], [m], ancho, alto, fijar_camara=True,
                           perdida=perdida, escala_huber=escala_huber)
    rms = float(np.sqrt(np.sum(res.residuos**2) / len(M)))
    return e.R[0], e.t[0], rms
