"""Imágenes sintéticas de un tablero con verdad conocida, para probar la calibración.

No sustituyen a las imágenes reales, pero permiten comprobar que el código
recupera valores conocidos: se fija una cámara (intrínsecos, distorsión y pose),
se dibuja el tablero en milímetros y se proyecta a píxeles con el mismo modelo de
:mod:`calibracion_camara.modelo_camara`, con desenfoque, ruido e iluminación desigual.
"""

from __future__ import annotations

import numpy as np

from .modelo_camara import Camara, exp_so3

__all__ = ["rayos_camara", "imagen_tablero", "poses_aleatorias", "degradar", "imagen_charuco",
           "poses_cobertura", "camara_gran_angular"]


def rayos_camara(camara: Camara, supermuestreo: int = 2) -> np.ndarray:
    """Coordenadas normalizadas ideales ``(x, y)`` del rayo de cada (sub)píxel: (H s, W s, 2)."""
    s = supermuestreo
    clave = (tuple(camara.vector), camara.ancho, camara.alto, s)
    if clave not in _RAYOS:
        u = (np.arange(camara.ancho * s) + 0.5) / s - 0.5
        v = (np.arange(camara.alto * s) + 0.5) / s - 0.5
        uu, vv = np.meshgrid(u, v)
        _RAYOS.clear()   # solo se guarda la última cámara
        _RAYOS[clave] = camara.pixeles_a_normalizadas(np.stack([uu, vv], axis=-1))
    return _RAYOS[clave]


_RAYOS: dict = {}
_CORTES: dict = {}


def _corte_plano(rayos: np.ndarray, R: np.ndarray, t: np.ndarray, z: float):
    """Corte de cada rayo con el plano ``Z = z`` del sistema de referencia. Devuelve (X, Y, valido)."""
    G = np.column_stack([R[:, 0], R[:, 1], z * R[:, 2] + t])
    q = np.c_[rayos.reshape(-1, 2), np.ones(rayos.size // 2)] @ np.linalg.inv(G).T
    w = q[:, 2]
    ok = w > 1e-12  # profundidad positiva: 1/w es la profundidad del punto
    w = np.where(ok, w, 1.0)
    forma = rayos.shape[:2]
    return (q[:, 0] / w).reshape(forma), (q[:, 1] / w).reshape(forma), ok.reshape(forma)


def degradar(img: np.ndarray, rng, desenfoque_px: float = 0.7, ruido: float = 2.0) -> np.ndarray:
    """Desenfoque del lente y ruido del sensor; devuelve uint8."""
    import cv2

    img = img.astype(np.float32)
    if desenfoque_px > 0:
        img = cv2.GaussianBlur(img, (0, 0), desenfoque_px)
    if ruido > 0:
        img = img + rng.normal(0, ruido, img.shape).astype(np.float32)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Tablero de calibración
# ---------------------------------------------------------------------------

def imagen_tablero(camara: Camara, R, t, columnas: int, filas: int, lado_mm: float, rng=None,
                   supermuestreo: int = 2, desenfoque_px: float = 0.8, ruido: float = 2.0,
                   gradiente: float = 0.15) -> np.ndarray:
    """Imagen (BGR, uint8) de un tablero con ``columnas x filas`` esquinas interiores.

    El origen del tablero es la primera esquina interior; las casillas se extienden
    una más hacia cada lado, con un margen blanco de una casilla.
    """
    import cv2

    rng = rng or np.random.default_rng(0)
    rayos = rayos_camara(camara, supermuestreo)
    X, Y, ok = _corte_plano(rayos, np.asarray(R, float), np.asarray(t, float), 0.0)
    i = np.floor(X / lado_mm).astype(int)
    j = np.floor(Y / lado_mm).astype(int)
    dentro = ok & (i >= -1) & (i <= columnas - 1) & (j >= -1) & (j <= filas - 1)
    margen = ok & (X >= -2 * lado_mm) & (X <= columnas * lado_mm + lado_mm) & \
        (Y >= -2 * lado_mm) & (Y <= filas * lado_mm + lado_mm)
    negro = ((i + j) % 2 == 0)
    img = np.full(X.shape, 120.0, np.float32)            # fondo gris
    img[margen] = 235.0                                    # papel
    img[dentro & negro] = 25.0
    h, w = img.shape
    if gradiente > 0:
        gx = np.linspace(-1, 1, w)[None, :] * rng.uniform(-1, 1)
        gy = np.linspace(-1, 1, h)[:, None] * rng.uniform(-1, 1)
        img *= (1.0 + gradiente * (gx + gy)).astype(np.float32)
    img = cv2.resize(img, (camara.ancho, camara.alto), interpolation=cv2.INTER_AREA)
    gris = degradar(img, rng, desenfoque_px, ruido)
    return cv2.cvtColor(gris, cv2.COLOR_GRAY2BGR)


def poses_aleatorias(camara: Camara, M: np.ndarray, n: int, rng, distancia=(350.0, 650.0),
                     inclinacion_max_grados: float = 40.0, margen_px: float = 25.0):
    """``n`` poses del tablero con orientaciones variadas y todas las esquinas dentro de la imagen."""
    centro = np.r_[M.mean(axis=0), 0.0]
    inc = np.radians(inclinacion_max_grados)
    poses = []
    intentos = 0
    while len(poses) < n:
        intentos += 1
        if intentos > 20000:
            raise RuntimeError("no se encontraron poses con el tablero completo en la imagen")
        w = np.r_[rng.uniform(-inc, inc, 2), rng.uniform(-0.4, 0.4)]
        R = exp_so3(w)
        d = rng.uniform(*distancia)
        c = np.array([rng.uniform(-0.25, 0.25) * d * camara.ancho / camara.alpha,
                      rng.uniform(-0.25, 0.25) * d * camara.alto / camara.beta, d])
        t = c - R @ centro
        uv = camara.proyectar(R, t, M)
        if (uv[:, 0].min() > margen_px and uv[:, 0].max() < camara.ancho - margen_px
                and uv[:, 1].min() > margen_px and uv[:, 1].max() < camara.alto - margen_px):
            poses.append((R, t))
    return poses


# ---------------------------------------------------------------------------
# Lente gran angular y tablero ChArUco (para comparar modelos de lente)
# ---------------------------------------------------------------------------

def camara_gran_angular(ancho: int = 960, alto: int = 540):
    """Cámara parecida a la Hikvision DS-2CD2143G2-I (2.8 mm), reducida a ``ancho x alto``.

    Su ficha técnica da campos de visión de 103 (horizontal), 55 (vertical) y 122
    grados (diagonal) a 2688 x 1520 px. Esos tres valores los cumple, con error
    de 1.5 px, un lente de ojo de pez con ``r_d = f (theta - 0.09 theta^3)`` y
    ``f = 1615 px``: el modelo de Kannala-Brandt con ``k1 = -0.09``.
    """
    from .modelos_lente import CamaraLente

    f = 1615.0 * ancho / 2688.0
    return CamaraLente("ojo_de_pez", f, f, (ancho - 1) / 2.0, (alto - 1) / 2.0, (-0.09, 0.0, 0.0, 0.0), ancho, alto)


def imagen_charuco(camara, R, t, tablero, rng=None, px_por_mm: float = 8.0, supermuestreo: int = 2,
                   desenfoque_px: float = 0.8, ruido: float = 2.0, z: float = 0.0) -> np.ndarray:
    """Imagen (BGR, uint8) de un tablero ChArUco (:class:`TableroCharuco`) con la pose ``(R, t)``.

    El origen del tablero es su esquina superior izquierda, como en OpenCV; ``z``
    desplaza el tablero sobre su normal (por ejemplo, para ponerlo encima de una capa).
    """
    import cv2

    rng = rng or np.random.default_rng(0)
    w = int(tablero.casillas_x * tablero.lado_mm * px_por_mm)
    h = int(tablero.casillas_y * tablero.lado_mm * px_por_mm)
    tex = tablero.tablero_cv().generateImage((w, h), marginSize=0, borderBits=1).astype(np.float32)
    rayos = rayos_camara(camara, supermuestreo)
    X, Y, ok = _corte_plano(rayos, np.asarray(R, float), np.asarray(t, float), z)
    ok &= np.all(np.isfinite(rayos), axis=-1)
    X, Y = np.nan_to_num(X, nan=-1e6), np.nan_to_num(Y, nan=-1e6)
    mx, my = (X * px_por_mm).astype(np.float32), (Y * px_por_mm).astype(np.float32)
    img = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=235.0)
    m = 0.6 * tablero.lado_mm
    fuera = ~ok | (X < -m) | (Y < -m) | (X > tablero.casillas_x * tablero.lado_mm + m) | \
        (Y > tablero.casillas_y * tablero.lado_mm + m)
    img[fuera] = 120.0
    img = cv2.resize(img, (camara.ancho, camara.alto), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(degradar(img, rng, desenfoque_px, ruido), cv2.COLOR_GRAY2BGR)


def poses_cobertura(camara, M: np.ndarray, n: int, rng, distancia=(250.0, 450.0),
                    inclinacion_max_grados: float = 45.0, margen_px: float = 8.0):
    """``n`` poses de un tablero repartidas por toda la imagen, incluidas las orillas y esquinas.

    Cada pose apunta el centro del tablero a una celda de una rejilla de 4 x 3
    sobre la imagen (recorrida en orden aleatorio), con una inclinación al azar.
    Se exige que todas las esquinas queden dentro de la imagen.
    """
    centro = np.r_[M.mean(axis=0), 0.0]
    inc = np.radians(inclinacion_max_grados)
    celdas = [((i + 0.5) / 4.0, (j + 0.5) / 3.0) for i in range(4) for j in range(3)]
    poses, intentos = [], 0
    while len(poses) < n:
        intentos += 1
        if intentos > 50000:
            raise RuntimeError("no se encontraron suficientes poses con el tablero dentro de la imagen")
        cu, cv_ = celdas[len(poses) % len(celdas)]
        u = (cu + rng.uniform(-0.12, 0.12)) * camara.ancho
        v = (cv_ + rng.uniform(-0.15, 0.15)) * camara.alto
        xy = camara.pixeles_a_normalizadas(np.array([[u, v]]))[0]
        if not np.all(np.isfinite(xy)):
            continue
        d = np.r_[xy, 1.0]
        d /= np.linalg.norm(d)
        c = d * rng.uniform(*distancia)
        # el tablero mira hacia la cámara y luego se inclina al azar
        z = -d
        x = np.cross([0.0, 1.0, 0.0], z)
        x /= np.linalg.norm(x)
        # ejes del tablero: X hacia la derecha y Y hacia abajo en la imagen; su Z se aleja de la cámara
        R0 = np.column_stack([x, -np.cross(z, x), -z])
        w = np.r_[rng.uniform(-inc, inc, 2), rng.uniform(-0.5, 0.5)]
        R = R0 @ exp_so3(w)
        t = c - R @ centro
        P = np.c_[M, np.zeros(len(M))] @ R.T + t
        if np.any(P[:, 2] <= 1.0):
            continue
        uv = camara.proyectar(R, t, M)
        if (np.all(np.isfinite(uv)) and uv[:, 0].min() > margen_px and uv[:, 0].max() < camara.ancho - margen_px
                and uv[:, 1].min() > margen_px and uv[:, 1].max() < camara.alto - margen_px):
            poses.append((R, t))
    return poses
