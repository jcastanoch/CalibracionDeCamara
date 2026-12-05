"""Tablero ChArUco: definición, detección de sus esquinas e impresión.

Un tablero ChArUco es un tablero de ajedrez con un marcador ArUco en cada casilla
blanca. Cada esquina interior queda identificada por los marcadores vecinos, así
que una foto sirve aunque parte del tablero esté tapada (por la boquilla, una mano)
o fuera del encuadre: se usan solo las esquinas que se ven.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["TableroCharuco", "Deteccion", "detectar", "generar_pdf", "PAGINAS"]

#: tamaño de página apaisada (mm)
PAGINAS = {"A4": (297.0, 210.0), "A3": (420.0, 297.0), "carta": (279.4, 215.9), "doble-carta": (431.8, 279.4)}


@dataclass(frozen=True)
class TableroCharuco:
    """Tablero de ``casillas_x x casillas_y`` casillas de ``lado_mm``, con marcadores de ``marcador_mm``.

    Las esquinas interiores son ``(casillas_x - 1) x (casillas_y - 1)``. Las medidas
    deben ser las del tablero impreso, medidas con calibrador.
    """

    casillas_x: int = 7
    casillas_y: int = 5
    lado_mm: float = 32.0
    marcador_mm: float = 24.0
    diccionario: str = "DICT_4X4_50"

    def __post_init__(self):
        if self.casillas_x < 3 or self.casillas_y < 3:
            raise ValueError("el tablero debe tener al menos 3 x 3 casillas")
        if not 0 < self.marcador_mm < self.lado_mm:
            raise ValueError("el marcador debe ser más pequeño que la casilla")

    @property
    def n_esquinas(self) -> int:
        return (self.casillas_x - 1) * (self.casillas_y - 1)

    def a_opencv(self):
        import cv2

        dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.diccionario))
        return cv2.aruco.CharucoBoard((int(self.casillas_x), int(self.casillas_y)), float(self.lado_mm),
                                      float(self.marcador_mm), dic)

    def puntos(self) -> np.ndarray:
        """Coordenadas (mm) de las esquinas interiores en el plano del tablero, (n_esquinas, 2).

        El origen es la esquina superior izquierda del tablero, como en OpenCV.
        """
        return np.asarray(self.a_opencv().getChessboardCorners(), float).reshape(-1, 3)[:, :2]

    def imagen(self, px_por_mm: float) -> np.ndarray:
        """Imagen (gris, uint8) del tablero, sin margen."""
        w = int(round(self.casillas_x * self.lado_mm * px_por_mm))
        h = int(round(self.casillas_y * self.lado_mm * px_por_mm))
        return self.a_opencv().generateImage((w, h), marginSize=0, borderBits=1)

    def como_dict(self) -> dict:
        return dict(casillas_x=self.casillas_x, casillas_y=self.casillas_y, lado_mm=self.lado_mm,
                    marcador_mm=self.marcador_mm, diccionario=self.diccionario)

    @classmethod
    def desde_texto(cls, casillas: str, lado_mm: float, marcador_mm: float, diccionario: str = "DICT_4X4_50"):
        """``casillas`` en la forma ``"7x5"``."""
        try:
            cx, cy = (int(v) for v in casillas.lower().split("x"))
        except ValueError as e:
            raise ValueError(f"casillas debe tener la forma CxF, por ejemplo 7x5 (se dio {casillas!r})") from e
        return cls(cx, cy, float(lado_mm), float(marcador_mm), diccionario)


@dataclass
class Deteccion:
    """Esquinas del tablero halladas en una imagen.

    * ``ids``: índice de cada esquina en :meth:`TableroCharuco.puntos`.
    * ``M``: sus coordenadas en el tablero (mm), (n, 2). Si la imagen está en
      espejo, reflejadas (ver :func:`detectar`).
    * ``m``: su posición en la imagen (px), (n, 2), con el centro del píxel j en j.
    * ``espejo``: si se detectaron en la imagen reflejada.
    """

    ids: np.ndarray
    M: np.ndarray
    m: np.ndarray
    espejo: bool = False

    def __len__(self) -> int:
        return len(self.ids)


def _esquina_limpia(gris: np.ndarray, p: np.ndarray, lado_px: float) -> bool:
    """Comprueba que alrededor de ``p`` se vea una esquina de tablero completa (una «X»).

    Se leen las intensidades en dos círculos de radio 0.08 y 0.14 veces el lado de la
    casilla en la imagen (menos de 0.177, para no entrar en el marcador de las casillas
    blancas). En una esquina limpia cada círculo cruza cuatro arcos que alternan claro y
    oscuro, de amplitud parecida (de 40 a 140 grados con la perspectiva). Si algo tapa
    parte de la esquina (una mano, la boquilla) o el borde de la imagen la corta, el
    patrón no tiene cuatro arcos alternos y la esquina se descarta, porque su posición
    refinada no sería fiable.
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


def _detectar_crudo(gris: np.ndarray, tablero: TableroCharuco, min_esquinas: int):
    """``(ids, m)`` de la mejor de varias versiones de la imagen, o None."""
    import cv2

    # minMarkers = 1: una esquina se acepta con un solo marcador vecino visible (con 2,
    # el valor por defecto, se pierden casi todas las esquinas junto a la boquilla);
    # cornerSubPix la refina y el control de esquina limpia descarta las dudosas.
    param = cv2.aruco.CharucoParameters()
    param.minMarkers = 1
    param.tryRefineMarkers = True
    det = cv2.aruco.CharucoDetector(tablero.a_opencv(), param, cv2.aruco.DetectorParameters())
    variantes = [(gris, 1.0), (cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gris), 1.0)]
    if max(gris.shape) <= 2000:     # en imágenes pequeñas, los marcadores se leen mejor ampliados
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
            # centro del píxel j en j: x = (x' + 0.5) / s - 0.5
            m = (esq.reshape(-1, 2).astype(float) + 0.5) / escala - 0.5
            mejor = (ids.ravel().astype(int), m)
    return mejor


def detectar(imagen: np.ndarray, tablero: TableroCharuco, min_esquinas: int = 8,
             espejo: bool | str = "auto") -> Deteccion | None:
    """Detecta las esquinas visibles del tablero en ``imagen`` (BGR o gris).

    Devuelve una :class:`Deteccion`, o ``None`` si quedan menos de ``min_esquinas``
    esquinas limpias o si están casi alineadas (con puntos alineados la pose del
    tablero no queda determinada). Prueba la imagen tal cual, con el contraste
    igualado por zonas y ampliada al doble, y se queda con la que da más esquinas.

    **Imagen en espejo.** Si la cámara entrega la imagen reflejada de izquierda a
    derecha (la opción «espejo» de las cámaras IP), los marcadores se leen al revés
    y casi no se detectan. Con ``espejo="auto"`` se prueba también la imagen
    reflejada y se usa la que dé más esquinas; con ``True`` solo la reflejada y con
    ``False`` solo la original. Las esquinas se devuelven siempre en píxeles de la
    imagen original, y en ese caso las coordenadas del tablero se reflejan,
    ``X -> casillas_x * lado - X``: una cámara que refleja la imagen equivale a una
    cámara normal que mira el mundo reflejado, donde el tablero está reflejado. Las
    distancias sobre un plano no cambian con la reflexión, así que las medidas en
    milímetros siguen siendo correctas.
    """
    import cv2

    gris = np.asarray(imagen)
    if gris.ndim == 3:
        gris = cv2.cvtColor(gris, cv2.COLOR_BGRA2GRAY if gris.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
    if gris.dtype != np.uint8:
        gris = cv2.normalize(gris, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    w = gris.shape[1]
    mejor, reflejada = None, False
    if espejo is not True:
        mejor = _detectar_crudo(gris, tablero, min_esquinas)
    if espejo is True or (espejo == "auto" and (mejor is None or len(mejor[0]) < 0.75 * tablero.n_esquinas)):
        r = _detectar_crudo(np.ascontiguousarray(gris[:, ::-1]), tablero, min_esquinas)
        if r is not None and (mejor is None or len(r[0]) > len(mejor[0])):
            ids, m = r
            m = m.copy()
            m[:, 0] = (w - 1) - m[:, 0]          # centro del píxel j en j: j -> w - 1 - j
            mejor, reflejada = (ids, m), True
    if mejor is None:
        return None
    ids, m = mejor
    # descarta las esquinas tapadas en parte o cortadas por el borde de la imagen
    if len(m) >= 2:
        d = np.linalg.norm(m[:, None, :] - m[None, :, :], axis=2)
        np.fill_diagonal(d, np.inf)
        lado_px = float(np.median(d.min(axis=1)))
        limpia = np.array([_esquina_limpia(gris, q, lado_px) for q in m])
        ids, m = ids[limpia], m[limpia]
    if len(ids) < min_esquinas:
        return None
    M = tablero.puntos()[ids].copy()
    if reflejada:
        M[:, 0] = tablero.casillas_x * tablero.lado_mm - M[:, 0]
    sv = np.linalg.svd(M - M.mean(axis=0), compute_uv=False)
    if sv[1] < 0.15 * sv[0]:
        return None
    return Deteccion(ids, M, m, reflejada)


def generar_pdf(tablero: TableroCharuco, pagina: str, salida: str) -> None:
    """Página apaisada a tamaño real con el tablero centrado y una barra de 100 mm (necesita matplotlib)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    W, H = PAGINAS[pagina]
    bw, bh = tablero.casillas_x * tablero.lado_mm, tablero.casillas_y * tablero.lado_mm
    if bw > W - 20 or bh > H - 24:
        raise ValueError(f"un tablero de {bw:.0f} x {bh:.0f} mm no cabe en {pagina} con margen; reduzca el lado")
    img = tablero.imagen(px_por_mm=20)               # 508 ppp: bordes nítidos al imprimir
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    x0, y0 = (W - bw) / 2.0, (H - bh) / 2.0
    ax.imshow(img, cmap="gray", vmin=0, vmax=255, extent=(x0, x0 + bw, y0, y0 + bh), interpolation="nearest")
    yb = max(3.0, y0 / 2.0 - 1.0)
    ax.add_patch(Rectangle((10.0, yb), 100.0, 1.2, color="black", lw=0))
    ax.text(112.0, yb + 0.6, "100 mm: compruebe con una regla", va="center", fontsize=7)
    fig.savefig(salida)
    plt.close(fig)
