#!/usr/bin/env python3
"""Genera un tablero de ajedrez para imprimir y calibrar la cámara.

Ejemplo (tablero de 10 x 7 casillas de 25 mm, es decir, 9 x 6 esquinas interiores):

    python scripts/generar_tablero.py --columnas 9 --filas 6 --lado-mm 25 --salida tablero.png

Con una salida ``.pdf`` se genera una página A4, A3, carta o doble carta apaisada a tamaño real, con una
barra de 100 mm para comprobar la escala de la impresión (necesita matplotlib):

    python scripts/generar_tablero.py --lado-mm 25 --pagina A4 --salida tablero_A4.pdf

Tablero ChArUco (casillas con marcadores ArUco; sirve aunque la boquilla tape una parte):

    python scripts/generar_tablero.py --charuco 7x5 --lado-mm 32 --marcador-mm 24 --pagina carta \
        --salida charuco_7x5_32mm_carta.pdf

Imprímalo SIN «ajustar a la página» (escala 100 %), mida una casilla con un
calibrador y use esa medida real como ``--lado-mm`` al calibrar. Péguelo sobre una
superficie rígida y plana: el método supone que el patrón es exactamente plano.
"""
import argparse

import numpy as np
import cv2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--columnas", type=int, default=9, help="esquinas interiores a lo ancho")
    ap.add_argument("--filas", type=int, default=6, help="esquinas interiores a lo alto")
    ap.add_argument("--lado-mm", type=float, default=25.0, help="lado de cada casilla")
    ap.add_argument("--ppp", type=int, default=300, help="puntos por pulgada de la impresión")
    ap.add_argument("--salida", default="tablero.png")
    ap.add_argument("--pagina", choices=("A4", "A3", "carta", "doble-carta"), default="A4",
                    help="tamaño de página de la salida PDF (carta: 216 x 279 mm; doble carta o tabloide: 279 x 432 mm)")
    ap.add_argument("--charuco", metavar="CxF", help="tablero ChArUco de C x F casillas (p. ej. 7x5)")
    ap.add_argument("--marcador-mm", type=float, help="ChArUco: lado del marcador (por defecto 0.75 de la casilla)")
    ap.add_argument("--diccionario", default="DICT_4X4_50", help="ChArUco: diccionario de marcadores")
    a = ap.parse_args()
    if a.charuco:
        cx, cy = (int(v) for v in a.charuco.lower().split("x"))
        marcador = a.marcador_mm or 0.75 * a.lado_mm
        if not a.salida.lower().endswith(".pdf"):
            raise SystemExit("el tablero ChArUco se genera en PDF: use una salida .pdf")
        return charuco_pdf(cx, cy, a.lado_mm, marcador, a.diccionario, a.pagina, a.salida)
    if a.salida.lower().endswith(".pdf"):
        return tablero_pdf(a.columnas, a.filas, a.lado_mm, a.pagina, a.salida)
    px = int(round(a.lado_mm / 25.4 * a.ppp))
    nx, ny = a.columnas + 1, a.filas + 1
    img = np.full(((ny + 2) * px, (nx + 2) * px), 255, np.uint8)
    for j in range(ny):
        for i in range(nx):
            if (i + j) % 2 == 0:
                img[(j + 1) * px:(j + 2) * px, (i + 1) * px:(i + 2) * px] = 0
    cv2.imwrite(a.salida, img)
    print(f"{a.salida}: {nx} x {ny} casillas de {a.lado_mm} mm, {img.shape[1]} x {img.shape[0]} px a {a.ppp} ppp "
          f"({img.shape[1] / a.ppp * 25.4:.0f} x {img.shape[0] / a.ppp * 25.4:.0f} mm con el margen)")


def tablero_pdf(columnas: int, filas: int, lado_mm: float, pagina: str, salida: str) -> None:
    """Página apaisada a tamaño real con el tablero centrado y una barra de 100 mm."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    W, H = {"A4": (297.0, 210.0), "A3": (420.0, 297.0), "carta": (279.4, 215.9), "doble-carta": (431.8, 279.4)}[pagina]
    nx, ny = columnas + 1, filas + 1
    bw, bh = nx * lado_mm, ny * lado_mm
    if bw > W - 20 or bh > H - 24:
        raise SystemExit(f"un tablero de {bw:.0f} x {bh:.0f} mm no cabe en {pagina} con margen; reduzca --lado-mm")
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    x0, y0 = (W - bw) / 2.0, (H - bh) / 2.0
    for j in range(ny):
        for i in range(nx):
            if (i + j) % 2 == 0:
                ax.add_patch(Rectangle((x0 + i * lado_mm, y0 + j * lado_mm), lado_mm, lado_mm, color="black", lw=0))
    margen_inf = y0
    yb = max(3.0, margen_inf / 2.0 - 1.0)
    ax.add_patch(Rectangle((10.0, yb), 100.0, 1.2, color="black", lw=0))
    ax.text(112.0, yb + 0.6, "100 mm: compruebe con una regla", va="center", fontsize=7)
    fig.savefig(salida)
    plt.close(fig)
    print(f"{salida}: {nx} x {ny} casillas de {lado_mm:g} mm ({bw:.0f} x {bh:.0f} mm) en {pagina} apaisado")


def charuco_pdf(cx: int, cy: int, lado_mm: float, marcador_mm: float, diccionario: str, pagina: str,
                salida: str) -> None:
    """Página apaisada a tamaño real con un tablero ChArUco centrado y una barra de 100 mm."""
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from calibracion_camara.calibracion import TableroCharuco

    W, H = {"A4": (297.0, 210.0), "A3": (420.0, 297.0), "carta": (279.4, 215.9), "doble-carta": (431.8, 279.4)}[pagina]
    bw, bh = cx * lado_mm, cy * lado_mm
    if bw > W - 20 or bh > H - 24:
        raise SystemExit(f"un tablero de {bw:.0f} x {bh:.0f} mm no cabe en {pagina} con margen; reduzca --lado-mm")
    tab = TableroCharuco(cx, cy, lado_mm, marcador_mm, diccionario)
    ppmm = 20                                       # 508 ppp: bordes nítidos al imprimir
    img = tab.tablero_cv().generateImage((int(bw * ppmm), int(bh * ppmm)), marginSize=0, borderBits=1)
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
    print(f"{salida}: ChArUco {cx} x {cy} casillas de {lado_mm:g} mm, marcadores de {marcador_mm:g} mm, "
          f"({bw:.0f} x {bh:.0f} mm) en {pagina} apaisado")


if __name__ == "__main__":
    main()
