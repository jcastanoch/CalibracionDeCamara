#!/usr/bin/env python3
"""Genera un tablero ChArUco en PDF, a tamaño real, para imprimir.

Ejemplo (PowerShell, una línea): tablero de 7 x 5 casillas de 32 mm con marcadores de 24 mm, en carta:

    py -3.12 scripts/generar_tablero.py --tablero 7x5 --lado-mm 32 --marcador-mm 24 --pagina carta --salida tableros/charuco_7x5_32mm_carta.pdf

Imprímalo SIN «ajustar a la página» (escala 100 %), compruebe la barra de 100 mm con
una regla, mida una casilla y un marcador con calibrador y use esas medidas al
calibrar. Péguelo sobre una superficie rígida y plana.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from calibracion_camara.tablero import PAGINAS, TableroCharuco, generar_pdf  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tablero", default="7x5", metavar="CxF", help="casillas a lo ancho x a lo alto (por defecto 7x5)")
    ap.add_argument("--lado-mm", type=float, default=32.0, help="lado de la casilla (mm)")
    ap.add_argument("--marcador-mm", type=float, default=None, help="lado del marcador (por defecto 0.75 de la casilla)")
    ap.add_argument("--diccionario", default="DICT_4X4_50", help="diccionario de los marcadores ArUco")
    ap.add_argument("--pagina", choices=tuple(PAGINAS), default="carta", help="tamaño de la página (apaisada)")
    ap.add_argument("--salida", default="charuco.pdf")
    a = ap.parse_args()
    try:
        tab = TableroCharuco.desde_texto(a.tablero, a.lado_mm, a.marcador_mm or 0.75 * a.lado_mm, a.diccionario)
        generar_pdf(tab, a.pagina, a.salida)
    except ValueError as e:
        sys.exit(str(e))
    print(f"{a.salida}: ChArUco {tab.casillas_x} x {tab.casillas_y} casillas de {tab.lado_mm:g} mm, marcadores de "
          f"{tab.marcador_mm:g} mm, en {a.pagina} apaisado")


if __name__ == "__main__":
    main()
