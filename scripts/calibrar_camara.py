#!/usr/bin/env python3
"""Calibra la cámara con fotos de un tablero (método de Zhang, problema P1).

Con un tablero ChArUco (recomendado: sirve aunque el tablero se vea solo en parte):

    python scripts/calibrar_camara.py "fotos/*.png" --charuco 7x5 --lado-mm 32 --marcador-mm 24 \\
        --sin-gamma --salida calibracion.json --guardar-esquinas revision/

Con un tablero de ajedrez (hay que ver todas sus esquinas interiores):

    python scripts/calibrar_camara.py "fotos/*.png" --columnas 9 --filas 6 --lado-mm 23 \\
        --salida calibracion.json

Opcionalmente, con una foto del tablero apoyado sobre la superficie de trabajo,
guarda también dónde está ese plano respecto a la cámara:

    ... --foto-plano tablero_en_mesa.png --altura-mm 0 --salida-plano plano.json

Consejos: de 15 a 40 fotos, con el tablero quieto, rígido, inclinado en direcciones
distintas (hasta unos 45 grados) y pasando por toda la imagen, incluidas las
esquinas; cámara con el enfoque fijo, sin estabilización de video y a la misma
resolución con la que se va a medir.
"""
import argparse
import glob
import os
import sys

import _ruta  # noqa: F401
import numpy as np
import cv2

from calibracion_camara.calibracion import (calibrar_imagenes, detectar_esquinas, detectar_charuco, estimar_pose,
                                      puntos_tablero, Cotas, TableroCharuco)
from calibracion_camara.plano import PlanoReferencia


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("imagenes", help="patrón de archivos entre comillas, p. ej. \"fotos/*.jpg\"")
    ap.add_argument("--columnas", type=int, help="tablero de ajedrez: esquinas interiores a lo ancho")
    ap.add_argument("--filas", type=int, help="tablero de ajedrez: esquinas interiores a lo alto")
    ap.add_argument("--lado-mm", type=float, required=True, help="lado real de una casilla (mm)")
    ap.add_argument("--charuco", metavar="CxF",
                    help="tablero ChArUco de C x F CASILLAS (p. ej. 7x5); sirve aunque el tablero se vea en parte")
    ap.add_argument("--marcador-mm", type=float, help="ChArUco: lado real del marcador (mm)")
    ap.add_argument("--diccionario", default="DICT_4X4_50", help="ChArUco: diccionario de marcadores")
    ap.add_argument("--salida", default="calibracion.json")
    ap.add_argument("--sin-gamma", action="store_true", help="fija gamma = 0 (píxeles rectangulares)")
    ap.add_argument("--coef-dist", type=int, default=2, choices=(0, 1, 2), help="coeficientes de distorsión radial")
    ap.add_argument("--huber", type=float, default=None, metavar="PX",
                    help="usa la pérdida robusta de Huber con esta escala en píxeles (p. ej. 1.0)")
    ap.add_argument("--gamma-max", type=float, default=1.0, help="cota del sesgo (px)")
    ap.add_argument("--k-max", type=float, default=1.0, help="cota de la distorsión")
    ap.add_argument("--guardar-esquinas", metavar="CARPETA", help="guarda las fotos con las esquinas dibujadas")
    ap.add_argument("--foto-plano", help="foto del tablero apoyado sobre el plano de referencia (la superficie de trabajo)")
    ap.add_argument("--altura-mm", type=float, default=0.0,
                    help="altura del plano que se medirá sobre la cara del tablero (mm); 0 si es el mismo plano")
    ap.add_argument("--salida-plano", default="plano.json")
    a = ap.parse_args()

    rutas = sorted(glob.glob(a.imagenes))
    if not rutas:
        sys.exit(f"no hay archivos que coincidan con {a.imagenes!r}")
    imagenes = []
    for r in rutas:
        img = cv2.imread(r)
        if img is None:
            print(f"  no se pudo leer {r}; se omite")
            continue
        imagenes.append((r, img))
    if a.charuco:
        try:
            cx, cy = (int(v) for v in a.charuco.lower().split("x"))
        except ValueError:
            sys.exit("--charuco debe tener la forma CxF, por ejemplo 7x5")
        if a.marcador_mm is None:
            sys.exit("con --charuco hay que dar --marcador-mm")
        charuco = TableroCharuco(cx, cy, a.lado_mm, a.marcador_mm, a.diccionario)
        patron = None
    else:
        if a.columnas is None or a.filas is None:
            sys.exit("indique --columnas y --filas (tablero de ajedrez) o --charuco (tablero ChArUco)")
        charuco = None
        patron = (a.columnas, a.filas)

    def detectar(img):
        """(M, m) del tablero en la imagen, o None."""
        if charuco is not None:
            return detectar_charuco(img, charuco)
        esq = detectar_esquinas(img, patron)
        return None if esq is None else (puntos_tablero(a.columnas, a.filas, a.lado_mm), esq)

    kw = dict(estimar_gamma=not a.sin_gamma, n_coef_dist=a.coef_dist,
              cotas=Cotas(gamma_max=a.gamma_max, k_max=a.k_max))
    if a.huber:
        kw.update(perdida="huber", escala_huber=a.huber)
    try:
        print(f"Buscando el tablero en {len(imagenes)} imágenes...", flush=True)

        def progreso(i, n, ok):
            print(f"  [{i + 1}/{n}] {os.path.basename(imagenes[i][0])}: {'tablero' if ok else 'sin tablero'}", flush=True)

        res, idx = calibrar_imagenes([im for _, im in imagenes], patron, a.lado_mm, charuco=charuco,
                                     progreso=progreso, **kw)
    except ValueError as e:
        sys.exit(f"error: {e}")

    print(f"Tablero detectado en {len(idx)} de {len(imagenes)} imágenes.")
    print(res.resumen())
    print("  RMS por imagen (px):")
    for j, k in enumerate(res.imagenes_usadas):
        print(f"    {imagenes[idx[k]][0]}: {res.rms_por_imagen[j]:.3f}")
    print("  Convergencia (iteración, F en px^2, lambda, gradiente escalado):")
    print(f"    {0:3d}  {res.costo_inicial:14.6f}   (punto inicial: pasos 4 y 5 de Zhang)")
    for h in res.historial:
        print(f"    {h['iteracion']:3d}  {h['costo']:14.6f}  {h['lambda_']:.2e}  {h['norma_gradiente']:.2e}")
    r = res.restricciones
    print(f"  Restricciones: ortogonalidad máx. {r['R1_ortogonalidad_max']:.1e}; det mín. {r['R2_det_min']:.6f}; "
          f"profundidad mín. {r['R3_profundidad_min_mm']:.1f} mm; ||t|| máx. {r['R6_norma_t_max_mm']:.1f} mm; "
          f"cotas activas: {r['R4_R5_cotas_activas'] or 'ninguna'}")
    res.guardar(a.salida)
    print(f"Guardado: {a.salida}" + ("" if res.fiable else "  (NO FIABLE: vea los avisos; el programa termina con código 2)"))

    if a.guardar_esquinas:
        os.makedirs(a.guardar_esquinas, exist_ok=True)
        for j, k in enumerate(res.imagenes_usadas):
            ruta, img = imagenes[idx[k]]
            vis = img.copy()
            R, t = res.poses[j]
            d = detectar(img)
            if d is not None:
                M, esq = d
                for p in res.camara.proyectar(R, t, M):
                    cv2.circle(vis, (int(round(p[0])), int(round(p[1]))), 4, (0, 0, 255), 1)
                for p in esq:
                    cv2.drawMarker(vis, (int(round(p[0])), int(round(p[1]))), (0, 255, 0), cv2.MARKER_CROSS, 8, 1)
                cv2.circle(vis, (int(round(esq[0][0])), int(round(esq[0][1]))), 10, (255, 0, 0), 2)  # origen
            cv2.imwrite(os.path.join(a.guardar_esquinas, os.path.basename(ruta)), vis)
        print(f"Esquinas dibujadas en {a.guardar_esquinas}/ (cruz verde: detectada; círculo rojo: modelo; "
              "círculo azul: origen del tablero)")

    if a.foto_plano:
        img = cv2.imread(a.foto_plano)
        if img is None:
            sys.exit(f"no se pudo leer {a.foto_plano}")
        d = detectar(img)
        if d is None:
            sys.exit(f"no se detectó el tablero en {a.foto_plano}")
        M, esq = d
        R, t, rms = estimar_pose(res.camara, M, esq)
        plano = PlanoReferencia(R, t, a.altura_mm)
        plano.guardar(a.salida_plano)
        eje = R[:, 2] if R[2, 2] > 0 else -R[:, 2]
        print(f"Plano de referencia: RMS {rms:.3f} px; cámara a {plano.altura_camara_mm:.1f} mm del plano medido; "
              f"inclinación del eje óptico respecto a la normal del plano: {np.degrees(np.arccos(abs(eje[2]))):.1f} grados")
        print(f"Guardado: {a.salida_plano}")
    if not res.fiable:
        sys.exit(2)


if __name__ == "__main__":
    main()
