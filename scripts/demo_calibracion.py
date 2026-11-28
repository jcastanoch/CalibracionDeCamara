#!/usr/bin/env python3
"""Demostración con imágenes sintéticas de verdad conocida.

1. Calibra una cámara simulada con 12 fotos de un tablero de ajedrez y compara el
   resultado con los valores verdaderos, con ``cv2.calibrateCamera`` y con el
   problema (P1) literal resuelto por SLSQP (si SciPy está instalado).
2. Calibra la misma cámara con 14 fotos de un tablero ChArUco con el centro tapado.

    python scripts/demo_calibracion.py
"""
import time

import _ruta  # noqa: F401
import numpy as np
import cv2

from calibracion_camara import Camara, calibrar_imagenes, puntos_tablero, detectar_esquinas, TableroCharuco
from calibracion_camara.calibracion import inicializar
from calibracion_camara.sintetico import poses_aleatorias, imagen_tablero, rayos_camara, _corte_plano, degradar

NOMBRES = ["alpha", "beta", "gamma", "u0", "v0", "k1", "k2"]


def titulo(t):
    print("\n" + t + "\n" + "=" * len(t))


def tabla(cam_real, res, columnas):
    cab = "  parámetro    verdadero     estimado   ± error est." + "".join(f"{n:>14s}" for n, _ in columnas)
    print(cab)
    for i, nmb in enumerate(NOMBRES):
        fila = f"  {nmb:9s} {cam_real.vector[i]:12.4f} {res.camara.vector[i]:12.4f}   ± {res.error_estandar[nmb]:9.4f} "
        fila += "".join(f"{v[i]:14.4f}" for _, v in columnas)
        print(fila)


def ajedrez(cam_real, rng):
    titulo("1. Tablero de ajedrez de 9 x 6 esquinas, 12 fotos")
    patron, lado = (9, 6), 20.0
    M = puntos_tablero(*patron, lado)
    poses = poses_aleatorias(cam_real, M, 12, rng, distancia=(280.0, 480.0))
    imagenes = [imagen_tablero(cam_real, R, t, *patron, lado, rng) for R, t in poses]
    t0 = time.time()
    res, idx = calibrar_imagenes(imagenes, patron, lado)
    print(f"Tablero detectado en {len(idx)} de {len(imagenes)} imágenes; {time.time() - t0:.2f} s.")
    print(res.resumen())
    esquinas = [detectar_esquinas(imagenes[i], patron) for i in idx]
    obj = [np.c_[M, np.zeros(len(M))].astype(np.float32)] * len(idx)
    rms_cv, K, d, _, _ = cv2.calibrateCamera(obj, [m.astype(np.float32) for m in esquinas],
                                             (cam_real.ancho, cam_real.alto), None, None,
                                             flags=cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3)
    columnas = [("OpenCV", np.array([K[0, 0], K[1, 1], K[0, 1], K[0, 2], K[1, 2], d.ravel()[0], d.ravel()[1]]))]
    try:
        from calibracion_camara.p1_literal import resolver_p1_literal
        a0, p0, _ = inicializar([M] * len(idx), esquinas, cam_real.ancho, cam_real.alto)
        lit = resolver_p1_literal([M] * len(idx), esquinas, cam_real.ancho, cam_real.alto, a0, p0)
        columnas.append(("P1 literal", lit["camara"].vector))
        print(f"(P1) literal con SLSQP: F = {lit['costo']:.6f} frente a F = {res.costo:.6f} de Levenberg-Marquardt.")
    except ImportError:
        print("(SciPy no está instalado: se omite la comprobación con el problema P1 literal)")
    tabla(cam_real, res, columnas)
    print(f"  RMS (px): {res.rms:.4f} (este paquete), {rms_cv:.4f} (OpenCV)")


def charuco(cam_real, rng):
    titulo("2. Tablero ChArUco de 7 x 5 casillas con el centro de la imagen tapado, 14 fotos")
    tab = TableroCharuco(7, 5, 32.0, 24.0)
    ppmm = 8
    tex = tab.tablero_cv().generateImage((7 * 32 * ppmm, 5 * 32 * ppmm), marginSize=0, borderBits=1).astype(np.float32)
    rayos = rayos_camara(cam_real, 2)
    imagenes = []
    for R, t in poses_aleatorias(cam_real, tab.puntos(), 14, rng, distancia=(420.0, 650.0)):
        X, Y, ok = _corte_plano(rayos, R, t, 0.0)
        img = cv2.remap(tex, (X * ppmm).astype(np.float32), (Y * ppmm).astype(np.float32), cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=235.0)
        img[~ok | (X < -40) | (Y < -40) | (X > 7 * 32 + 40) | (Y > 5 * 32 + 40)] = 120.0
        img = cv2.resize(img, (cam_real.ancho, cam_real.alto), interpolation=cv2.INTER_AREA)
        cv2.circle(img, (cam_real.ancho // 2, cam_real.alto // 2), 90, 90.0, -1)       # la «boquilla»
        imagenes.append(degradar(img, rng, 0.8, 2.0))
    res, idx = calibrar_imagenes(imagenes, None, None, charuco=tab, estimar_gamma=False)
    print(f"Tablero detectado en {len(idx)} de {len(imagenes)} imágenes.")
    print(res.resumen())
    tabla(cam_real, res, [])


def main():
    rng = np.random.default_rng(2024)
    cam_real = Camara(992.0, 989.0, 0.0, 487.0, 352.0, -0.12, 0.05, 960, 720)
    ajedrez(cam_real, rng)
    charuco(cam_real, rng)


if __name__ == "__main__":
    main()
