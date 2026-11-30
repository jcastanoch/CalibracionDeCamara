#!/usr/bin/env python3
"""Fabrica fotos sintéticas para probar scripts/comparar_modelos_lente.py antes de tener datos reales.

Simula una cámara como la Hikvision DS-2CD2143G2-I (lente de 2.8 mm, que se comporta
como ojo de pez), reducida a 960 x 540 px, y genera en la carpeta de salida:

* calibracion/: fotos de un tablero ChArUco 7x5 (casillas de 32 mm) por toda la imagen;
* plano/tablero_en_plano.png: el tablero apoyado sobre un plano visto en oblicuo
  (como la cámara del cabezal mira la capa);
* plano/prueba_*.png: el tablero movido y girado sobre ese mismo plano;
* plano/longitudes.csv: segmentos de 50 mm sobre el plano (como una regla), con
  los píxeles de sus extremos.

Como aquí se conoce la verdad, el modelo de ojo de pez debería ganar y medir con
error de centésimas de milímetro. Uso (una sola línea en PowerShell):

    py -3.12 scripts/demo_modelos_lente.py --salida demo_lente
    py -3.12 scripts/comparar_modelos_lente.py "demo_lente/calibracion/*.png" --charuco 7x5 --lado-mm 32
        --marcador-mm 24 --plano demo_lente/plano/tablero_en_plano.png --prueba "demo_lente/plano/prueba_*.png"
        --longitudes demo_lente/plano/longitudes.csv --salida demo_lente/resultados
"""
import argparse
import os

import _ruta  # noqa: F401
import numpy as np
import cv2

from calibracion_camara.calibracion import TableroCharuco
from calibracion_camara.modelo_camara import exp_so3
from calibracion_camara.sintetico import camara_gran_angular, imagen_charuco, poses_cobertura


def poses_sobre_plano(cam, M, Rp, c, n, rng, desplazamiento=(110.0, 70.0), giro_grados=35.0):
    """Poses del tablero apoyado sobre el plano (Rp, c), movido y girado dentro de él."""
    centro = np.r_[M.mean(axis=0), 0.0]
    poses = []
    while len(poses) < n:
        ab = rng.uniform(-1, 1, 2) * desplazamiento
        R = Rp @ exp_so3([0.0, 0.0, np.radians(rng.uniform(-giro_grados, giro_grados))])
        t = c + Rp[:, :2] @ ab - R @ centro
        uv = cam.proyectar(R, t, M)
        if np.all(np.isfinite(uv)) and uv[:, 0].min() > 8 and uv[:, 0].max() < cam.ancho - 8 \
                and uv[:, 1].min() > 8 and uv[:, 1].max() < cam.alto - 8:
            poses.append((R, t))
    return poses


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--salida", default="demo_lente")
    ap.add_argument("--n-calibracion", type=int, default=28)
    ap.add_argument("--n-prueba", type=int, default=8)
    ap.add_argument("--inclinacion-plano", type=float, default=40.0,
                    help="ángulo entre el eje óptico y la normal del plano de medida (grados)")
    ap.add_argument("--semilla", type=int, default=1)
    a = ap.parse_args()

    rng = np.random.default_rng(a.semilla)
    cam = camara_gran_angular()
    tab = TableroCharuco(7, 5, 32.0, 24.0)
    M = tab.puntos()
    os.makedirs(os.path.join(a.salida, "calibracion"), exist_ok=True)
    os.makedirs(os.path.join(a.salida, "plano"), exist_ok=True)

    for k, (R, t) in enumerate(poses_cobertura(cam, M, a.n_calibracion, rng)):
        cv2.imwrite(os.path.join(a.salida, "calibracion", f"cal_{k:02d}.png"), imagen_charuco(cam, R, t, tab, rng))
    print(f"{a.n_calibracion} fotos de calibración en {a.salida}/calibracion/")

    # plano de medida visto en oblicuo, con su origen sobre el eje óptico a 330 mm
    Rp = exp_so3([np.radians(a.inclinacion_plano), 0.0, 0.0])
    c = np.array([0.0, 0.0, 330.0])
    centro = np.r_[M.mean(axis=0), 0.0]
    cv2.imwrite(os.path.join(a.salida, "plano", "tablero_en_plano.png"),
                imagen_charuco(cam, Rp, c - Rp @ centro, tab, rng))
    for k, (R, t) in enumerate(poses_sobre_plano(cam, M, Rp, c, a.n_prueba, rng)):
        cv2.imwrite(os.path.join(a.salida, "plano", f"prueba_{k:02d}.png"), imagen_charuco(cam, R, t, tab, rng))
    print(f"foto del plano y {a.n_prueba} de prueba en {a.salida}/plano/")

    # «reglas» de 50 mm sobre el plano. En el sistema del tablero de la foto del
    # plano, el plano es Z = 0 y el centro del tablero está en ``centro``.
    filas = []
    while len(filas) < 20:
        p = centro[:2] + rng.uniform([-150, -90], [150, 90])
        ang = rng.uniform(0, np.pi)
        q = p + 50.0 * np.array([np.cos(ang), np.sin(ang)])
        uv = cam.proyectar(Rp, c - Rp @ centro, np.array([p, q])) + rng.normal(0, 0.3, (2, 2))
        if np.all(np.isfinite(uv)) and uv[:, 0].min() > 5 and uv[:, 0].max() < cam.ancho - 5 \
                and uv[:, 1].min() > 5 and uv[:, 1].max() < cam.alto - 5:
            filas.append(f"regla_{len(filas):02d},{uv[0, 0]:.2f},{uv[0, 1]:.2f},{uv[1, 0]:.2f},{uv[1, 1]:.2f},50.0")
    with open(os.path.join(a.salida, "plano", "longitudes.csv"), "w", encoding="utf-8") as f:
        f.write("imagen,u1,v1,u2,v2,mm\n" + "\n".join(filas) + "\n")
    print(f"20 longitudes de 50 mm en {a.salida}/plano/longitudes.csv")


if __name__ == "__main__":
    main()
