#!/usr/bin/env python3
"""Extrae fotogramas nítidos de un video para calibrar.

De cada tramo de N fotogramas guarda el más nítido (mayor varianza del laplaciano),
porque en un video con el tablero en movimiento muchos fotogramas salen movidos.

    python scripts/extraer_fotogramas.py video.mp4 30 fotos

guarda un fotograma por cada 30 (uno por segundo a 30 fps) en la carpeta ``fotos``,
con nombres ``fNNNNN.png`` (NNNNN es el número del fotograma en el video).
Lo ideal es obtener de 20 a 40 imágenes: si salen más, use un N mayor.
"""
import os
import sys

import cv2


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    video, cada, carpeta = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    os.makedirs(carpeta, exist_ok=True)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        sys.exit("no se pudo abrir el video")
    print(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), "fotogramas a", round(cap.get(cv2.CAP_PROP_FPS), 1), "fps",
          flush=True)
    i = n = 0
    mejor, nit_max, i_mejor, tam = None, -1.0, 0, "?"
    while True:
        ok, img = cap.read()
        if ok:
            nit = cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
            if nit > nit_max:
                nit_max, mejor, i_mejor = nit, img, i
            tam = f"{img.shape[1]}x{img.shape[0]}"
            i += 1
        if (not ok or i % cada == 0) and mejor is not None:
            cv2.imwrite(os.path.join(carpeta, f"f{i_mejor:05d}.png"), mejor)
            n += 1
            mejor, nit_max = None, -1.0
        if not ok:
            break
    print(n, "imágenes de", tam, "en", carpeta)


if __name__ == "__main__":
    main()
