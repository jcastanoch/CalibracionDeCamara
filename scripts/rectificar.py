#!/usr/bin/env python3
"""Quita el efecto de ojo de pez (rectifica) fotos o videos con la calibración, y muestra que las rectas quedan rectas.

La imagen rectificada es la que habría tomado una cámara ideal sin distorsión: las
rectas del mundo salen rectas. Sirve para ver la imagen sin curvatura y como
demostración de que la calibración es buena.

Prueba de rectitud: en cada foto donde aparece el tablero, sus filas y columnas de
esquinas están sobre rectas del mundo. Se ajusta una recta a cada una y se mide
cuánto se apartan las esquinas de ella (px), en la foto original (curvada por la
lente) y en la rectificada (el tablero se vuelve a detectar en ella). En
<salida>/comparacion/ cada foto aparece al lado de su versión rectificada: en
verde las esquinas unidas en orden y en rojo la recta entre la primera y la
última; en la original se ven separadas (curva) y en la rectificada, encima.

Ejemplos (PowerShell, una línea cada uno):

    py -3.12 scripts/rectificar.py resultados/calibracion.json resultados/fotogramas --salida rectificadas
    py -3.12 scripts/rectificar.py resultados/calibracion.json videosCalibracion/videoCalibracion3.mp4 --salida rectificadas

--balance va de 0 (sin zonas negras, se recortan las esquinas de la imagen) a 1
(se ve todo lo que vio la cámara, con zonas negras y el centro más pequeño).
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from calibracion_camara import TableroCharuco, cargar_camara, detectar  # noqa: E402
from calibracion_camara.fotogramas import EXT_IMAGEN, EXT_VIDEO  # noqa: E402
from calibracion_camara.rectificacion import Rectificador, rectitud  # noqa: E402


def dibujar(img, m, lineas):
    out = img.copy()
    for sel in lineas:
        p = m[sel]
        cv2.line(out, tuple(np.round(p[0]).astype(int)), tuple(np.round(p[-1]).astype(int)), (0, 0, 255), 1,
                 cv2.LINE_AA)
        cv2.polylines(out, [np.round(p).astype(np.int32).reshape(-1, 1, 2)], False, (0, 200, 0), 1, cv2.LINE_AA)
    return out


def lado_a_lado(a, b, texto_a, texto_b):
    h = max(a.shape[0], b.shape[0])
    filas = []
    for x, t in ((a, texto_a), (b, texto_b)):
        x = cv2.copyMakeBorder(x, 28, h - x.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(40, 40, 40))
        cv2.putText(x, t, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        filas.append(x)
    return np.hstack([filas[0], np.full((h + 28, 6, 3), 255, np.uint8), filas[1]])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("calibracion", help="calibracion.json de scripts/calibrar.py")
    ap.add_argument("fuente", nargs="+", help="foto(s), carpeta de fotos, patrón entre comillas, o un video")
    ap.add_argument("--balance", type=float, default=0.0, help="0: sin zonas negras; 1: todo el campo (por defecto 0)")
    ap.add_argument("--ancho", type=int, default=None, help="ancho de la imagen rectificada (px); por defecto, "
                    "el que conserva la resolución del centro")
    ap.add_argument("--paso", type=int, default=25, help="video: comparar 1 de cada N fotogramas (por defecto 25)")
    ap.add_argument("--max-comparaciones", type=int, default=30, help="máximo de comparaciones a guardar")
    ap.add_argument("--salida", default="rectificadas", help="carpeta de resultados")
    a = ap.parse_args()

    cam = cargar_camara(a.calibracion)
    with open(a.calibracion, encoding="utf-8") as fh:
        meta = json.load(fh)
    t = meta.get("tablero", {})
    tab = TableroCharuco(t.get("casillas_x", 7), t.get("casillas_y", 5), t.get("lado_mm", 32.0),
                         t.get("marcador_mm", 24.0), t.get("diccionario", "DICT_4X4_50"))
    espejo = meta.get("espejo", "auto")
    try:
        rect = Rectificador.desde_camara(cam, a.balance, a.ancho)
    except ValueError as e:
        sys.exit(str(e))
    os.makedirs(os.path.join(a.salida, "comparacion"), exist_ok=True)
    print(f"Cámara de {cam.ancho} x {cam.alto} px -> imagen rectificada de {rect.ancho} x {rect.alto} px, "
          f"f' = {rect.f:.1f} px (píxeles cuadrados), balance {a.balance:g}")

    filas = []

    def comparar(nombre, img, rec):
        if len(filas) >= a.max_comparaciones:
            return
        d = detectar(img, tab, espejo=espejo)
        if d is None:
            return
        r0 = rectitud(d.ids, d.m, tab.casillas_x, tab.casillas_y)
        d2 = detectar(rec, tab, espejo=espejo)
        if d2 is not None:
            ids2, m2, como = d2.ids, d2.m, "detectado de nuevo"
        else:                                    # si no se detecta en la rectificada, se llevan las esquinas
            ids2, m2, como = d.ids, rect.puntos(d.m), "esquinas llevadas"
        r1 = rectitud(ids2, m2, tab.casillas_x, tab.casillas_y)
        if not r0["n_lineas"] or not r1["n_lineas"]:
            return
        filas.append(dict(foto=nombre, lineas=r0["n_lineas"], original_rms_px=r0["rms_px"],
                          original_max_px=r0["max_px"], rectificada_rms_px=r1["rms_px"],
                          rectificada_max_px=r1["max_px"], tablero_en_rectificada=como))
        comp = lado_a_lado(dibujar(img, d.m, r0["lineas"]), dibujar(rec, m2, r1["lineas"]),
                           f"original: las esquinas se apartan {r0['rms_px']:.2f} px de la recta",
                           f"rectificada: {r1['rms_px']:.2f} px")
        cv2.imwrite(os.path.join(a.salida, "comparacion", os.path.splitext(nombre)[0] + ".jpg"), comp,
                    [cv2.IMWRITE_JPEG_QUALITY, 92])

    if len(a.fuente) == 1 and a.fuente[0].lower().endswith(EXT_VIDEO):
        cap = cv2.VideoCapture(a.fuente[0])
        if not cap.isOpened():
            sys.exit(f"no se pudo abrir {a.fuente[0]}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        base = os.path.splitext(os.path.basename(a.fuente[0]))[0]
        ruta_video = os.path.join(a.salida, base + "_rectificado.mp4")
        out = cv2.VideoWriter(ruta_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (rect.ancho, rect.alto))
        k = 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            try:
                rec = rect.aplicar(img)
            except ValueError as e:
                sys.exit(f"{a.fuente[0]}: {e}")
            out.write(rec)
            if k % a.paso == 0:
                comparar(f"{base}_f{k:06d}.png", img, rec)
            if k % 1000 == 0:
                print(f"   ... fotograma {k} de {n}", flush=True)
            k += 1
        out.release()
        print(f"Video rectificado: {ruta_video} ({k} fotogramas)")
    else:
        if len(a.fuente) == 1 and os.path.isdir(a.fuente[0]):
            rutas = sorted(p for p in glob.glob(os.path.join(a.fuente[0], "*")) if p.lower().endswith(EXT_IMAGEN))
        else:
            rutas = sorted(p for f in a.fuente for p in glob.glob(f) if p.lower().endswith(EXT_IMAGEN))
        if not rutas:
            sys.exit("no hay fotos en la fuente indicada")
        os.makedirs(os.path.join(a.salida, "rectificadas"), exist_ok=True)
        for r in rutas:
            img = cv2.imread(r)
            if img is None:
                print(f"   no se pudo leer {r}")
                continue
            try:
                rec = rect.aplicar(img)
            except ValueError as e:
                sys.exit(f"{r}: {e}")
            nombre = os.path.basename(r)
            cv2.imwrite(os.path.join(a.salida, "rectificadas", os.path.splitext(nombre)[0] + ".png"), rec)
            comparar(nombre, img, rec)
        print(f"{len(rutas)} fotos rectificadas en {os.path.join(a.salida, 'rectificadas')}")

    if not filas:
        print("No se vio el tablero en ninguna foto: no hay prueba de rectitud.")
        return
    o = np.array([f["original_rms_px"] for f in filas])
    r = np.array([f["rectificada_rms_px"] for f in filas])
    print(f"\nPrueba de rectitud en {len(filas)} fotos con tablero (desvío RMS de las esquinas respecto a la recta "
          f"de su fila o columna):")
    print(f"   original:    mediana {np.median(o):.3f} px, máximo {o.max():.3f} px")
    print(f"   rectificada: mediana {np.median(r):.3f} px, máximo {r.max():.3f} px")
    print("   Con una buena calibración, en la rectificada el desvío es del orden del error de detección "
          "(una o dos décimas de píxel).")
    with open(os.path.join(a.salida, "rectitud.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(calibracion=os.path.abspath(a.calibracion), balance=a.balance,
                       camara_ideal=dict(f=rect.f, cx=rect.cx, cy=rect.cy, ancho=rect.ancho, alto=rect.alto),
                       mediana_original_px=float(np.median(o)), mediana_rectificada_px=float(np.median(r)),
                       fotos=filas), fh, indent=2, ensure_ascii=False)
    print(f"Comparaciones en {os.path.join(a.salida, 'comparacion')}; números en rectitud.json")


if __name__ == "__main__":
    main()
