#!/usr/bin/env python3
"""Calibra la cámara (ojo de pez) desde un video del tablero ChArUco, o desde una carpeta de fotos.

Pasos:

1. Fotogramas: elige del video fotogramas nítidos y distintos entre sí y los guarda
   en <salida>/fotogramas/ (si la fuente es una carpeta de fotos, se salta).
2. Detección: busca el tablero en esa carpeta; <salida>/esquinas/ muestra cada foto
   con sus esquinas marcadas.
3. Calibración con todas las fotos -> <salida>/calibracion.json.
4. Validación cruzada en K grupos: calibra sin un grupo y mide el error en ese
   grupo, por turnos. Es la nota de «examen» de la calibración.
5. Informe en pantalla y en <salida>/informe.txt, datos en resumen.json y CSV, y
   gráficas (si está matplotlib).

Ejemplo (PowerShell, una línea; tablero ChArUco de 7 x 5 casillas de 32 mm con marcadores de 24 mm):

    py -3.12 scripts/calibrar.py videosCalibracion/video1.mp4 --lado-mm 32 --marcador-mm 24 --salida resultados

Mida el lado de la casilla y del marcador con calibrador en el tablero impreso.
Se pueden dar varios videos, siempre que tengan el mismo tamaño de imagen.
"""
import argparse
import csv
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np  # noqa: E402

from calibracion_camara import TableroCharuco, calibrar, detectar_en_fotos, extraer_fotogramas  # noqa: E402
from calibracion_camara.fotogramas import EXT_IMAGEN, EXT_VIDEO  # noqa: E402
from calibracion_camara.validacion import ZONAS, cobertura, validacion_cruzada, zona_imagen  # noqa: E402


class Informe:
    """Escribe en pantalla y en ``informe.txt`` a la vez."""

    def __init__(self, ruta):
        self.f = open(ruta, "w", encoding="utf-8")

    def __call__(self, s=""):
        print(s, flush=True)
        self.f.write(s + "\n")
        self.f.flush()


def _f(v, d=3):
    return "-" if v is None or not np.isfinite(v) else f"{v:.{d}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fuente", nargs="+", help="video(s) del tablero, o una carpeta de fotos o un patrón entre comillas")
    ap.add_argument("--tablero", default="7x5", metavar="CxF", help="casillas del tablero ChArUco (por defecto 7x5)")
    ap.add_argument("--lado-mm", type=float, default=32.0, help="lado de la casilla, medido con calibrador (mm)")
    ap.add_argument("--marcador-mm", type=float, default=24.0, help="lado del marcador, medido con calibrador (mm)")
    ap.add_argument("--diccionario", default="DICT_4X4_50", help="diccionario de los marcadores ArUco")
    ap.add_argument("--espejo", choices=("auto", "si", "no"), default="auto",
                    help="imagen reflejada de izquierda a derecha: auto (se detecta), si, no")
    ap.add_argument("--grupos", type=int, default=5, help="K de la validación cruzada (por defecto 5)")
    ap.add_argument("--paso", type=int, default=5, help="revisar 1 de cada N fotogramas del video (por defecto 5)")
    ap.add_argument("--max-fotos", type=int, default=40, help="máximo de fotogramas a extraer (por defecto 40)")
    ap.add_argument("--separacion", type=float, default=0.04,
                    help="separación mínima entre fotogramas elegidos, fracción de la diagonal (por defecto 0.04)")
    ap.add_argument("--salida", default="resultados_calibracion", help="carpeta de resultados")
    a = ap.parse_args()

    try:
        tab = TableroCharuco.desde_texto(a.tablero, a.lado_mm, a.marcador_mm, a.diccionario)
    except ValueError as e:
        sys.exit(str(e))
    espejo = {"auto": "auto", "si": True, "no": False}[a.espejo]
    os.makedirs(a.salida, exist_ok=True)
    log = Informe(os.path.join(a.salida, "informe.txt"))
    decir = lambda s: log("   " + s)  # noqa: E731
    log("Calibración de cámara (ojo de pez, Kannala–Brandt)")
    log(f"Fuente: {' '.join(a.fuente)}")
    log(f"Tablero ChArUco {tab.casillas_x} x {tab.casillas_y} casillas de {tab.lado_mm:g} mm, "
        f"marcadores de {tab.marcador_mm:g} mm ({tab.diccionario})")
    t0 = time.time()

    # -- 1. fotogramas -------------------------------------------------------
    es_video = all(os.path.isfile(f) and f.lower().endswith(EXT_VIDEO) for f in a.fuente)
    if es_video:
        log("\n1. Fotogramas del video")
        try:
            rutas, info = extraer_fotogramas(a.fuente, tab, os.path.join(a.salida, "fotogramas"), paso=a.paso,
                                             max_fotos=a.max_fotos, separacion=a.separacion, espejo=espejo,
                                             progreso=decir)
        except ValueError as e:
            sys.exit(str(e))
        decir(f"{info['revisados_con_tablero']} fotogramas revisados con tablero, {info['nitidos']} nítidos; "
              f"se eligen {info['elegidos']} distintos entre sí -> {os.path.join(a.salida, 'fotogramas')}")
    else:
        log("\n1. Fotos ya extraídas")
        if len(a.fuente) == 1 and os.path.isdir(a.fuente[0]):
            rutas = sorted(p for p in glob.glob(os.path.join(a.fuente[0], "*")) if p.lower().endswith(EXT_IMAGEN))
        else:
            rutas = sorted(p for f in a.fuente for p in glob.glob(f) if p.lower().endswith(EXT_IMAGEN))
        if not rutas:
            sys.exit("no hay fotos en la fuente indicada")
        decir(f"{len(rutas)} fotos")

    # -- 2. detección ----------------------------------------------------------
    log("\n2. Tablero en las fotos")
    try:
        fotos, (ancho, alto), sin = detectar_en_fotos(rutas, tab, espejo, os.path.join(a.salida, "esquinas"), decir)
    except ValueError as e:
        sys.exit(str(e))
    if len(fotos) < max(10, 2 * a.grupos):
        sys.exit(f"solo {len(fotos)} fotos con tablero: hacen falta al menos {max(10, 2 * a.grupos)}")
    m_todas = np.concatenate([f.m for f in fotos])
    zonas = zona_imagen(m_todas, ancho, alto)
    cob, _ = cobertura(m_todas, ancho, alto)
    en_espejo = fotos[0].det.espejo
    decir(f"{len(fotos)} fotos con tablero" + (f" ({len(sin)} sin tablero)" if sin else "")
          + f"; {len(m_todas)} esquinas, de {min(len(f.m) for f in fotos)} a {max(len(f.m) for f in fotos)} "
            f"por foto; imagen de {ancho} x {alto} px")
    decir("esquinas por zona: " + ", ".join(f"{z} {int(np.sum(zonas == z))}" for z in ZONAS)
          + f"; cobertura de la imagen: {cob:.0%} de 8 x 6 celdas")
    avisos = []
    if en_espejo:
        avisos.append("la imagen está en ESPEJO (reflejada de izquierda a derecha). La calibración vale solo para "
                      "imágenes con el mismo espejo; revise en la cámara Configuración > Imagen > Espejo (Mirror).")
    if cob < 0.6:
        avisos.append(f"el tablero pasó solo por el {cob:.0%} de la imagen: en las zonas vacías el modelo extrapola. "
                      "Grabe otra vez llevando el tablero también a las orillas y esquinas.")
    if np.sum(zonas == "orilla") < 0.1 * len(m_todas):
        avisos.append("pocas esquinas en la orilla de la imagen, que es donde más pesa la distorsión.")

    # -- 3. calibración con todas las fotos ------------------------------------
    log("\n3. Calibración con todas las fotos")
    try:
        cal = calibrar([f.M for f in fotos], [f.m for f in fotos], ancho, alto)
    except ValueError as e:
        sys.exit(f"no se pudo calibrar: {e}")
    cam = cal.camara
    nombres = [f.nombre for f in fotos]
    fov = cam.campos_de_vision()
    decir(f"RMS de reproyección: {cal.rms:.3f} px ({len(cal.usadas)} de {len(fotos)} fotos, {cal.n_esquinas} esquinas)")
    for av in cal.avisos:
        decir(f"aviso: {av}")
    decir(f"campos de visión: horizontal {_f(fov['horizontal'], 1)}°, vertical {_f(fov['vertical'], 1)}°, "
          f"diagonal {_f(fov['diagonal'], 1)}°")

    # -- 4. validación cruzada -------------------------------------------------
    usadas = cal.usadas
    log(f"\n4. Validación cruzada en {min(a.grupos, len(usadas))} grupos")
    try:
        vc = validacion_cruzada([fotos[i].M for i in usadas], [fotos[i].m for i in usadas], ancho, alto,
                                a.grupos, camara_total=cam, nombres=[nombres[i] for i in usadas])
    except ValueError as e:
        sys.exit(str(e))
    for fl in vc["fallos"]:
        decir(f"aviso: {fl}")
    g = np.array(vc["rms_por_grupo_px"], float)
    decir(f"error en fotos apartadas: RMS {vc['rms_px']:.3f} px, mediana {vc['mediana_px']:.3f}, "
          f"95 % {vc['p95_px']:.3f}, máximo {vc['max_px']:.3f} ({vc['esquinas']} esquinas)")
    decir("por grupo: " + ", ".join(_f(x) for x in g) + f"  (media {np.nanmean(g):.3f} ± {np.nanstd(g, ddof=1):.3f})")
    decir("por zona: " + ", ".join(f"{z} {v:.3f}" for z, v in vc["rms_por_zona_px"].items()))
    decir("por distancia al centro (fracción de la media diagonal: RMS / sesgo radial, px):")
    decir("  " + "  ".join(f"{x['desde']:.1f}-{x['hasta']:.1f}: {x['rms_px']:.2f}/{x['sesgo_radial_px']:+.2f}"
                           for x in vc["por_distancia"]))
    e = vc.get("estabilidad_mapa_px", {})
    txt = lambda d: "-" if not d else f"mediana {d['mediana']:.2f}, 95 % {d['p95']:.2f} px"  # noqa: E731
    decir(f"estabilidad de la lente entre grupos: {txt(e.get('con_esquinas'))} donde hubo esquinas; "
          f"{txt(e.get('sin_esquinas'))} donde no")
    if vc["rms_px"] > 1.0:
        avisos.append(f"el error en fotos apartadas ({vc['rms_px']:.2f} px) pasa de 1 px: revise las esquinas "
                      "en esquinas/ (fotos movidas, reflejos) y las medidas del tablero.")
    ext = [x for x in vc["por_distancia"] if x["desde"] >= 0.6]
    if ext and max(abs(x["sesgo_radial_px"]) for x in ext) > 0.5:
        avisos.append("hay sesgo radial de más de 0.5 px hacia la orilla: el modelo no sigue bien la lente allí.")

    log("\n   Parámetros: todas las fotos | media ± desviación entre grupos")
    for nmb, v in cam.parametros().items():
        log(f"     {nmb:>2} = {v:12.5f}   | {vc['parametros_media'][nmb]:12.5f} ± {vc['parametros_desv'][nmb]:.5f}")

    # -- 5. archivos -----------------------------------------------------------
    cal.guardar(os.path.join(a.salida, "calibracion.json"), nombres=nombres, tablero=tab.como_dict(),
                espejo=bool(en_espejo), validacion_cruzada_rms_px=vc["rms_px"])
    vc_json = {k: v for k, v in vc.items() if k not in ("residuos", "uv")}
    with open(os.path.join(a.salida, "resumen.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(fuente=a.fuente, imagen=[ancho, alto], tablero=tab.como_dict(), espejo=bool(en_espejo),
                       fotos=nombres, sin_tablero=sin, cobertura=cob, camara=cam.a_dict(), campos_de_vision=fov,
                       rms_calibracion_px=cal.rms, validacion_cruzada=vc_json, avisos=avisos + cal.avisos),
                  fh, indent=2, ensure_ascii=False)
    with open(os.path.join(a.salida, "validacion_por_foto.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["foto", "grupo", "rms_px"])
        w.writeheader()
        w.writerows(dict(r, rms_px=f"{r['rms_px']:.4f}") for r in vc["por_foto"])
    with open(os.path.join(a.salida, "residuos.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["u", "v", "du", "dv", "zona"])
        for q, d, z in zip(vc["uv"], vc["residuos"], zona_imagen(vc["uv"], ancho, alto)):
            w.writerow([f"{q[0]:.2f}", f"{q[1]:.2f}", f"{d[0]:.4f}", f"{d[1]:.4f}", z])
    try:
        from calibracion_camara.graficas import graficar_validacion
        graficas = graficar_validacion(a.salida, vc, m_todas, ancho, alto)
    except ImportError:
        graficas = []
        log("\n   (sin matplotlib no hay gráficas; instálelo con  py -3.12 -m pip install matplotlib)")

    log("\nAvisos:" if avisos else "\nSin avisos.")
    for av in avisos:
        log(f"   - {av}")
    log(f"\nResultados en {a.salida}: calibracion.json, informe.txt, resumen.json, validacion_por_foto.csv, "
        f"residuos.csv, esquinas/" + (", fotogramas/" if es_video else "") + "".join(", " + g_ for g_ in graficas)
        + f"  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
