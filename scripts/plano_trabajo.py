#!/usr/bin/env python3
"""Ubica el plano de trabajo (la cama o una capa) respecto a la cámara calibrada y prueba la medida en mm.

Con la cámara en su posición de trabajo, una foto del tablero apoyado sobre la
superficie da la pose de ese plano (plano.json). Con ella, cada píxel se lleva a
milímetros sobre el plano.

Opcionalmente, mide el error en milímetros:

* --prueba: otras fotos con el tablero movido y girado sobre la misma superficie;
  se comparan las distancias medidas entre esquinas con las reales.
* --longitudes: un CSV con objetos de longitud conocida apoyados en el plano
  (columnas imagen,u1,v1,u2,v2,mm: los píxeles de los dos extremos y la longitud).

Ejemplo (PowerShell, una línea):

    py -3.12 scripts/plano_trabajo.py resultados/calibracion.json plano/tablero_en_cama.png --prueba "plano/prueba_*.png" --salida resultados/plano.json

--altura-mm desplaza el plano medido sobre la cara del tablero (positiva hacia la
cámara): por ejemplo, la altura de una capa impresa menos el grosor del tablero.
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from calibracion_camara import PlanoTrabajo, TableroCharuco, cargar_camara, detectar  # noqa: E402
from calibracion_camara.validacion import (errores_longitud, errores_longitudes_csv, leer_longitudes_csv,  # noqa: E402
                                           resumir, zona_imagen)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("calibracion", help="calibracion.json de scripts/calibrar.py")
    ap.add_argument("foto", help="foto del tablero apoyado sobre la superficie de trabajo")
    ap.add_argument("--altura-mm", type=float, default=0.0, help="altura del plano medido sobre la cara del tablero (mm)")
    ap.add_argument("--prueba", metavar="PATRON", help="fotos del tablero movido sobre el mismo plano (entre comillas)")
    ap.add_argument("--longitudes", metavar="CSV", help="longitudes medidas a mano: imagen,u1,v1,u2,v2,mm")
    ap.add_argument("--tablero", default=None, metavar="CxF", help="casillas del tablero (por defecto, el de la calibración)")
    ap.add_argument("--lado-mm", type=float, default=None, help="lado de la casilla (mm)")
    ap.add_argument("--marcador-mm", type=float, default=None, help="lado del marcador (mm)")
    ap.add_argument("--salida", default="plano.json")
    a = ap.parse_args()

    cam = cargar_camara(a.calibracion)
    with open(a.calibracion, encoding="utf-8") as fh:
        meta = json.load(fh)
    t = meta.get("tablero", {})
    tab = TableroCharuco.desde_texto(a.tablero or f"{t.get('casillas_x', 7)}x{t.get('casillas_y', 5)}",
                                     a.lado_mm or t.get("lado_mm", 32.0), a.marcador_mm or t.get("marcador_mm", 24.0),
                                     t.get("diccionario", "DICT_4X4_50"))
    espejo = meta.get("espejo", "auto")

    def leer(ruta):
        img = cv2.imread(ruta)
        if img is None:
            sys.exit(f"no se pudo leer {ruta}")
        if img.shape[:2] != (cam.alto, cam.ancho):
            sys.exit(f"{ruta} es de {img.shape[1]} x {img.shape[0]} px, pero la calibración es de "
                     f"{cam.ancho} x {cam.alto}: hay que usar el mismo tamaño de imagen")
        return detectar(img, tab, espejo=espejo)

    d = leer(a.foto)
    if d is None:
        sys.exit(f"no se detectó el tablero en {a.foto}")
    plano = PlanoTrabajo.desde_foto(cam, d.M, d.m, a.altura_mm)
    centro = np.array([[cam.cx, cam.cy]])
    print(f"Plano: {len(d)} esquinas, RMS {plano.rms_px:.3f} px; cámara a {plano.distancia_camara_mm:.1f} mm del plano, "
          f"eje óptico inclinado {plano.inclinacion_grados:.1f}° respecto a su normal; "
          f"{plano.mm_por_pixel(cam, centro)[0]:.3f} mm por píxel en el centro de la imagen")
    extra = dict(foto=os.path.basename(a.foto), calibracion=os.path.abspath(a.calibracion))

    if a.prueba:
        rutas = sorted(glob.glob(a.prueba))
        if not rutas:
            sys.exit(f"--prueba: no hay archivos que coincidan con {a.prueba!r}")
        real, med, zon = [], [], []
        for r in rutas:
            dp = leer(r)
            if dp is None:
                print(f"   {os.path.basename(r)}: sin tablero")
                continue
            e = errores_longitud(cam, plano, dp.M, dp.m, 2.0 * tab.lado_mm)
            real.append(e["real"])
            med.append(e["medida"])
            zon.append(zona_imagen(e["uv_medio"], cam.ancho, cam.alto))
        if real:
            s = resumir(np.concatenate(real), np.concatenate(med), np.concatenate(zon))
            extra["longitud_tablero"] = s
            print(f"Longitudes entre esquinas ({s['n']} medidas): sesgo {s['sesgo_mm']:+.3f} mm, desv. "
                  f"{s['desv_mm']:.3f} mm, máx. |e| {s['max_abs_mm']:.3f} mm ({s['rel_pct']:.2f} %)")
            for z, v in s.get("por_zona", {}).items():
                print(f"   {z}: sesgo {v['sesgo_mm']:+.3f} mm, desv. {v['desv_mm']:.3f} mm ({v['n']})")
    if a.longitudes:
        e = errores_longitudes_csv(cam, plano, leer_longitudes_csv(a.longitudes))
        s = resumir(e["real"], e["medida"], zona_imagen(e["uv_medio"], cam.ancho, cam.alto))
        extra["longitud_csv"] = s
        print(f"Longitudes del CSV ({s['n']}): sesgo {s['sesgo_mm']:+.3f} mm, desv. {s['desv_mm']:.3f} mm, "
              f"máx. |e| {s['max_abs_mm']:.3f} mm")
    plano.guardar(a.salida, **extra)
    print(f"Guardado {a.salida}")


if __name__ == "__main__":
    main()
