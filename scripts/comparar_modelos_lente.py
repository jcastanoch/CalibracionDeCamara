#!/usr/bin/env python3
"""Calibra con tres modelos de lente (estándar, racional y ojo de pez) y los compara.

Con las mismas fotos del tablero, ajusta cada modelo y le pone tres notas:

1. Error de reproyección de la calibración (px): sobre las fotos con que se
   ajustó. Es la nota de «tarea»; más parámetros siempre la bajan.
2. Error de reproyección en fotos retenidas (px): fotos que se apartan antes de
   calibrar. Es la nota de «examen» del modelo de lente.
3. Error de longitud conocida (mm): solo si se da la foto del plano de medida
   (--plano) y fotos de prueba sobre ese plano (--prueba) o un CSV con longitudes
   medidas a mano (--longitudes). Es la prueba que más se parece al uso real.

Recomienda el modelo con menor error de longitud (o, si no hay datos de longitud,
con menor error en fotos retenidas); ante un empate (diferencia menor que 10 %),
el de menos parámetros.

Ejemplo con un tablero ChArUco (una sola línea en PowerShell):

    py -3.12 scripts/comparar_modelos_lente.py "fotos/*.png" --charuco 7x5 --lado-mm 32 --marcador-mm 24
        --plano plano/tablero_en_cama.png --prueba "plano/prueba_*.png" --salida comparacion/

Qué fotos tomar:

* Calibración (el primer argumento): de 20 a 40 fotos con el tablero en toda la
  imagen, sobre todo en las orillas y esquinas, inclinado en varias direcciones.
* --plano: una foto con el tablero plano sobre la superficie donde se va a medir
  (por ejemplo, encima de una capa ya impresa), con la cámara en su posición de trabajo.
* --prueba: de 5 a 10 fotos más, con la cámara en la misma posición y el tablero
  movido y girado sobre la misma superficie, pasando por la zona donde se mide.
* --longitudes: opcional, un CSV con columnas imagen,u1,v1,u2,v2,mm: los píxeles de
  los dos extremos de algo de longitud conocida apoyado en el plano (una regla, el
  calibrador abierto) y su longitud real. Los píxeles se pueden leer en Paint.
"""
import argparse
import csv
import glob
import json
import os
import sys

import _ruta  # noqa: F401
import numpy as np
import cv2

from calibracion_camara.calibracion import detectar_esquinas, detectar_charuco, puntos_tablero, TableroCharuco
from calibracion_camara.modelos_lente import MODELOS, calibrar_modelo, estimar_pose_modelo
from calibracion_camara.plano import PlanoReferencia
from calibracion_camara.validacion import (reproyeccion_retenida, errores_longitud, leer_longitudes_csv,
                                           errores_longitudes_csv, resumir, zona_imagen)


def _rutas(patron, nombre):
    r = sorted(glob.glob(patron))
    if not r:
        sys.exit(f"{nombre}: no hay archivos que coincidan con {patron!r}")
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("imagenes", help="fotos de calibración, patrón entre comillas, p. ej. \"fotos/*.png\"")
    ap.add_argument("--columnas", type=int, help="tablero de ajedrez: esquinas interiores a lo ancho")
    ap.add_argument("--filas", type=int, help="tablero de ajedrez: esquinas interiores a lo alto")
    ap.add_argument("--lado-mm", type=float, required=True, help="lado real de una casilla, medido con calibrador (mm)")
    ap.add_argument("--charuco", metavar="CxF", help="tablero ChArUco de C x F casillas (p. ej. 7x5)")
    ap.add_argument("--marcador-mm", type=float, help="ChArUco: lado real del marcador (mm)")
    ap.add_argument("--diccionario", default="DICT_4X4_50", help="ChArUco: diccionario de marcadores")
    ap.add_argument("--modelos", default="estandar,racional,ojo_de_pez",
                    help="modelos a comparar, separados por comas: estandar, racional, ojo_de_pez, p1 "
                         "(p1 es el Zhang de este paquete, con k1 y k2)")
    ap.add_argument("--validacion", metavar="PATRON",
                    help="fotos del tablero apartadas para el examen; si no se dan, se aparta una parte de las de calibración")
    ap.add_argument("--retener", type=float, default=0.25,
                    help="fracción de las fotos de calibración que se aparta si no hay --validacion (0 para ninguna)")
    ap.add_argument("--plano", metavar="FOTO", help="foto del tablero apoyado sobre el plano donde se mide")
    ap.add_argument("--altura-mm", type=float, default=0.0,
                    help="altura del plano de medida sobre la cara del tablero de --plano (mm), positiva hacia la cámara")
    ap.add_argument("--prueba", metavar="PATRON", help="fotos del tablero movido sobre el plano de medida")
    ap.add_argument("--longitudes", metavar="CSV", help="longitudes medidas a mano sobre el plano (imagen,u1,v1,u2,v2,mm)")
    ap.add_argument("--min-sep-mm", type=float, default=None,
                    help="en --prueba, solo pares de esquinas separados al menos esto (por defecto, 2 casillas)")
    ap.add_argument("--salida", default="comparacion_modelos", help="carpeta de resultados")
    a = ap.parse_args()

    modelos = [m.strip() for m in a.modelos.split(",") if m.strip()]
    for m in modelos:
        if m not in MODELOS:
            sys.exit(f"modelo desconocido {m!r}; opciones: {', '.join(MODELOS)}")
    if (a.prueba or a.longitudes) and not a.plano:
        sys.exit("--prueba y --longitudes necesitan --plano (la foto que fija dónde está el plano de medida)")

    if a.charuco:
        try:
            cx, cy = (int(v) for v in a.charuco.lower().split("x"))
        except ValueError:
            sys.exit("--charuco debe tener la forma CxF, por ejemplo 7x5")
        if a.marcador_mm is None:
            sys.exit("con --charuco hay que dar --marcador-mm")
        charuco = TableroCharuco(cx, cy, a.lado_mm, a.marcador_mm, a.diccionario)
    else:
        if a.columnas is None or a.filas is None:
            sys.exit("indique --columnas y --filas (tablero de ajedrez) o --charuco (tablero ChArUco)")
        charuco = None
    min_sep = a.min_sep_mm if a.min_sep_mm is not None else 2.0 * a.lado_mm

    tam = [None]

    def detectar(ruta, rol):
        img = cv2.imread(ruta)
        if img is None:
            print(f"  {rol}: no se pudo leer {ruta}; se omite")
            return None
        if tam[0] is None:
            tam[0] = img.shape[:2]
        elif img.shape[:2] != tam[0]:
            sys.exit(f"{ruta}: todas las fotos deben tener el mismo tamaño ({tam[0][1]}x{tam[0][0]}); "
                     "la calibración vale solo para el tamaño con que se hizo")
        if charuco is not None:
            d = detectar_charuco(img, charuco)
        else:
            e = detectar_esquinas(img, (a.columnas, a.filas))
            d = None if e is None else (puntos_tablero(a.columnas, a.filas, a.lado_mm), e)
        print(f"  {rol}: {os.path.basename(ruta)}: " + ("sin tablero" if d is None else f"{len(d[0])} esquinas"),
              flush=True)
        return d

    # -- 1. detección ---------------------------------------------------------
    print("1. Buscando el tablero en las fotos...")
    cal = [(r, d) for r in _rutas(a.imagenes, "calibración") if (d := detectar(r, "calibración")) is not None]
    if a.validacion:
        ret = [(r, d) for r in _rutas(a.validacion, "validación") if (d := detectar(r, "validación")) is not None]
    elif a.retener > 0 and len(cal) >= 8:
        paso = max(2, int(round(1.0 / a.retener)))
        ret = [x for k, x in enumerate(cal) if k % paso == paso // 2]
        cal = [x for k, x in enumerate(cal) if k % paso != paso // 2]
    else:
        ret = []
        if a.retener > 0:
            print("  (hay menos de 8 fotos con tablero: no se aparta ninguna para el examen)")
    if len(cal) < 3:
        sys.exit("hacen falta al menos 3 fotos de calibración con el tablero detectado")
    plano_det = detectar(a.plano, "plano") if a.plano else None
    if a.plano and plano_det is None:
        sys.exit(f"no se detectó el tablero en {a.plano}")
    prueba = [(r, d) for r in _rutas(a.prueba, "prueba") if (d := detectar(r, "prueba")) is not None] if a.prueba else []
    filas_csv = leer_longitudes_csv(a.longitudes) if a.longitudes else []
    alto, ancho = tam[0]
    print(f"   {len(cal)} fotos para calibrar, {len(ret)} retenidas para el examen, "
          f"{len(prueba)} de prueba sobre el plano, {len(filas_csv)} longitudes del CSV; imagen {ancho}x{alto}.")

    os.makedirs(a.salida, exist_ok=True)
    resultados = {}
    filas_long = []

    # -- 2. cada modelo -------------------------------------------------------
    for mod in modelos:
        print(f"\n2. Modelo {MODELOS[mod][1]}")
        r = dict(modelo=mod, descripcion=MODELOS[mod][1])
        try:
            res = calibrar_modelo([d[0] for _, d in cal], [d[1] for _, d in cal], ancho, alto, mod)
        except ValueError as e:
            print(f"   no se pudo calibrar: {e}")
            r["error"] = str(e)
            resultados[mod] = r
            continue
        cam = res.camara
        r.update(parametros=res.n_parametros, rms_calibracion_px=res.rms, camara=cam.a_dict(), avisos=res.avisos)
        print(f"   RMS de calibración: {res.rms:.3f} px ({len(res.vistas)} fotos, {res.n_parametros} parámetros internos)")
        for av in res.avisos:
            print(f"   AVISO: {av}")

        if ret:
            rms_v, resid, zonas = reproyeccion_retenida(cam, [d[0] for _, d in ret], [d[1] for _, d in ret])
            norma = np.linalg.norm(resid, axis=1)
            r["rms_retenidas_px"] = float(np.sqrt(np.mean(norma ** 2))) if len(norma) else float("nan")
            r["rms_retenidas_por_foto_px"] = {os.path.basename(p): float(x) for (p, _), x in zip(ret, rms_v)}
            r["rms_retenidas_por_zona_px"] = {z: float(np.sqrt(np.mean(norma[zonas == z] ** 2)))
                                             for z in ("centro", "medio", "orilla") if np.any(zonas == z)}
            print(f"   RMS en fotos retenidas: {r['rms_retenidas_px']:.3f} px  "
                  + "  ".join(f"{z}: {v:.3f}" for z, v in r["rms_retenidas_por_zona_px"].items()))

        if plano_det is not None:
            try:
                R, t, rms_p = estimar_pose_modelo(cam, *plano_det)
            except ValueError as e:
                print(f"   no se pudo ubicar el plano: {e}")
                r["error_plano"] = str(e)
                resultados[mod] = r
                continue
            plano = PlanoReferencia(R, t, a.altura_mm)
            r["plano"] = dict(rms_px=rms_p, distancia_camara_mm=plano.altura_camara_mm, **plano.a_dict())
            real, medida, zonas = [], [], []
            for ruta, (M, m) in prueba:
                e = errores_longitud(cam, plano, M, m, min_sep)
                z = zona_imagen(e["uv_medio"], ancho, alto)
                real.append(e["real"])
                medida.append(e["medida"])
                zonas.append(z)
                for k in range(len(e["real"])):
                    filas_long.append(dict(modelo=mod, fuente="tablero", imagen=os.path.basename(ruta),
                                           real_mm=e["real"][k], medida_mm=e["medida"][k],
                                           u=e["uv_medio"][k, 0], v=e["uv_medio"][k, 1], zona=z[k]))
            if prueba:
                r["longitud_tablero"] = resumir(np.concatenate(real), np.concatenate(medida), np.concatenate(zonas))
            if filas_csv:
                e = errores_longitudes_csv(cam, plano, filas_csv)
                z = zona_imagen(e["uv_medio"], ancho, alto)
                r["longitud_csv"] = resumir(e["real"], e["medida"], z)
                for k in range(len(e["real"])):
                    filas_long.append(dict(modelo=mod, fuente="csv", imagen=e["imagen"][k], real_mm=e["real"][k],
                                           medida_mm=e["medida"][k], u=e["uv_medio"][k, 0], v=e["uv_medio"][k, 1],
                                           zona=z[k]))
            for clave, nombre in (("longitud_tablero", "tablero sobre el plano"), ("longitud_csv", "longitudes del CSV")):
                if clave in r:
                    s = r[clave]
                    print(f"   Longitud conocida ({nombre}, {s['n']} medidas): sesgo {s['sesgo_mm']:+.3f} mm, "
                          f"desv. {s['desv_mm']:.3f} mm, máx. |e| {s['max_abs_mm']:.3f} mm, {s['rel_pct']:.2f} %")

        # la calibración que se guarda usa todas las fotos (las retenidas también)
        todas = cal + ret
        try:
            fin = calibrar_modelo([d[0] for _, d in todas], [d[1] for _, d in todas], ancho, alto, mod)
            extra = dict(fotos=[os.path.basename(p) for p, _ in todas],
                         nota="calibrada con todas las fotos (también las retenidas para el examen)")
            if plano_det is not None:
                Rf, tf, _ = estimar_pose_modelo(fin.camara, *plano_det)
                pf = PlanoReferencia(Rf, tf, a.altura_mm)
                pf.guardar(os.path.join(a.salida, f"plano_{mod}.json"))
            fin.guardar(os.path.join(a.salida, f"calibracion_{mod}.json"), **extra)
        except ValueError as e:
            print(f"   no se pudo recalibrar con todas las fotos: {e}")
        resultados[mod] = r

    # -- 3. comparación -------------------------------------------------------
    validos = {m: r for m, r in resultados.items() if "rms_calibracion_px" in r}
    if not validos:
        sys.exit("ningún modelo se pudo calibrar")

    def err_long(r):
        s = r.get("longitud_tablero") or r.get("longitud_csv")
        return float(np.hypot(s["sesgo_mm"], s["desv_mm"])) if s and s["n"] else None

    criterio = None
    if all(err_long(r) is not None for r in validos.values()):
        criterio, nota = err_long, "error de longitud conocida (raíz de sesgo² + desv²)"
    elif all("rms_retenidas_px" in r for r in validos.values()):
        criterio, nota = (lambda r: r["rms_retenidas_px"]), "error de reproyección en fotos retenidas"
    recomendado = None
    if criterio is not None:
        orden = sorted(validos, key=lambda m: criterio(validos[m]))
        mejor = criterio(validos[orden[0]])
        empatados = [m for m in orden if criterio(validos[m]) <= 1.10 * mejor + 1e-9]
        recomendado = min(empatados, key=lambda m: validos[m]["parametros"])

    print("\n3. Comparación")
    enc = f"{'modelo':<12}{'parám.':>7}{'RMS calib.':>12}{'RMS retenidas':>15}{'sesgo long.':>13}{'desv. long.':>13}{'máx |e|':>10}"
    print("   " + enc)
    print("   " + "-" * len(enc))
    for m, r in resultados.items():
        if "rms_calibracion_px" not in r:
            print(f"   {m:<12}  (falló: {r.get('error', '')})")
            continue
        s = r.get("longitud_tablero") or r.get("longitud_csv") or {}
        f = lambda v, u: f"{v:.3f} {u}" if v is not None and np.isfinite(v) else "-"  # noqa: E731
        print(f"   {m:<12}{r['parametros']:>7}{f(r['rms_calibracion_px'], 'px'):>12}"
              f"{f(r.get('rms_retenidas_px'), 'px'):>15}{f(s.get('sesgo_mm'), 'mm'):>13}"
              f"{f(s.get('desv_mm'), 'mm'):>13}{f(s.get('max_abs_mm'), 'mm'):>10}")
    hay_tab = any("longitud_tablero" in r for r in validos.values())
    hay_csv = any("longitud_csv" in r for r in validos.values())
    if hay_tab or hay_csv:
        print("   (columnas de longitud: " + ("tablero sobre el plano" if hay_tab else "longitudes del CSV") + ")")
    if hay_tab and hay_csv:
        print("   Longitudes del CSV:")
        for m, r in validos.items():
            s = r.get("longitud_csv")
            if s and s["n"]:
                print(f"   {m:<12} sesgo {s['sesgo_mm']:+.3f} mm, desv. {s['desv_mm']:.3f} mm, "
                      f"máx. |e| {s['max_abs_mm']:.3f} mm ({s['n']} medidas)")
    if recomendado:
        print(f"\n   Recomendado: {recomendado} (criterio: {nota}; ante diferencias menores que 10 %, "
              "el de menos parámetros).")
    else:
        print("\n   Sin recomendación: falta el examen (fotos retenidas o longitud conocida). "
              "El RMS de calibración solo no sirve para elegir, porque más parámetros siempre lo bajan.")

    with open(os.path.join(a.salida, "comparacion.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(imagen=[ancho, alto], fotos_calibracion=[os.path.basename(p) for p, _ in cal],
                       fotos_retenidas=[os.path.basename(p) for p, _ in ret],
                       fotos_prueba=[os.path.basename(p) for p, _ in prueba],
                       plano=a.plano, altura_mm=a.altura_mm, min_sep_mm=min_sep,
                       recomendado=recomendado, modelos=resultados), fh, indent=2, ensure_ascii=False)
    if filas_long:
        with open(os.path.join(a.salida, "longitudes.csv"), "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(filas_long[0]))
            w.writeheader()
            for fila in filas_long:
                w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in fila.items()})
    print(f"\nResultados en {a.salida}/: comparacion.json, calibracion_<modelo>.json"
          + (", plano_<modelo>.json" if a.plano else "") + (", longitudes.csv" if filas_long else ""))


if __name__ == "__main__":
    main()
