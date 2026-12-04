#!/usr/bin/env python3
"""Todo en uno: de un video del tablero a la comparación de los modelos de lente.

Pasos que hace solo:

1. **Fotogramas.** Recorre el video (o varios, del mismo tamaño), busca el
   tablero en uno de cada ``--paso`` fotogramas y elige hasta ``--max-fotos``
   fotogramas nítidos, con muchas esquinas y en posiciones distintas del tablero
   (dos fotogramas casi iguales no aportan nada). Los guarda en
   ``<salida>/fotogramas/``.
2. **Detección.** Vuelve a leer esa carpeta y detecta el tablero en cada foto,
   que es lo que se usa en adelante. En ``<salida>/esquinas/`` deja cada foto con
   las esquinas dibujadas, para revisarlas a ojo.
3. **Validación cruzada en K grupos** («entrenar» con unas fotos y «medir» con
   otras). Las fotos se reparten en ``--grupos`` grupos. Por turnos, cada grupo
   queda fuera: se calibra con los demás y, con la cámara ya fija, se estima solo
   la pose del tablero en las fotos apartadas y se mide su error de reproyección.
   Así cada foto se usa una vez como examen y nunca se examina con una cámara que
   la vio.
4. **Modelos.** Lo anterior con cada modelo de lente (``--modelos``): estándar,
   racional, ojo de pez y (P1) de este paquete.
5. **Informe.** Para cada modelo: error de calibración, error en fotos apartadas
   (total, por grupo, por zona de la imagen y según la distancia al centro),
   parámetros con su variación entre grupos, estabilidad del mapa de la lente,
   campos de visión, cobertura de la imagen; recomienda un modelo y guarda la
   calibración de cada uno hecha con todas las fotos.

Uso (PowerShell, una línea; con el tablero ChArUco de 7 x 5 casillas de 32 mm):

    py -3.12 scripts/calibrar_video.py videosCalibracion/videoCalibracion3.mp4 --lado-mm 32 --marcador-mm 24 --salida resultados_video3

``--lado-mm`` y ``--marcador-mm`` deben medirse con calibrador en el tablero
impreso: la impresora puede cambiar la escala. También se puede dar una carpeta
de fotos en lugar del video (se salta el paso 1).
"""
import argparse
import csv
import glob
import json
import os
import sys
import time

import _ruta  # noqa: F401
import numpy as np
import cv2

from calibracion_camara.calibracion import TableroCharuco, detectar_charuco, detectar_esquinas, puntos_tablero
from calibracion_camara.modelos_lente import MODELOS, calibrar_modelo
from calibracion_camara.validacion import reproyeccion_retenida, zona_imagen

EXT_VIDEO = (".mp4", ".avi", ".mkv", ".mov", ".m4v", ".wmv", ".mpg", ".mpeg", ".ts")
NOMBRES_DIST = {
    "estandar": ["k1", "k2", "p1", "p2", "k3"],
    "racional": ["k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6"],
    "ojo_de_pez": ["k1", "k2", "k3", "k4"],
    "p1": ["k1", "k2"],
}


# ---------------------------------------------------------------------------
# utilidades
# ---------------------------------------------------------------------------

class Informe:
    """Escribe en pantalla y, a la vez, en ``informe.txt``."""

    def __init__(self, ruta):
        self.f = open(ruta, "w", encoding="utf-8")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")
        self.f.flush()


def parametros_camara(cam, modelo):
    """Diccionario plano ``fx, fy, cx, cy, k1, ...`` de cualquier modelo."""
    if modelo == "p1":
        return dict(fx=cam.alpha, fy=cam.beta, cx=cam.u0, cy=cam.v0, k1=cam.k1, k2=cam.k2)
    d = dict(fx=cam.fx, fy=cam.fy, cx=cam.cx, cy=cam.cy)
    d.update(zip(NOMBRES_DIST[modelo], cam.dist))
    return d


def campos_de_vision(cam, ancho, alto):
    """Campos de visión horizontal, vertical y diagonal (grados) según el modelo."""
    cx, cy = (ancho - 1) / 2.0, (alto - 1) / 2.0
    try:
        cx, cy = float(cam.cx), float(cam.cy)
    except AttributeError:
        cx, cy = float(cam.u0), float(cam.v0)

    def ang(uv):
        xy = normalizadas_fiables(cam, np.asarray(uv, float).reshape(-1, 2))
        return np.degrees(np.arctan(np.linalg.norm(xy, axis=1)))

    try:
        h = ang([[-0.5, cy], [ancho - 0.5, cy]]).sum()
        v = ang([[cx, -0.5], [cx, alto - 0.5]]).sum()
        d = ang([[-0.5, -0.5], [ancho - 0.5, alto - 0.5]]).sum()
    except Exception:  # noqa: BLE001
        return None
    if not all(np.isfinite([h, v, d])):
        return None
    return dict(horizontal=float(h), vertical=float(v), diagonal=float(d))


def malla(ancho, alto, n=24):
    us = np.linspace(0, ancho - 1, n)
    vs = np.linspace(0, alto - 1, max(2, int(round(n * alto / ancho))))
    U, V = np.meshgrid(us, vs)
    return np.c_[U.ravel(), V.ravel()]


def normalizadas_fiables(cam, uv, tol=0.05):
    """Píxeles -> coordenadas normalizadas, con ``nan`` donde la inversa del modelo no es fiable.

    Donde la distorsión «se dobla» (la proyección deja de ser inyectiva), quitarla
    puede converger a un punto que no vuelve al mismo píxel; se comprueba
    proyectando de nuevo.
    """
    xy = cam.pixeles_a_normalizadas(uv)
    ok = np.all(np.isfinite(xy), axis=1)
    if ok.any():
        uv2 = cam.proyectar_camara(np.c_[xy[ok], np.ones(ok.sum())])
        mal = ~(np.linalg.norm(uv2 - uv[ok], axis=1) < tol)
        idx = np.flatnonzero(ok)[mal]
        xy[idx] = np.nan
    # y debe quedar del mismo lado del centro que el píxel (si no, se tomó la otra rama del «doblez»)
    A = cam.A
    ideal = np.c_[(uv[:, 0] - A[0, 2]) / A[0, 0], (uv[:, 1] - A[1, 2]) / A[1, 1]]
    nrm = np.linalg.norm(ideal, axis=1) * np.linalg.norm(xy, axis=1)
    with np.errstate(invalid="ignore"):
        coseno = np.sum(ideal * xy, axis=1) / np.where(nrm > 0, nrm, 1.0)
    xy[(nrm > 1e-9) & ~(coseno > 0.9)] = np.nan
    return xy


def diferencia_mapas(cam_a, cam_b, uv, f, peso=None):
    """Diferencia (px) entre los mapas píxel -> rayo de dos cámaras, salvo una homografía.

    Dos cámaras que difieren solo en ``fx, fy, cx, cy`` o en una rotación pequeña
    asignan a cada píxel rayos que se relacionan por una homografía del plano
    normalizado; esa parte la compensa la pose y no cambia las medidas. Por eso se
    ajusta la mejor homografía entre los dos mapas (con los puntos de ``peso``, si
    se da) y se reporta lo que queda: la diferencia real de la forma de la lente.
    Los puntos donde alguna cámara no se puede invertir quedan como ``nan``.
    """
    a = normalizadas_fiables(cam_a, uv)
    b = normalizadas_fiables(cam_b, uv)
    ok = np.all(np.isfinite(a), axis=1) & np.all(np.isfinite(b), axis=1)
    sel = ok if peso is None else ok & peso
    out = np.full(len(uv), np.nan)
    if sel.sum() < 8:
        return out
    H, _ = cv2.findHomography(a[sel].astype(np.float64), b[sel].astype(np.float64), cv2.RANSAC, 2.0 / f)
    if H is None:
        return out
    ah = np.c_[a[ok], np.ones(ok.sum())] @ H.T
    out[ok] = np.linalg.norm(ah[:, :2] / ah[:, 2:3] - b[ok], axis=1) * f
    return out


def cobertura(m_todas, ancho, alto, nx=8, ny=6):
    """Fracción de las ``nx x ny`` celdas de la imagen que tienen al menos una esquina."""
    H = np.zeros((ny, nx), int)
    if len(m_todas):
        ix = np.clip((m_todas[:, 0] / ancho * nx).astype(int), 0, nx - 1)
        iy = np.clip((m_todas[:, 1] / alto * ny).astype(int), 0, ny - 1)
        np.add.at(H, (iy, ix), 1)
    return float(np.mean(H > 0)), H


def fmt(v, dec=3):
    return "-" if v is None or not np.isfinite(v) else f"{v:.{dec}f}"


# ---------------------------------------------------------------------------
# paso 1: fotogramas del video
# ---------------------------------------------------------------------------

def nitidez_tablero(gris, m):
    x0, y0 = np.floor(m.min(axis=0)).astype(int)
    x1, y1 = np.ceil(m.max(axis=0)).astype(int) + 1
    rec = gris[max(y0, 0):max(y1, 1), max(x0, 0):max(x1, 1)]
    if rec.size < 16:
        return 0.0
    return float(cv2.Laplacian(rec, cv2.CV_64F).var())


def distancia_vistas(a, b, diag):
    """Qué tan distintas son dos vistas del tablero, en fracción de la diagonal de la imagen."""
    ida, ma = a["ids"], a["m"]
    idb, mb = b["ids"], b["m"]
    comunes, ia, ib = np.intersect1d(ida, idb, return_indices=True)
    if len(comunes) >= 4:
        return float(np.mean(np.linalg.norm(ma[ia] - mb[ib], axis=1))) / diag
    return float(np.linalg.norm(ma.mean(axis=0) - mb.mean(axis=0))) / diag + 0.5


def extraer(videos, detectar, carpeta, paso, max_fotos, sep_min, log):
    os.makedirs(carpeta, exist_ok=True)
    candidatos, tam = [], None
    for iv, ruta in enumerate(videos):
        cap = cv2.VideoCapture(ruta)
        if not cap.isOpened():
            sys.exit(f"no se pudo abrir el video {ruta}")
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        log(f"   {os.path.basename(ruta)}: {n} fotogramas a {fps:.1f} fps; se revisa 1 de cada {paso}")
        i, t0 = 0, time.time()
        while True:
            if not cap.grab():
                break
            if i % paso == 0:
                ok, img = cap.retrieve()
                if ok:
                    if tam is None:
                        tam = img.shape[:2]
                    elif img.shape[:2] != tam:
                        sys.exit(f"{ruta}: los videos deben tener el mismo tamaño ({tam[1]}x{tam[0]}); "
                                 f"este es de {img.shape[1]}x{img.shape[0]}. La calibración vale para un solo tamaño.")
                    info = {}
                    d = detectar(img, info)
                    if d is not None:
                        gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                        ids = d[2]
                        candidatos.append(dict(video=iv, cuadro=i, ids=ids, m=d[1], n=len(ids),
                                               nitidez=nitidez_tablero(gris, d[1]), espejo=info.get("espejo", False)))
            if i % (paso * 100) == 0 and i:
                print(f"     ... fotograma {i} de {n} ({len(candidatos)} con tablero, {time.time() - t0:.0f} s)",
                      flush=True)
            i += 1
        cap.release()
    if not candidatos:
        sys.exit("no se encontró el tablero en ningún fotograma; revise --charuco/--columnas y las medidas")
    alto, ancho = tam
    diag = float(np.hypot(ancho, alto))

    # orientación: todas las fotos deben ser del mismo «tipo» (en espejo o no)
    n_esp = sum(c["espejo"] for c in candidatos)
    espejo = n_esp > len(candidatos) / 2
    if 0 < n_esp < len(candidatos):
        log(f"   {n_esp} de {len(candidatos)} fotogramas con tablero salieron en espejo; se usan solo los "
            f"{'reflejados' if espejo else 'normales'}")
        candidatos = [c for c in candidatos if c["espejo"] == espejo]

    # descarta los movidos: nitidez menor que la mitad de la mediana
    med = float(np.median([c["nitidez"] for c in candidatos]))
    nitidos = [c for c in candidatos if c["nitidez"] >= 0.5 * med]
    log(f"   {len(candidatos)} fotogramas con tablero; {len(nitidos)} nítidos")

    # elección voraz: primero los de más esquinas y más nítidos, solo si son distintos de los ya elegidos
    nmax = max(c["nitidez"] for c in nitidos)
    nitidos.sort(key=lambda c: -(c["n"] + 4.0 * c["nitidez"] / nmax))
    elegidos = []
    for c in nitidos:
        if len(elegidos) >= max_fotos:
            break
        if all(distancia_vistas(c, e, diag) >= sep_min for e in elegidos):
            elegidos.append(c)
    elegidos.sort(key=lambda c: (c["video"], c["cuadro"]))
    log(f"   se eligen {len(elegidos)} fotogramas distintos entre sí (separación mínima {sep_min:.0%} de la diagonal)")

    # segunda pasada: guarda los elegidos
    por_video = {}
    for c in elegidos:
        por_video.setdefault(c["video"], set()).add(c["cuadro"])
    rutas = []
    for iv, ruta in enumerate(videos):
        quiero = por_video.get(iv, set())
        if not quiero:
            continue
        cap = cv2.VideoCapture(ruta)
        i = 0
        while quiero:
            if not cap.grab():
                break
            if i in quiero:
                ok, img = cap.retrieve()
                if ok:
                    nombre = f"v{iv + 1}_f{i:06d}.png" if len(videos) > 1 else f"f{i:06d}.png"
                    p = os.path.join(carpeta, nombre)
                    cv2.imwrite(p, img)
                    rutas.append(p)
                quiero.discard(i)
            i += 1
        cap.release()
    return rutas, espejo


# ---------------------------------------------------------------------------
# programa
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fuente", nargs="+",
                    help="video(s) del tablero, o una carpeta de fotos (o un patrón entre comillas, p. ej. \"fotos/*.png\")")
    ap.add_argument("--charuco", default="7x5", metavar="CxF", help="tablero ChArUco de C x F casillas (por defecto 7x5)")
    ap.add_argument("--lado-mm", type=float, default=32.0, help="lado real de una casilla, medido con calibrador (mm)")
    ap.add_argument("--marcador-mm", type=float, default=24.0, help="ChArUco: lado real del marcador (mm)")
    ap.add_argument("--diccionario", default="DICT_4X4_50", help="ChArUco: diccionario de marcadores")
    ap.add_argument("--ajedrez", metavar="CxF", help="tablero de ajedrez de C x F esquinas interiores (en vez de ChArUco)")
    ap.add_argument("--espejo", choices=("auto", "si", "no"), default="auto",
                    help="imagen reflejada de izquierda a derecha: auto (lo detecta), si, no")
    ap.add_argument("--modelos", default="estandar,racional,ojo_de_pez,p1",
                    help="modelos separados por comas: estandar, racional, ojo_de_pez, p1")
    ap.add_argument("--grupos", type=int, default=5, help="K de la validación cruzada (por defecto 5)")
    ap.add_argument("--paso", type=int, default=5, help="revisar 1 de cada N fotogramas del video (por defecto 5)")
    ap.add_argument("--max-fotos", type=int, default=40, help="máximo de fotogramas que se extraen (por defecto 40)")
    ap.add_argument("--separacion", type=float, default=0.04,
                    help="separación mínima entre dos fotogramas elegidos, en fracción de la diagonal (por defecto 0.04)")
    ap.add_argument("--salida", default="resultados_calibracion", help="carpeta de resultados")
    a = ap.parse_args()

    os.makedirs(a.salida, exist_ok=True)
    log = Informe(os.path.join(a.salida, "informe.txt"))
    modelos = [m.strip() for m in a.modelos.split(",") if m.strip()]
    for m in modelos:
        if m not in MODELOS:
            sys.exit(f"modelo desconocido {m!r}; opciones: {', '.join(MODELOS)}")
    if a.grupos < 2:
        sys.exit("--grupos debe ser al menos 2")

    espejo_arg = {"auto": "auto", "si": True, "no": False}[a.espejo]
    if a.ajedrez:
        cxx, cyy = (int(v) for v in a.ajedrez.lower().split("x"))
        M_aj = puntos_tablero(cxx, cyy, a.lado_mm)
        tablero_desc = dict(tipo="ajedrez", columnas=cxx, filas=cyy, lado_mm=a.lado_mm)

        def detectar(img, info):
            e = detectar_esquinas(img, (cxx, cyy))
            return None if e is None else (M_aj, e, np.arange(len(M_aj)))
    else:
        cx, cy = (int(v) for v in a.charuco.lower().split("x"))
        tab = TableroCharuco(cx, cy, a.lado_mm, a.marcador_mm, a.diccionario)
        tablero_desc = tab.como_dict()
        puntos = tab.puntos()

        def detectar(img, info):
            d = detectar_charuco(img, tab, espejo=espejo_arg, info=info)
            if d is None:
                return None
            M, m = d
            # identificador de cada esquina (para comparar vistas): su posición en el tablero
            Mn = M.copy()
            if info.get("espejo"):
                Mn[:, 0] = tab.casillas_x * tab.lado_mm - Mn[:, 0]
            ids = np.array([int(np.argmin(np.linalg.norm(puntos - p, axis=1))) for p in Mn])
            return M, m, ids

    log("Calibración desde video: " + " ".join(sys.argv[1:]))
    log(f"Tablero: {tablero_desc}")

    # -- 1. fotogramas ----------------------------------------------------------
    fuente = a.fuente
    es_video = all(os.path.isfile(f) and f.lower().endswith(EXT_VIDEO) for f in fuente)
    espejo_video = None
    if es_video:
        log("\n1. Extrayendo fotogramas")
        carpeta = os.path.join(a.salida, "fotogramas")
        rutas, espejo_video = extraer(fuente, detectar, carpeta, a.paso, a.max_fotos, a.separacion, log)
        log(f"   guardados en {carpeta}")
    else:
        log("\n1. Fotos ya extraídas (no hay video)")
        if len(fuente) == 1 and os.path.isdir(fuente[0]):
            rutas = sorted(p for p in glob.glob(os.path.join(fuente[0], "*"))
                           if p.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")))
        else:
            rutas = sorted(p for f in fuente for p in glob.glob(f))
        if not rutas:
            sys.exit("no hay fotos en la fuente indicada")

    # -- 2. detección en la carpeta --------------------------------------------
    log("\n2. Buscando el tablero en las fotos")
    carpeta_esq = os.path.join(a.salida, "esquinas")
    os.makedirs(carpeta_esq, exist_ok=True)
    fotos, tam, n_espejo = [], None, 0
    for p in rutas:
        img = cv2.imread(p)
        if img is None:
            log(f"   {os.path.basename(p)}: no se pudo leer")
            continue
        if tam is None:
            tam = img.shape[:2]
        elif img.shape[:2] != tam:
            sys.exit(f"{p}: todas las fotos deben tener el mismo tamaño")
        info = {}
        d = detectar(img, info)
        if d is None:
            log(f"   {os.path.basename(p)}: sin tablero")
            continue
        n_espejo += bool(info.get("espejo"))
        fotos.append(dict(nombre=os.path.basename(p), M=d[0], m=d[1], espejo=bool(info.get("espejo"))))
        dib = img.copy()
        for q in d[1]:
            cv2.circle(dib, (int(round(q[0])), int(round(q[1]))), 3, (0, 255, 0), -1)
        cv2.imwrite(os.path.join(carpeta_esq, os.path.splitext(os.path.basename(p))[0] + ".jpg"), dib)
    if len(fotos) < 2 * a.grupos and len(fotos) < 10:
        sys.exit(f"solo {len(fotos)} fotos con tablero: hacen falta al menos 10 (o 2 por grupo)")
    if 0 < n_espejo < len(fotos):
        mayoria = n_espejo > len(fotos) / 2
        fotos = [f for f in fotos if f["espejo"] == mayoria]
        log(f"   aviso: había fotos en espejo y normales; se usan solo las {'reflejadas' if mayoria else 'normales'}")
    espejo = bool(fotos and fotos[0]["espejo"])
    alto, ancho = tam
    m_todas = np.concatenate([f["m"] for f in fotos])
    cob, celdas = cobertura(m_todas, ancho, alto)
    zonas_todas = zona_imagen(m_todas, ancho, alto)
    log(f"   {len(fotos)} fotos con tablero, {len(m_todas)} esquinas (de {min(len(f['m']) for f in fotos)} "
        f"a {max(len(f['m']) for f in fotos)} por foto); imagen de {ancho}x{alto} px")
    log("   esquinas por zona: " + ", ".join(f"{z} {int(np.sum(zonas_todas == z))}" for z in ("centro", "medio", "orilla")))
    log(f"   cobertura: {cob:.0%} de las 8x6 celdas de la imagen tienen esquinas")
    if espejo:
        log("   AVISO: la imagen está en ESPEJO (reflejada de izquierda a derecha). La calibración es válida, pero")
        log("   solo para imágenes con el mismo espejo. Revise en la cámara Configuración > Imagen > Espejo (Mirror).")
    if cob < 0.6:
        log("   AVISO: el tablero no pasó por buena parte de la imagen; los modelos extrapolan en las zonas vacías.")

    # -- 3. grupos ---------------------------------------------------------------
    K = min(a.grupos, len(fotos))
    grupo = np.arange(len(fotos)) % K           # intercalados en el orden del video
    log(f"\n3. Validación cruzada en {K} grupos (unas {len(fotos) // K} fotos apartadas cada vez)")

    f_ref = None
    uv_malla = malla(ancho, alto)
    en_esquinas = celdas[np.clip((uv_malla[:, 1] / alto * celdas.shape[0]).astype(int), 0, celdas.shape[0] - 1),
                         np.clip((uv_malla[:, 0] / ancho * celdas.shape[1]).astype(int), 0, celdas.shape[1] - 1)] > 0
    resultados, filas_cv, filas_par = {}, [], []
    for mod in modelos:
        log(f"\n4. Modelo {MODELOS[mod][1]}")
        r = dict(modelo=mod, descripcion=MODELOS[mod][1])
        t0 = time.time()
        try:
            fin = calibrar_modelo([f["M"] for f in fotos], [f["m"] for f in fotos], ancho, alto, mod)
        except ValueError as e:
            log(f"   no se pudo calibrar: {e}")
            r["error"] = str(e)
            resultados[mod] = r
            continue
        cam = fin.camara
        par = parametros_camara(cam, mod)
        r.update(parametros_internos=fin.n_parametros, rms_calibracion_px=fin.rms, fotos_usadas=len(fin.vistas),
                 parametros=par, avisos=list(fin.avisos))
        fov = campos_de_vision(cam, ancho, alto)
        r["campo_vision_grados"] = fov
        f_cam = 0.5 * (par["fx"] + par["fy"])
        f_ref = f_ref or f_cam
        fin.guardar(os.path.join(a.salida, f"calibracion_{mod}.json"),
                    fotos=[fotos[i]["nombre"] for i in fin.vistas], espejo=espejo, patron=tablero_desc,
                    nota="calibrada con todas las fotos")

        # validación cruzada
        resid, zonas, uv_res, rms_grupos, par_grupos, dif_mapa = [], [], [], [], [], []
        for k in range(K):
            ent = [i for i in range(len(fotos)) if grupo[i] != k]
            ret = [i for i in range(len(fotos)) if grupo[i] == k]
            try:
                rk = calibrar_modelo([fotos[i]["M"] for i in ent], [fotos[i]["m"] for i in ent], ancho, alto, mod)
            except ValueError as e:
                log(f"   grupo {k + 1}: no se pudo calibrar ({e})")
                continue
            rms_v, res_k, zon_k = reproyeccion_retenida(rk.camara, [fotos[i]["M"] for i in ret],
                                                        [fotos[i]["m"] for i in ret])
            m_ret = np.concatenate([fotos[i]["m"] for i, x in zip(ret, rms_v) if np.isfinite(x)]) \
                if any(np.isfinite(rms_v)) else np.zeros((0, 2))
            resid.append(res_k)
            zonas.append(zon_k)
            uv_res.append(m_ret)
            nk = np.linalg.norm(res_k, axis=1)
            rms_grupos.append(float(np.sqrt(np.mean(nk ** 2))) if len(nk) else float("nan"))
            pk = parametros_camara(rk.camara, mod)
            par_grupos.append(pk)
            filas_par.append(dict(modelo=mod, grupo=k + 1, rms_calibracion_px=rk.rms, **pk))
            for i, x in zip(ret, rms_v):
                filas_cv.append(dict(modelo=mod, grupo=k + 1, foto=fotos[i]["nombre"], rms_px=x))
            dif_mapa.append(diferencia_mapas(rk.camara, cam, uv_malla, f_cam, peso=en_esquinas))
        if not resid:
            r["error"] = "falló la validación cruzada en todos los grupos"
            resultados[mod] = r
            continue
        resid, zonas, uv_res = np.concatenate(resid), np.concatenate(zonas), np.concatenate(uv_res)
        norma = np.linalg.norm(resid, axis=1)
        cv = dict(rms_px=float(np.sqrt(np.mean(norma ** 2))), mediana_px=float(np.median(norma)),
                  p95_px=float(np.percentile(norma, 95)), max_px=float(norma.max()), esquinas=int(len(norma)),
                  rms_por_grupo_px=rms_grupos,
                  rms_por_zona_px={z: float(np.sqrt(np.mean(norma[zonas == z] ** 2)))
                                   for z in ("centro", "medio", "orilla") if np.any(zonas == z)})
        # error según la distancia al centro de la imagen (10 anillos)
        c = np.array([(ancho - 1) / 2.0, (alto - 1) / 2.0])
        rad = np.linalg.norm(uv_res - c, axis=1) / np.linalg.norm(c)
        anillos = []
        for j in range(10):
            sel = (rad >= j / 10) & (rad < (j + 1) / 10)
            if sel.sum() >= 5:
                anillos.append(dict(desde=j / 10, hasta=(j + 1) / 10, n=int(sel.sum()),
                                    rms_px=float(np.sqrt(np.mean(norma[sel] ** 2))),
                                    sesgo_radial_px=float(np.mean(np.sum(resid[sel] * (uv_res[sel] - c), axis=1)
                                                                  / np.maximum(np.linalg.norm(uv_res[sel] - c, axis=1), 1e-9)))))
        cv["por_distancia_al_centro"] = anillos
        r["validacion_cruzada"] = cv
        # variación de los parámetros entre grupos
        r["parametros_entre_grupos"] = {n: dict(media=float(np.mean([p[n] for p in par_grupos])),
                                                desv=float(np.std([p[n] for p in par_grupos], ddof=1))
                                                if len(par_grupos) > 1 else 0.0)
                                        for n in par}
        D = np.stack(dif_mapa)                       # (grupos, puntos de la malla)
        invalido = ~np.isfinite(D).all(axis=0)       # el modelo no se puede invertir allí
        D = np.nanmax(np.where(np.isfinite(D), D, -np.inf), axis=0)
        D[~np.isfinite(D)] = np.nan
        celda_x = np.clip((uv_malla[:, 0] / ancho * celdas.shape[1]).astype(int), 0, celdas.shape[1] - 1)
        celda_y = np.clip((uv_malla[:, 1] / alto * celdas.shape[0]).astype(int), 0, celdas.shape[0] - 1)
        dentro = celdas[celda_y, celda_x] > 0

        def _res(sel):
            v = D[sel & ~invalido]
            v = v[np.isfinite(v)]
            return None if not len(v) else dict(mediana=float(np.median(v)), p95=float(np.percentile(v, 95)),
                                                maximo=float(v.max()))
        r["estabilidad_mapa_px"] = dict(
            con_esquinas=_res(dentro), sin_esquinas=_res(~dentro),
            fraccion_no_invertible=float(invalido.mean()),
            nota="diferencia, en px, entre la forma de la lente estimada en cada grupo y con todas las fotos (el peor "
                 "grupo), salvo una homografía (lo que absorbe la pose), sobre una malla de la imagen; separada en "
                 "celdas con y sin esquinas")
        r["_residuos"] = (resid, uv_res, zonas)
        resultados[mod] = r

        # resumen en pantalla
        log(f"   RMS de calibración (todas las fotos): {fin.rms:.3f} px; {len(fin.vistas)} de {len(fotos)} fotos usadas;"
            f" {fin.n_parametros} parámetros internos  ({time.time() - t0:.0f} s)")
        for av in fin.avisos:
            log(f"   AVISO: {av}")
        log(f"   Fotos apartadas: RMS {cv['rms_px']:.3f} px, mediana {cv['mediana_px']:.3f}, 95 % {cv['p95_px']:.3f},"
            f" máx. {cv['max_px']:.3f} ({cv['esquinas']} esquinas)")
        log("     por grupo: " + ", ".join(fmt(x) for x in rms_grupos)
            + f"   (media {np.nanmean(rms_grupos):.3f} ± {np.nanstd(rms_grupos, ddof=1):.3f})")
        log("     por zona:  " + ", ".join(f"{z} {v:.3f}" for z, v in cv["rms_por_zona_px"].items()))
        log("     por distancia al centro (fracción de la media diagonal: RMS px / sesgo radial px):")
        log("       " + "  ".join(f"{x['desde']:.1f}-{x['hasta']:.1f}: {x['rms_px']:.2f}/{x['sesgo_radial_px']:+.2f}"
                                  for x in anillos))
        log("   Parámetros (todas las fotos | media ± desv. entre grupos):")
        for n, v in par.items():
            s = r["parametros_entre_grupos"][n]
            log(f"     {n:>3} = {v:12.5f}   | {s['media']:12.5f} ± {s['desv']:.5f}")
        if fov:
            log(f"   Campo de visión: horizontal {fov['horizontal']:.1f}°, vertical {fov['vertical']:.1f}°, "
                f"diagonal {fov['diagonal']:.1f}°")
        e = r["estabilidad_mapa_px"]
        txt = lambda d: "-" if d is None else f"mediana {d['mediana']:.2f}, 95 % {d['p95']:.2f}, máx. {d['maximo']:.2f} px"  # noqa: E731
        log(f"   Estabilidad del mapa de la lente entre grupos: donde hubo esquinas {txt(e['con_esquinas'])};")
        log(f"     donde no hubo {txt(e['sin_esquinas'])}")
        if e["fraccion_no_invertible"] > 0:
            log(f"   AVISO: en {e['fraccion_no_invertible']:.0%} de la imagen el modelo no se puede invertir (la "
                "distorsión se «dobla»): allí no sirve para medir.")
        if not fov:
            log("   Campo de visión: no se puede calcular (el modelo no es invertible en la orilla de la imagen)")

    # -- 5. comparación -----------------------------------------------------------
    validos = {m: r for m, r in resultados.items() if "validacion_cruzada" in r}
    if not validos:
        sys.exit("ningún modelo se pudo calibrar")
    crit = {m: r["validacion_cruzada"]["rms_px"] for m, r in validos.items()}
    orden = sorted(crit, key=crit.get)
    mejor = orden[0]
    # empate estadístico: diferencia por foto entre el mejor y cada otro (error cuadrático medio de la foto);
    # si la diferencia media no supera dos errores estándar, los dos modelos no se distinguen con estos datos
    por_foto = {}
    for f in filas_cv:
        if np.isfinite(f["rms_px"]):
            por_foto.setdefault(f["modelo"], {})[f["foto"]] = f["rms_px"] ** 2
    empates = {}
    for m in orden:
        comunes = sorted(set(por_foto.get(m, {})) & set(por_foto.get(mejor, {})))
        d = np.array([por_foto[m][k] - por_foto[mejor][k] for k in comunes])
        if m == mejor:
            empates[m] = dict(diferencia_media_px2=0.0, error_estandar_px2=0.0, empata=True)
        elif len(d) >= 5:
            se = float(np.std(d, ddof=1) / np.sqrt(len(d)))
            empates[m] = dict(diferencia_media_px2=float(d.mean()), error_estandar_px2=se,
                              empata=bool(d.mean() <= 2.0 * se))
        else:
            empates[m] = dict(diferencia_media_px2=float("nan"), error_estandar_px2=float("nan"), empata=False)
    empatados = [m for m in orden if empates[m]["empata"]]
    recomendado = min(empatados, key=lambda m: (validos[m]["parametros_internos"], crit[m]))
    for m in validos:
        validos[m]["comparacion_con_el_mejor"] = empates[m]

    log("\n5. Comparación (la columna que decide es «RMS apartadas»: error en fotos que el modelo no vio)")
    enc = (f"{'modelo':<11}{'parám.':>7}{'RMS calib.':>11}{'RMS apartadas':>14}{'±grupos':>9}{'centro':>8}"
           f"{'medio':>8}{'orilla':>8}{'p95':>7}{'máx':>7}{'estab.95%':>10}")
    log("   " + enc)
    log("   " + "-" * len(enc))
    for m, r in resultados.items():
        if m not in validos:
            log(f"   {m:<11}  falló: {r.get('error', '')}")
            continue
        cv = r["validacion_cruzada"]
        z = cv["rms_por_zona_px"]
        log(f"   {m:<11}{r['parametros_internos']:>7}{r['rms_calibracion_px']:>11.3f}{cv['rms_px']:>14.3f}"
            f"{np.nanstd(cv['rms_por_grupo_px'], ddof=1):>9.3f}{fmt(z.get('centro')):>8}{fmt(z.get('medio')):>8}"
            f"{fmt(z.get('orilla')):>8}{cv['p95_px']:>7.2f}{cv['max_px']:>7.2f}"
            f"{fmt((r['estabilidad_mapa_px']['con_esquinas'] or {}).get('p95', float('nan')), 2):>10}")
    log(f"\n   Menor RMS en fotos apartadas: {mejor}.")
    for m in orden[1:]:
        e = empates[m]
        if np.isfinite(e["diferencia_media_px2"]):
            log(f"   {m}: peor por {e['diferencia_media_px2']:+.4f} ± {e['error_estandar_px2']:.4f} px² por foto "
                f"(media ± error estándar) -> " + ("no se distingue del mejor" if e["empata"] else "peor de verdad"))
    log(f"   Recomendado: {recomendado} (entre los que no se distinguen del mejor, el de menos parámetros).")
    log("   Ojo: el RMS de calibración siempre baja con más parámetros; no sirve para elegir.")
    log("   Para el error en milímetros sobre la cama, use además scripts/comparar_modelos_lente.py con --plano y --prueba.")

    # -- archivos -----------------------------------------------------------------
    resumen = dict(fuente=fuente, imagen=[ancho, alto], tablero=tablero_desc, espejo=espejo, grupos=K,
                   fotos=[f["nombre"] for f in fotos], grupo_de_cada_foto=[int(g) + 1 for g in grupo],
                   cobertura=cob, recomendado=recomendado,
                   modelos={m: {k: v for k, v in r.items() if not k.startswith("_")} for m, r in resultados.items()})
    with open(os.path.join(a.salida, "resumen.json"), "w", encoding="utf-8") as fh:
        json.dump(resumen, fh, indent=2, ensure_ascii=False)
    for nombre, filas in (("validacion_por_foto.csv", filas_cv), ("parametros_por_grupo.csv", filas_par)):
        if filas:
            claves = []
            for f in filas:
                claves += [k for k in f if k not in claves]
            with open(os.path.join(a.salida, nombre), "w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=claves)
                w.writeheader()
                for f in filas:
                    w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in f.items()})
    with open(os.path.join(a.salida, "residuos_apartadas.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["modelo", "u", "v", "du", "dv", "zona"])
        for m, r in validos.items():
            res, uv, zz = r["_residuos"]
            for q, d, z in zip(uv, res, zz):
                w.writerow([m, f"{q[0]:.2f}", f"{q[1]:.2f}", f"{d[0]:.4f}", f"{d[1]:.4f}", z])
    graficas(a.salida, validos, ancho, alto, celdas, m_todas, log)
    log(f"\nResultados en {a.salida}/: informe.txt, resumen.json, validacion_por_foto.csv, parametros_por_grupo.csv,"
        " residuos_apartadas.csv, calibracion_<modelo>.json, fotogramas/, esquinas/ y gráficas .png")


def graficas(salida, validos, ancho, alto, celdas, m_todas, log):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log("   (sin matplotlib: no se hacen gráficas; instálelo con  py -3.12 -m pip install matplotlib)")
        return
    c = np.array([(ancho - 1) / 2.0, (alto - 1) / 2.0])
    # error según la distancia al centro
    fig, ax = plt.subplots(figsize=(7, 4))
    for m, r in validos.items():
        an = r["validacion_cruzada"]["por_distancia_al_centro"]
        ax.plot([(x["desde"] + x["hasta"]) / 2 for x in an], [x["rms_px"] for x in an], "o-", label=m)
    ax.set_xlabel("distancia al centro de la imagen (fracción de la media diagonal)")
    ax.set_ylabel("RMS en fotos apartadas (px)")
    ax.set_title("Error de reproyección en fotos que el modelo no vio")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(salida, "error_vs_distancia.png"), dpi=130)
    plt.close(fig)
    # residuos sobre la imagen
    n = len(validos)
    fig, axs = plt.subplots(1, n, figsize=(4.2 * n, 4.2 * alto / ancho + 0.8), squeeze=False)
    for ax, (m, r) in zip(axs[0], validos.items()):
        res, uv, _ = r["_residuos"]
        norma = np.linalg.norm(res, axis=1)
        sc = ax.scatter(uv[:, 0], uv[:, 1], c=norma, s=6, cmap="viridis", vmin=0,
                        vmax=max(np.percentile(norma, 98), 1e-3))
        ax.quiver(uv[:, 0], uv[:, 1], res[:, 0], -res[:, 1], angles="xy", scale_units="xy",
                  scale=0.02, width=0.002,
                  color="k", alpha=0.5)
        ax.set_xlim(0, ancho)
        ax.set_ylim(alto, 0)
        ax.set_aspect("equal")
        ax.set_title(f"{m}: RMS {r['validacion_cruzada']['rms_px']:.3f} px")
        fig.colorbar(sc, ax=ax, fraction=0.046, label="error (px)")
    fig.suptitle("Error en fotos apartadas sobre la imagen (flechas aumentadas 50 veces)")
    fig.tight_layout()
    fig.savefig(os.path.join(salida, "residuos_en_imagen.png"), dpi=130)
    plt.close(fig)
    # cobertura
    fig, ax = plt.subplots(figsize=(6, 6 * alto / ancho + 0.5))
    ax.scatter(m_todas[:, 0], m_todas[:, 1], s=3, alpha=0.5)
    for f in (1 / 3, 2 / 3):
        ax.add_patch(plt.matplotlib.patches.Ellipse(c, 2 * f * np.linalg.norm(c), 2 * f * np.linalg.norm(c),
                                                    fill=False, ls="--", color="gray"))
    ax.set_xlim(0, ancho)
    ax.set_ylim(alto, 0)
    ax.set_aspect("equal")
    ax.set_title(f"Esquinas detectadas ({len(m_todas)}); círculos: centro / medio / orilla")
    fig.tight_layout()
    fig.savefig(os.path.join(salida, "cobertura.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
