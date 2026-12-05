"""Fotos para calibrar: fotogramas elegidos de un video y detección del tablero en una carpeta.

En un video del tablero en movimiento, la mayoría de los fotogramas están movidos o
repiten casi la misma vista. :func:`extraer_fotogramas` revisa uno de cada ``paso``
fotogramas y elige pocos, nítidos, con muchas esquinas y en posiciones distintas
del tablero. Dos fotos casi iguales no aportan información nueva a la calibración, y
en la validación cruzada harían parecer el examen más fácil de lo que es.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from .tablero import TableroCharuco, Deteccion, detectar

__all__ = ["Foto", "extraer_fotogramas", "detectar_en_fotos", "EXT_IMAGEN", "EXT_VIDEO"]

EXT_VIDEO = (".mp4", ".avi", ".mkv", ".mov", ".m4v", ".wmv", ".mpg", ".mpeg", ".ts")
EXT_IMAGEN = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


@dataclass
class Foto:
    """Una foto con el tablero detectado: su nombre y la :class:`Deteccion`."""

    nombre: str
    det: Deteccion

    @property
    def M(self):
        return self.det.M

    @property
    def m(self):
        return self.det.m


def _nitidez(gris: np.ndarray, m: np.ndarray) -> float:
    """Varianza del laplaciano en el rectángulo que ocupa el tablero (más alta: más nítido)."""
    import cv2

    x0, y0 = np.floor(m.min(axis=0)).astype(int)
    x1, y1 = np.ceil(m.max(axis=0)).astype(int) + 1
    rec = gris[max(y0, 0):max(y1, 1), max(x0, 0):max(x1, 1)]
    return float(cv2.Laplacian(rec, cv2.CV_64F).var()) if rec.size >= 16 else 0.0


def _distancia_vistas(a: Deteccion, b: Deteccion, diag: float) -> float:
    """Qué tan distintas son dos vistas del tablero, en fracción de la diagonal de la imagen.

    Promedio del desplazamiento de las esquinas que se ven en las dos; si comparten
    menos de cuatro, la distancia entre sus centros más 0.5 (son vistas distintas).
    """
    _, ia, ib = np.intersect1d(a.ids, b.ids, return_indices=True)
    if len(ia) >= 4:
        return float(np.mean(np.linalg.norm(a.m[ia] - b.m[ib], axis=1))) / diag
    return float(np.linalg.norm(a.m.mean(axis=0) - b.m.mean(axis=0))) / diag + 0.5


def extraer_fotogramas(videos, tablero: TableroCharuco, carpeta: str, *, paso: int = 5, max_fotos: int = 40,
                       separacion: float = 0.04, espejo="auto", progreso=None):
    """Elige y guarda en ``carpeta`` fotogramas de uno o varios videos del mismo tamaño.

    1. Revisa uno de cada ``paso`` fotogramas y detecta el tablero.
    2. Si hay fotogramas en espejo y normales, se queda con los del tipo mayoritario.
    3. Descarta los movidos: nitidez (en la zona del tablero) menor que la mitad de la mediana.
    4. Elige de forma voraz, primero los de más esquinas y más nítidos, y acepta uno
       solo si su vista se separa de todas las ya elegidas al menos ``separacion``
       (fracción de la diagonal de la imagen), hasta ``max_fotos``.
    5. Los guarda como PNG (``fNNNNNN.png``, el número del fotograma; ``vK_`` delante
       si hay varios videos).

    Devuelve ``(rutas, resumen)``. ``progreso(texto)`` recibe mensajes de avance.
    """
    import cv2

    decir = progreso or (lambda s: None)
    os.makedirs(carpeta, exist_ok=True)
    cand, tam = [], None
    for iv, ruta in enumerate(videos):
        cap = cv2.VideoCapture(ruta)
        if not cap.isOpened():
            raise ValueError(f"no se pudo abrir el video {ruta}")
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        decir(f"{os.path.basename(ruta)}: {n} fotogramas a {cap.get(cv2.CAP_PROP_FPS) or 0:.1f} fps; "
              f"se revisa 1 de cada {paso}")
        i = 0
        while cap.grab():
            if i % paso == 0:
                ok, img = cap.retrieve()
                if ok:
                    if tam is None:
                        tam = img.shape[:2]
                    elif img.shape[:2] != tam:
                        raise ValueError(f"{ruta}: los videos deben tener el mismo tamaño ({tam[1]}x{tam[0]}); este "
                                         f"es de {img.shape[1]}x{img.shape[0]}. La calibración vale para un solo tamaño.")
                    d = detectar(img, tablero, espejo=espejo)
                    if d is not None:
                        gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                        cand.append((iv, i, d, _nitidez(gris, d.m)))
                if i % (paso * 200) == 0 and i:
                    decir(f"  ... fotograma {i} de {n}: {len(cand)} con tablero")
            i += 1
        cap.release()
    if not cand:
        raise ValueError("no se encontró el tablero en ningún fotograma; revise las medidas del tablero")
    alto, ancho = tam
    diag = float(np.hypot(ancho, alto))
    resumen = dict(revisados_con_tablero=len(cand))

    n_esp = sum(c[2].espejo for c in cand)
    espejo_mayoria = n_esp > len(cand) / 2
    if 0 < n_esp < len(cand):
        cand = [c for c in cand if c[2].espejo == espejo_mayoria]
    med = float(np.median([c[3] for c in cand]))
    nitidos = [c for c in cand if c[3] >= 0.5 * med]
    nmax = max(c[3] for c in nitidos) or 1.0
    nitidos.sort(key=lambda c: -(len(c[2]) + 4.0 * c[3] / nmax))
    elegidos = []
    for c in nitidos:
        if len(elegidos) >= max_fotos:
            break
        if all(_distancia_vistas(c[2], e[2], diag) >= separacion for e in elegidos):
            elegidos.append(c)
    elegidos.sort(key=lambda c: (c[0], c[1]))
    resumen.update(nitidos=len(nitidos), elegidos=len(elegidos), espejo=bool(espejo_mayoria))

    rutas = []
    for iv, ruta in enumerate(videos):
        quiero = {c[1] for c in elegidos if c[0] == iv}
        if not quiero:
            continue
        cap = cv2.VideoCapture(ruta)
        i = 0
        while quiero and cap.grab():
            if i in quiero:
                ok, img = cap.retrieve()
                if ok:
                    nombre = (f"v{iv + 1}_" if len(videos) > 1 else "") + f"f{i:06d}.png"
                    cv2.imwrite(os.path.join(carpeta, nombre), img)
                    rutas.append(os.path.join(carpeta, nombre))
                quiero.discard(i)
            i += 1
        cap.release()
    return rutas, resumen


def detectar_en_fotos(rutas, tablero: TableroCharuco, espejo="auto", carpeta_dibujos: str | None = None,
                      progreso=None):
    """Detecta el tablero en cada foto. Devuelve ``(fotos, (ancho, alto), sin_tablero)``.

    Todas las fotos deben tener el mismo tamaño. Si hay fotos en espejo y normales,
    se usan solo las del tipo mayoritario (son, en efecto, cámaras distintas). Con
    ``carpeta_dibujos`` se guarda cada foto con sus esquinas marcadas, para revisarlas.
    """
    import cv2

    decir = progreso or (lambda s: None)
    if carpeta_dibujos:
        os.makedirs(carpeta_dibujos, exist_ok=True)
    fotos, sin, tam = [], [], None
    for p in rutas:
        img = cv2.imread(p)
        nombre = os.path.basename(p)
        if img is None:
            decir(f"{nombre}: no se pudo leer")
            sin.append(nombre)
            continue
        if tam is None:
            tam = img.shape[:2]
        elif img.shape[:2] != tam:
            raise ValueError(f"{p}: todas las fotos deben tener el mismo tamaño ({tam[1]}x{tam[0]})")
        d = detectar(img, tablero, espejo=espejo)
        if d is None:
            sin.append(nombre)
            continue
        fotos.append(Foto(nombre, d))
        if carpeta_dibujos:
            for q in d.m:
                cv2.circle(img, (int(round(q[0])), int(round(q[1]))), 3, (0, 255, 0), -1)
            cv2.imwrite(os.path.join(carpeta_dibujos, os.path.splitext(nombre)[0] + ".jpg"), img)
    n_esp = sum(f.det.espejo for f in fotos)
    if 0 < n_esp < len(fotos):
        mayoria = n_esp > len(fotos) / 2
        decir(f"aviso: había fotos en espejo y normales; se usan solo las {'reflejadas' if mayoria else 'normales'}")
        fotos = [f for f in fotos if f.det.espejo == mayoria]
    if tam is None:
        raise ValueError("no se pudo leer ninguna foto")
    return fotos, (tam[1], tam[0]), sin
