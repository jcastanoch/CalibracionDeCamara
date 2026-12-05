"""Calibración de una cámara con lente de ojo de pez (Kannala–Brandt) con un tablero ChArUco.

Módulos:

* :mod:`.camara`: el modelo de la cámara (proyección, inversa, campos de visión, archivo).
* :mod:`.tablero`: el tablero ChArUco, la detección de sus esquinas (con la boquilla
  tapando parte y con imágenes en espejo) y el PDF para imprimirlo.
* :mod:`.fotogramas`: elección de fotogramas de un video y detección en una carpeta.
* :mod:`.calibracion`: el ajuste de la cámara y la pose del tablero con la cámara fija.
* :mod:`.validacion`: validación cruzada y error de longitud conocida sobre el plano.
* :mod:`.plano`: el plano de trabajo y el paso de píxeles a milímetros.
* :mod:`.rectificacion`: quitar el efecto de ojo de pez (imagen de una cámara ideal).
* :mod:`.graficas`: gráficas del informe (matplotlib).
"""

from .camara import CamaraOjoDePez, cargar_camara
from .tablero import TableroCharuco, Deteccion, detectar
from .calibracion import Calibracion, calibrar, estimar_pose
from .plano import PlanoTrabajo
from .fotogramas import Foto, extraer_fotogramas, detectar_en_fotos
from .validacion import validacion_cruzada

__version__ = "2.1.0"

__all__ = [
    "CamaraOjoDePez", "cargar_camara",
    "TableroCharuco", "Deteccion", "detectar",
    "Calibracion", "calibrar", "estimar_pose",
    "PlanoTrabajo",
    "Foto", "extraer_fotogramas", "detectar_en_fotos",
    "validacion_cruzada",
]
