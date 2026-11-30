"""Calibración de una cámara por el método de Zhang, planteada como problema de optimización (P1).

Módulos:

* :mod:`calibracion_camara.modelo_camara` -- modelo de cámara (intrínsecos con sesgo, distorsión radial) y rotaciones.
* :mod:`calibracion_camara.optimizacion`  -- Levenberg-Marquardt con retracción en SO(3), cotas y factibilidad.
* :mod:`calibracion_camara.calibracion`   -- detección del tablero (ajedrez o ChArUco) y calibración de Zhang.
* :mod:`calibracion_camara.p1_literal`    -- (P1) escrito tal cual y resuelto con SLSQP, como comprobación.
* :mod:`calibracion_camara.plano`         -- pose de un plano respecto a la cámara calibrada.
* :mod:`calibracion_camara.modelos_lente` -- modelos de lente estándar, racional y ojo de pez (OpenCV).
* :mod:`calibracion_camara.validacion`    -- examen de una calibración: fotos retenidas y longitud conocida.
* :mod:`calibracion_camara.sintetico`     -- imágenes sintéticas de un tablero con verdad conocida.
"""

from .modelo_camara import Camara
from .calibracion import (calibrar, calibrar_imagenes, estimar_pose, puntos_tablero, detectar_esquinas,
                          detectar_charuco, TableroCharuco, cargar_camara, Cotas)
from .plano import PlanoReferencia
from .modelos_lente import CamaraLente, calibrar_modelo, estimar_pose_modelo, cargar_modelo, MODELOS

__version__ = "1.1.0"
