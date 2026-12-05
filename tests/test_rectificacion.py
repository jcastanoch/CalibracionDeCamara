"""La rectificación: la imagen nueva es la de una cámara ideal y las rectas salen rectas."""
import numpy as np
import pytest

from calibracion_camara import CamaraOjoDePez, detectar
from calibracion_camara.rectificacion import Rectificador, camara_ideal, rectitud
from sintetico import TABLERO, foto, poses

# un ojo de pez marcado, para que la curvatura se note
CAM = CamaraOjoDePez(300.0, 300.0, 321.0, 238.0, (0.05, -0.02, 0.0, 0.0), 640, 480)


def test_puntos_van_a_la_camara_ideal():
    r = Rectificador.desde_camara(CAM, 0.5)
    P = np.array([[30.0, -20.0, 200.0], [-80.0, 40.0, 150.0], [0.0, 0.0, 100.0]])
    ideal = r.K @ (P / P[:, 2:3]).T
    assert np.allclose(r.puntos(CAM.proyectar_camara(P)), ideal[:2].T, atol=1e-6)


def test_balance():
    f0, *_, w0, h0 = camara_ideal(CAM, 0.0, ancho=800)
    f1, *_, w1, h1 = camara_ideal(CAM, 1.0, ancho=800)
    assert f1 < f0 and (w0, h0) == (w1, h1)
    with pytest.raises(ValueError):
        camara_ideal(CAM, 1.5)


def test_las_filas_del_tablero_quedan_rectas():
    rng = np.random.default_rng(20)
    r = Rectificador.desde_camara(CAM, 0.3)
    antes, despues = [], []
    for R, t in poses(CAM, 6, rng, distancia=(150.0, 220.0)):
        img = foto(CAM, R, t, rng=rng)
        d = detectar(img, TABLERO)
        d2 = detectar(r.aplicar(img), TABLERO)
        if d is None or d2 is None:
            continue
        antes.append(rectitud(d.ids, d.m, 7, 5)["rms_px"])
        despues.append(rectitud(d2.ids, d2.m, 7, 5)["rms_px"])
    assert len(antes) >= 3
    assert np.median(despues) < 0.25 and np.median(despues) < 0.5 * np.median(antes)


def test_tamano_equivocado():
    with pytest.raises(ValueError):
        Rectificador.desde_camara(CAM).aplicar(np.zeros((360, 640, 3), np.uint8))
