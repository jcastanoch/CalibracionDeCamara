"""El ajuste recupera una cámara conocida y la pose con la cámara fija."""
import numpy as np
import pytest

from calibracion_camara import calibrar, detectar, estimar_pose
from sintetico import TABLERO, camara_hikvision, esquinas, foto, poses

CAM = camara_hikvision()


def test_recupera_la_camara_con_esquinas_exactas():
    P = poses(CAM, 15, np.random.default_rng(0))
    Ms, ms = esquinas(CAM, P)
    c = calibrar(Ms, ms, CAM.ancho, CAM.alto)
    assert c.rms < 1e-4 and len(c.usadas) == 15
    assert np.allclose(c.camara.vector[:4], CAM.vector[:4], atol=1e-2)
    assert np.allclose(c.camara.k, CAM.k, atol=1e-4)


def test_con_ruido_y_una_foto_mala():
    rng = np.random.default_rng(1)
    P = poses(CAM, 15, rng)
    Ms, ms = esquinas(CAM, P, rng=rng, ruido_px=0.2)
    ms[4] = ms[4] + rng.normal(0, 4.0, ms[4].shape)      # esquinas mal detectadas en la foto 4
    c = calibrar(Ms, ms, CAM.ancho, CAM.alto)
    assert 4 not in c.usadas and c.avisos
    assert c.rms == pytest.approx(0.2 * np.sqrt(2), rel=0.15)   # ruido de 0.2 px en cada eje
    assert abs(c.camara.fx - CAM.fx) < 2 and abs(c.camara.fy - CAM.fy) < 2


def test_calibra_con_fotos_renderizadas_y_tapadas():
    rng = np.random.default_rng(2)
    Ms, ms = [], []
    for R, t in poses(CAM, 12, rng):
        d = detectar(foto(CAM, R, t, rng=rng, tapar_px=40), TABLERO)
        if d is not None:
            Ms.append(d.M)
            ms.append(d.m)
    assert len(Ms) >= 9
    c = calibrar(Ms, ms, CAM.ancho, CAM.alto)
    assert c.rms < 0.3
    assert abs(c.camara.fx - CAM.fx) < 3 and abs(c.camara.fy - CAM.fy) < 3


def test_estimar_pose():
    rng = np.random.default_rng(4)
    (R, t), = poses(CAM, 1, rng)
    Ms, ms = esquinas(CAM, [(R, t)], rng=rng, ruido_px=0.1)
    Re, te, rms = estimar_pose(CAM, Ms[0], ms[0])
    assert np.allclose(Re, R, atol=1e-2) and np.linalg.norm(te - t) < 0.01 * np.linalg.norm(t) and rms < 0.2


def test_entradas_invalidas():
    with pytest.raises(ValueError):
        calibrar([np.zeros((3, 2))], [np.zeros((3, 2))], 640, 480)
