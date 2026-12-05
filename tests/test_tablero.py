"""Detección del tablero ChArUco: completo, tapado por la boquilla y en espejo."""
import numpy as np
import pytest

from calibracion_camara import TableroCharuco, detectar
from calibracion_camara.tablero import generar_pdf
from sintetico import TABLERO, camara_hikvision, foto, poses

CAM = camara_hikvision()


@pytest.fixture(scope="module")
def pose():
    return poses(CAM, 1, np.random.default_rng(3), inclinacion_grados=20.0)[0]


def test_detecta_todas_las_esquinas(pose):
    R, t = pose
    d = detectar(foto(CAM, R, t), TABLERO)
    assert d is not None and len(d) == TABLERO.n_esquinas and not d.espejo
    assert np.abs(CAM.proyectar(R, t, d.M) - d.m).max() < 0.6


def test_tablero_tapado_por_la_boquilla(pose):
    R, t = pose
    centro = CAM.proyectar(R, t, TABLERO.puntos()).mean(axis=0)
    d = detectar(foto(CAM, R, t, tapar_px=30, tapar_en=centro), TABLERO)
    assert d is not None and 8 <= len(d) < TABLERO.n_esquinas
    # las esquinas que quedan son buenas: ninguna a medio tapar
    assert np.abs(CAM.proyectar(R, t, d.M) - d.m).max() < 0.6


def test_imagen_en_espejo(pose):
    R, t = pose
    img = foto(CAM, R, t, espejo=True)
    sin = detectar(img, TABLERO, espejo=False)
    d = detectar(img, TABLERO)
    assert d is not None and d.espejo and len(d) == TABLERO.n_esquinas
    assert sin is None or len(sin) < len(d)
    # reflejadas de vuelta, las esquinas caen donde la cámara proyecta el tablero real
    m = d.m.copy()
    m[:, 0] = CAM.ancho - 1 - m[:, 0]
    assert np.abs(CAM.proyectar(R, t, TABLERO.puntos()[d.ids]) - m).max() < 0.6
    # en el mundo reflejado, el tablero reflejado tiene las mismas distancias entre esquinas
    D = lambda P: np.linalg.norm(P[:, None] - P[None], axis=2)  # noqa: E731
    assert np.allclose(D(d.M), D(TABLERO.puntos()[d.ids]))


def test_sin_tablero_da_none():
    assert detectar(np.full((480, 640, 3), 128, np.uint8), TABLERO) is None


def test_desde_texto_y_errores():
    assert TableroCharuco.desde_texto("9x6", 40, 30).n_esquinas == 40
    with pytest.raises(ValueError):
        TableroCharuco.desde_texto("9por6", 40, 30)
    with pytest.raises(ValueError):
        TableroCharuco(7, 5, 32, 40)


def test_pdf(tmp_path):
    pytest.importorskip("matplotlib")
    ruta = tmp_path / "t.pdf"
    generar_pdf(TABLERO, "carta", str(ruta))
    assert ruta.read_bytes()[:4] == b"%PDF"
    with pytest.raises(ValueError):
        generar_pdf(TableroCharuco(9, 6, 40, 30), "A4", str(tmp_path / "x.pdf"))
