"""El modelo de ojo de pez: proyección, inversa, campos de visión y archivo."""
import cv2
import numpy as np
import pytest

from calibracion_camara import CamaraOjoDePez, cargar_camara
from sintetico import camara_hikvision


def test_proyeccion_igual_a_opencv():
    cam = camara_hikvision()
    rng = np.random.default_rng(0)
    P = np.c_[rng.uniform(-1.5, 1.5, (200, 2)), np.ones(200)] * rng.uniform(100, 600, (200, 1))
    uv_cv, _ = cv2.fisheye.projectPoints(P.reshape(1, -1, 3), np.zeros(3), np.zeros(3), cam.K, np.array(cam.k))
    assert np.allclose(cam.proyectar_camara(P), uv_cv.reshape(-1, 2), atol=1e-8)


def test_inversa_ida_y_vuelta():
    cam = camara_hikvision()
    u, v = np.meshgrid(np.linspace(0, cam.ancho - 1, 30), np.linspace(0, cam.alto - 1, 20))
    uv = np.c_[u.ravel(), v.ravel()]
    xy = cam.pixeles_a_normalizadas(uv)
    assert np.all(np.isfinite(xy))
    assert np.allclose(cam.proyectar_camara(np.c_[xy, np.ones(len(xy))]), uv, atol=1e-8)


def test_fuera_de_la_zona_invertible_da_nan():
    cam = CamaraOjoDePez(300, 300, 320, 240, (-0.3, 0, 0, 0), 640, 480)
    tmax = cam.theta_max()
    assert tmax < np.pi / 2
    lejos = cam.normalizadas_a_pixeles(np.array([[3.0, 0.0]]))   # theta_d mayor que el máximo alcanzable
    assert np.all(np.isnan(cam.pixeles_a_normalizadas(lejos)))


def test_campos_de_vision_lente_ideal():
    # sin distorsión, theta_d = theta: el campo horizontal es 2 * (w/2) / f radianes
    cam = CamaraOjoDePez(400, 400, 319.5, 239.5, (0, 0, 0, 0), 640, 480)
    fov = cam.campos_de_vision()
    assert fov["horizontal"] == pytest.approx(np.degrees(640 / 400), abs=1e-6)
    assert fov["vertical"] == pytest.approx(np.degrees(480 / 400), abs=1e-6)


def test_escalada_equivale_a_reescalar_la_imagen():
    cam = camara_hikvision()
    c2 = cam.escalada(2.0)
    P = np.array([[30.0, -20.0, 200.0], [-50.0, 40.0, 150.0]])
    assert np.allclose((cam.proyectar_camara(P) + 0.5) * 2 - 0.5, c2.proyectar_camara(P))


def test_guardar_y_cargar(tmp_path):
    cam = camara_hikvision()
    ruta = tmp_path / "cam.json"
    cam.guardar(str(ruta), nota="prueba")
    c2 = cargar_camara(str(ruta))
    assert np.allclose(c2.vector, cam.vector) and (c2.ancho, c2.alto) == (cam.ancho, cam.alto)


def test_mas_de_cuatro_coeficientes_es_error():
    with pytest.raises(ValueError):
        CamaraOjoDePez(1, 1, 0, 0, (0, 0, 0, 0, 0))
