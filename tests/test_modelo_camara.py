import numpy as np

from calibracion_camara.modelo_camara import Camara, exp_so3, log_so3, rotacion_mas_cercana


def test_exponencial_y_logaritmo_son_inversas():
    rng = np.random.default_rng(0)
    for _ in range(50):
        w = rng.normal(size=3)
        w *= rng.uniform(0, 3.1) / np.linalg.norm(w)
        R = exp_so3(w)
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(R), 1.0)
        assert np.allclose(log_so3(R), w, atol=1e-8)


def test_logaritmo_cerca_de_180_grados():
    for a in (np.pi - 1e-3, np.pi - 1e-5, np.pi - 1e-7, np.pi):
        w = np.array([0.3, -0.5, 0.8])
        w *= a / np.linalg.norm(w)
        R = exp_so3(w)
        assert np.allclose(exp_so3(log_so3(R)), R, atol=1e-9)


def test_rotacion_mas_cercana_excluye_reflexiones():
    Q = np.diag([1.0, 1.0, -1.0]) + 0.01
    R = rotacion_mas_cercana(Q)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-12) and np.linalg.det(R) > 0


def test_jacobianos_coinciden_con_diferencias_finitas():
    rng = np.random.default_rng(1)
    cam = Camara(830, 835, 0.3, 310, 230, -0.23, 0.19, 640, 480)
    R, t = exp_so3(rng.normal(size=3) * 0.4), np.array([-40.0, -30.0, 400.0])
    M = rng.uniform(0, 150, (15, 2))
    m, Ja, Jw, Jt = cam.proyectar_con_jacobianos(R, t, M)
    assert np.allclose(m, cam.proyectar(R, t, M))
    h = 1e-6
    v = cam.vector
    for i in range(7):
        e = np.zeros(7)
        e[i] = h
        num = (Camara.desde_vector(v + e).proyectar(R, t, M) - Camara.desde_vector(v - e).proyectar(R, t, M)) / (2 * h)
        assert np.allclose(num, Ja[:, :, i], atol=1e-5)
    for i in range(3):
        e = np.zeros(3)
        e[i] = h
        num = (cam.proyectar(exp_so3(e) @ R, t, M) - cam.proyectar(exp_so3(-e) @ R, t, M)) / (2 * h)
        assert np.allclose(num, Jw[:, :, i], atol=1e-4)
        num = (cam.proyectar(R, t + e, M) - cam.proyectar(R, t - e, M)) / (2 * h)
        assert np.allclose(num, Jt[:, :, i], atol=1e-5)


def test_quitar_distorsion_invierte_la_proyeccion():
    rng = np.random.default_rng(2)
    cam = Camara(900, 900, 0.0, 640, 360, -0.25, 0.1, 1280, 720)
    xy = rng.uniform(-0.6, 0.6, (200, 2))
    uv = cam.normalizadas_a_pixeles(cam.distorsionar(xy))
    assert np.allclose(cam.pixeles_a_normalizadas(uv), xy, atol=1e-9)


def test_camara_escalada():
    cam = Camara(900, 880, 0.2, 640, 360, -0.2, 0.05, 1280, 720)
    P = np.array([[10.0, -20.0, 400.0], [-50.0, 30.0, 350.0]])
    assert np.allclose(cam.escalada(0.5).proyectar_camara(P), 0.5 * cam.proyectar_camara(P))
