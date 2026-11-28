import numpy as np
import pytest

from calibracion_camara.modelo_camara import Camara
from calibracion_camara.calibracion import (calibrar, calibrar_imagenes, estimar_pose, estimar_homografia,
                                      puntos_tablero, inicializar, Cotas, detectar_esquinas)
from calibracion_camara.sintetico import poses_aleatorias, imagen_tablero

CAM = Camara(832.5, 832.53, 0.2045, 303.96, 206.59, -0.2286, 0.1903, 640, 480)   # valores del experimento de Zhang
M = puntos_tablero(9, 6, 25.0)


def datos(n, sigma, semilla=1):
    rng = np.random.default_rng(semilla)
    poses = poses_aleatorias(CAM, M, n, rng)
    return poses, [CAM.proyectar(R, t, M) + rng.normal(0, sigma, M.shape) for R, t in poses]


def test_homografia_exacta():
    rng = np.random.default_rng(0)
    H = np.array([[1.1, 0.1, 30.0], [-0.05, 0.9, 12.0], [1e-4, -2e-4, 1.0]])
    q = np.c_[M, np.ones(len(M))] @ H.T
    m = q[:, :2] / q[:, 2:]
    He = estimar_homografia(M, m)
    assert np.allclose(He / He[2, 2], H, atol=1e-8)


def test_sin_ruido_recupera_la_camara_exacta():
    poses, ms = datos(6, 0.0)
    res = calibrar([M] * 6, ms, 640, 480)
    assert res.convergio
    assert res.rms < 1e-6
    assert np.allclose(res.camara.vector, CAM.vector, atol=1e-5)
    for (R, t), (Re, te) in zip(poses, res.poses):
        assert np.allclose(R, Re, atol=1e-7) and np.allclose(t, te, atol=1e-4)


def test_con_ruido_el_error_es_compatible_con_el_error_estandar():
    _, ms = datos(15, 0.3)
    res = calibrar([M] * 15, ms, 640, 480)
    assert res.convergio
    assert abs(res.sigma - 0.3) < 0.03                       # sigma estimada ~ sigma real
    nombres = ["alpha", "beta", "gamma", "u0", "v0", "k1", "k2"]
    for i, n in enumerate(nombres):
        assert abs(res.camara.vector[i] - CAM.vector[i]) < 4.0 * res.error_estandar[n] + 1e-9
    r = res.restricciones
    assert r["R1_ortogonalidad_max"] < 1e-12 and abs(r["R2_det_min"] - 1) < 1e-12
    costos = [res.costo_inicial] + [h["costo"] for h in res.historial]
    assert all(b <= a + 1e-9 for a, b in zip(costos, costos[1:]))      # el costo nunca sube


def test_coincide_con_opencv():
    cv2 = pytest.importorskip("cv2")
    _, ms = datos(10, 0.3, semilla=4)
    res = calibrar([M] * 10, ms, 640, 480, estimar_gamma=False)
    obj = [np.c_[M, np.zeros(len(M))].astype(np.float32)] * 10
    rms, K, d, _, _ = cv2.calibrateCamera(obj, [m.astype(np.float32) for m in ms], (640, 480), None, None,
                                          flags=cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3)
    assert abs(res.rms - rms) < 2e-3
    assert abs(res.camara.alpha - K[0, 0]) < 0.5 and abs(res.camara.u0 - K[0, 2]) < 0.5
    assert res.camara.gamma == 0.0


def test_huber_resiste_esquinas_mal_detectadas():
    _, ms = datos(10, 0.2, semilla=5)
    limpio = calibrar([M] * 10, ms, 640, 480, rechazar_imagenes=False)
    rng = np.random.default_rng(9)
    for m in ms:                               # 4 % de esquinas con un error de 15 px
        idx = rng.choice(len(M), 2, replace=False)
        m[idx] += rng.choice([-15.0, 15.0], (2, 2))
    cuad = calibrar([M] * 10, ms, 640, 480, rechazar_imagenes=False)
    hub = calibrar([M] * 10, ms, 640, 480, rechazar_imagenes=False, perdida="huber", escala_huber=1.0)
    dist = lambda r: np.abs(r.camara.vector[[0, 1, 3, 4]] - limpio.camara.vector[[0, 1, 3, 4]]).max()
    assert dist(cuad) > 10.0          # los mínimos cuadrados se van lejos
    assert dist(hub) < 4.0            # Huber se queda junto a la solución sin datos atípicos


def test_descarta_una_imagen_defectuosa():
    _, ms = datos(8, 0.2, semilla=6)
    ms[3] = ms[3] + np.random.default_rng(0).normal(0, 12.0, M.shape)    # detección fallida
    res = calibrar([M] * 8, ms, 640, 480)
    assert 3 not in res.imagenes_usadas
    assert res.rms < 0.5
    assert any("descartaron" in a for a in res.avisos)


def test_las_cotas_se_respetan():
    _, ms = datos(8, 0.5, semilla=7)
    res = calibrar([M] * 8, ms, 640, 480, cotas=Cotas(gamma_max=0.01, k_max=0.2))
    assert abs(res.camara.gamma) <= 0.01 + 1e-12
    assert abs(res.camara.k1) <= 0.2 + 1e-12 and abs(res.camara.k2) <= 0.2 + 1e-12
    assert res.restricciones["R4_R5_cotas_activas"]       # k1 verdadero = -0.2286 queda fuera: la cota se activa


def test_entradas_invalidas():
    _, ms = datos(4, 0.1)
    with pytest.raises(ValueError):
        calibrar([M] * 2, ms[:2], 640, 480)                 # pocas imágenes
    with pytest.raises(ValueError):
        calibrar([M] * 4, ms[:3], 640, 480)                 # longitudes distintas
    malo = [m.copy() for m in ms]
    malo[0][0, 0] = np.nan
    with pytest.raises(ValueError):
        calibrar([M] * 4, malo, 640, 480)
    linea = np.c_[np.arange(10.0), np.zeros(10)]
    with pytest.raises(ValueError):
        calibrar([linea] * 4, [linea] * 4, 640, 480)        # puntos alineados


def test_vistas_paralelas_dan_aviso():
    rng = np.random.default_rng(3)
    poses = poses_aleatorias(CAM, M, 5, rng, inclinacion_max_grados=2.0)
    ms = [CAM.proyectar(R, t, M) + rng.normal(0, 0.2, M.shape) for R, t in poses]
    res = calibrar([M] * 5, ms, 640, 480)
    assert any("orientaciones" in a or "condicionado" in a or "poco determinada" in a for a in res.avisos)


def test_pose_de_un_plano():
    poses, ms = datos(1, 0.1, semilla=8)
    R, t, rms = estimar_pose(CAM, M, ms[0])
    assert rms < 0.3
    assert np.allclose(R, poses[0][0], atol=5e-3) and np.allclose(t, poses[0][1], atol=1.5)


def test_calibracion_desde_imagenes():
    pytest.importorskip("cv2")
    rng = np.random.default_rng(11)
    poses = poses_aleatorias(CAM, M, 7, rng)
    imgs = [imagen_tablero(CAM, R, t, 9, 6, 25.0, rng) for R, t in poses]
    assert detectar_esquinas(imgs[0], (9, 6)) is not None
    assert detectar_esquinas(np.full((480, 640), 128, np.uint8), (9, 6)) is None
    res, idx = calibrar_imagenes(imgs, (9, 6), 25.0)
    assert len(idx) == 7 and res.rms < 0.3
    assert abs(res.camara.alpha - CAM.alpha) < 5 and abs(res.camara.u0 - CAM.u0) < 4
    assert abs(res.camara.k1 - CAM.k1) < 0.03


def test_p1_literal_llega_al_mismo_minimo():
    pytest.importorskip("scipy")
    from calibracion_camara.p1_literal import resolver_p1_literal

    _, ms = datos(5, 0.3, semilla=2)
    res = calibrar([M] * 5, ms, 640, 480, rechazar_imagenes=False)
    a0, p0, _ = inicializar([M] * 5, ms, 640, 480)
    lit = resolver_p1_literal([M] * 5, ms, 640, 480, a0, p0)
    assert lit["exito"]
    assert abs(lit["costo"] - res.costo) < 1e-6 * res.costo
    assert lit["violacion_R1"] < 1e-9 and lit["det_min"] > 0.999
    assert np.allclose(lit["camara"].vector, res.camara.vector, atol=1e-3)
