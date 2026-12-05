"""Validación cruzada y medida de longitudes sobre el plano de trabajo."""
import numpy as np

from calibracion_camara import PlanoTrabajo, calibrar, validacion_cruzada
from calibracion_camara.validacion import errores_longitud, resumir, zona_imagen
from sintetico import TABLERO, camara_hikvision, esquinas, poses

CAM = camara_hikvision()


def test_validacion_cruzada_da_el_ruido():
    rng = np.random.default_rng(5)
    Ms, ms = esquinas(CAM, poses(CAM, 20, rng), rng=rng, ruido_px=0.2)
    total = calibrar(Ms, ms, CAM.ancho, CAM.alto).camara
    vc = validacion_cruzada(Ms, ms, CAM.ancho, CAM.alto, grupos=4, camara_total=total)
    assert vc["grupos"] == 4 and not vc["fallos"] and len(vc["por_foto"]) == 20
    # en fotos no vistas el error es algo mayor que el ruido, pero del mismo orden
    assert 0.22 < vc["rms_px"] < 0.4
    # la forma de la lente cambia poco entre grupos donde hubo esquinas (en las esquinas
    # extremas de la imagen, sin datos cerca, puede cambiar varios píxeles)
    assert vc["estabilidad_mapa_px"]["con_esquinas"]["mediana"] < 1.0


def test_longitudes_sobre_el_plano():
    rng = np.random.default_rng(6)
    (R, t), (R2, t2) = poses(CAM, 2, rng)
    M = TABLERO.puntos()
    plano = PlanoTrabajo.desde_foto(CAM, M, CAM.proyectar(R, t, M))
    assert plano.rms_px < 1e-6
    # otra foto del tablero sobre el mismo plano: movido y girado dentro del plano
    a = 0.6
    Q = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    XY = M @ Q.T + [15.0, -10.0]
    e = errores_longitud(CAM, plano, M, plano.plano_a_imagen(CAM, XY), 2 * TABLERO.lado_mm)
    s = resumir(e["real"], e["medida"], zona_imagen(e["uv_medio"], CAM.ancho, CAM.alto))
    assert s["n"] > 50 and s["max_abs_mm"] < 1e-6


def test_altura_del_plano():
    rng = np.random.default_rng(7)
    (R, t), = poses(CAM, 1, rng)
    M = TABLERO.puntos()
    plano = PlanoTrabajo.desde_foto(CAM, M, CAM.proyectar(R, t, M))
    alto = plano.con_altura(20.0)
    assert abs(alto.distancia_camara_mm - (plano.distancia_camara_mm - 20.0)) < 1e-9
    XY = np.array([[10.0, 20.0], [100.0, 50.0]])
    assert np.allclose(alto.imagen_a_plano(CAM, alto.plano_a_imagen(CAM, XY)), XY, atol=1e-8)
