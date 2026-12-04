"""Calibración con un tablero ChArUco visto solo en parte (tapado o cortado por el borde)."""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
if not hasattr(cv2, "aruco") or not hasattr(cv2.aruco, "CharucoDetector"):
    pytest.skip("esta versión de OpenCV no trae el detector ChArUco", allow_module_level=True)

from calibracion_camara.modelo_camara import Camara
from calibracion_camara.calibracion import TableroCharuco, detectar_charuco, calibrar_imagenes
from calibracion_camara.sintetico import rayos_camara, _corte_plano, poses_aleatorias, degradar

CAM = Camara(700.0, 700.0, 0.0, 480.0, 360.0, -0.30, 0.15, 960, 720)
TAB = TableroCharuco()            # 7 x 5 casillas de 32 mm, marcadores de 24 mm
PPMM = 8                          # resolución de la textura (píxeles por mm)


def textura():
    w = int(TAB.casillas_x * TAB.lado_mm * PPMM)
    h = int(TAB.casillas_y * TAB.lado_mm * PPMM)
    return TAB.tablero_cv().generateImage((w, h), marginSize=0, borderBits=1)


def render(R, t, tapar=True, rng=None):
    """Imagen sintética del tablero con la cámara CAM; con ``tapar``, una «boquilla» gris tapa el centro."""
    tex = textura().astype(np.float32)
    rayos = rayos_camara(CAM, 2)
    X, Y, ok = _corte_plano(rayos, R, t, 0.0)
    # en la textura de OpenCV el origen del tablero está en la esquina superior izquierda
    mx, my = (X * PPMM).astype(np.float32), (Y * PPMM).astype(np.float32)
    img = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=235.0)
    fuera = ~ok | (X < -40) | (Y < -40) | (X > TAB.casillas_x * TAB.lado_mm + 40) | (Y > TAB.casillas_y * TAB.lado_mm + 40)
    img[fuera] = 120.0
    img = cv2.resize(img, (CAM.ancho, CAM.alto), interpolation=cv2.INTER_AREA)
    if tapar:
        cv2.circle(img, (CAM.ancho // 2, CAM.alto // 2), 70, 90.0, -1)
    return degradar(img, rng or np.random.default_rng(0), 0.8, 2.0)


def test_detecta_esquinas_aunque_este_tapado():
    rng = np.random.default_rng(4)
    M_todo = TAB.puntos()
    (R, t), = poses_aleatorias(CAM, M_todo, 1, rng, distancia=(450.0, 550.0))
    img = render(R, t, tapar=True, rng=rng)
    d = detectar_charuco(img, TAB)
    assert d is not None
    M, m = d
    assert 8 <= len(M) < len(M_todo)            # se ven algunas, no todas
    real = CAM.proyectar(R, t, M)
    assert np.sqrt(np.mean(np.sum((m - real) ** 2, axis=1))) < 0.5


def test_detecta_esquinas_junto_a_un_tapado_grande():
    """Con media imagen tapada, las esquinas con un solo marcador vecino también cuentan."""
    rng = np.random.default_rng(4)
    (R, t), = poses_aleatorias(CAM, TAB.puntos(), 1, rng, distancia=(450.0, 550.0))
    img = render(R, t, tapar=False, rng=rng)
    cv2.circle(img, (CAM.ancho // 2, CAM.alto // 2), 110, 90, -1)
    d = detectar_charuco(img, TAB)
    assert d is not None
    M, m = d
    real = CAM.proyectar(R, t, M)
    assert np.sqrt(np.mean(np.sum((m - real) ** 2, axis=1))) < 0.5


def test_calibra_con_tableros_tapados():
    rng = np.random.default_rng(7)
    poses = poses_aleatorias(CAM, TAB.puntos(), 14, rng, distancia=(420.0, 650.0))
    imgs = [render(R, t, tapar=True, rng=rng) for R, t in poses]
    res, idx = calibrar_imagenes(imgs, None, None, charuco=TAB, estimar_gamma=False)
    assert len(idx) >= 10
    assert res.rms < 0.5
    assert abs(res.camara.alpha - CAM.alpha) / CAM.alpha < 0.02
    assert abs(res.camara.u0 - CAM.u0) < 10 and abs(res.camara.v0 - CAM.v0) < 10
    assert res.patron["tipo"] == "charuco"


def test_imagen_en_espejo():
    """Una cámara que refleja la imagen: se detecta el espejo y la calibración sigue siendo buena."""
    rng = np.random.default_rng(11)
    poses = poses_aleatorias(CAM, TAB.puntos(), 12, rng, distancia=(420.0, 650.0))
    imgs = [np.ascontiguousarray(render(R, t, tapar=False, rng=rng)[:, ::-1]) for R, t in poses]
    info = {}
    d = detectar_charuco(imgs[0], TAB, info=info)
    assert d is not None and info["espejo"] is True
    assert detectar_charuco(imgs[0], TAB, espejo=False) is None or len(detectar_charuco(imgs[0], TAB, espejo=False)[0]) < len(d[0])
    res, idx = calibrar_imagenes(imgs, None, None, charuco=TAB, estimar_gamma=False)
    assert len(idx) >= 10
    assert res.rms < 0.5
    assert abs(res.camara.alpha - CAM.alpha) / CAM.alpha < 0.02
    # el punto principal de la imagen reflejada es el reflejo del verdadero
    assert abs(res.camara.u0 - (CAM.ancho - 1 - CAM.u0)) < 10 and abs(res.camara.v0 - CAM.v0) < 10
