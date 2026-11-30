"""Modelos de lente estándar, racional y ojo de pez, y las pruebas de validación."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from calibracion_camara.modelo_camara import exp_so3
from calibracion_camara.modelos_lente import CamaraLente, calibrar_modelo, estimar_pose_modelo, cargar_modelo
from calibracion_camara.plano import PlanoReferencia
from calibracion_camara.sintetico import camara_gran_angular, poses_cobertura
from calibracion_camara.validacion import (reproyeccion_retenida, errores_longitud, resumir,
                                           leer_longitudes_csv, zona_imagen)

DIST = {
    "estandar": (-0.3, 0.1, 0.001, -0.002, -0.02),
    "racional": (-0.3, 0.1, 0.001, -0.002, -0.02, 0.05, 0.01, 0.002),
    "ojo_de_pez": (-0.09, 0.01, -0.002, 0.0005),
}
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _puntos(rng, n=60):
    return np.c_[rng.uniform(-300, 300, (n, 2)), rng.uniform(250, 600, n)]


@pytest.mark.parametrize("modelo", list(DIST))
def test_proyeccion_igual_a_opencv(modelo):
    cam = CamaraLente(modelo, 577.0, 575.0, 480.0, 270.0, DIST[modelo], 960, 540)
    P = _puntos(np.random.default_rng(1))
    uv = cam.proyectar_camara(P)
    D = np.array(DIST[modelo])
    if modelo == "ojo_de_pez":
        ref = cv2.fisheye.projectPoints(P.reshape(1, -1, 3), np.zeros(3), np.zeros(3), cam.A, D)[0]
    else:
        ref = cv2.projectPoints(P, np.zeros(3), np.zeros(3), cam.A, D)[0]
    assert np.abs(uv - ref.reshape(-1, 2)).max() < 1e-9


@pytest.mark.parametrize("modelo", list(DIST))
def test_quitar_distorsion_invierte(modelo):
    cam = CamaraLente(modelo, 577.0, 575.0, 480.0, 270.0, DIST[modelo], 960, 540)
    P = _puntos(np.random.default_rng(2))
    xy = cam.pixeles_a_normalizadas(cam.proyectar_camara(P))
    assert np.abs(xy - P[:, :2] / P[:, 2:]).max() < 1e-10


def _vistas(cam, n, rng, ruido=0.15):
    M = np.array([[i * 30.0, j * 30.0] for j in range(6) for i in range(8)])
    poses = poses_cobertura(cam, M, n, rng)
    return [M] * n, [cam.proyectar(R, t, M) + rng.normal(0, ruido, (len(M), 2)) for R, t in poses]


def test_ojo_de_pez_recupera_la_camara_y_gana_el_examen():
    rng = np.random.default_rng(3)
    verdad = camara_gran_angular()
    M_cal, m_cal = _vistas(verdad, 18, rng)
    M_ret, m_ret = _vistas(verdad, 6, rng)
    res = {m: calibrar_modelo(M_cal, m_cal, verdad.ancho, verdad.alto, m) for m in ("estandar", "ojo_de_pez")}
    c = res["ojo_de_pez"].camara
    assert abs(c.fx - verdad.fx) < 1.0 and abs(c.cx - verdad.cx) < 1.0 and abs(c.cy - verdad.cy) < 1.0
    rms = {m: np.sqrt(np.mean(np.sum(reproyeccion_retenida(r.camara, M_ret, m_ret)[1] ** 2, axis=1)))
           for m, r in res.items()}
    assert rms["ojo_de_pez"] < 0.25            # al nivel del ruido (0.15 px por coordenada)
    assert rms["ojo_de_pez"] < rms["estandar"]

    # longitud conocida: plano oblicuo, tablero en otra posición sobre el mismo plano
    Rp = exp_so3([np.radians(40), 0, 0])
    tp = np.array([-100.0, -60.0, 330.0])
    M = M_cal[0]
    m_plano = verdad.proyectar(Rp, tp, M) + rng.normal(0, 0.15, (len(M), 2))
    Rb = Rp @ exp_so3([0, 0, np.radians(25)])
    tb = tp + Rp[:, :2] @ np.array([40.0, 20.0])
    m_prueba = verdad.proyectar(Rb, tb, M) + rng.normal(0, 0.15, (len(M), 2))
    R, t, _ = estimar_pose_modelo(c, M, m_plano)
    e = errores_longitud(c, PlanoReferencia(R, t), M, m_prueba, 60.0)
    s = resumir(e["real"], e["medida"], zona_imagen(e["uv_medio"], 960, 540))
    assert abs(s["sesgo_mm"]) < 0.1 and s["desv_mm"] < 0.3


def test_guardar_y_cargar(tmp_path):
    rng = np.random.default_rng(4)
    verdad = camara_gran_angular()
    M_cal, m_cal = _vistas(verdad, 8, rng)
    r = calibrar_modelo(M_cal, m_cal, 960, 540, "racional")
    ruta = tmp_path / "c.json"
    r.guardar(str(ruta), nota="x")
    c = cargar_modelo(str(ruta))
    assert isinstance(c, CamaraLente) and c.modelo == "racional" and len(c.dist) == 8
    assert json.loads(ruta.read_text(encoding="utf-8"))["nota"] == "x"


def test_csv_con_punto_y_coma(tmp_path):
    ruta = tmp_path / "l.csv"
    ruta.write_text("imagen;u1;v1;u2;v2;mm\nfoto1;10;20;110;20.5;50\n", encoding="utf-8")
    f = leer_longitudes_csv(str(ruta))
    assert f[0]["p2"] == (110.0, 20.5) and f[0]["mm"] == 50.0


def test_script_de_punta_a_punta(tmp_path):
    """La demostración sintética completa, con pocas fotos."""
    py = sys.executable
    d = tmp_path / "demo"
    subprocess.run([py, os.path.join(RAIZ, "scripts", "demo_modelos_lente.py"), "--salida", str(d),
                    "--n-calibracion", "14", "--n-prueba", "3"], check=True, capture_output=True)
    out = subprocess.run([py, os.path.join(RAIZ, "scripts", "comparar_modelos_lente.py"),
                          str(d / "calibracion" / "*.png"), "--charuco", "7x5", "--lado-mm", "32",
                          "--marcador-mm", "24", "--plano", str(d / "plano" / "tablero_en_plano.png"),
                          "--prueba", str(d / "plano" / "prueba_*.png"),
                          "--longitudes", str(d / "plano" / "longitudes.csv"), "--salida", str(d / "res")],
                         check=True, capture_output=True, text=True)
    comp = json.loads((d / "res" / "comparacion.json").read_text(encoding="utf-8"))
    assert comp["recomendado"] in ("ojo_de_pez", "racional"), out.stdout
    lt = comp["modelos"]["ojo_de_pez"]["longitud_tablero"]
    assert abs(lt["sesgo_mm"]) < 0.15
    for m in ("estandar", "racional", "ojo_de_pez"):
        assert (d / "res" / f"calibracion_{m}.json").exists()
