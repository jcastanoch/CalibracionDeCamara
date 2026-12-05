"""Los tres scripts de punta a punta, con un video sintético en espejo (como la Hikvision)."""
import json
import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

from calibracion_camara.calibracion import rotacion
from sintetico import TABLERO, camara_hikvision, foto, poses

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAM = camara_hikvision()


def correr(*args):
    r = subprocess.run([sys.executable, os.path.join(RAIZ, "scripts", args[0]), *map(str, args[1:])],
                       capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


@pytest.fixture(scope="module")
def calibrado(tmp_path_factory):
    """Video sintético en espejo con la boquilla tapando el centro, y su calibración."""
    d = tmp_path_factory.mktemp("cal")
    video = str(d / "video.avi")
    out = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), 10, (CAM.ancho, CAM.alto))
    rng = np.random.default_rng(10)
    for R, t in poses(CAM, 18, rng):
        img = foto(CAM, R, t, rng=rng, tapar_px=25, espejo=True)
        for _ in range(3):           # el tablero quieto unos fotogramas
            out.write(img)
    out.release()
    salida = d / "resultados"
    texto = correr("calibrar.py", video, "--grupos", "4", "--paso", "1", "--salida", salida)
    return salida, texto


def test_calibrar_video(calibrado):
    salida, texto = calibrado
    assert "ESPEJO" in texto
    for f in ("calibracion.json", "informe.txt", "resumen.json", "validacion_por_foto.csv", "residuos.csv"):
        assert (salida / f).is_file(), f
    assert len(os.listdir(salida / "fotogramas")) >= 10 and os.listdir(salida / "esquinas")
    cal = json.loads((salida / "calibracion.json").read_text(encoding="utf-8"))
    assert cal["espejo"] is True and cal["rms_px"] < 0.5
    # con la imagen en espejo, la cámara calibrada es la del mundo reflejado: fx, fy y cy
    # son los mismos y cx se refleja, cx' = ancho - 1 - cx
    c = cal["camara"]
    assert abs(c["fx"] - CAM.fx) < 4 and abs(c["fy"] - CAM.fy) < 4
    assert abs(c["cx"] - (CAM.ancho - 1 - CAM.cx)) < 3 and abs(c["cy"] - CAM.cy) < 3
    resumen = json.loads((salida / "resumen.json").read_text(encoding="utf-8"))
    assert resumen["validacion_cruzada"]["rms_px"] < 0.6


def test_plano_trabajo(calibrado, tmp_path):
    salida, _ = calibrado
    rng = np.random.default_rng(11)
    # la cama vista de lado, como en la impresora: un plano inclinado unos 30 grados
    R0 = rotacion([np.radians(-30), 0.0, 0.0])
    t0 = np.array([-100.0, -60.0, 330.0])
    cv2.imwrite(str(tmp_path / "cama.png"), foto(CAM, R0, t0, rng=rng, espejo=True))
    for k, (a, dx, dy) in enumerate([(0.3, 10, 5), (-0.2, -20, 15), (0.5, 0, -10)]):
        Rz = rotacion([0, 0, a])            # el tablero girado y movido sobre la misma cama
        R, t = R0 @ Rz, t0 + R0[:, :2] @ [dx, dy]
        cv2.imwrite(str(tmp_path / f"prueba_{k}.png"), foto(CAM, R, t, rng=rng, espejo=True))
    plano = tmp_path / "plano.json"
    texto = correr("plano_trabajo.py", salida / "calibracion.json", tmp_path / "cama.png",
                   "--prueba", str(tmp_path / "prueba_*.png"), "--salida", plano)
    p = json.loads(plano.read_text(encoding="utf-8"))
    assert abs(p["distancia_camara_mm"] - abs(t0 @ R0[:, 2])) < 5
    assert abs(p["inclinacion_grados"] - 30) < 1.5
    assert p["longitud_tablero"]["n"] > 50 and p["longitud_tablero"]["max_abs_mm"] < 0.5, texto


def test_generar_tablero(tmp_path):
    pytest.importorskip("matplotlib")
    pdf = tmp_path / "t.pdf"
    correr("generar_tablero.py", "--tablero", "7x5", "--lado-mm", "32", "--marcador-mm", "24",
           "--pagina", "carta", "--salida", pdf)
    assert pdf.read_bytes()[:4] == b"%PDF"


def test_rectificar(calibrado, tmp_path):
    salida, _ = calibrado
    texto = correr("rectificar.py", salida / "calibracion.json", salida / "fotogramas", "--salida", tmp_path)
    assert "Prueba de rectitud" in texto
    r = json.loads((tmp_path / "rectitud.json").read_text(encoding="utf-8"))
    assert r["mediana_rectificada_px"] < 0.3 and os.listdir(tmp_path / "comparacion")
