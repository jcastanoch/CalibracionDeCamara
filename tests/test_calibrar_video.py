"""El script todo en uno: de un video sintético a la comparación de modelos."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
if not hasattr(cv2, "aruco") or not hasattr(cv2.aruco, "CharucoDetector"):
    pytest.skip("esta versión de OpenCV no trae el detector ChArUco", allow_module_level=True)

from test_charuco import CAM, TAB, render  # noqa: E402
from calibracion_camara.sintetico import poses_aleatorias  # noqa: E402

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_calibrar_video_de_punta_a_punta(tmp_path):
    rng = np.random.default_rng(3)
    poses = poses_aleatorias(CAM, TAB.puntos(), 30, rng, distancia=(420.0, 650.0))
    ruta = str(tmp_path / "tablero.avi")
    vw = cv2.VideoWriter(ruta, cv2.VideoWriter_fourcc(*"MJPG"), 10, (CAM.ancho, CAM.alto))
    assert vw.isOpened()
    for R, t in poses:
        img = np.clip(render(R, t, tapar=True, rng=rng), 0, 255).astype(np.uint8)
        for _ in range(2):
            vw.write(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    vw.release()
    salida = tmp_path / "res"
    r = subprocess.run([sys.executable, os.path.join(RAIZ, "scripts", "calibrar_video.py"), ruta, "--paso", "2",
                        "--modelos", "estandar,ojo_de_pez,p1", "--grupos", "4", "--salida", str(salida)],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    res = json.load(open(salida / "resumen.json", encoding="utf-8"))
    assert len(res["fotos"]) >= 20 and res["espejo"] is False
    assert res["recomendado"] in ("estandar", "ojo_de_pez", "p1")
    for m in ("estandar", "ojo_de_pez", "p1"):
        cvm = res["modelos"][m]["validacion_cruzada"]
        assert cvm["rms_px"] < 0.6
        assert len(cvm["rms_por_grupo_px"]) == 4
        assert abs(res["modelos"][m]["parametros"]["fx"] - CAM.alpha) / CAM.alpha < 0.03
    assert (salida / "calibracion_ojo_de_pez.json").exists()
    assert len(os.listdir(salida / "fotogramas")) == len(res["fotos"])
