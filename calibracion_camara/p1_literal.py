"""El problema (P1) de la entrega 1, resuelto tal como está escrito.

:mod:`calibracion_camara.calibracion` resuelve (P1) moviéndose sobre el grupo de
rotaciones, de modo que la ortogonalidad nunca se viola. Aquí, en cambio, se toma
la formulación literal de la entrega:

* variables: ``theta = (a, k, R_1, t_1, ..., R_n, t_n)`` en ``R^(7 + 12 n)``, con
  las nueve entradas de cada ``R_i`` como variables independientes;
* restricciones explícitas: (R1) seis igualdades cuadráticas por imagen,
  (R2) ``det R_i >= 0``, (R3) profundidades, (R4)-(R5) cotas de caja y (R6) alcance;

y se entrega a un método de programación cuadrática secuencial (SLSQP, de SciPy),
que sí admite iteraciones no factibles. Sirve como comprobación independiente:
los dos caminos deben llegar al mismo minimizador.

Requiere SciPy (solo este módulo).
"""

from __future__ import annotations

import numpy as np

from .modelo_camara import Camara
from .calibracion import Cotas

__all__ = ["resolver_p1_literal"]


def _desempaquetar(x, n):
    a = x[:7]
    bloque = x[7:].reshape(n, 12)
    R = bloque[:, :9].reshape(n, 3, 3).transpose(0, 2, 1)   # guardada por columnas r1, r2, r3
    t = bloque[:, 9:]
    return a, R, t


def resolver_p1_literal(M_lista, m_lista, ancho, alto, a0, poses0, cotas: Cotas | None = None,
                        max_iter: int = 500, tol: float = 1e-12):
    """Resuelve (P1) con SLSQP desde el punto inicial ``(a0, poses0)``.

    Devuelve un diccionario con la cámara, las poses, el costo ``F``, el número de
    iteraciones y la violación máxima de cada grupo de restricciones.
    """
    from scipy.optimize import minimize

    M_lista = [np.asarray(M, float) for M in M_lista]
    m_lista = [np.asarray(m, float) for m in m_lista]
    n = len(M_lista)
    cotas = (cotas or Cotas()).completar(ancho, alto, M_lista)
    nv = 7 + 12 * n

    x0 = np.zeros(nv)
    x0[:7] = a0
    for i, (R, t) in enumerate(poses0):
        x0[7 + 12 * i: 7 + 12 * i + 9] = np.asarray(R).T.ravel()   # columnas r1, r2, r3
        x0[7 + 12 * i + 9: 7 + 12 * i + 12] = t
    # escalado de variables: sin él, alpha ~ 1e3 y k ~ 1e-1 conviven mal (dificultad numérica de la entrega)
    f0 = max(a0[0], a0[1])
    tm = max(np.linalg.norm(t) for _, t in poses0)
    esc = np.ones(nv)
    esc[:5] = [f0, f0, 1.0, f0, f0]
    esc[5:7] = 0.1
    for i in range(n):
        esc[7 + 12 * i + 9: 7 + 12 * i + 12] = tm

    def F_y_grad(z):
        x = z * esc
        a, R, t = _desempaquetar(x, n)
        cam = Camara.desde_vector(a)
        F = 0.0
        g = np.zeros(nv)
        for i in range(n):
            M, mo = M_lista[i], m_lista[i]
            pred, Ja, _, Jt = cam.proyectar_con_jacobianos(R[i], t[i], M)
            r = mo - pred
            F += float(np.sum(r * r))
            g[:7] += -2.0 * np.einsum("nk,nkj->j", r, Ja)
            gP = -2.0 * np.einsum("nk,nkj->nj", r, Jt)           # dF/dP por punto
            b = 7 + 12 * i
            g[b: b + 3] = (M[:, 0:1] * gP).sum(axis=0)            # r1
            g[b + 3: b + 6] = (M[:, 1:2] * gP).sum(axis=0)        # r2
            g[b + 9: b + 12] = gP.sum(axis=0)                     # t   (r3 no interviene en F)
        return F, g * esc

    pares = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]

    def h_R1(z):
        _, R, _ = _desempaquetar(z * esc, n)
        return np.array([R[i][:, k] @ R[i][:, l] - (k == l) for i in range(n) for k, l in pares])

    def jac_R1(z):
        _, R, _ = _desempaquetar(z * esc, n)
        J = np.zeros((6 * n, nv))
        f = 0
        for i in range(n):
            b = 7 + 12 * i
            for k, l in pares:
                J[f, b + 3 * k: b + 3 * k + 3] += R[i][:, l]
                J[f, b + 3 * l: b + 3 * l + 3] += R[i][:, k]
                f += 1
        return J * esc

    def g_des(z):
        a, R, t = _desempaquetar(z * esc, n)
        partes = [np.array([np.linalg.det(R[i]) for i in range(n)])]                       # (R2)
        for i in range(n):                                                                  # (R3)
            M = M_lista[i]
            partes.append(M[:, 0] * R[i][2, 0] + M[:, 1] * R[i][2, 1] + t[i][2] - cotas.z_min)
        partes.append(cotas.t_max**2 - np.sum(t * t, axis=1))                               # (R6)
        return np.concatenate(partes)

    def jac_des(z):
        a, R, t = _desempaquetar(z * esc, n)
        filas = []
        for i in range(n):   # d det / dR = matriz de cofactores
            fila = np.zeros(nv)
            b = 7 + 12 * i
            r1, r2, r3 = R[i][:, 0], R[i][:, 1], R[i][:, 2]
            fila[b: b + 3], fila[b + 3: b + 6], fila[b + 6: b + 9] = np.cross(r2, r3), np.cross(r3, r1), np.cross(r1, r2)
            filas.append(fila)
        for i in range(n):
            M = M_lista[i]
            b = 7 + 12 * i
            blo = np.zeros((len(M), nv))
            blo[:, b + 2] = M[:, 0]
            blo[:, b + 5] = M[:, 1]
            blo[:, b + 11] = 1.0
            filas.extend(blo)
        for i in range(n):
            fila = np.zeros(nv)
            b = 7 + 12 * i
            fila[b + 9: b + 12] = -2.0 * t[i]
            filas.append(fila)
        return np.array(filas) * esc

    lo = np.full(nv, -np.inf)
    hi = np.full(nv, np.inf)
    lo[:7] = [cotas.alpha[0], cotas.beta[0], -cotas.gamma_max, 0.0, 0.0, -cotas.k_max, -cotas.k_max]
    hi[:7] = [cotas.alpha[1], cotas.beta[1], cotas.gamma_max, float(ancho), float(alto), cotas.k_max, cotas.k_max]
    limites = list(zip(lo / esc, hi / esc))
    limites = [(None if not np.isfinite(a) else a, None if not np.isfinite(b) else b) for a, b in limites]

    z0 = np.clip(x0 / esc, lo / esc, hi / esc)
    res = minimize(F_y_grad, z0, jac=True, method="SLSQP", bounds=limites,
                   constraints=[dict(type="eq", fun=h_R1, jac=jac_R1), dict(type="ineq", fun=g_des, jac=jac_des)],
                   options=dict(maxiter=max_iter, ftol=tol))
    x = res.x * esc
    a, R, t = _desempaquetar(x, n)
    gd = g_des(res.x)
    N = sum(len(M) for M in M_lista)
    return dict(
        camara=Camara.desde_vector(a, ancho, alto),
        poses=[(R[i].copy(), t[i].copy()) for i in range(n)],
        costo=float(res.fun), rms=float(np.sqrt(res.fun / N)),
        iteraciones=int(res.nit), exito=bool(res.success), mensaje=str(res.message),
        violacion_R1=float(np.abs(h_R1(res.x)).max()),
        det_min=float(gd[:n].min()),
        holgura_R3_min=float(gd[n: n + N].min()),
        holgura_R6_min=float(gd[n + N:].min()),
        n_variables=nv, n_igualdades=6 * n, n_desigualdades=int(len(gd)),
    )
