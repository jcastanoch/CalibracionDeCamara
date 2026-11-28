"""Levenberg-Marquardt para mínimos cuadrados no lineales con restricciones sencillas.

Resuelve problemas de la forma

    minimizar  F(x) = sum_i rho(||r_i(x)||)

donde ``r_i`` son bloques del vector de residuos (por ejemplo, el error de
reproyección de un punto, que tiene dos componentes) y ``rho`` es el cuadrado
(mínimos cuadrados clásicos) o la pérdida de Huber (robusta a datos atípicos).

Es la herramienta que la entrega 1 anuncia para el problema de calibración (P1):
en cada iteración se resuelve el sistema amortiguado

    (J^T J + lambda S) delta = -J^T r,

con ``J`` el jacobiano de los residuos, ``lambda > 0`` y ``S`` diagonal
(Levenberg 1944, Marquardt 1963, Moré 1978).

Tres añadidos permiten tratar las restricciones de (P1) sin salir nunca del
conjunto factible:

* **Retracción.** El optimizador no suma ``delta`` al estado; llama a una función
  ``retraer(estado, delta)`` que el problema define. Para una rotación ``R`` la
  retracción es ``exp([w]x) R``, que vuelve a ser una rotación: así las
  restricciones de ortogonalidad y de orientación se cumplen en toda iteración.
* **Cotas de caja** sobre el paso (``cotas_paso``): se resuelven con un método de
  conjunto activo (las variables que chocan con su cota se fijan en ella y se
  vuelve a resolver el sistema para las demás).
* **Prueba de factibilidad** (``factible``): un paso de prueba que viola una
  restricción se rechaza y se aumenta ``lambda``, lo que acorta el paso.

Solo depende de NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

__all__ = ["ResultadoLM", "levenberg_marquardt", "costo_y_pesos"]


@dataclass
class ResultadoLM:
    estado: Any
    costo: float
    iteraciones: int
    convergio: bool
    motivo: str
    residuos: np.ndarray
    jacobiano: np.ndarray
    pesos: np.ndarray
    norma_gradiente: float
    cotas_activas: np.ndarray
    historial: list = field(default_factory=list)


def costo_y_pesos(r: np.ndarray, tam_bloque: int, perdida: str, c: float):
    """Costo ``F = sum rho(s_i)`` y pesos de los mínimos cuadrados reponderados.

    ``s_i`` es la norma euclídea del bloque ``i`` de ``r``.

    * ``perdida="cuadratica"``: ``rho(s) = s^2``, pesos 1.
    * ``perdida="huber"``: ``rho(s) = s^2`` si ``s <= c`` y ``2 c s - c^2`` si no;
      el peso es ``min(1, c/s)``. Es continua, con derivada continua y convexa.
    """
    if tam_bloque > 1:
        s = np.sqrt(np.sum(r.reshape(-1, tam_bloque) ** 2, axis=1))
    else:
        s = np.abs(r)
    if perdida == "cuadratica":
        return float(np.sum(s * s)), np.ones_like(s)
    if perdida == "huber":
        dentro = s <= c
        costo = np.sum(np.where(dentro, s * s, 2.0 * c * s - c * c))
        w = np.where(dentro, 1.0, c / np.maximum(s, 1e-300))
        return float(costo), w
    raise ValueError(f"pérdida desconocida: {perdida!r}")


def _resolver_spd(H: np.ndarray, b: np.ndarray) -> np.ndarray:
    try:
        L = np.linalg.cholesky(H)
        return np.linalg.solve(L.T, np.linalg.solve(L, b))
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(H, b, rcond=None)[0]


def _paso_con_cotas(H, g, lo, hi):
    """Minimiza aproximadamente ``g^T d + d^T H d / 2`` con ``lo <= d <= hi``.

    Conjunto activo primal: resuelve el sistema libre, recorta las variables que
    se salen de su cota, las fija y repite con las restantes.
    """
    p = g.size
    libres = np.ones(p, dtype=bool)
    d = np.zeros(p)
    for _ in range(p + 1):
        if not libres.any():
            break
        rhs = -g[libres]
        if (~libres).any():
            rhs = rhs - H[np.ix_(libres, ~libres)] @ d[~libres]
        dl = _resolver_spd(H[np.ix_(libres, libres)], rhs)
        idx = np.flatnonzero(libres)
        fuera = (dl < lo[idx] - 1e-15) | (dl > hi[idx] + 1e-15)
        if not fuera.any():
            d[idx] = dl
            break
        d[idx[fuera]] = np.clip(dl[fuera], lo[idx[fuera]], hi[idx[fuera]])
        libres[idx[fuera]] = False
    return d, ~libres


def levenberg_marquardt(
    estado0: Any,
    evaluar: Callable[[Any], tuple[np.ndarray, np.ndarray]],
    retraer: Callable[[Any, np.ndarray], Any],
    *,
    solo_residuos: Callable[[Any], np.ndarray] | None = None,
    cotas_paso: Callable[[Any], tuple[np.ndarray, np.ndarray]] | None = None,
    factible: Callable[[Any], bool] | None = None,
    perdida: str = "cuadratica",
    escala_huber: float = 1.0,
    tam_bloque: int = 1,
    max_iter: int = 200,
    tol_grad: float = 1e-9,
    tol_paso: float = 1e-10,
    tol_costo: float = 1e-12,
    lambda0: float = 1e-3,
) -> ResultadoLM:
    """Levenberg-Marquardt con retracción, cotas de caja y prueba de factibilidad.

    Parámetros
    ----------
    estado0
        Punto inicial (cualquier objeto; el optimizador no mira dentro).
    evaluar(estado) -> (r, J)
        Residuos ``r`` (N,) y jacobiano ``J`` (N, p) respecto a las coordenadas
        locales ``delta`` de la retracción, en ``delta = 0``.
    retraer(estado, delta) -> estado
        Mueve el estado según el paso ``delta`` (p,).
    solo_residuos(estado) -> r
        Opcional; evalúa solo ``r`` (más barato) para los pasos de prueba.
    cotas_paso(estado) -> (lo, hi)
        Opcional; cotas del paso, con ``lo <= 0 <= hi``; ``-inf``/``inf`` si no hay.
    factible(estado) -> bool
        Opcional; restricciones generales. Un paso de prueba no factible se rechaza.
    perdida, escala_huber, tam_bloque
        Ver :func:`costo_y_pesos`.

    Criterios de parada: gradiente proyectado pequeño (``tol_grad``, relativo),
    paso pequeño (``tol_paso``, sobre la norma del paso escalado por ``sqrt(S)``,
    que tiene las unidades de los residuos) o descenso relativo del costo menor
    que ``tol_costo``.
    """
    estado = estado0
    if factible is not None and not factible(estado):
        raise ValueError("el punto inicial no cumple las restricciones")
    r, J = evaluar(estado)
    if not (np.all(np.isfinite(r)) and np.all(np.isfinite(J))):
        raise ValueError("los residuos o el jacobiano no son finitos en el punto inicial")
    costo, w = costo_y_pesos(r, tam_bloque, perdida, escala_huber)
    lam, nu = float(lambda0), 2.0
    p = J.shape[1]
    S = np.zeros(p)
    historial = []
    motivo, convergio = "se alcanzó el máximo de iteraciones", False
    activas = np.zeros(p, dtype=bool)
    norma_g = np.inf
    it = 0
    g0 = None

    for it in range(1, max_iter + 1):
        sw = np.sqrt(np.repeat(w, tam_bloque))
        Jw = J * sw[:, None]
        rw = r * sw
        B = Jw.T @ Jw
        g = Jw.T @ rw  # la mitad del gradiente de F
        S = np.maximum(S, np.diag(B))  # escalado de Marquardt, no decreciente (Moré)
        Sreg = np.where(S > 0, S, 1.0)
        if cotas_paso is not None:
            lo, hi = cotas_paso(estado)
        else:
            lo, hi = np.full(p, -np.inf), np.full(p, np.inf)
        # gradiente proyectado: se ignoran las direcciones bloqueadas por una cota
        bloqueada = ((hi <= 0) & (g < 0)) | ((lo >= 0) & (g > 0))
        gp = np.where(bloqueada, 0.0, g)
        norma_g = float(np.max(np.abs(gp / np.sqrt(Sreg)))) if p else 0.0
        if g0 is None:
            g0 = max(norma_g, 1e-300)
        if norma_g <= tol_grad * max(1.0, np.sqrt(costo)):
            motivo, convergio = "gradiente proyectado nulo (punto estacionario)", True
            activas = bloqueada
            break

        aceptado = False
        estacionario = False
        for _ in range(60):  # bucle interior: ajusta lambda hasta aceptar un paso
            H = B + lam * np.diag(Sreg)
            d, fijadas = _paso_con_cotas(H, g, lo, hi)
            pred = -(2.0 * g @ d + d @ B @ d)
            norma_d = float(np.linalg.norm(d * np.sqrt(Sreg)))
            if not np.all(np.isfinite(d)):
                lam *= nu
                nu *= 2.0
                continue
            if pred <= tol_costo * max(costo, 1e-300):
                # el modelo cuadrático ya no promete mejora apreciable: es un punto estacionario
                estacionario = True
                break
            cand = retraer(estado, d)
            if factible is not None and not factible(cand):
                lam *= nu
                nu *= 2.0
                continue
            r_c = solo_residuos(cand) if solo_residuos is not None else evaluar(cand)[0]
            if not np.all(np.isfinite(r_c)):
                lam *= nu
                nu *= 2.0
                continue
            costo_c, _ = costo_y_pesos(r_c, tam_bloque, perdida, escala_huber)
            rho = (costo - costo_c) / pred
            if rho > 0:  # hay descenso: se acepta
                aceptado = True
                break
            lam *= nu
            nu *= 2.0
            if lam > 1e20:
                break

        if estacionario:
            motivo, convergio = "el descenso previsto es despreciable (punto estacionario)", True
            activas = bloqueada
            break
        if not aceptado:
            motivo, convergio = "no se encontró un paso de descenso (lambda muy grande)", norma_g < 1e-4 * g0
            activas = bloqueada
            break

        descenso = costo - costo_c
        historial.append(
            dict(iteracion=it, costo=costo_c, lambda_=lam, norma_gradiente=norma_g,
                 norma_paso=norma_d, razon_ganancia=float(rho), cotas_activas=int(fijadas.sum()))
        )
        estado = cand
        r, J = evaluar(estado)
        costo_ant = costo
        costo, w = costo_y_pesos(r, tam_bloque, perdida, escala_huber)
        lam *= max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3)  # regla de Nielsen
        lam = max(lam, 1e-15)
        nu = 2.0
        activas = fijadas
        if descenso <= tol_costo * max(costo_ant, 1e-300):
            motivo, convergio = "el costo dejó de disminuir", True
            break
        if norma_d <= tol_paso:       # norma escalada del paso, en unidades de los residuos
            motivo, convergio = "el paso es despreciable", True
            break

    return ResultadoLM(
        estado=estado, costo=costo, iteraciones=it, convergio=convergio, motivo=motivo,
        residuos=r, jacobiano=J, pesos=w, norma_gradiente=norma_g,
        cotas_activas=activas, historial=historial,
    )
