"""Gráficas del informe de calibración (necesitan matplotlib)."""

from __future__ import annotations

import os

import numpy as np

__all__ = ["graficar_validacion"]


def graficar_validacion(carpeta: str, vc: dict, m_todas: np.ndarray, ancho: int, alto: int) -> list:
    """Guarda tres gráficas en ``carpeta`` y devuelve sus nombres.

    * ``error_vs_distancia.png``: RMS y sesgo radial en fotos apartadas según la distancia al centro.
    * ``residuos_en_imagen.png``: cada residuo en su lugar de la imagen (flechas aumentadas 50 veces).
    * ``cobertura.png``: dónde cayeron las esquinas detectadas.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse

    c = np.array([(ancho - 1) / 2.0, (alto - 1) / 2.0])
    rc = float(np.linalg.norm(c))
    hechas = []

    an = vc["por_distancia"]
    x = [(a["desde"] + a["hasta"]) / 2 for a in an]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(x, [a["rms_px"] for a in an], "o-", label="RMS")
    ax.plot(x, [a["sesgo_radial_px"] for a in an], "s--", label="sesgo radial (hacia afuera)")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("distancia al centro de la imagen (fracción de la media diagonal)")
    ax.set_ylabel("px")
    ax.set_title("Error en fotos que la calibración no vio")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(carpeta, "error_vs_distancia.png"), dpi=130)
    plt.close(fig)
    hechas.append("error_vs_distancia.png")

    res, uv = vc["residuos"], vc["uv"]
    norma = np.linalg.norm(res, axis=1)
    fig, ax = plt.subplots(figsize=(7, 7 * alto / ancho + 0.6))
    sc = ax.scatter(uv[:, 0], uv[:, 1], c=norma, s=7, cmap="viridis", vmin=0,
                    vmax=max(float(np.percentile(norma, 98)), 1e-3))
    ax.quiver(uv[:, 0], uv[:, 1], res[:, 0], -res[:, 1], angles="xy", scale_units="xy", scale=0.02, width=0.002,
              color="k", alpha=0.5)
    ax.set_xlim(0, ancho)
    ax.set_ylim(alto, 0)
    ax.set_aspect("equal")
    ax.set_title(f"Residuos en fotos apartadas: RMS {vc['rms_px']:.3f} px (flechas x50)")
    fig.colorbar(sc, ax=ax, fraction=0.046, label="error (px)")
    fig.tight_layout()
    fig.savefig(os.path.join(carpeta, "residuos_en_imagen.png"), dpi=130)
    plt.close(fig)
    hechas.append("residuos_en_imagen.png")

    fig, ax = plt.subplots(figsize=(7, 7 * alto / ancho + 0.6))
    ax.scatter(m_todas[:, 0], m_todas[:, 1], s=3, alpha=0.5)
    for f in (1 / 3, 2 / 3):
        ax.add_patch(Ellipse(c, 2 * f * rc, 2 * f * rc, fill=False, ls="--", color="gray"))
    ax.set_xlim(0, ancho)
    ax.set_ylim(alto, 0)
    ax.set_aspect("equal")
    ax.set_title(f"Esquinas detectadas ({len(m_todas)}); círculos: centro / medio / orilla")
    fig.tight_layout()
    fig.savefig(os.path.join(carpeta, "cobertura.png"), dpi=130)
    plt.close(fig)
    hechas.append("cobertura.png")
    return hechas
