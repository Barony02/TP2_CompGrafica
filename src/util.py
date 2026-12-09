"""
util.py

Funcoes compartilhadas pelos modulos do TP2 (leitura do modelo e pasta de figuras).
"""

import os

import numpy as np

PASTA_FIGURAS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")


def caminho_figura(nome):
    """Devolve ../figures/<nome> (a pasta e criada se nao existir)."""
    os.makedirs(PASTA_FIGURAS, exist_ok=True)
    return os.path.normpath(os.path.join(PASTA_FIGURAS, nome))


def carregar_modelo(caminho):
    """
    Le o VTK e devolve, mantendo a conectividade:
      pontos    : matriz (N, 3) com x, y, z de cada ponto
      segmentos : matriz (M, 2) com os indices dos dois pontos de cada vaso
      raios     : vetor (M,) com o raio de cada vaso

    Usa o PyVista; se ele nao estiver instalado, cai no leitor proprio
    readVtk.py (VTK legado ASCII).
    """
    try:
        import pyvista as pv
    except ImportError:
        from readVtk import ler_vtk
        m = ler_vtk(caminho)
        raios = m.raios if m.raios is not None else np.ones(m.num_segmentos)
        return np.asarray(m.pontos, float), np.asarray(m.segmentos), np.asarray(raios, float)

    malha = pv.read(caminho)
    if malha.lines.size != 3 * malha.n_cells:
        raise ValueError("Esperado um VTK com apenas segmentos de 2 pontos.")
    nome = "raio" if "raio" in malha.cell_data else list(malha.cell_data.keys())[0]
    raios = np.asarray(malha.cell_data[nome], dtype=float)
    segmentos = malha.lines.reshape(-1, 3)[:, 1:]
    return np.asarray(malha.points, float), np.asarray(segmentos), raios


def resumo(pontos, segmentos, raios):
    """Imprime as informacoes basicas do modelo."""
    print("=== Resumo do modelo CCO ===")
    print(f"Pontos   : {len(pontos)}")
    print(f"Segmentos: {len(segmentos)}")
    print(f"Raio min : {raios.min():.7f}   Raio max : {raios.max():.7f}")
    lo, hi = pontos.min(axis=0), pontos.max(axis=0)
    for eixo, a, b in zip("xyz", lo, hi):
        print(f"Limites {eixo}: [{a:.4f}, {b:.4f}]")
    print(f"Modelo {'2D (plano z = 0)' if np.allclose(pontos[:, 2], 0) else '3D'}\n")
