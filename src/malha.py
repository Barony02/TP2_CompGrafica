"""
malha.py

Modulo 1 do TP2: geometria 3D da arvore CCO. Cada vaso (segmento) vira um
CILINDRO FECHADO triangulado, construido pelo grupo (sem o filtro 'tube' do
VTK). Uma malha fechada e orientada e o que o Back-Face Culling (Modulo 2)
exige: cada triangulo tem a ordem dos vertices anti-horaria vista de FORA,
de modo que a normal  N = (v1 - v0) x (v2 - v0)  aponta para fora do solido.

Construcao de um vaso de a ate b, raio visual r, n lados:
  - eixo d = (b - a)/|b - a| e base ortonormal (u, v, d) positiva (u x v = d);
  - aneis de n pontos  p_k = c + r (cos(th_k) u + sin(th_k) v), th_k = 2 pi k / n,
    em a e em b  ->  parede lateral com 2n triangulos;
  - duas tampas em leque (n triangulos cada), com vertices proprios para que
    a normal das tampas seja +-d (importante nos modelos de iluminacao).
  Cada vaso tem 4n triangulos e 4n + 2 vertices, independentes dos demais
  (como no visualizador do TP1: um ponto compartilhado nao teria 3 raios).

Uso:
    python malha.py ../data/arvore.vtk
Confere automaticamente que a malha e fechada e orientada para fora.
"""

import argparse
from dataclasses import dataclass

import numpy as np

from util import carregar_modelo, resumo


@dataclass
class Malha:
    vertices: np.ndarray           # (V, 3)
    faces: np.ndarray              # (F, 3) indices de vertices, anti-horario visto de fora
    normais_vertices: np.ndarray   # (V, 3) radial na parede, +-d nas tampas
    normais_faces: np.ndarray      # (F, 3) unitarias, a partir da ordem dos vertices
    segmento_face: np.ndarray      # (F,) vaso a que cada triangulo pertence
    raio_vertices: np.ndarray      # (V,) raio ORIGINAL (do arquivo) do vaso do vertice
    raio_faces: np.ndarray         # (F,) idem, por triangulo
    n_lados: int


def normalizar(v):
    return v / np.linalg.norm(v)


def base_ortonormal(d):
    """(u, v) com u x v = d, todos unitarios e perpendiculares entre si."""
    aux = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = normalizar(np.cross(aux, d))
    v = np.cross(d, u)
    return u, v


def normais_das_faces(vertices, faces):
    """N = (v1 - v0) x (v2 - v0), normalizada. O sentido vem da ordem dos vertices."""
    p = vertices[faces]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    comp = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.where(comp > 0, comp, 1.0)


def criar_malha_tubos(pontos, segmentos, raios, lados=12, fracao_max=0.015):
    """
    Triangula todos os vasos. Os raios do arquivo estao em outra escala que as
    coordenadas; o raio visual e reescalado para que o vaso mais grosso tenha
    raio igual a 'fracao_max' da maior dimensao do modelo (como no TP1).
    """
    tamanho = float(np.ptp(pontos, axis=0).max())
    escala = fracao_max * tamanho / raios.max()
    n = lados
    theta = 2 * np.pi * np.arange(n) / n
    cos, sen = np.cos(theta)[:, None], np.sin(theta)[:, None]

    V, N, F, SEG, RV = [], [], [], [], []
    base = 0
    for i, (ia, ib) in enumerate(segmentos):
        a, b = pontos[ia], pontos[ib]
        if np.linalg.norm(b - a) == 0:
            continue                                   # vaso degenerado
        d = normalizar(b - a)
        u, v = base_ortonormal(d)
        r = raios[i] * escala
        radial = cos * u + sen * v                     # (n, 3) direcoes dos aneis
        A, B = a + r * radial, b + r * radial

        # indices locais: A 0..n-1 | B n..2n-1 | centro a | anel a' | centro b | anel b'
        ca, cb = 2 * n, 3 * n + 1
        V += [A, B, a[None], A, b[None], B]
        N += [radial, radial, -d[None], np.tile(-d, (n, 1)), d[None], np.tile(d, (n, 1))]
        for k in range(n):
            k1 = (k + 1) % n
            F += [(base + k, base + k1, base + n + k),               # parede, triangulo 1
                  (base + k1, base + n + k1, base + n + k),          # parede, triangulo 2
                  (base + ca, base + ca + 1 + k1, base + ca + 1 + k),      # tampa em a  (-d)
                  (base + cb, base + cb + 1 + k, base + cb + 1 + k1)]      # tampa em b  (+d)
        SEG += [i] * (4 * n)
        RV += [raios[i]] * (4 * n + 2)
        base += 4 * n + 2

    vertices = np.vstack(V)
    faces = np.array(F, dtype=int)
    seg_face = np.array(SEG, dtype=int)
    raio_v = np.array(RV, dtype=float)
    return Malha(vertices, faces, np.vstack(N), normais_das_faces(vertices, faces),
                 seg_face, raio_v, raio_v[faces[:, 0]], n)


# ---------------------------------------------------------------------------
# Verificacao automatica
# ---------------------------------------------------------------------------

def verificar_malha(malha):
    """
    Confere, vaso a vaso:
      1. orientacao: a normal de cada triangulo aponta para FORA do cilindro
         (produto escalar com o vetor do centro do vaso ao centroide > 0);
      2. malha FECHADA: toda aresta e compartilhada por exatamente 2 triangulos;
      3. as normais por vertice sao unitarias.
    Devolve (num_vasos, num_triangulos).
    """
    tri = malha.vertices[malha.faces]
    centroides = tri.mean(axis=1)
    vasos = np.unique(malha.segmento_face)
    for s in vasos:
        idx = np.nonzero(malha.segmento_face == s)[0]
        # centro do cilindro (convexo): ponto medio dos centros das duas tampas,
        # que sao o 1o vertice dos triangulos de tampa (3o e 4o triangulos do vaso)
        centro = 0.5 * (malha.vertices[malha.faces[idx[2]][0]]
                        + malha.vertices[malha.faces[idx[3]][0]])
        saida = np.einsum("ij,ij->i", malha.normais_faces[idx], centroides[idx] - centro)
        assert (saida > 0).all(), f"vaso {s}: triangulo com normal para dentro"

        arestas = {}
        for f in malha.faces[idx]:
            for p, q in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
                chave = tuple(sorted((tuple(np.round(malha.vertices[p], 12)),
                                      tuple(np.round(malha.vertices[q], 12)))))
                arestas[chave] = arestas.get(chave, 0) + 1
        assert set(arestas.values()) == {2}, f"vaso {s}: malha aberta"
    comp = np.linalg.norm(malha.normais_vertices, axis=1)
    assert np.allclose(comp, 1.0), "normais por vertice nao unitarias"
    return len(vasos), len(malha.faces)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arquivo", help="arquivo .vtk")
    ap.add_argument("--lados", type=int, default=12, help="lados de cada cilindro")
    ap.add_argument("--espessura", type=float, default=0.015,
                    help="raio do vaso mais grosso, como fracao do tamanho do modelo")
    a = ap.parse_args()

    pontos, segmentos, raios = carregar_modelo(a.arquivo)
    resumo(pontos, segmentos, raios)
    malha = criar_malha_tubos(pontos, segmentos, raios, a.lados, a.espessura)
    nv, nt = verificar_malha(malha)
    print(f"Malha: {len(malha.vertices)} vertices, {nt} triangulos "
          f"({4 * a.lados} por vaso, {nv} vasos).")
    print("Verificacao: todas as normais apontam para fora e a malha de cada vaso "
          "e fechada (toda aresta em 2 triangulos).")
