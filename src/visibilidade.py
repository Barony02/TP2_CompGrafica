"""
visibilidade.py

Modulo 2 do TP2: remocao de superficies escondidas, com um rasterizador de
SOFTWARE escrito pelo grupo (so NumPy; o Matplotlib apenas mostra as imagens).
Ele usa a malha de cilindros do Modulo 1 (malha.py) e a camera de camera.py.

Tecnicas implementadas:
  1. Back-Face Culling: descarta o triangulo se  N . V <= 0, onde N e a normal
     (para fora) e V o vetor do triangulo ao observador.
       - ortografica: V = -frente (constante); perspectiva: V = olho - centroide.
  2. Z-Buffer: guarda, por pixel, a menor profundidade (z_ndc) ja desenhada e
     so escreve o fragmento se  z < zbuffer[pixel]. O z e interpolado com as
     coordenadas baricentricas (z_ndc e linear no espaco da tela, mesmo em perspectiva).
  3. Painter's Algorithm: sem Z-buffer, ordena do mais longe para o mais perto e
     desenha nessa ordem (o que esta perto sobrescreve o que esta longe).
       - por triangulo (cada triangulo e ordenado) ou por objeto (cada vaso inteiro).

O sombreamento aqui e so uma "lanterna" (brilho = 0,35 + 0,65 max(N.V, 0)) para
dar relevo e mostrar as faces traseiras; a iluminacao de verdade e o Modulo 3.

Uso:
    python visibilidade.py ../data/arvore.vtk
    python visibilidade.py ../data/arvore.vtk --vista xz --ortografica --res 600
Gera em ../figures: visibilidade_comparacao.png, zbuffer_profundidade.png,
painter_ciclico.png e bfc_criterio.png.
"""

import argparse
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np

from camera import VISTAS, camera_para_modelo, Camera
from malha import Malha, criar_malha_tubos, normais_das_faces, verificar_malha
from util import caminho_figura, carregar_modelo, resumo

FUNDO = np.array([1.0, 1.0, 1.0])


# ---------------------------------------------------------------------------
# Rasterizador
# ---------------------------------------------------------------------------

@dataclass
class Resultado:
    imagem: np.ndarray          # (H, W, 3)
    zbuffer: np.ndarray         # (H, W) menor z_ndc desenhado (inf = vazio); so com zbuffer=True
    n_triangulos: int           # triangulos da malha
    n_descartados: int          # descartados pelo Back-Face Culling
    n_rasterizados: int         # triangulos que chegaram ao rasterizador


def cores_por_raio(malha):
    r = malha.raio_faces
    t = (r - r.min()) / (r.max() - r.min()) if r.max() > r.min() else np.zeros_like(r)
    return plt.get_cmap("viridis")(t)[:, :3]


def renderizar(malha, camera, largura=480, altura=480, zbuffer=True, bfc=False,
               painter=None, cores_faces=None):
    """
    Rasteriza a malha.
      zbuffer : usa o teste de profundidade (se False, o ultimo triangulo desenhado vence);
      bfc     : descarta triangulos com N . V <= 0 antes de rasterizar;
      painter : None (ordem dos indices), "triangulo" ou "objeto": ordena do mais
                longe para o mais perto pela profundidade do centroide.
    """
    x, y, z = camera.projetar(malha.vertices, largura, altura)
    tri = malha.faces
    centroides = malha.vertices[tri].mean(axis=1)

    ndotv = np.einsum("ij,ij->i", malha.normais_faces, camera.direcao_para_camera(centroides))
    manter = ndotv > 0 if bfc else np.ones(len(tri), dtype=bool)
    ordem = np.nonzero(manter)[0]

    if painter is not None:
        prof = camera.profundidade_visao(centroides)
        if painter == "objeto":
            soma = np.bincount(malha.segmento_face, weights=prof)
            cont = np.bincount(malha.segmento_face)
            chave = (soma / np.maximum(cont, 1))[malha.segmento_face]
        else:
            chave = prof
        ordem = ordem[np.argsort(-chave[ordem], kind="stable")]     # mais longe primeiro

    base = cores_por_raio(malha) if cores_faces is None else cores_faces
    cor = base * (0.35 + 0.65 * np.clip(ndotv, 0, 1))[:, None]

    imagem = np.tile(FUNDO, (altura, largura, 1))
    zbuf = np.full((altura, largura), np.inf)

    for f in ordem:
        i0, i1, i2 = tri[f]
        x0, y0, x1, y1, x2, y2 = x[i0], y[i0], x[i1], y[i1], x[i2], y[i2]
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area) < 1e-12:
            continue                                   # triangulo degenerado na tela
        xa = max(int(np.floor(min(x0, x1, x2))), 0)
        xb = min(int(np.ceil(max(x0, x1, x2))), largura - 1)
        ya = max(int(np.floor(min(y0, y1, y2))), 0)
        yb = min(int(np.ceil(max(y0, y1, y2))), altura - 1)
        if xa > xb or ya > yb:
            continue
        px, py = np.meshgrid(np.arange(xa, xb + 1) + 0.5, np.arange(ya, yb + 1) + 0.5)
        # coordenadas baricentricas pela area (funcao de aresta); o sinal de 'area'
        # cobre triangulos nos dois sentidos
        w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) / area
        w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) / area
        w2 = 1.0 - w0 - w1
        dentro = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        zi = w0 * z[i0] + w1 * z[i1] + w2 * z[i2]
        if zbuffer:
            dentro &= zi < zbuf[ya:yb + 1, xa:xb + 1]
            zbuf[ya:yb + 1, xa:xb + 1][dentro] = zi[dentro]
        imagem[ya:yb + 1, xa:xb + 1][dentro] = cor[f]

    return Resultado(imagem, zbuf, len(tri), len(tri) - int(manter.sum()), len(ordem))


def pixels_diferentes(a, b, tol=1e-9):
    return np.any(np.abs(a - b) > tol, axis=2)


# ---------------------------------------------------------------------------
# Cena de teste: tres barras em ciclo (o Painter's Algorithm nao consegue ordenar)
# ---------------------------------------------------------------------------

def cena_ciclica(ext=0.25, meia_largura=0.18):
    """
    Tres barras formando um triangulo. Cada barra e inclinada em z (perto no
    inicio, longe no fim), e o fim de uma cruza o inicio da proxima:
    B1 esta sobre B0, B2 sobre B1 e B0 sobre B2 -> nao existe ordem valida.
    """
    angulos = np.radians([90, 210, 330])
    P = np.stack([np.cos(angulos), np.sin(angulos)], axis=1)
    verts, faces, seg = [], [], []
    for k in range(3):
        e = P[(k + 1) % 3] - P[k]
        d = e / np.linalg.norm(e)
        perp = np.array([-d[1], d[0]])
        S, E = P[k] - ext * d, P[(k + 1) % 3] + ext * d
        zS, zE = 0.6 + 0.03 * k, -0.6 + 0.03 * k      # pequeno deslocamento: sem empates
        quad = np.array([[*(S + meia_largura * perp), zS], [*(S - meia_largura * perp), zS],
                         [*(E - meia_largura * perp), zE], [*(E + meia_largura * perp), zE]])
        b = len(verts)
        verts += list(quad)
        faces += [(b, b + 1, b + 2), (b, b + 2, b + 3)]
        seg += [k, k]
    vertices, faces = np.array(verts), np.array(faces)
    n = normais_das_faces(vertices, faces)
    for i in np.nonzero(n[:, 2] < 0)[0]:               # normais para o lado da camera (+z)
        faces[i] = faces[i][::-1]
    n = normais_das_faces(vertices, faces)
    seg = np.array(seg)
    return Malha(vertices, faces, np.zeros_like(vertices), n, seg,
                 np.zeros(len(vertices)), np.zeros(len(faces)), 0)


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------

def figura_comparacao(malha, camera, caminho, res):
    """Seis combinacoes de tecnicas na mesma vista."""
    casos = [("Sem Z-buffer, sem BFC\n(ordem dos indices)", dict(zbuffer=False)),
             ("Sem Z-buffer, com BFC", dict(zbuffer=False, bfc=True)),
             ("Z-buffer, sem BFC", dict(zbuffer=True)),
             ("Z-buffer + BFC", dict(zbuffer=True, bfc=True)),
             ("Painter por triangulo\n(sem Z-buffer, sem BFC)",
              dict(zbuffer=False, painter="triangulo")),
             ("Painter por vaso + BFC\n(sem Z-buffer)",
              dict(zbuffer=False, bfc=True, painter="objeto"))]
    fig, eixos = plt.subplots(2, 3, figsize=(14, 9.5))
    refs = {}
    for ax, (titulo, kw) in zip(eixos.ravel(), casos):
        r = renderizar(malha, camera, res, res, **kw)
        refs[titulo] = r
        ax.imshow(r.imagem, interpolation="nearest")
        ax.set_title(f"{titulo}\n{r.n_rasterizados} de {r.n_triangulos} triangulos rasterizados",
                     fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def figura_zbuffer(malha, camera, caminho, res):
    """Imagem com Z-buffer, conteudo do Z-buffer e diferenca para a imagem sem teste de profundidade."""
    com = renderizar(malha, camera, res, res, zbuffer=True)
    sem = renderizar(malha, camera, res, res, zbuffer=False)
    dif = pixels_diferentes(com.imagem, sem.imagem)

    z = com.zbuffer.copy()
    vazio = ~np.isfinite(z)
    zn = np.full(z.shape, np.nan)
    zn[~vazio] = (z[~vazio] - z[~vazio].min()) / max(np.ptp(z[~vazio]), 1e-12)

    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(16, 5.4))
    a1.imshow(com.imagem, interpolation="nearest")
    a1.set_title("Com Z-buffer")
    img = a2.imshow(zn, cmap="gray_r", interpolation="nearest")
    a2.set_title("Conteudo do Z-buffer (claro = perto, escuro = longe)")
    fig.colorbar(img, ax=a2, shrink=0.75, label="profundidade normalizada")
    base = 0.85 * np.ones_like(com.imagem)
    base[dif] = (0.85, 0.1, 0.1)
    a3.imshow(base, interpolation="nearest")
    a3.set_title(f"Pixels diferentes sem Z-buffer: {int(dif.sum())} "
                 f"({100 * dif.mean():.1f}% da imagem)")
    for ax in (a1, a2, a3):
        ax.axis("off")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    return int(dif.sum())


def figura_painter(caminho, res=420):
    """O Painter's Algorithm falha na cena ciclica; o Z-buffer acerta."""
    malha = cena_ciclica()
    cam = camera_para_modelo(malha.vertices, "xy", ortografica=True)
    cores = np.repeat(np.array([[0.85, 0.2, 0.2], [0.2, 0.65, 0.25], [0.2, 0.35, 0.85]]), 2, axis=0)
    painter = renderizar(malha, cam, res, res, zbuffer=False, painter="objeto", cores_faces=cores)
    zbuf = renderizar(malha, cam, res, res, zbuffer=True, cores_faces=cores)
    dif = pixels_diferentes(painter.imagem, zbuf.imagem)

    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 5.2))
    a1.imshow(painter.imagem, interpolation="nearest")
    a1.set_title("Painter (ordenado por barra): erro em um canto")
    a2.imshow(zbuf.imagem, interpolation="nearest")
    a2.set_title("Z-buffer: correto nos tres cantos")
    base = 0.85 * np.ones_like(painter.imagem)
    base[dif] = (0.85, 0.1, 0.1)
    a3.imshow(base, interpolation="nearest")
    a3.set_title(f"Pixels diferentes: {int(dif.sum())}")
    for ax in (a1, a2, a3):
        ax.axis("off")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    return int(dif.sum())


def figura_bfc_criterio(caminho, n=12):
    """Criterio N . V na secao reta de um cilindro, com observador ortografico e em perspectiva."""
    theta = 2 * np.pi * (np.arange(n) + 0.5) / n
    ang = 2 * np.pi * np.arange(n + 1) / n
    normais = np.stack([np.cos(theta), np.sin(theta)], axis=1)       # normal de cada face
    centros = normais * np.cos(np.pi / n)                            # centro de cada face

    fig, eixos = plt.subplots(1, 2, figsize=(12, 6))
    for ax, tit, persp in ((eixos[0], "Projecao ortografica: V constante", False),
                           (eixos[1], "Perspectiva: V = olho - centro da face", True)):
        olho = np.array([1.8, 2.6])
        for k in range(n):
            if persp:
                v = olho - centros[k]
                v /= np.linalg.norm(v)
            else:
                v = np.array([0.5, 0.8]) / np.linalg.norm([0.5, 0.8])
            nv = float(normais[k] @ v)
            cor = "tab:green" if nv > 0 else "tab:red"
            a, b = ang[k], ang[k + 1]
            ax.plot([np.cos(a), np.cos(b)], [np.sin(a), np.sin(b)], color=cor, linewidth=5)
            ax.annotate("", xy=centros[k] + 0.35 * normais[k], xytext=centros[k],
                        arrowprops=dict(arrowstyle="->", color="k"))
            ax.annotate("", xy=centros[k] + 0.35 * v, xytext=centros[k],
                        arrowprops=dict(arrowstyle="->", color="tab:orange", linestyle="--"))
            ax.text(*(centros[k] * 1.38), f"{nv:+.2f}", ha="center", va="center", fontsize=8)
        if persp:
            ax.plot(*olho, "k*", markersize=14)
            ax.text(olho[0] + 0.05, olho[1] + 0.1, "observador")
        else:
            ax.annotate("", xy=(0.95, 1.9), xytext=(0.5, 1.15),
                        arrowprops=dict(arrowstyle="->", color="tab:orange", lw=2))
            ax.text(1.0, 1.95, "V (ate o observador)", color="tab:orange")
        ax.set_xlim(-2, 2.6)
        ax.set_ylim(-2, 3)
        ax.set_aspect("equal")
        ax.set_title(tit)
        ax.axis("off")
    eixos[0].plot([], [], color="tab:green", linewidth=5, label="N . V > 0: face frontal (desenhada)")
    eixos[0].plot([], [], color="tab:red", linewidth=5, label="N . V <= 0: face traseira (descartada)")
    eixos[0].plot([], [], color="k", label="N (normal)")
    eixos[0].plot([], [], color="tab:orange", linestyle="--", label="V")
    h, l = eixos[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=9)
    fig.suptitle("Back-Face Culling na secao reta de um cilindro (numero = N . V)")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Verificacao automatica
# ---------------------------------------------------------------------------

def verificar_visibilidade(malha, camera, res):
    """
    - BFC descarta cerca de metade dos triangulos de solidos fechados;
    - com Z-buffer, o BFC nao muda a imagem (so evita trabalho) -> compara pixels;
    - o Z-buffer nao depende da ordem de desenho (embaralhando os triangulos).
    """
    com = renderizar(malha, camera, res, res, zbuffer=True)
    com_bfc = renderizar(malha, camera, res, res, zbuffer=True, bfc=True)
    frac_desc = com_bfc.n_descartados / com_bfc.n_triangulos
    dif_bfc = int(pixels_diferentes(com.imagem, com_bfc.imagem).sum())

    rng = np.random.default_rng(0)
    perm = rng.permutation(len(malha.faces))
    emb = Malha(malha.vertices, malha.faces[perm], malha.normais_vertices,
                malha.normais_faces[perm], malha.segmento_face[perm], malha.raio_vertices,
                malha.raio_faces[perm], malha.n_lados)
    r_emb = renderizar(emb, camera, res, res, zbuffer=True)
    ok_z = np.array_equal(np.isfinite(com.zbuffer), np.isfinite(r_emb.zbuffer)) and \
        np.allclose(com.zbuffer[np.isfinite(com.zbuffer)], r_emb.zbuffer[np.isfinite(r_emb.zbuffer)])
    assert ok_z, "o Z-buffer depende da ordem de desenho"
    return frac_desc, dif_bfc, int(np.isfinite(com.zbuffer).sum())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arquivo", help="arquivo .vtk")
    ap.add_argument("--vista", choices=list(VISTAS), default="isometrica")
    ap.add_argument("--ortografica", action="store_true", help="projecao ortografica (padrao: perspectiva)")
    ap.add_argument("--res", type=int, default=480, help="lado da imagem, em pixels")
    ap.add_argument("--lados", type=int, default=12, help="lados de cada cilindro")
    ap.add_argument("--espessura", type=float, default=0.03,
                    help="raio do vaso mais grosso, como fracao do tamanho do modelo "
                         "(maior que no visualizador, para os efeitos aparecerem)")
    a = ap.parse_args()

    pontos, segmentos, raios = carregar_modelo(a.arquivo)
    resumo(pontos, segmentos, raios)
    malha = criar_malha_tubos(pontos, segmentos, raios, a.lados, a.espessura)
    nv, nt = verificar_malha(malha)
    print(f"Malha fechada e orientada: {nt} triangulos em {nv} vasos.\n")

    camera = camera_para_modelo(malha.vertices, a.vista, a.ortografica)
    proj = "ortografica" if a.ortografica else "perspectiva"
    print(f"Vista {a.vista}, projecao {proj}, imagem {a.res}x{a.res}")

    frac, dif_bfc, pix = verificar_visibilidade(malha, camera, a.res)
    print(f"  BFC descartou {100 * frac:.1f}% dos triangulos")
    print(f"  Pixels que mudam ao ligar o BFC com Z-buffer: {dif_bfc} de {pix} pintados")
    print("  Z-buffer independe da ordem de desenho (conferido embaralhando os triangulos)\n")

    figura_comparacao(malha, camera, caminho_figura("visibilidade_comparacao.png"), a.res)
    n_dif = figura_zbuffer(malha, camera, caminho_figura("zbuffer_profundidade.png"), a.res)
    print(f"Sem Z-buffer, {n_dif} pixels ficam diferentes da imagem correta.")
    n_pin = figura_painter(caminho_figura("painter_ciclico.png"))
    print(f"Cena ciclica: o Painter erra {n_pin} pixels; o Z-buffer acerta todos.")
    figura_bfc_criterio(caminho_figura("bfc_criterio.png"))
    print("Figuras salvas em ../figures")
