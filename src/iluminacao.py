"""
iluminacao.py

Modulo 3 do TP2: fontes de luz e sombreamento, escritos pelo grupo (so NumPy; o
Matplotlib apenas mostra as imagens). Usa a malha de cilindros (malha.py) e a
camera (camera.py).

MODELO DE ILUMINACAO (reflexao de Phong), por ponto P com normal N:

    I = ka*C  +  kd*C * Il * max(N.L, 0)  +  ks * Il * max(R.V, 0)^n * [N.L > 0]
        ambiente      difusa (Lambert)        especular (Phong)

  C = cor do material (viridis pelo raio do vaso), Il = intensidade (e cor) da luz,
  L = direcao ate a luz, V = direcao ate o observador, R = 2 (N.L) N - L,
  n = brilho. Com blinn=True usa max(N.H, 0)^n, H = (L + V)/|L + V| (Blinn-Phong).
  Fonte de luz: PONTUAL (L = posicao - P, muda de ponto para ponto) ou
  DIRECIONAL (L constante).

MODELOS DE SOMBREAMENTO (onde a formula acima e calculada):
  Flat    : uma vez por TRIANGULO (normal da face, no centroide)  -> aspecto facetado;
  Gouraud : uma vez por VERTICE (normal do vertice); a COR e interpolada nos pixels;
  Phong   : por PIXEL; a NORMAL e a posicao sao interpoladas e a formula e calculada
            em cada pixel.
  A interpolacao e perspective-correct (pesos baricentricos divididos pela profundidade
  de cada vertice); na projecao ortografica ela e exata.

Para comparar os tres com a MESMA visibilidade, a rasterizacao e feita uma vez
(buffer de visibilidade: triangulo e pesos de cada pixel, com Z-buffer e Back-Face
Culling) e depois cada modelo "sombreia" esse buffer.

Uso:
    python iluminacao.py ../data/arvore.vtk
    python iluminacao.py ../data/arvore.vtk --luz direcional --brilho 80 --ortografica
Gera em ../figures: sombreamento_comparacao.png, iluminacao_componentes.png e
iluminacao_luz.png.
"""

import argparse
import time
from dataclasses import dataclass, field, replace

import matplotlib.pyplot as plt
import numpy as np

from camera import VISTAS, Camera, camera_para_modelo, normalizar
from malha import Malha, criar_malha_tubos, normais_das_faces, verificar_malha
from util import caminho_figura, carregar_modelo, resumo

FUNDO = np.array([1.0, 1.0, 1.0])
COMPONENTES = ("ambiente", "difusa", "especular")


# ---------------------------------------------------------------------------
# Luz e material
# ---------------------------------------------------------------------------

@dataclass
class Luz:
    tipo: str = "pontual"                                   # "pontual" ou "direcional"
    posicao: np.ndarray = field(default_factory=lambda: np.zeros(3))   # pontual
    direcao: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, -1.0]))
    intensidade: float = 1.0                                # direcional: sentido em que a luz VIAJA
    cor: tuple = (1.0, 1.0, 1.0)

    def direcao_para_luz(self, pontos):
        """L: vetor unitario de cada ponto ate a luz."""
        if self.tipo == "direcional":
            return np.tile(-normalizar(self.direcao), (len(pontos), 1))
        v = self.posicao - pontos
        return v / np.linalg.norm(v, axis=1, keepdims=True)


@dataclass
class Material:
    ka: float = 0.20          # coeficiente ambiente
    kd: float = 0.70          # difuso
    ks: float = 0.50          # especular
    brilho: float = 40.0      # expoente n do termo especular
    blinn: bool = False       # True: Blinn-Phong (N.H) em vez de Phong (R.V)


def luz_padrao(camera, vertices, tipo="pontual", intensidade=1.0, azimute=35.0, elevacao=35.0):
    """
    Luz posicionada em relacao a camera: 'azimute' graus para a direita e 'elevacao'
    graus para cima, do lado do observador (assim ela ilumina o que se ve).
    """
    centro = 0.5 * (vertices.min(axis=0) + vertices.max(axis=0))
    raio = float(np.linalg.norm(vertices - centro, axis=1).max())
    f = camera.frente
    s = normalizar(np.cross(f, camera.cima))
    u = np.cross(s, f)
    az, el = np.radians(azimute), np.radians(elevacao)
    para_luz = np.cos(el) * np.sin(az) * s + np.sin(el) * u - np.cos(el) * np.cos(az) * f
    return Luz(tipo=tipo, posicao=centro + 2.2 * raio * para_luz, direcao=-para_luz,
               intensidade=intensidade)


def refletir(pontos, normais, base, camera, luz, material):
    """
    Modelo de Phong em lote. pontos/normais/base: (n, 3).
    Devolve as tres parcelas (ambiente, difusa, especular), cada uma (n, 3), sem limitar a [0, 1].
    """
    N = normais / np.linalg.norm(normais, axis=1, keepdims=True)
    L = luz.direcao_para_luz(pontos)
    V = camera.direcao_para_camera(pontos)
    ndl = np.einsum("ij,ij->i", N, L)
    cor_luz = np.array(luz.cor) * luz.intensidade

    ambiente = material.ka * base
    difusa = material.kd * base * cor_luz * np.clip(ndl, 0, None)[:, None]

    if material.blinn:
        H = L + V
        H /= np.linalg.norm(H, axis=1, keepdims=True)
        cos_esp = np.einsum("ij,ij->i", N, H)
    else:
        R = 2 * ndl[:, None] * N - L
        cos_esp = np.einsum("ij,ij->i", R, V)
    esp = np.where(ndl > 0, np.clip(cos_esp, 0, None) ** material.brilho, 0.0)
    especular = material.ks * cor_luz * esp[:, None]
    return ambiente, difusa, especular


def somar(parcelas, componentes):
    """Soma as parcelas escolhidas e limita a [0, 1]."""
    total = sum(p for nome, p in zip(COMPONENTES, parcelas) if nome in componentes)
    return np.clip(total, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Buffer de visibilidade (Z-buffer + BFC), com pesos perspective-correct
# ---------------------------------------------------------------------------

@dataclass
class Visibilidade:
    tri_id: np.ndarray        # (H, W) triangulo visivel em cada pixel (-1 = fundo)
    bary: np.ndarray          # (H, W, 3) pesos baricentricos perspective-correct
    zbuffer: np.ndarray       # (H, W)


def buffer_visibilidade(malha, camera, largura, altura, bfc=True):
    """
    Rasteriza todos os triangulos (mesmo algoritmo do Modulo 2: funcoes de aresta,
    Z-buffer, Back-Face Culling) guardando, por pixel, o triangulo e os pesos.
    """
    x, y, z = camera.projetar(malha.vertices, largura, altura)
    d = np.ones(len(x)) if camera.ortografica else camera.profundidade_visao(malha.vertices)
    tri = malha.faces
    centroides = malha.vertices[tri].mean(axis=1)
    ndotv = np.einsum("ij,ij->i", malha.normais_faces, camera.direcao_para_camera(centroides))
    manter = ndotv > 0 if bfc else np.ones(len(tri), dtype=bool)

    tri_id = np.full((altura, largura), -1, dtype=int)
    bary = np.zeros((altura, largura, 3))
    zbuf = np.full((altura, largura), np.inf)

    for f in np.nonzero(manter)[0]:
        i0, i1, i2 = tri[f]
        x0, y0, x1, y1, x2, y2 = x[i0], y[i0], x[i1], y[i1], x[i2], y[i2]
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area) < 1e-12:
            continue
        xa = max(int(np.floor(min(x0, x1, x2))), 0)
        xb = min(int(np.ceil(max(x0, x1, x2))), largura - 1)
        ya = max(int(np.floor(min(y0, y1, y2))), 0)
        yb = min(int(np.ceil(max(y0, y1, y2))), altura - 1)
        if xa > xb or ya > yb:
            continue
        px, py = np.meshgrid(np.arange(xa, xb + 1) + 0.5, np.arange(ya, yb + 1) + 0.5)
        w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) / area      # pesos na TELA
        w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) / area
        w2 = 1.0 - w0 - w1
        zi = w0 * z[i0] + w1 * z[i1] + w2 * z[i2]            # z_ndc e linear na tela
        zsub = zbuf[ya:yb + 1, xa:xb + 1]
        ok = (w0 >= 0) & (w1 >= 0) & (w2 >= 0) & (zi < zsub)
        if not ok.any():
            continue
        zsub[ok] = zi[ok]
        tri_id[ya:yb + 1, xa:xb + 1][ok] = f
        q0, q1, q2 = w0 / d[i0], w1 / d[i1], w2 / d[i2]       # perspective-correct
        s = q0 + q1 + q2
        bary[ya:yb + 1, xa:xb + 1][ok] = np.stack([q0 / s, q1 / s, q2 / s], axis=-1)[ok]
    return Visibilidade(tri_id, bary, zbuf)


# ---------------------------------------------------------------------------
# Sombreamento: Flat, Gouraud, Phong
# ---------------------------------------------------------------------------

def cores_base(malha):
    """Cor do material por vertice: mapa viridis pelo raio do vaso."""
    r = malha.raio_vertices
    t = (r - r.min()) / (r.max() - r.min()) if r.max() > r.min() else np.zeros_like(r)
    return plt.get_cmap("viridis")(t)[:, :3]


def sombrear(malha, camera, vis, luz, material, modo="phong", componentes=COMPONENTES,
             base_vertices=None):
    """Aplica o modelo de sombreamento ao buffer de visibilidade. Devolve imagem (H, W, 3)."""
    imagem = np.tile(FUNDO, vis.tri_id.shape + (1,))
    mascara = vis.tri_id >= 0
    f = vis.tri_id[mascara]
    b = vis.bary[mascara]
    tri = malha.faces
    base_v = cores_base(malha) if base_vertices is None else base_vertices

    if modo == "flat":
        # uma cor por triangulo: normal da face, calculada no centroide
        cent = malha.vertices[tri].mean(axis=1)
        parcelas = refletir(cent, malha.normais_faces, base_v[tri[:, 0]], camera, luz, material)
        cor = somar(parcelas, componentes)[f]
    elif modo == "gouraud":
        # uma cor por vertice (normal do vertice); a cor e interpolada nos pixels
        parcelas = refletir(malha.vertices, malha.normais_vertices, base_v, camera, luz, material)
        cv = somar(parcelas, componentes)
        cor = np.einsum("nk,nkc->nc", b, cv[tri[f]])
    elif modo == "phong":
        # por pixel: interpola posicao, normal e cor do material; calcula a formula em cada pixel
        P = np.einsum("nk,nkc->nc", b, malha.vertices[tri[f]])
        N = np.einsum("nk,nkc->nc", b, malha.normais_vertices[tri[f]])
        C = np.einsum("nk,nkc->nc", b, base_v[tri[f]])
        cor = somar(refletir(P, N, C, camera, luz, material), componentes)
    else:
        raise ValueError(f"modo de sombreamento desconhecido: {modo}")
    imagem[mascara] = np.clip(cor, 0.0, 1.0)
    return imagem


def luminancia(img):
    return img @ np.array([0.2126, 0.7152, 0.0722])


# ---------------------------------------------------------------------------
# Verificacao automatica
# ---------------------------------------------------------------------------

def testar_modelo_de_reflexao():
    """Casos em que o resultado da formula e conhecido."""
    cam = Camera(olho=np.array([0.0, 0.0, 5.0]), alvo=np.zeros(3), cima=np.array([0.0, 1.0, 0.0]),
                 ortografica=True)
    P = np.zeros((1, 3))
    base = np.array([[0.5, 0.25, 1.0]])
    mat = Material(ka=0.2, kd=0.7, ks=0.5, brilho=10)

    # 1) N = L: difusa maxima (kd*C*I); ambiente sempre ka*C
    luz = Luz("direcional", direcao=np.array([0.0, 0.0, -1.0]), intensidade=0.8)
    amb, dif, esp = refletir(P, np.array([[0.0, 0.0, 1.0]]), base, cam, luz, mat)
    assert np.allclose(amb, 0.2 * base) and np.allclose(dif, 0.7 * base * 0.8)
    assert np.allclose(esp, 0.5 * 0.8), "N = L = V: reflexo especular maximo"

    # 2) luz por tras da superficie: so ambiente
    luz = Luz("direcional", direcao=np.array([0.0, 0.0, 1.0]))
    amb, dif, esp = refletir(P, np.array([[0.0, 0.0, 1.0]]), base, cam, luz, mat)
    assert np.allclose(dif, 0) and np.allclose(esp, 0) and np.allclose(amb, 0.2 * base)

    # 3) espelho perfeito: L e V simetricos em relacao a N -> R = V -> especular = ks*I
    ang = np.radians(30)
    cam2 = Camera(olho=np.array([-np.sin(ang), 0.0, np.cos(ang)]) * 5, alvo=np.zeros(3),
                  cima=np.array([0.0, 1.0, 0.0]), ortografica=True)
    luz = Luz("direcional", direcao=-np.array([np.sin(ang), 0.0, np.cos(ang)]))
    _, _, esp = refletir(P, np.array([[0.0, 0.0, 1.0]]), base, cam2, luz, mat)
    assert np.allclose(esp, 0.5), "R = V deve dar ks * I"
    mat_b = Material(0.2, 0.7, 0.5, 10, blinn=True)
    _, _, esp_b = refletir(P, np.array([[0.0, 0.0, 1.0]]), base, cam2, luz, mat_b)
    assert np.allclose(esp_b, 0.5), "Blinn-Phong: H = N neste caso"

    # 4) luz pontual: L aponta do ponto para a posicao da luz
    luz = Luz("pontual", posicao=np.array([3.0, 0.0, 4.0]))
    assert np.allclose(luz.direcao_para_luz(P)[0], [0.6, 0.0, 0.8])
    return 4


def _plano_inclinado():
    """Quadrado de 2 triangulos, inclinado em relacao a camera, normal constante."""
    v = np.array([[-1, -1, 0.5], [1, -1, -0.5], [1, 1, -0.5], [-1, 1, 0.5]], dtype=float)
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    n = normais_das_faces(v, faces)
    nv = np.tile(n[0], (4, 1))
    seg = np.zeros(2, dtype=int)
    return Malha(v, faces, nv, n, seg, np.full(4, 0.5), np.full(2, 0.5), 0)


def testar_sombreamento():
    """
    1) Plano com luz direcional e camera ortografica: normal e L constantes, entao
       Flat, Gouraud e Phong dao a MESMA imagem.
    2) Em perspectiva, a posicao interpolada num pixel (pesos perspective-correct) coincide
       com a intersecao do raio do pixel com o plano.
    3) Plano com luz pontual proxima: Phong (por pixel) difere de Gouraud (por vertice).
    """
    malha = _plano_inclinado()
    res = 120
    base = np.tile([0.3, 0.6, 0.9], (4, 1))
    cam_o = camera_para_modelo(malha.vertices, "xy", ortografica=True)
    luz_d = Luz("direcional", direcao=np.array([-0.4, -0.3, -1.0]))
    mat = Material()
    vis = buffer_visibilidade(malha, cam_o, res, res, bfc=True)
    imgs = {m: sombrear(malha, cam_o, vis, luz_d, mat, m, base_vertices=base)
            for m in ("flat", "gouraud", "phong")}
    assert np.abs(imgs["flat"] - imgs["phong"]).max() < 1e-9, "flat != phong em plano/direcional"
    assert np.abs(imgs["gouraud"] - imgs["phong"]).max() < 1e-9, "gouraud != phong em plano/direcional"

    cam_p = camera_para_modelo(malha.vertices, "xy", ortografica=False, fov=60)
    cam_p.olho = cam_p.olho + np.array([0.6, 0.0, 0.0])      # visao oblicua: perspectiva faz diferenca
    vis_p = buffer_visibilidade(malha, cam_p, res, res, bfc=False)
    ys, xs = np.nonzero(vis_p.tri_id >= 0)
    rng = np.random.default_rng(0)
    erro = 0.0
    for k in rng.choice(len(xs), size=min(300, len(xs)), replace=False):
        i, j = ys[k], xs[k]
        f = vis_p.tri_id[i, j]
        P = vis_p.bary[i, j] @ malha.vertices[malha.faces[f]]
        O, D = cam_p.raio_do_pixel(j + 0.5, i + 0.5, res, res)
        n, p0 = malha.normais_faces[f], malha.vertices[malha.faces[f][0]]
        t = ((p0 - O) @ n) / (D @ n)
        erro = max(erro, np.linalg.norm(P - (O + t * D)))
    assert erro < 1e-6, f"interpolacao perspective-correct fora do esperado: {erro}"

    luz_p = Luz("pontual", posicao=np.array([0.3, 0.2, 0.6]))
    mat_e = Material(brilho=20, ks=0.8)
    vis_o = buffer_visibilidade(malha, cam_o, res, res, bfc=True)
    g = sombrear(malha, cam_o, vis_o, luz_p, mat_e, "gouraud", base_vertices=base)
    p = sombrear(malha, cam_o, vis_o, luz_p, mat_e, "phong", base_vertices=base)
    assert np.abs(g - p).max() > 0.02, "com luz pontual, Phong deveria diferir de Gouraud"
    return erro


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------

def recorte_em_torno(img_lum, mascara, meia=34):
    """Janela centrada no pixel mais brilhante (onde esta o reflexo especular)."""
    lum = np.where(mascara, img_lum, -1)
    i, j = np.unravel_index(np.argmax(lum), lum.shape)
    h, w = img_lum.shape
    i0, j0 = int(np.clip(i - meia, 0, h - 2 * meia)), int(np.clip(j - meia, 0, w - 2 * meia))
    return i0, i0 + 2 * meia, j0, j0 + 2 * meia


def figura_comparacao(malha, camera, vis, luz, material, caminho):
    """Flat, Gouraud e Phong na mesma cena; linha de baixo: ampliacao do reflexo especular."""
    modos = [("flat", "Flat"), ("gouraud", "Gouraud"), ("phong", "Phong")]
    imgs, esp, tempos = {}, {}, {}
    for m, _ in modos:
        t0 = time.perf_counter()
        imgs[m] = sombrear(malha, camera, vis, luz, material, m)
        tempos[m] = time.perf_counter() - t0
        esp[m] = sombrear(malha, camera, vis, luz, material, m, ("especular",))
    mascara = vis.tri_id >= 0
    # ampliacao centrada onde o termo ESPECULAR do Phong e maximo (nao onde a cor do material e clara)
    i0, i1, j0, j1 = recorte_em_torno(luminancia(esp["phong"]), mascara)

    fig, eixos = plt.subplots(2, 3, figsize=(14, 9.6))
    for k, (m, nome) in enumerate(modos):
        eixos[0, k].imshow(imgs[m], interpolation="nearest")
        eixos[0, k].add_patch(plt.Rectangle((j0 - 0.5, i0 - 0.5), j1 - j0, i1 - i0, fill=False,
                                            edgecolor="red", linewidth=1.4))
        eixos[0, k].set_title(f"{nome}  ({tempos[m] * 1000:.0f} ms)")
        eixos[1, k].imshow(imgs[m][i0:i1, j0:j1], interpolation="nearest")
        eixos[1, k].set_title(f"{nome}: detalhe (regiao em vermelho)")
    for ax in eixos.ravel():
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)

    ref = imgs["phong"][mascara]                       # erro so nos pixels da arvore
    erros = {m: float(np.mean((imgs[m][mascara] - ref) ** 2)) for m in ("flat", "gouraud")}
    soma = {m: float(luminancia(esp[m])[mascara].sum()) for m, _ in modos}
    energia = {m: soma[m] / soma["phong"] for m in soma}   # luz especular total, relativa ao Phong
    return erros, energia, tempos


def figura_componentes(malha, camera, vis, luz, material, caminho):
    """Parcelas do modelo de Phong (sombreamento de Phong): ambiente, difusa, especular e soma."""
    casos = [("Ambiente  ka*C", ("ambiente",)), ("Difusa  kd*C*max(N.L,0)", ("difusa",)),
             ("Especular  ks*max(R.V,0)^n", ("especular",)), ("Soma (resultado final)", COMPONENTES)]
    material = replace(material, brilho=min(material.brilho, 8.0))   # reflexo mais largo, para aparecer
    fig, eixos = plt.subplots(1, 4, figsize=(18, 5.2))
    for ax, (titulo, comp) in zip(eixos, casos):
        ax.imshow(sombrear(malha, camera, vis, luz, material, "phong", comp), interpolation="nearest")
        ax.set_title(titulo)
        ax.axis("off")
    fig.suptitle(f"Parcelas do modelo de Phong (sombreamento de Phong, n = {material.brilho:g})")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def figura_luz(malha, camera, vis, material, caminho, tipo_inicial, intensidade, az, el):
    """Efeito do tipo, da intensidade e da posicao da luz (todas com sombreamento de Phong)."""
    v = malha.vertices
    casos = [("Direcional", luz_padrao(camera, v, "direcional", 1.0, az, el)),
             ("Pontual", luz_padrao(camera, v, "pontual", 1.0, az, el)),
             ("Pontual, intensidade 0,4", luz_padrao(camera, v, "pontual", 0.4, az, el)),
             ("Pontual, do lado oposto", luz_padrao(camera, v, "pontual", 1.0, -az - 40, el))]
    fig, eixos = plt.subplots(1, 4, figsize=(18, 4.9))
    for ax, (titulo, luz) in zip(eixos, casos):
        ax.imshow(sombrear(malha, camera, vis, luz, material, "phong"), interpolation="nearest")
        ax.set_title(titulo)
        ax.axis("off")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arquivo", help="arquivo .vtk")
    ap.add_argument("--vista", choices=list(VISTAS), default="isometrica")
    ap.add_argument("--ortografica", action="store_true", help="projecao ortografica (padrao: perspectiva)")
    ap.add_argument("--res", type=int, default=480, help="lado da imagem, em pixels")
    ap.add_argument("--lados", type=int, default=12, help="lados de cada cilindro")
    ap.add_argument("--espessura", type=float, default=0.03,
                    help="raio do vaso mais grosso, como fracao do tamanho do modelo")
    ap.add_argument("--luz", choices=["pontual", "direcional"], default="pontual")
    ap.add_argument("--intensidade", type=float, default=1.0)
    ap.add_argument("--azimute", type=float, default=35.0, help="graus para a direita da camera")
    ap.add_argument("--elevacao", type=float, default=35.0, help="graus acima da camera")
    ap.add_argument("--brilho", type=float, default=40.0, help="expoente especular n")
    ap.add_argument("--blinn", action="store_true", help="usa Blinn-Phong (N.H)")
    a = ap.parse_args()

    n1 = testar_modelo_de_reflexao()
    erro = testar_sombreamento()
    print(f"Testes: {n1} casos do modelo de reflexao; Flat = Gouraud = Phong em plano com luz "
          f"direcional; interpolacao perspective-correct confere com o raio (erro {erro:.1e}).\n")

    pontos, segmentos, raios = carregar_modelo(a.arquivo)
    resumo(pontos, segmentos, raios)
    malha = criar_malha_tubos(pontos, segmentos, raios, a.lados, a.espessura)
    nv, nt = verificar_malha(malha)
    camera = camera_para_modelo(malha.vertices, a.vista, a.ortografica)
    luz = luz_padrao(camera, malha.vertices, a.luz, a.intensidade, a.azimute, a.elevacao)
    material = Material(brilho=a.brilho, blinn=a.blinn)

    t0 = time.perf_counter()
    vis = buffer_visibilidade(malha, camera, a.res, a.res, bfc=True)
    print(f"Malha: {nt} triangulos. Buffer de visibilidade ({a.res}x{a.res}): "
          f"{(time.perf_counter() - t0):.2f} s")
    print(f"Luz {a.luz}, intensidade {a.intensidade}, azimute {a.azimute}, elevacao {a.elevacao}; "
          f"{'Blinn-Phong' if a.blinn else 'Phong'}, n = {a.brilho}\n")

    erros, energia, tempos = figura_comparacao(malha, camera, vis, luz, material,
                                            caminho_figura("sombreamento_comparacao.png"))
    print("Erro quadratico medio (pixels da arvore) em relacao ao sombreamento de Phong:")
    print(f"  Flat   : {erros['flat']:.5f}\n  Gouraud: {erros['gouraud']:.5f}")
    print("Luz especular total relativa ao Phong (Gouraud perde reflexos estreitos): "
          + ", ".join(f"{m} = {100 * e:.1f}%" for m, e in energia.items()))
    print("Tempo do sombreamento: " + ", ".join(f"{m} = {t * 1000:.0f} ms" for m, t in tempos.items()))

    figura_componentes(malha, camera, vis, luz, material, caminho_figura("iluminacao_componentes.png"))
    figura_luz(malha, camera, vis, material, caminho_figura("iluminacao_luz.png"),
               a.luz, a.intensidade, a.azimute, a.elevacao)
    print("Figuras salvas em ../figures")
