"""
app.py

Aplicacao interativa do TP2 (Modulos 1, 2 e 3).

- Geometria: a malha de cilindros fechados triangulada pelo grupo (malha.py);
  o PyVista/VTK apenas DESENHA os triangulos.
- Camera: interativa pelo mouse (girar, zoom, mover) e quatro vistas
  predefinidas; projecao ortografica ou perspectiva.
- Back-Face Culling: ligado/desligado com a tecla 'c' (o descarte e feito pelo
  VTK/OpenGL, usando a orientacao dos triangulos que o grupo construiu; o criterio
  N . V e demonstrado e implementado em visibilidade.py).
  O modo translucido mostra o efeito: as faces traseiras (vermelhas) somem com o BFC.
- Iluminacao: uma fonte de luz configuravel (tipo pontual/direcional, posicao em
  azimute e elevacao em torno do modelo, intensidade) e a escolha do sombreamento
  Flat ou suave (normais por vertice interpoladas, usando as normais que o grupo
  calculou em malha.py). O calculo da luz e feito pelo VTK/OpenGL; os modelos
  Flat, Gouraud e Phong, com o modelo de Phong, estao implementados em iluminacao.py.
- O Z-buffer do OpenGL fica sempre ligado aqui; a comparacao com/sem teste de
  profundidade e feita pelo rasterizador de software de visibilidade.py.

Uso:
    python app.py ../data/arvore.vtk
    python app.py ../data/arvore.vtk --modo 3 --culling --vista isometrica
    python app.py ../data/arvore.vtk --sombreamento flat --luz direcional --azimute 60
    python app.py ../data/arvore.vtk --captura vista.png     (salva em ../figures, sem janela)
"""

import argparse
import os

import numpy as np
import pyvista as pv

from camera import VISTAS
from malha import criar_malha_tubos, verificar_malha
from util import PASTA_FIGURAS, carregar_modelo, resumo

NOMES_VISTAS = list(VISTAS)          # xy, xz, yz, isometrica


def caminho_captura(nome):
    """So o nome -> ../figures/<nome>; com pasta -> usa como esta; sem extensao -> .png."""
    if not os.path.splitext(nome)[1]:
        nome += ".png"
    pasta = os.path.dirname(nome)
    if pasta == "":
        pasta = PASTA_FIGURAS
        nome = os.path.join(pasta, nome)
    os.makedirs(pasta, exist_ok=True)
    return os.path.normpath(nome)


def _vista(valor):
    if valor in NOMES_VISTAS:
        return NOMES_VISTAS.index(valor)
    if valor.isdigit() and int(valor) < len(NOMES_VISTAS):
        return int(valor)
    raise argparse.ArgumentTypeError(f"vista invalida: {valor} (use 0-3 ou {', '.join(NOMES_VISTAS)})")


class Aplicacao:
    MODOS = ["Solido (cor pelo raio)", "Solido (cor unica)", "Wireframe",
             "Translucido (frente azul, tras vermelha)"]

    def __init__(self, caminho, off_screen=False, lados=12, espessura=0.03,
                 modo=0, vista=3, ortografica=False, culling=False,
                 suave=True, luz_pontual=True, azimute=40.0, elevacao=35.0, intensidade=1.0):
        pontos, segmentos, raios = carregar_modelo(caminho)
        resumo(pontos, segmentos, raios)

        # Modulo 1: geometria 3D triangulada pelo grupo (cilindros fechados)
        self.malha = criar_malha_tubos(pontos, segmentos, raios, lados, espessura)
        verificar_malha(self.malha)
        self.raios = raios
        faces = np.column_stack([np.full(len(self.malha.faces), 3), self.malha.faces]).ravel()
        self.poly = pv.PolyData(self.malha.vertices, faces)
        self.poly.point_data["raio"] = self.malha.raio_vertices
        self._definir_normais()
        print(f"Malha: {len(self.malha.vertices)} vertices, {len(self.malha.faces)} triangulos "
              f"({4 * lados} por vaso). Fechada e orientada para fora.\n")

        self.modo, self.vista = modo, vista
        self.ortografica, self.culling = ortografica, culling
        self.ator = None
        # Modulo 3: sombreamento e fonte de luz
        self.suave, self.luz_pontual = suave, luz_pontual
        self.az, self.el, self.intensidade = azimute, elevacao, intensidade
        self.centro = 0.5 * (self.malha.vertices.min(axis=0) + self.malha.vertices.max(axis=0))
        self.raio_modelo = float(np.linalg.norm(self.malha.vertices - self.centro, axis=1).max())
        self.luz = None
        self.p = pv.Plotter(off_screen=off_screen, window_size=(1000, 800))
        self.p.set_background("white")

    # -- Desenho -------------------------------------------------------------
    def desenhar(self):
        if self.modo == 0:
            self.ator = self.p.add_mesh(
                self.poly, scalars="raio", cmap="viridis",
                clim=[self.raios.min(), self.raios.max()], name="arvore",
                scalar_bar_args={"title": "Raio", "color": "black"})
        elif self.modo == 1:
            self._sem_barra()
            self.ator = self.p.add_mesh(self.poly, color="steelblue", name="arvore")
        elif self.modo == 2:
            self._sem_barra()
            self.ator = self.p.add_mesh(self.poly, style="wireframe", color="black",
                                        name="arvore")
        else:
            self._sem_barra()
            self.ator = self.p.add_mesh(self.poly, color="steelblue", opacity=0.45,
                                        name="arvore")
        self._face_traseira()
        self.ator.GetProperty().SetBackfaceCulling(bool(self.culling))
        self._aplicar_material()
        self.atualizar_texto()

    def _sem_barra(self):
        try:
            self.p.remove_scalar_bar("Raio")
        except (StopIteration, KeyError):
            pass

    def _face_traseira(self):
        """No modo translucido, as faces traseiras ganham outra cor (vermelha)."""
        try:
            if self.modo == 3:
                from vtkmodules.vtkRenderingCore import vtkProperty
                prop = vtkProperty()
                prop.SetColor(0.85, 0.1, 0.1)
                prop.SetOpacity(0.45)
                self.ator.SetBackfaceProperty(prop)
            else:
                self.ator.SetBackfaceProperty(None)
        except Exception:
            pass                                   # versao do VTK sem essa propriedade

    # -- Modulo 3: normais, material, sombreamento e luz ---------------------------
    def _definir_normais(self):
        """Usa as normais por vertice calculadas pelo grupo (radiais na parede, +-d nas tampas)."""
        try:
            self.poly.point_data["Normals"] = self.malha.normais_vertices
            self.poly.point_data.active_normals_name = "Normals"
        except AttributeError:
            pass                                   # versao do PyVista sem 'active_normals_name'

    def _aplicar_material(self):
        """Coeficientes iguais aos do modelo de Phong de iluminacao.py e tipo de sombreamento."""
        prop = self.ator.GetProperty()
        prop.SetAmbient(0.2)
        prop.SetDiffuse(0.7)
        prop.SetSpecular(0.5)
        prop.SetSpecularPower(40)
        if self.suave:
            prop.SetInterpolationToPhong()         # normais interpoladas
        else:
            prop.SetInterpolationToFlat()          # uma normal por triangulo

    def _posicao_luz(self):
        """Posicao da luz em esfera ao redor do modelo (azimute/elevacao em graus, z para cima)."""
        az, el = np.radians(self.az), np.radians(self.el)
        d = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        return self.centro + 2.2 * self.raio_modelo * d

    def criar_luz(self):
        """Substitui as luzes padrao por uma unica fonte configuravel."""
        self.p.remove_all_lights()
        self.luz = pv.Light(light_type="scene light")
        self.p.add_light(self.luz)
        self.atualizar_luz()

    def atualizar_luz(self):
        pos = self._posicao_luz()
        self.luz.SetPosition(*pos)
        self.luz.SetFocalPoint(*self.centro)
        self.luz.SetPositional(bool(self.luz_pontual))
        self.luz.SetIntensity(float(self.intensidade))
        marcador = pv.Sphere(radius=0.05 * self.raio_modelo, center=pos)    # onde esta a luz
        self.p.add_mesh(marcador, color="gold", name="luz", reset_camera=False)
        self.atualizar_texto()
        self.p.render()

    def alternar_sombreamento(self):
        self.suave = not self.suave
        self._aplicar_material()
        self.atualizar_texto()
        self.p.render()

    def alternar_tipo_luz(self):
        self.luz_pontual = not self.luz_pontual
        self.atualizar_luz()

    def mover_luz(self, d_az, d_el):
        self.az = (self.az + d_az) % 360
        self.el = float(np.clip(self.el + d_el, -85, 85))
        self.atualizar_luz()

    def mudar_intensidade(self, delta):
        self.intensidade = float(np.clip(self.intensidade + delta, 0.1, 2.0))
        self.atualizar_luz()

    def atualizar_texto(self):
        proj = "ortografica" if self.ortografica else "perspectiva"
        bfc = "LIGADO" if self.culling else "desligado"
        self.p.add_text(f"Modo: {self.MODOS[self.modo]}\n"
                        f"Vista: {NOMES_VISTAS[self.vista]} | Projecao: {proj}\n"
                        f"Back-Face Culling: {bfc}\n"
                        f"Sombreamento: {'suave (normais interpoladas)' if self.suave else 'Flat'}\n"
                        f"Luz: {'pontual' if self.luz_pontual else 'direcional'} | "
                        f"azimute {self.az:.0f}, elevacao {self.el:.0f} | "
                        f"intensidade {self.intensidade:.1f}",
                        position="upper_left", font_size=10, color="black", name="info")

    # -- Observador ------------------------------------------------------------
    def aplicar_vista(self):
        v = NOMES_VISTAS[self.vista]
        {"xy": self.p.view_xy, "xz": self.p.view_xz, "yz": self.p.view_yz,
         "isometrica": self.p.view_isometric}[v]()
        self.atualizar_texto()
        self.p.render()

    def proxima_vista(self):
        self.vista = (self.vista + 1) % len(NOMES_VISTAS)
        self.aplicar_vista()

    def alternar_projecao(self):
        self.ortografica = not self.ortografica
        self._projecao()
        self.atualizar_texto()
        self.p.render()

    def _projecao(self):
        if self.ortografica:
            self.p.enable_parallel_projection()
        else:
            self.p.disable_parallel_projection()

    # -- Modulo 2: Back-Face Culling --------------------------------------------
    def alternar_culling(self):
        self.culling = not self.culling
        self.ator.GetProperty().SetBackfaceCulling(bool(self.culling))
        self.atualizar_texto()
        self.p.render()

    def proximo_modo(self):
        self.modo = (self.modo + 1) % len(self.MODOS)
        self.desenhar()
        self.p.render()

    # -- Execucao ----------------------------------------------------------------
    def preparar(self):
        self.desenhar()
        self.criar_luz()
        self._projecao()
        self.aplicar_vista()

    def executar(self):
        self.preparar()
        ev = self.p.add_key_event            # evitamos letras que o VTK ja usa (w, s, r, f, e, q, p)
        ev("m", self.proximo_modo)
        ev("v", self.proxima_vista)
        ev("o", self.alternar_projecao)
        ev("c", self.alternar_culling)
        ev("n", self.alternar_sombreamento)
        ev("t", self.alternar_tipo_luz)
        ev("Left", lambda: self.mover_luz(-15, 0))
        ev("Right", lambda: self.mover_luz(15, 0))
        ev("Up", lambda: self.mover_luz(0, 10))
        ev("Down", lambda: self.mover_luz(0, -10))
        ev("plus", lambda: self.mudar_intensidade(0.1))
        ev("equal", lambda: self.mudar_intensidade(0.1))
        ev("minus", lambda: self.mudar_intensidade(-0.1))
        self.p.add_text("TECLAS\nmouse: esq = girar | roda = zoom | meio = mover\n"
                        "m modo | v vista | o ortografica/perspectiva\n"
                        "c Back-Face Culling (veja no modo 3)\n"
                        "n Flat/suave | t luz pontual/direcional\n"
                        "setas: move a luz | + / - : intensidade da luz",
                        position="lower_left", font_size=8, color="black", name="ajuda")
        self.p.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arquivo", help="arquivo .vtk")
    ap.add_argument("--captura", metavar="NOME.png",
                    help="salva uma imagem e fecha (sem janela); so o nome vai para ../figures/")
    ap.add_argument("--modo", type=int, default=0, choices=range(4),
                    help="0 solido colorido, 1 solido, 2 wireframe, 3 translucido")
    ap.add_argument("--vista", type=_vista, default=3, help="0/xy, 1/xz, 2/yz ou 3/isometrica")
    ap.add_argument("--projecao", choices=["perspectiva", "ortografica"], default="perspectiva")
    ap.add_argument("--culling", action="store_true", help="inicia com o Back-Face Culling ligado")
    ap.add_argument("--sombreamento", choices=["suave", "flat"], default="suave")
    ap.add_argument("--luz", choices=["pontual", "direcional"], default="pontual")
    ap.add_argument("--azimute", type=float, default=40.0, help="posicao da luz, em graus")
    ap.add_argument("--elevacao", type=float, default=35.0, help="altura da luz, em graus")
    ap.add_argument("--intensidade", type=float, default=1.0, help="intensidade da luz (0,1 a 2)")
    ap.add_argument("--lados", type=int, default=12, help="lados de cada cilindro")
    ap.add_argument("--espessura", type=float, default=0.03,
                    help="raio do vaso mais grosso, como fracao do tamanho do modelo")
    a = ap.parse_args()

    captura = caminho_captura(a.captura) if a.captura else None
    app = Aplicacao(a.arquivo, off_screen=captura is not None, lados=a.lados,
                    espessura=a.espessura, modo=a.modo, vista=a.vista,
                    ortografica=a.projecao == "ortografica", culling=a.culling,
                    suave=a.sombreamento == "suave", luz_pontual=a.luz == "pontual",
                    azimute=a.azimute, elevacao=a.elevacao, intensidade=a.intensidade)
    if captura:
        app.preparar()
        app.p.show(screenshot=captura)
        print(f"Imagem salva em {captura}")
    else:
        app.executar()
