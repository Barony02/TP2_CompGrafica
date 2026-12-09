# TP2 – Visualização 3D Avançada de Árvores CCO: Visibilidade e Iluminação

Disciplina BCC327 – Computação Gráfica (UFOP, 2026.2) · Prof. Dr. Rafael Alves Bonfim de Queiroz

Este trabalho implementa os módulos **obrigatórios** do enunciado: Módulo 1 (geometria 3D e cena), Módulo 2 (remoção de superfícies escondidas) e Módulo 3 (fontes de luz e sombreamento). Os Módulos 4 a 8 são opcionais e **não foram implementados**.

## 1. Integrantes do grupo

**Grupo XX**

- [NOME 1] – [MATRÍCULA]
- [NOME 2] – [MATRÍCULA]
- [NOME 3] – [MATRÍCULA]

## 2. Tecnologia gráfica utilizada

- **Python 3** com **PyVista (VTK)** para a janela interativa (`app.py`).
- **NumPy** para todos os algoritmos de software escritos pelo grupo (rasterização, visibilidade e iluminação).
- **Matplotlib** apenas para *mostrar* as imagens geradas pelos módulos didáticos.

## 3. Dependências e versões

| Biblioteca | Versão testada | Uso |
|---|---|---|
| Python | [VERSÃO] (mínimo 3.10) | linguagem |
| NumPy | [VERSÃO] | cálculo numérico |
| Matplotlib | [VERSÃO] | figuras dos módulos didáticos |
| PyVista | [VERSÃO] | leitura do VTK, janela, câmera, desenho |

Para preencher as versões, dentro do ambiente virtual:

```bash
python --version
pip freeze | grep -iE "numpy|matplotlib|pyvista|vtk"
```

## 4. Instruções de instalação

Não há compilação: é Python puro.

```bash
python3 -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install numpy matplotlib pyvista
```

Em Linux sem as bibliotecas gráficas, a janela do PyVista pode exigir:

```bash
sudo apt install libgl1 libxrender1
```

Se o PyVista não estiver instalado, os módulos didáticos (`malha.py`, `visibilidade.py`, `iluminacao.py`) ainda funcionam: o arquivo é lido pelo leitor próprio `readVtk.py` (VTK legado em formato ASCII). Só o `app.py` exige o PyVista.

## 5. Localização esperada dos arquivos VTK

Os arquivos `.vtk` ficam em `data/`. Se não forem incluídos no `.zip`, devem ser obtidos de `dados_modelos3D.zip` / `dados_modelos2D.zip` (professor) e colocados nessa pasta. Recomenda-se um **modelo 3D**: os efeitos de visibilidade e iluminação aparecem melhor.

```
Grupo_XX/
├── src/            código-fonte (os comandos abaixo são executados aqui)
├── data/           arquivos .vtk
├── figures/        imagens geradas pelos programas (criada automaticamente)
├── report/         relatorio.tex, relatorio.pdf, figures/
├── presentation/   apresentacao.tex, apresentacao.pdf, figures/
├── demo/           video.gif (opcional)
└── README.md
```

Todos os comandos devem ser executados **de dentro de `src/`**. Os programas gravam as imagens em `../figures/`. Para usá-las no relatório e na apresentação, copie-as para `report/figures/` e `presentation/figures/`.

## 6. Como executar

Substitua `../data/arvore3d.vtk` pelo arquivo escolhido.

```bash
cd src

# Módulo 1 – geometria: triangula os vasos e confere a malha
python malha.py        ../data/arvore3d.vtk

# Aplicação interativa (Módulos 1, 2 e 3)
python app.py          ../data/arvore3d.vtk

# Módulo 2 – visibilidade (Back-Face Culling, Z-Buffer, Painter's Algorithm)
python visibilidade.py ../data/arvore3d.vtk

# Módulo 3 – iluminação e sombreamento (Flat, Gouraud, Phong)
python iluminacao.py   ../data/arvore3d.vtk
```

Opções úteis:

```bash
# aplicação interativa
python app.py ../data/arvore3d.vtk --modo 3 --culling --vista isometrica
python app.py ../data/arvore3d.vtk --projecao ortografica --sombreamento flat
python app.py ../data/arvore3d.vtk --luz direcional --azimute 60 --elevacao 40 --intensidade 0.8
python app.py ../data/arvore3d.vtk --captura vista.png            # salva ../figures/vista.png, sem janela

# módulos didáticos
python visibilidade.py ../data/arvore3d.vtk --vista xz --ortografica --res 600
python iluminacao.py   ../data/arvore3d.vtk --luz direcional --brilho 80 --blinn
```

`--vista` aceita `xy`, `xz`, `yz` e `isometrica` (no `app.py`, também 0 a 3). `--espessura` e `--lados` controlam a espessura e o número de lados dos cilindros.

## 7. Comandos de teclado e mouse (`app.py`)

**Mouse** (padrão do PyVista): botão esquerdo gira a câmera, roda faz zoom, botão do meio (ou Shift + esquerdo) move a câmera.

| Tecla | Ação |
|---|---|
| `m` | alterna o modo: sólido (cor pelo raio) / sólido (cor única) / wireframe / translúcido (frente azul, traseira vermelha) |
| `v` | próxima vista: xy, xz, yz, isométrica |
| `o` | alterna projeção ortográfica / perspectiva |
| `c` | liga/desliga o Back-Face Culling |
| `n` | alterna sombreamento Flat / suave (normais interpoladas) |
| `t` | alterna luz pontual / direcional |
| setas | movem a luz (azimute com ← →, elevação com ↑ ↓) |
| `+` / `-` | aumentam/diminuem a intensidade da luz |

Uma esfera dourada marca a posição da luz. O texto no canto superior esquerdo mostra o estado atual (modo, vista, projeção, culling, sombreamento e luz).

## 8. Roteiro mínimo de teste

1. **Módulo 1.** `python malha.py ../data/arvore3d.vtk` imprime o resumo do modelo (pontos, segmentos, raio mínimo e máximo, limites) e `Verificacao: todas as normais apontam para fora e a malha de cada vaso e fechada`.
2. **Navegação.** `python app.py ../data/arvore3d.vtk`: gire e dê zoom com o mouse; `v` percorre as 4 vistas; `o` alterna a projeção; `m` troca o modo (com barra de cores de raio no modo 0).
3. **Back-Face Culling.** No `app.py`, `m` até o modo 3 (translúcido) e `c` para ligar/desligar o culling, observando as faces traseiras. A demonstração do critério N·V está em `visibilidade.py` (item 4).
4. **Módulo 2.** `python visibilidade.py ../data/arvore3d.vtk` imprime, entre outras linhas: `BFC descartou ...% dos triangulos`, `Pixels que mudam ao ligar o BFC com Z-buffer: 0 de ...`, `Z-buffer independe da ordem de desenho` e `Cena ciclica: o Painter erra ... pixels; o Z-buffer acerta todos.` Gera `visibilidade_comparacao.png`, `zbuffer_profundidade.png`, `painter_ciclico.png` e `bfc_criterio.png`.
5. **Módulo 3 – testes e figuras.** `python iluminacao.py ../data/arvore3d.vtk` imprime `Testes: 4 casos do modelo de reflexao; Flat = Gouraud = Phong em plano com luz direcional; interpolacao perspective-correct confere com o raio`, o erro quadrático médio de Flat e Gouraud em relação ao Phong, a luz especular total relativa e os tempos. Gera `sombreamento_comparacao.png`, `iluminacao_componentes.png` e `iluminacao_luz.png`.
6. **Módulo 3 – interação.** No `app.py`: `n` (Flat × suave), `t` (pontual × direcional), setas (posição da luz) e `+`/`-` (intensidade).

## 9. Correspondência com o enunciado

| Módulo do enunciado | Arquivos | Figuras geradas |
|---|---|---|
| 1 – Geometria 3D e preparação da cena | `util.py`, `readVtk.py`, `malha.py`, `camera.py`, `app.py` | capturas do `app.py` (`--captura`) |
| 2 – Remoção de superfícies escondidas | `visibilidade.py`, `app.py` (tecla `c`) | `visibilidade_comparacao`, `zbuffer_profundidade`, `painter_ciclico`, `bfc_criterio` |
| 3 – Fontes de luz e sombreamento | `iluminacao.py`, `app.py` (teclas `n`, `t`, setas, `+`/`-`) | `sombreamento_comparacao`, `iluminacao_componentes`, `iluminacao_luz` |

## 10. O que foi implementado pelo grupo e o que usa biblioteca

### Implementado pelo grupo

**Módulo 1**
- **Triangulação dos vasos** (`malha.py`): cada vaso vira um cilindro fechado (4n triângulos), com normais por face e por vértice e orientação anti-horária vista de fora. Verificação automática de normais para fora e de malha fechada.
- **Câmera** (`camera.py`): matrizes de visão (lookAt) e de projeção (perspectiva e ortográfica), vistas predefinidas, raio que passa por um pixel.
- **Leitor de VTK ASCII** (`readVtk.py`).

**Módulo 2** (`visibilidade.py`, rasterizador de software)
- **Back-Face Culling:** descarta o triângulo se `N·V ≤ 0` (V constante na ortográfica e `olho − centroide` na perspectiva).
- **Z-Buffer:** teste `z < zbuffer[pixel]`, com z interpolado por coordenadas baricêntricas.
- **Painter's Algorithm:** ordenação do mais longe para o mais perto, por triângulo ou por vaso, e uma cena de três barras em ciclo em que ele falha.
- Verificações: o BFC não altera a imagem quando há Z-buffer; o Z-buffer não depende da ordem dos triângulos.

**Módulo 3** (`iluminacao.py`)
- **Modelo de iluminação de Phong** (ambiente + difusa + especular), com variante Blinn-Phong; luz **pontual** e **direcional**.
- **Sombreamento Flat, Gouraud e Phong**, com interpolação *perspective-correct* sobre um buffer de visibilidade (Z-buffer + BFC).
- Testes: casos com resultado conhecido, Flat = Gouraud = Phong em plano com luz direcional, interpolação conferida contra o raio do pixel; métricas (erro quadrático médio, luz especular total, tempo).

### Realizado com auxílio de bibliotecas (PyVista/VTK)

- Leitura do arquivo (`pv.read`), janela interativa, desenho dos triângulos e mapa de cores *viridis*.
- Rotação, zoom e movimento da câmera com o mouse; vistas e projeção ortográfica/perspectiva da janela.
- **Na janela interativa:** o descarte de faces traseiras (tecla `c`), o teste de profundidade, o sombreamento Flat/suave e o cálculo da luz são executados pelo VTK/OpenGL. O grupo fornece a malha, a orientação dos triângulos, as normais por vértice e os coeficientes do material (iguais aos de `iluminacao.py`). A luz é uma `Light` do VTK posicionada pelo código do grupo.
- **Matplotlib:** exibição das imagens dos módulos didáticos. **NumPy:** operações vetoriais e matriciais.

## 11. Observações e limitações

- Na janela interativa, o **Z-buffer do OpenGL fica sempre ligado**. A comparação com e sem teste de profundidade está no rasterizador de software (`visibilidade.py`).
- O VTK não ordena nem grava profundidade para geometria translúcida; por isso o aspecto do modo 3 do `app.py` pode variar conforme a versão do VTK. A demonstração rigorosa do Back-Face Culling é a de `visibilidade.py` (`bfc_criterio.png` e `visibilidade_comparacao.png`).
- O VTK calcula a iluminação suave por fragmento; por isso a janela distingue apenas **Flat × suave**. A diferença entre **Gouraud e Phong** está demonstrada em `iluminacao.py`.
- O Painter's Algorithm é demonstrado no módulo de visibilidade (cena em ciclo e comparação com Z-buffer), não em um módulo de transparência, que é opcional e não foi implementado.
- A espessura dos vasos é reescalada (o raio do arquivo está em outra escala que as coordenadas): o vaso mais grosso tem raio igual a uma fração do tamanho do modelo (`--espessura`, padrão 0,015 no `malha.py` e 0,03 nos demais).
- Os módulos de software (`visibilidade.py`, `iluminacao.py`) usam imagens de resolução moderada (padrão 480×480) e são lentos para modelos muito grandes.
- O leitor próprio `readVtk.py` não lê VTK em formato binário.