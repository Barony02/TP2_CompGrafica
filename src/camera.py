"""
camera.py

Camera do TP2 escrita pelo grupo (matrizes 4x4 em coordenadas homogeneas),
usada pelos modulos didaticos de software (rasterizador do Modulo 2 e, depois,
Ray Casting e Ray Tracing). O visualizador interativo usa a camera do PyVista.

Convencao (a mesma do OpenGL):
  - espaco da camera: o observador olha para -z, x a direita, y para cima;
  - matriz de visao  V : mundo -> camera (lookAt);
  - matriz de projecao P: camera -> recorte (perspectiva ou ortografica);
  - NDC = (P V p)_xyz / (P V p)_w, com z_ndc em [-1, 1]; MENOR z_ndc = MAIS PERTO.
"""

from dataclasses import dataclass

import numpy as np


def normalizar(v):
    return v / np.linalg.norm(v)


def matriz_lookat(olho, alvo, cima):
    """Mundo -> camera: linhas = eixos da camera (direita, cima, -frente), mais a translacao."""
    f = normalizar(alvo - olho)             # frente
    s = normalizar(np.cross(f, cima))       # direita
    u = np.cross(s, f)                      # cima
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ olho
    return m


def matriz_perspectiva(fov_graus, aspecto, near, far):
    f = 1.0 / np.tan(np.radians(fov_graus) / 2)
    m = np.zeros((4, 4))
    m[0, 0], m[1, 1] = f / aspecto, f
    m[2, 2], m[2, 3] = (far + near) / (near - far), 2 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


def matriz_ortografica(meia_altura, aspecto, near, far):
    m = np.eye(4)
    m[0, 0], m[1, 1] = 1.0 / (meia_altura * aspecto), 1.0 / meia_altura
    m[2, 2], m[2, 3] = -2.0 / (far - near), -(far + near) / (far - near)
    return m


# Vistas predefinidas: (direcao do alvo ate o olho, vetor "cima")
VISTAS = {"xy": ((0, 0, 1), (0, 1, 0)),
          "xz": ((0, -1, 0), (0, 0, 1)),
          "yz": ((1, 0, 0), (0, 0, 1)),
          "isometrica": ((1, 1, 1), (0, 0, 1))}


@dataclass
class Camera:
    olho: np.ndarray
    alvo: np.ndarray
    cima: np.ndarray
    ortografica: bool = False
    fov: float = 40.0            # graus (so perspectiva)
    meia_altura: float = 1.0     # so ortografica
    near: float = 0.01
    far: float = 100.0

    @property
    def frente(self):
        return normalizar(self.alvo - self.olho)

    def matriz_visao(self):
        return matriz_lookat(self.olho, self.alvo, self.cima)

    def matriz_projecao(self, aspecto):
        if self.ortografica:
            return matriz_ortografica(self.meia_altura, aspecto, self.near, self.far)
        return matriz_perspectiva(self.fov, aspecto, self.near, self.far)

    def projetar(self, pontos, largura, altura):
        """
        Pontos do mundo -> (x_pix, y_pix, z_ndc). Pixel (0, 0) no canto superior
        esquerdo; o centro do pixel (i, j) fica em (j + 0.5, i + 0.5).
        """
        m = self.matriz_projecao(largura / altura) @ self.matriz_visao()
        hom = np.hstack([pontos, np.ones((len(pontos), 1))]) @ m.T
        w = hom[:, 3]
        if (w <= 0).any():
            raise ValueError("ha pontos atras da camera; afaste o olho do modelo")
        ndc = hom[:, :3] / w[:, None]
        return ((ndc[:, 0] + 1) * 0.5 * largura,
                (1 - ndc[:, 1]) * 0.5 * altura,
                ndc[:, 2])

    def raio_do_pixel(self, x_pix, y_pix, largura, altura):
        """
        Raio P(t) = O + t D que passa pelo ponto (x_pix, y_pix) da imagem: devolve (O, D).
        Desfaz a projecao: leva o ponto do NDC (z = -1 e z = +1) de volta ao mundo com a
        inversa de (P V). Na ortografica os raios sao paralelos; na perspectiva saem do olho.
        """
        inv = np.linalg.inv(self.matriz_projecao(largura / altura) @ self.matriz_visao())
        nx, ny = 2 * x_pix / largura - 1, 1 - 2 * y_pix / altura
        perto = inv @ np.array([nx, ny, -1.0, 1.0])
        longe = inv @ np.array([nx, ny, 1.0, 1.0])
        perto, longe = perto[:3] / perto[3], longe[:3] / longe[3]
        direcao = normalizar(longe - perto)
        origem = perto if self.ortografica else self.olho
        return origem, direcao

    def profundidade_visao(self, pontos):
        """Distancia de cada ponto ao plano da camera, ao longo do olhar (maior = mais longe)."""
        return (pontos - self.olho) @ self.frente

    def direcao_para_camera(self, pontos):
        """
        Vetor unitario V do ponto ate o observador (usado em N . V).
        Perspectiva: V = olho - ponto (muda de ponto para ponto);
        ortografica: V = -frente (o mesmo para todos).
        """
        if self.ortografica:
            return np.tile(-self.frente, (len(pontos), 1))
        v = self.olho - pontos
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def camera_para_modelo(vertices, vista="isometrica", ortografica=False, fov=40.0):
    """Enquadra o modelo inteiro numa das vistas predefinidas (xy, xz, yz, isometrica)."""
    direcao, cima = VISTAS[vista]
    centro = 0.5 * (vertices.min(axis=0) + vertices.max(axis=0))
    raio = float(np.linalg.norm(vertices - centro, axis=1).max())
    d = normalizar(np.array(direcao, dtype=float))
    dist = raio / np.sin(np.radians(fov) / 2) * 1.05 if not ortografica else 4 * raio
    return Camera(olho=centro + d * dist, alvo=centro, cima=np.array(cima, dtype=float),
                  ortografica=ortografica, fov=fov, meia_altura=raio * 1.05,
                  near=max(dist - 1.5 * raio, 1e-3 * raio), far=dist + 1.5 * raio)
