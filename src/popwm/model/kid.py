"""Caja del príncipe en pantalla a partir del estado del grabador del curso (aux, popwm.actions.State).

Sirve para pesar más la pérdida alrededor del príncipe (≈ 1 % del cuadro) aunque esté quieto
(popwm.model.flow.KID_WEIGHT, opción --peso-principe del entrenamiento).

Correspondencia motor → píxeles, MEDIDA el 30-11 en el nivel 1: 29 617 cuadros de 36 episodios re-simulados
(exp_C/E/F), con el príncipe entero a la vista y sin guardia en la sala; el príncipe se localiza por sus
colores propios (ropa crema, piel, pelo), que no aparecen en el fondo, las antorchas ni el HUD.
- Horizontal: el sprite se ancla en su borde DELANTERO, en
      x_px = 16/7·x − 132,6   (el motor dibuja en (2·(x ± dx) − 116)·320/280; seg008.c)
  Ajuste de pie (cuadro de animación 15): borde izquierdo mirando a la izquierda = 2,2861·x − 131,1
  (N = 3 259, rmse 0,7 px); borde derecho mirando a la derecha = 2,2856·x − 135,2 (N = 722, rmse 1,1 px).
  El resto del sprite se extiende hacia la ESPALDA: hasta 52 px (p99,5) detrás del ancla y 10 px delante.
- Vertical: el sprite se ancla en los pies, y_px = y (ajuste de pie: 0,9996·y + 0,04, rmse 0,1 px). Al
  saltar, colgarse o trepar sube hasta 76 px por encima; mide 39 px de alto (mediana) y 17 px de ancho.
La caja de BOX_H×BOX_W va centrada BACK px detrás del ancla y termina FOOT px bajo los pies (BACK y FOOT
elegidos por búsqueda en rejilla). En otros 31 147 cuadros contiene el 99,0 % de los píxeles del príncipe y
el sprite entero en el 93 % de los cuadros; lo que queda fuera son puntas de saltos (cuadros de animación
24–26 y 40–43) y de trepadas o cuelgues (80, 91, 135–148). 56×72 cubriría el 99,6 % con 31 % más de área.
"""
from __future__ import annotations

import math

import numpy as np

X_SLOPE = 16 / 7  # px por unidad x del motor (14 unidades = 32 px = 1 baldosa)
X_FRONT = -132.57  # x_px del borde delantero del sprite para x = 0 (X0 = 58 → x_px = 0)
BOX_H, BOX_W = 64, 48
BACK = 14  # el centro de la caja va BACK px detrás del ancla (hacia la espalda)
FOOT = 5  # la caja termina FOOT px bajo los pies (y1 exclusivo = y + FOOT)
HEIGHT, WIDTH = 200, 320


def kid_box(aux_row) -> tuple[int, int, int, int]:
    """(y0, y1, x0, x1) de la caja del príncipe, extremos finales excluidos, recortada al cuadro.

    `aux_row` = (nivel, sala, x, y, dirección, vida, cuadro de animación, espada); dirección 0 mira a la
    derecha y −1 a la izquierda. Con sala 0 el motor no dibuja al príncipe y la caja queda vacía.
    """
    room, x, y, direction = (int(v) for v in aux_row[1:5])
    if room == 0:
        return 0, 0, 0, 0
    back = 1 if direction < 0 else -1  # mirando a la izquierda, la espalda queda a la derecha
    x0 = math.floor(X_SLOPE * x + X_FRONT + back * BACK - BOX_W / 2)
    y1 = y + FOOT

    def clip(v: int, hi: int) -> int:
        return min(max(v, 0), hi)

    return clip(y1 - BOX_H, HEIGHT), clip(y1, HEIGHT), clip(x0, WIDTH), clip(x0 + BOX_W, WIDTH)


_AUX_FROM = {"sala": 1, "principe_x": 2, "principe_y": 3, "principe_dir": 4, "principe_anim": 6, "principe_espada": 7}


def aux_from_state(state_row, names) -> np.ndarray:
    """Fila tipo aux [8] (int64) desde un estado del mundo (popwm.model.state) con la pose del príncipe.

    Sirve para sacar `kid_box` de un estado PREDICHO (argmax de la cabeza). Llena sala, x, y, dirección
    (clase 1 = izquierda → −1), cuadro de animación y espada; el resto queda en 0. Si falta o es desconocida
    (−1) alguna de sala, x, y o dirección, deja sala 0: la caja queda vacía.
    """
    s = dict(zip(names, (int(v) for v in np.asarray(state_row).reshape(-1))))
    aux = np.zeros(8, np.int64)
    for name, i in _AUX_FROM.items():
        aux[i] = s.get(name, 0)
    aux[4] = -1 if aux[4] == 1 else 0
    if any(s.get(n, -1) < 0 for n in ("sala", "principe_x", "principe_y", "principe_dir")):
        aux[1] = 0
    return aux


def box_mask(boxes, H: int = HEIGHT, W: int = WIDTH):
    """Máscara float [B,1,H,W] (1 dentro de cada caja (y0, y1, x0, x1), extremos finales excluidos; caja vacía → 0)."""
    import torch

    b = torch.as_tensor(boxes).to(torch.long)[:, :, None, None]  # [B,4,1,1]
    ys = torch.arange(H, device=b.device)[:, None]
    xs = torch.arange(W, device=b.device)[None, :]
    inside = (ys >= b[:, 0]) & (ys < b[:, 1]) & (xs >= b[:, 2]) & (xs < b[:, 3])  # [B,H,W]
    return inside[:, None].float()
