"""Celdas de Go-Explore y salas alcanzables de cada nivel.

Una celda resume «dónde está el príncipe» con la resolución justa para explorar: nivel, sala, fila de
piso (3 por sala: y≈55, 118, 181), columna de baldosa (10 por sala, 14 px cada una desde x=58) y si
lleva la espada desenvainada. La cobertura se mide contra las salas alcanzables siguiendo los enlaces
del archivo de nivel (el byte de «salas usadas» no es fiable: vale 25 en varios niveles).
"""
from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np

from popwm.actions import State

# Disposición del archivo de nivel (res2000+N.bin), la misma que usa sdlpop_recorder.levels.
LEVEL_BYTES = 2305
ROOM_COUNT = 24
ROOM_LINKS = 1952  # 4 bytes por sala: izquierda, derecha, arriba, abajo (0 = sin enlace)
START_ROOM = 2112

FLOOR_EDGES = (86, 150)  # límites entre las filas de piso 0|1|2
X0, TILE_W, COLUMNS = 58, 14, 10

Cell = tuple[int, ...]


def cell_of(state: State, world=None, gates=()) -> Cell:
    """(nivel, sala, fila, columna, espada desenvainada) y, si se pasa el mundo, (tiene espada, rejas abiertas).

    Sin el mundo, «reja abierta» y «reja cerrada» son la misma celda, y Go-Explore descarta el camino que
    abrió la reja por ser más largo (experimento del 30-11). Con el mundo se conservan como celdas distintas.
    """
    row = int(np.digitize(state.y, FLOOR_EDGES))
    col = int(np.clip((state.x - X0) // TILE_W, 0, COLUMNS - 1))
    base = (state.level, state.room, row, col, int(state.sword == 2))
    if world is None:
        return base
    return base + (int(world.has_sword), world.gate_mask(list(gates)))


def reachable_rooms(level_bytes: bytes) -> set[int]:
    """Salas a las que se llega desde la sala inicial cruzando bordes (BFS por los enlaces)."""
    start = level_bytes[START_ROOM]
    seen, queue = {start}, deque([start])
    while queue:
        room = queue.popleft()
        for target in level_bytes[ROOM_LINKS + (room - 1) * 4: ROOM_LINKS + room * 4]:
            if 1 <= target <= ROOM_COUNT and target not in seen:
                seen.add(target)
                queue.append(target)
    return seen


def level_file(engine: Path, level: int) -> Path:
    return Path(engine) / "data" / "LEVELS" / f"res{2000 + level}.bin"
