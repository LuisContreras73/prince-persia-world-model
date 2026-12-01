"""Lectura de un nivel de SDLPoP (archivo res2000+N.bin, estructura `level_type` de types.h).

Da el inventario (espada, pociones, rejas, placas, baldosas sueltas, pinchos, guardias), los enlaces
entre salas, qué reja abre o cierra cada placa (decodificado como `get_doorlink_room/tile`, seg007.c) y
una disposición en cuadrícula para dibujar el mapa.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import NamedTuple

FG, BG, DOORLINKS1, DOORLINKS2, ROOM_LINKS = 0, 720, 1440, 1696, 1952
START_ROOM, START_DIR, GUARDS_TILE = 2112, 2114, 2119
ROOMS, TILES = 24, 30

KINDS = {2: "pinchos", 4: "reja", 6: "placa_cierra", 10: "pocion", 11: "baldosa_suelta", 13: "espejo",
         15: "placa_abre", 16: "puerta_salida_izq", 17: "puerta_salida_der", 18: "guillotina", 22: "espada"}


@dataclass
class Level:
    class Obj(NamedTuple):
        room: int
        row: int  # 0 = piso de arriba … 2 = piso de abajo
        col: int  # 0 … 9
        kind: str

    start_room: int
    start_dir: int  # 0 = derecha, -1 = izquierda
    links: dict[int, tuple[int, int, int, int]]  # sala → (izquierda, derecha, arriba, abajo); 0 = nada
    objects: list[Obj]
    guards: dict[int, int]  # sala → baldosa donde empieza el guardia
    plates: dict[tuple[int, int], list[tuple[int, int]]]  # (sala, baldosa) de la placa → [(sala, baldosa)] afectadas

    @classmethod
    def from_bytes(cls, data: bytes) -> "Level":
        links, objects, plates, guards = {}, [], {}, {}
        for room in range(1, ROOMS + 1):
            links[room] = tuple(data[ROOM_LINKS + (room - 1) * 4: ROOM_LINKS + room * 4])
            if data[GUARDS_TILE + room - 1] < TILES:
                guards[room] = data[GUARDS_TILE + room - 1]
            for i in range(TILES):
                kind = KINDS.get(data[FG + (room - 1) * TILES + i] & 0x1F)
                if kind is None:
                    continue
                objects.append(cls.Obj(room, i // 10, i % 10, kind))
                if kind.startswith("placa"):
                    plates[(room, i)] = cls._follow_doorlinks(data, data[BG + (room - 1) * TILES + i])
        return cls(data[START_ROOM], -1 if data[START_DIR] >= 128 else data[START_DIR], links, objects, guards, plates)

    @staticmethod
    def _follow_doorlinks(data: bytes, index: int) -> list[tuple[int, int]]:
        targets = []
        while index < 256:
            dl1, dl2 = data[DOORLINKS1 + index], data[DOORLINKS2 + index]
            targets.append((((dl1 & 0x60) >> 5) + ((dl2 & 0xE0) >> 3), dl1 & 0x1F))
            if dl1 & 0x80:  # último enlace de la lista
                break
            index += 1
        return targets

    def layout(self) -> dict[int, tuple[int, int]]:
        """Posición (x, y) de cada sala alcanzable, poniendo la sala inicial en (0, 0)."""
        pos = {self.start_room: (0, 0)}
        queue = deque([self.start_room])
        while queue:
            room = queue.popleft()
            x, y = pos[room]
            for target, (dx, dy) in zip(self.links[room], ((-1, 0), (1, 0), (0, -1), (0, 1))):
                if 1 <= target <= ROOMS and target not in pos and (x + dx, y + dy) not in pos.values():
                    pos[target] = (x + dx, y + dy)
                    queue.append(target)
        return pos
