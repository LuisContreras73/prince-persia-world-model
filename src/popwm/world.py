"""Estado del mundo del juego (parche world.patch, opción --world del motor).

Con --world, antes de cada línea POP1 el motor emite:
  POPW have_sword hitp_max guard_hp guard_hp_max guard_room guard_x guard_y guard_dir guard_alive
       guard_frame guard_sword guard_charid rem_min rem_tick kid_alive HEX
donde HEX son las 1464 baldosas vivas del nivel: level.fg (720), level.bg (720) y level.guards_tile (24).
Ahí están el estado de cada reja (bg: 0 cerrada … 188 abierta, 255 abierta para siempre), las baldosas
sueltas que cayeron, las pociones bebidas y si la espada sigue en el suelo. Sin --world el motor es
idéntico al del curso (lo verifica tests/test_world.py cuadro a cuadro).
"""
from __future__ import annotations

import os
import queue
import subprocess
import threading
from dataclasses import dataclass, fields

import numpy as np
from sdlpop_recorder.engine import NATIVE_ENDS, RGB_SHAPE, STATE_KEYS, Frame, Game

WORLD_FIELDS = ("have_sword", "hitp_max", "guard_hp", "guard_hp_max", "guard_room", "guard_x", "guard_y",
                "guard_dir", "guard_alive", "guard_frame", "guard_sword", "guard_charid", "rem_min", "rem_tick",
                "kid_alive")
TILE_BYTES = 720 + 720 + 24
GATE_OPEN = 188  # valor de bg de una reja completamente abierta (seg007.c)


@dataclass(frozen=True)
class World:
    have_sword: int
    hitp_max: int
    guard_hp: int
    guard_hp_max: int
    guard_room: int
    guard_x: int
    guard_y: int
    guard_dir: int
    guard_alive: int
    guard_frame: int
    guard_sword: int
    guard_charid: int
    rem_min: int
    rem_tick: int
    kid_alive: int  # −1 = vivo; ≥ 0 = muriendo (cuenta pasos desde la muerte)
    tiles: bytes  # fg (720) + bg (720) + guards_tile (24)

    @classmethod
    def parse(cls, line: str) -> "World":
        parts = line.split()
        if len(parts) != 2 + len(WORLD_FIELDS) or parts[0] != "POPW" or len(parts[-1]) != 2 * TILE_BYTES:
            raise ValueError("Línea POPW inválida")
        return cls(*map(int, parts[1:-1]), bytes.fromhex(parts[-1]))

    @property
    def has_sword(self) -> bool:
        """El motor guarda la espada recogida como have_sword = -1 (seg006.c:1860), o sea 65535 en un word."""
        return self.have_sword != 0

    @property
    def kid_dying(self) -> bool:
        return self.kid_alive >= 0

    def vector(self) -> np.ndarray:
        return np.array([getattr(self, f) for f in WORLD_FIELDS], dtype=np.int32)  # guardhp_* son word: llegan a 65535

    def tile_type(self, room: int, tile: int) -> int:
        return self.tiles[(room - 1) * 30 + tile] & 0x1F

    def modifier(self, room: int, tile: int) -> int:
        return self.tiles[720 + (room - 1) * 30 + tile]

    def gate_mask(self, gates: list[tuple[int, int]]) -> int:
        """Bit i encendido si la reja i está completamente abierta."""
        return sum(1 << i for i, (r, t) in enumerate(gates) if self.modifier(r, t) >= GATE_OPEN)


EVENT_TILES = {10: "pocion", 11: "baldosa", 22: "espada"}


def room_events(prev: "World | None", cur: "World | None", room: int) -> list[str]:
    """Eventos de persistencia en `room` entre dos cuadros: poción bebida, baldosa suelta caída, espada recogida."""
    if prev is None or cur is None or not 1 <= room <= 24:
        return []
    a, b = prev.tiles[(room - 1) * 30: room * 30], cur.tiles[(room - 1) * 30: room * 30]
    return [EVENT_TILES[x & 0x1F] for x, y in zip(a, b) if (x & 0x1F) in EVENT_TILES and (y & 0x1F) != (x & 0x1F)]


@dataclass(frozen=True)
class WorldFrame(Frame):
    world: World | None = None


def _read_world_frames(pipe, messages):
    """Como `sdlpop_recorder.engine._read_frames`, pero acepta la línea POPW previa a cada POP1."""
    try:
        while True:
            line = pipe.readline(2 * TILE_BYTES + 256)
            if not line:
                raise EOFError("El motor cerró el canal de captura.")
            world = None
            if line.startswith(b"POPW"):
                world = World.parse(line.decode("ascii"))
                line = pipe.readline(256)
            parts = line.decode("ascii").split()
            if len(parts) != 6 + len(STATE_KEYS) or parts[0] != "POP1":
                raise ValueError("El motor no reconoce el protocolo de captura.")
            step, mask, dt, next_dt = map(int, parts[1:5])
            end = parts[5]
            if end not in ("playing", *NATIVE_ENDS) or next_dt <= 0:
                raise ValueError("Estado del motor no válido.")
            payload = pipe.read(RGB_SHAPE[0] * RGB_SHAPE[1] * 3)
            if len(payload) != RGB_SHAPE[0] * RGB_SHAPE[1] * 3:
                raise EOFError("Llegó una imagen incompleta.")
            rgb = np.frombuffer(payload, np.uint8).reshape(RGB_SHAPE)
            messages.put(WorldFrame(step, mask, dt, next_dt, end, tuple(map(int, parts[6:])), rgb, world))
            if end != "playing":
                return
    except (OSError, ValueError, EOFError) as error:
        messages.put(error)


class WorldGame(Game):
    """`Game` del curso lanzado con --world; cada cuadro trae `.world`.

    death_tail=N: graba N pasos después de morir (animación) antes de declarar el fin «death».

    Reproduce el arranque de `Game.__enter__` (sdlpop_recorder/engine.py) cambiando solo el comando y el
    lector, porque el original no permite agregar argumentos. Si el curso cambia su arranque, la prueba
    de cuadros idénticos lo detecta.
    """

    def __init__(self, engine, level=1, seed=None, mod=None, death_tail: int = 0):
        super().__init__(engine, level, seed, mod=mod)
        self.death_tail = int(death_tail)

    def __enter__(self):
        if self.process is not None:
            raise RuntimeError("El motor ya está en ejecución.")
        binary = self.directory / ("prince.exe" if os.name == "nt" else "prince")
        if not binary.is_file():
            raise FileNotFoundError(f"Falta {binary}. Compila el motor --world.")
        environment = dict(os.environ)
        environment.setdefault("SDL_AUDIODRIVER", "dummy")
        environment.setdefault("SDL_RENDER_DRIVER", "software")
        if not environment.get("SDL_VIDEODRIVER") and not (environment.get("DISPLAY") or environment.get("WAYLAND_DISPLAY")):
            environment["SDL_VIDEODRIVER"] = "dummy"
        self.messages = queue.Queue()
        command = [str(binary)]
        if self.mod:
            command.extend(("mod", self.mod))
        command.extend(("--recorder", str(self.level), f"seed={self.seed}", "mute", "--world"))
        if self.death_tail > 0:
            command.append(f"--death-tail={self.death_tail}")
        self.process = subprocess.Popen(command, cwd=self.directory, env=environment,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.reader = threading.Thread(target=_read_world_frames, args=(self.process.stdout, self.messages), daemon=True)
        self.reader.start()
        try:
            self.frame = self._receive(0, 0)
            if self.frame.state[0] != self.level or self.frame.end != "playing" or self.frame.dt_ticks != 0:
                raise RuntimeError("El motor no devolvió el estado inicial solicitado.")
        except BaseException:
            self.close()
            raise
        return self


assert [f.name for f in fields(WorldFrame)][-1] == "world"
