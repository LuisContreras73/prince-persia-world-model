"""Estado del mundo compacto del nivel (diseño § 5.4): lo que el modelo debe recordar aunque no lo vea.

Variables discretas, sacadas del estado del motor `--world` (baldosas, `have_sword`, vida máxima, guardia
activo) y del estado del grabador del curso (sala, vida). Las rejas y las sueltas usan el VALOR CRUDO del
motor: así su dinámica es determinista (abrir, esperar, cerrar; temblar y caer) y la cabeza puede seguirla
fuera de pantalla; con cubetas, el argmax las dejaba congeladas (auditoría de escenarios, 30-11).
  espada          2 clases   tiene la espada (have_sword ≠ 0; el motor pone −1 = 65535 al recogerla)
  reja:S:F:C    256 clases   valor bg crudo de cada reja (0 = cerrada … 188 = abierta, 255 = siempre abierta)
  salida        256 clases   valor bg crudo de la puerta de salida
  baldosa:S:F:C  33 clases   0 intacta · 1..15 temblando por contacto · 16..31 temblando por golpe (0x80..)
                             · 32 caída
  pocion:S:F:C    2 clases   0 llena · 1 bebida
  guardia:S       2 clases   1 el guardia sigue registrado en su sala (guards_tile < 30) · 0 ya no
  guardia_muerto:S 2 clases  1 el guardia de la sala S murió (se acumula en la trayectoria: sigue muerto
                             aunque ya no esté en pantalla) · 0 no
  vida, vida_max 8 clases  vida actual (grabador) y máxima (--world), recortadas a 0..7
  sala          25 clases  sala actual (0..24)
  vivo          2 clases   1 vivo · 0 muriendo (kid_alive ≥ 0)
Con `completo` (implica la pose del príncipe), además:
  guardia_presente 2 clases  1 el guardia activo del motor está en la sala actual
  guardia_x/_y  256 clases   posición del guardia (0 si no está en la sala) · guardia_dir 2 · guardia_anim 256
  guardia_vida    8 clases   vida del guardia, recortada a 0..7
  cruce           5 clases   0 sigue en la sala · 1 izquierda · 2 derecha · 3 arriba · 4 abajo: hacia dónde
                             salió en este paso. Al jugar, la sala nueva NO sale de la cabeza (25 clases desde
                             cero, mal aprendida: los cruces son < 1 % de los pasos) sino de la tabla de vecinos
                             del nivel (`room_fix`). Medido en 115 cruces reales: 115 coherentes con la tabla.
La red recibe el estado del paso t como condición y predice el del paso t+1 (cabeza de estado). Al
jugar, arrastra su propia predicción: así «recuerda» la espada o la reja abierta en otra sala.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from popwm.agents.cells import level_file
from popwm.game.level import Level
from popwm.world import WORLD_FIELDS

TILES = 30
BG = 720
GUARDS = 1440
LOOSE_FALLEN = 32
_SWORD, _HPMAX, _ALIVE = (WORLD_FIELDS.index(f) for f in ("have_sword", "hitp_max", "kid_alive"))
_GROOM, _GALIVE = WORLD_FIELDS.index("guard_room"), WORLD_FIELDS.index("guard_alive")


@dataclass(frozen=True)
class StateSpec:
    names: tuple[str, ...]
    classes: tuple[int, ...]
    kinds: tuple[str, ...]  # espada | reja | baldosa | pocion | guardia | guardia_muerto | vida | vida_max | sala | vivo
    slots: tuple[int, ...]  # índice de baldosa ((sala-1)*30 + fila*10 + col) o de sala; -1 si no aplica
    links: tuple = ()  # links[sala] = (izquierda, derecha, arriba, abajo); 0 = nada (sala 0: sin vecinas)


def level_state_spec(engine: Path, level: int = 1, kid: bool = False, completo: bool = False) -> StateSpec:
    """Variables del nivel. Con `kid`, agrega la pose del príncipe (grabador del curso): x, y, dirección, cuadro
    de animación y espada desenvainada. Predecirlas como clases da UNA posición (argmax) y el generador solo
    tiene que dibujarlo ahí: sin ellas, el príncipe que corre sale como un promedio de posiciones (fantasmas).
    """
    lv = Level.from_bytes(level_file(Path(engine), level).read_bytes())
    slot = lambda o: (o.room - 1) * TILES + o.row * 10 + o.col  # noqa: E731
    objs = sorted(lv.objects, key=lambda o: (o.room, o.row, o.col))
    rows: list[tuple[str, int, str, int]] = [("espada", 2, "espada", -1)]
    rows += [(f"reja:{o.room}:{o.row}:{o.col}", 256, "reja", slot(o)) for o in objs if o.kind == "reja"]
    salida = [o for o in objs if o.kind.startswith("puerta_salida")]
    if salida:
        rows.append(("salida", 256, "reja", slot(salida[0])))
    rows += [(f"baldosa:{o.room}:{o.row}:{o.col}", LOOSE_FALLEN + 1, "baldosa", slot(o))
             for o in objs if o.kind == "baldosa_suelta"]
    rows += [(f"pocion:{o.room}:{o.row}:{o.col}", 2, "pocion", slot(o)) for o in objs if o.kind == "pocion"]
    rows += [(f"guardia:{r}", 2, "guardia", r - 1) for r in sorted(lv.guards)]
    rows += [(f"guardia_muerto:{r}", 2, "guardia_muerto", r) for r in sorted(lv.guards)]
    rows += [("vida", 8, "vida", -1), ("vida_max", 8, "vida_max", -1), ("sala", 25, "sala", -1), ("vivo", 2, "vivo", -1)]
    if kid or completo:
        rows += [("principe_x", 256, "kid_x", 2), ("principe_y", 256, "kid_y", 3), ("principe_dir", 2, "kid_dir", 4),
                 ("principe_anim", 256, "kid_anim", 6), ("principe_espada", 3, "kid_sword", 7)]
    if completo:
        g = WORLD_FIELDS.index
        rows += [("guardia_presente", 2, "g_presente", -1), ("guardia_x", 256, "g_x", g("guard_x")),
                 ("guardia_y", 256, "g_y", g("guard_y")), ("guardia_dir", 2, "g_dir", g("guard_dir")),
                 ("guardia_anim", 256, "g_anim", g("guard_frame")), ("guardia_vida", 8, "g_vida", g("guard_hp")),
                 ("cruce", 5, "cruce", -1)]
    names, classes, kinds, slots = zip(*rows)
    links = ((0, 0, 0, 0),) + tuple(tuple(lv.links.get(r, (0, 0, 0, 0))) for r in range(1, 25))
    return StateSpec(names, classes, kinds, slots, links)


def spec_for(engine: Path, level: int, V: int) -> StateSpec:
    """La especificación (base, con pose del príncipe o completa) de V variables, la que trae la red."""
    for kw in ({}, {"kid": True}, {"completo": True}):
        spec = level_state_spec(engine, level, **kw)
        if len(spec.names) == V:
            return spec
    raise ValueError(f"ninguna especificación del estado tiene {V} variables")


def room_fix(names, links):
    """Corrector de la sala predicha (torch): sala nueva = vecina de la sala ANTERIOR en la dirección del cruce
    predicho; sin cruce (o sin vecina en esa dirección), la sala no cambia. None si el estado no tiene «cruce».
    Si la sala anterior es desconocida (−1), deja la de la cabeza."""
    names = tuple(names)
    if "cruce" not in names or "sala" not in names or not links:
        return None
    r, c = names.index("sala"), names.index("cruce")
    table = np.zeros((len(links), 5), np.int64)
    for room, lk in enumerate(links):
        table[room, 0] = room
        table[room, 1:] = [t if t else room for t in lk]

    def fix(prev, pred):
        import torch

        t = torch.as_tensor(table, device=pred.device)
        p = prev[:, r]
        known = (p >= 0) & (p < len(links))
        cr = pred[:, c].clamp(0, 4)
        out = pred.clone()
        out[:, r] = torch.where(known, t[p.clamp(0, len(links) - 1), cr], pred[:, r])
        return out

    return fix


def extract_state(spec: StateSpec, vec: np.ndarray, tiles: np.ndarray, aux: np.ndarray) -> np.ndarray:
    """Estado [..., V] (int64) desde vector del mundo [..., F], baldosas [..., 1464] y estado del grabador [..., 8]."""
    vec, tiles, aux = (np.asarray(a) for a in (vec, tiles, aux))
    out = np.zeros((*vec.shape[:-1], len(spec.names)), np.int64)
    for v, (kind, slot) in enumerate(zip(spec.kinds, spec.slots)):
        if kind == "espada":
            out[..., v] = vec[..., _SWORD] != 0
        elif kind == "reja":
            out[..., v] = tiles[..., BG + slot]
        elif kind == "baldosa":
            fg, mod = tiles[..., slot] & 0x1F, tiles[..., BG + slot].astype(np.int64)
            shake = np.where(mod >= 0x80, 16 + np.minimum(mod - 0x80, 15), np.minimum(mod, 15))
            out[..., v] = np.where(fg != 11, LOOSE_FALLEN, shake)
        elif kind == "pocion":
            out[..., v] = (tiles[..., slot] & 0x1F) != 10
        elif kind == "guardia":
            out[..., v] = tiles[..., GUARDS + slot] < TILES
        elif kind == "guardia_muerto":
            out[..., v] = (vec[..., _GROOM] == slot) & (vec[..., _GALIVE] >= 0)
        elif kind == "vida":
            out[..., v] = np.clip(aux[..., 5], 0, 7)
        elif kind == "vida_max":
            out[..., v] = np.clip(vec[..., _HPMAX], 0, 7)
        elif kind == "sala":
            out[..., v] = np.clip(aux[..., 1], 0, 24)
        elif kind == "vivo":
            out[..., v] = vec[..., _ALIVE] < 0
        elif kind == "kid_dir":
            out[..., v] = aux[..., slot] < 0  # 0 = mira a la derecha, 1 = a la izquierda
        elif kind in ("kid_x", "kid_y", "kid_anim", "kid_sword"):
            out[..., v] = np.clip(aux[..., slot], 0, spec.classes[v] - 1)
        elif kind.startswith("g_"):
            here = vec[..., _GROOM] == aux[..., 1]
            if kind == "g_presente":
                val = np.ones_like(here, np.int64)
            elif kind == "g_dir":
                val = (vec[..., slot] < 0).astype(np.int64)
            else:
                val = np.clip(vec[..., slot], 0, spec.classes[v] - 1)
            out[..., v] = np.where(here, val, 0)
        # «cruce» necesita el cuadro anterior: lo llena extract_states (aquí queda 0)
    return out


def extract_states(spec: StateSpec, vec: np.ndarray, tiles: np.ndarray, aux: np.ndarray) -> np.ndarray:
    """Estado [T, V] de una trayectoria (cuadros en orden desde el inicio del nivel).

    Igual que `extract_state` cuadro a cuadro, pero «guardia muerto» se acumula: el motor solo informa del
    guardia de la sala actual, y un guardia muerto sigue muerto al salir de su sala.
    """
    out = extract_state(spec, vec, tiles, aux)
    dead = [v for v, k in enumerate(spec.kinds) if k == "guardia_muerto"]
    if dead and len(out):
        out[:, dead] = np.maximum.accumulate(out[:, dead], axis=0)
    if "cruce" in spec.kinds and len(out) > 1:
        c = spec.kinds.index("cruce")
        room = np.asarray(aux)[:, 1].astype(np.int64)
        for t in np.flatnonzero(room[1:] != room[:-1]) + 1:
            a, b = int(room[t - 1]), int(room[t])
            lk = spec.links[a] if 0 < a < len(spec.links) else ()
            out[t, c] = lk.index(b) + 1 if b and b in lk else 0
    return out
