"""Agente genético: aprende a jugar el nivel 1 desde el inicio hasta recoger la espada (sala 15).

Cada individuo es una lista de macro-genes (acción 0..17, duración 1..16 pasos) que se decodifica en una
secuencia de máscaras de teclas. Como el motor es determinista, jugar esa secuencia desde el inicio del nivel
con la semilla fija da siempre la misma trayectoria: la aptitud es una función pura de las teclas.

Aptitud = mejor progreso alcanzado en CUALQUIER paso de la trayectoria (morir después de avanzar casi no se
castiga): 1000·espada + 100·(D0 − d(sala)) + 90·(avance dentro de la sala hacia la salida), con d = distancia en
salas hasta la meta por los enlaces del nivel (sin mirar rejas). Desempate: menos pasos. Los últimos
`SAFE_STEPS` pasos antes de morir no cuentan: así no se premia el salto que termina en un foso.

Horizonte largo: congelamiento incremental del prefijo (como Go-Explore). Cuando el mejor individuo llega a
una sala más cercana a la meta (o cada `freeze_every` generaciones si avanzó dentro de la sala), sus teclas
hasta ese punto se fijan como prefijo y solo se evoluciona el sufijo desde ahí.

Metas (`--goal`): espada (la original), nivel (por etapas: espada → matar al guardia de la sala 3 → placa de
la salida → entrar por la puerta, `level_complete`), pociones (beber cada poción y volver a entrar a su sala) y
salida (genérica, cualquier nivel 1–14 con `--level`: salas hacia la sala de salida, `MetaSalida`).
Ejemplo de la meta salida: run MOTOR_WORLD SALIDA --goal salida --level 7 --macros --workers 60
(`--mejoras`: segunda ronda; ver MetaSalida, SAFE_GUARD y `unfreeze_after` en evolve).

Uso (laptop, 16 procesos):
  python -m popwm.agents.genetico run MOTOR_WORLD SALIDA --minutes 45 --workers 16
  python -m popwm.agents.genetico run MOTOR_WORLD SALIDA --goal nivel --tag nivel --macros \\
      --prefix-from SALIDA/mejor_teclas.json
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from popwm.actions import ACTIONS, State, action_of, mask_of

MAX_DURATION = 16
MAX_GENES = 150
SAFE_STEPS = 36  # 3 s: el progreso de los últimos pasos antes de morir no cuenta (y no se congela ahí)
SAFE_GUARD = 60  # con --mejoras: si lo mata un guardia de su sala, se descartan 5 s en vez de 3
FREEZE_MARGIN = 6  # al congelar por estancamiento se corta unos pasos antes del mejor punto
X0, X1, Y0, Y1 = 58, 198, 55, 181  # columnas 0..9 y pisos 0..2 de una sala (ver agents/cells.py)
IN_ROOM = 90.0  # peso del avance dentro de la sala (< 100: cambiar de sala siempre manda)

_MASKS = np.array([mask_of(a) for a in ACTIONS], np.uint8)
# Pesos de las acciones al crear genes: correr, paso cuidadoso, salto con carrera, saltar hacia arriba.
# Índice = 6·horizontal + 2·vertical + shift (orden de popwm.actions.ACTIONS).
ACTION_WEIGHTS = np.array([
    1.0, 1.0,   # nada, shift (recoger)
    1.5, 1.5,   # arriba, arriba+shift (trepar, agarrarse)
    1.0, 0.5,   # abajo, abajo+shift
    3.0, 2.0,   # izquierda, izquierda+shift (paso cuidadoso)
    2.0, 1.0,   # izquierda+arriba (salto), +shift
    0.5, 0.5,   # izquierda+abajo, +shift
    3.0, 2.0,   # derecha, derecha+shift
    2.0, 1.0,   # derecha+arriba, +shift
    0.5, 0.5,   # derecha+abajo, +shift
])
ACTION_P = ACTION_WEIGHTS / ACTION_WEIGHTS.sum()
assert len(ACTION_WEIGHTS) == len(ACTIONS)

# Macro-genes de combate (índices 18..21): la tecla se pulsa y se suelta en pasos alternos, porque un golpe o
# un paso de esgrima se dispara al pulsar, no al mantener. golpe = shift; avanzar/retroceder = derecha/izquierda
# (según hacia dónde mire el príncipe); bloquear = arriba.
GOLPE = len(ACTIONS)
_MACROS = (("shift",), ("right",), ("left",), ("up",))
PATTERNS = [np.array([m], np.uint8) for m in _MASKS] + [np.array([mask_of(k), 0], np.uint8) for k in _MACROS]
MACRO_WEIGHTS = np.r_[ACTION_WEIGHTS, 3.0, 1.5, 1.5, 1.0]
MACRO_P = MACRO_WEIGHTS / MACRO_WEIGHTS.sum()

Gene = tuple[int, int]  # (índice de acción o macro, duración en pasos)


# ---------------------------------------------------------------- genoma

def random_gene(rng: np.random.Generator, p: np.ndarray = ACTION_P) -> Gene:
    return int(rng.choice(len(p), p=p)), int(rng.integers(1, MAX_DURATION + 1))


def random_genome(rng: np.random.Generator, n_genes: int, p: np.ndarray = ACTION_P) -> list[Gene]:
    return [random_gene(rng, p) for _ in range(max(1, n_genes))]


def decode(genes: list[Gene]) -> np.ndarray:
    """Máscaras de teclas paso a paso (uint8, las mismas que recibe el motor)."""
    if not genes:
        return np.zeros(0, np.uint8)
    acts, durs = zip(*genes)
    if max(acts) < len(ACTIONS):
        return np.repeat(_MASKS[list(acts)], durs)
    return np.concatenate([np.resize(PATTERNS[a], d) for a, d in genes]).astype(np.uint8)


def split(genes: list[Gene], steps: int) -> tuple[list[Gene], list[Gene]]:
    """Corta el genoma en el paso `steps`: decode(cabeza) + decode(cola) == decode(genes)."""
    head, tail, t = [], [], 0
    for a, d in genes:
        if t + d <= steps:
            head.append((a, d))
        elif t >= steps:
            tail.append((a, d))
        else:
            k = steps - t
            head.append((a, k))
            if len(PATTERNS[a]) > 1 and k % 2:  # macro cortado en fase impar: el paso que sigue es «soltar»
                tail.append((0, 1))
                if d - k - 1 > 0:
                    tail.append((a, d - k - 1))
            else:
                tail.append((a, d - k))
        t += d
    return head, tail


def mutate(genes: list[Gene], rng: np.random.Generator, p: np.ndarray = ACTION_P) -> list[Gene]:
    """Cambia acción o duración de algunos genes; a veces inserta o borra un gen."""
    g = list(genes) or [random_gene(rng, p)]
    rate = min(0.5, 2.0 / len(g))
    for i in range(len(g)):
        if rng.random() < rate:
            a, d = g[i]
            if rng.random() < 0.5:
                a = random_gene(rng, p)[0]
            else:
                d = int(np.clip(d + rng.integers(-5, 6), 1, MAX_DURATION))
            g[i] = (a, d)
    if rng.random() < 0.3 and len(g) < MAX_GENES:
        g.insert(int(rng.integers(0, len(g) + 1)), random_gene(rng, p))
    if rng.random() < 0.3 and len(g) > 1:
        del g[int(rng.integers(0, len(g)))]
    return g[:MAX_GENES]


def crossover(a: list[Gene], b: list[Gene], rng: np.random.Generator) -> list[Gene]:
    """Un punto, en la misma posición de gen en ambos padres."""
    i = int(rng.integers(1, max(1, min(len(a), len(b))) + 1))
    return (list(a[:i]) + list(b[i:]))[:MAX_GENES] or [random_gene(rng)]


# ---------------------------------------------------------------- progreso

@dataclass(frozen=True)
class Mapa:
    """Distancia en salas hasta la meta y por dónde se sale de cada sala hacia ella."""

    dist: dict[int, int]
    exits: dict[int, tuple[int, ...]]  # 0 izquierda, 1 derecha, 2 arriba, 3 abajo
    start: int
    goal: int
    goal_xy: tuple[int, int] | None = None  # dentro de la sala meta: acercarse a este punto (la espada)
    d0: int = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "d0", self.dist[self.start])

    @classmethod
    def from_links(cls, links: dict, start: int, goal: int, goal_xy=None) -> "Mapa":
        """BFS hacia atrás desde la meta por los enlaces (izquierda, derecha, arriba, abajo) de cada sala."""
        dist, exits = room_distances(links, (goal,))
        return cls(dist, exits, start, goal, goal_xy)

    def tracker(self) -> "_EspadaTracker":
        return _EspadaTracker(self)

    def stage(self, room: int, sword: bool) -> float:
        """Nivel grueso: salas ganadas (×100) y la espada (+1000)."""
        return 1000.0 * bool(sword) + 100.0 * (self.d0 - self.dist.get(room, self.d0 + 1))

    def progress(self, room: int, x: int, y: int, sword: bool) -> float:
        fx = min(1.0, max(0.0, (x - X0) / (X1 - X0)))
        fy = min(1.0, max(0.0, (y - Y0) / (Y1 - Y0)))
        if sword:
            inside = 0.0
        elif room == self.goal and self.goal_xy:
            gx, gy = self.goal_xy
            inside = 1.0 - 0.5 * (abs(x - gx) / (X1 - X0) + abs(y - gy) / (Y1 - Y0))
        else:
            axis = {0: 1.0 - fx, 1: fx, 2: 1.0 - fy, 3: fy}
            ex = self.exits.get(room, ())
            inside = sum(axis[e] for e in ex) / len(ex) if ex else 0.0
        return self.stage(room, sword) + IN_ROOM * min(1.0, max(0.0, inside))


def room_distances(links: dict, goals) -> tuple[dict[int, int], dict[int, tuple[int, ...]]]:
    """Distancia en salas desde cada sala hasta la meta más cercana de `goals`, y por qué bordes se sale hacia
    ella (0 izquierda, 1 derecha, 2 arriba, 3 abajo). BFS hacia atrás por los enlaces; no mira rejas."""
    back: dict[int, list[int]] = {}
    for room, targets in links.items():
        for t in targets:
            if t:
                back.setdefault(t, []).append(room)
    dist, queue = {g: 0 for g in goals}, deque(goals)
    while queue:
        r = queue.popleft()
        for p in back.get(r, ()):
            if p not in dist:
                dist[p] = dist[r] + 1
                queue.append(p)
    exits = {r: tuple(k for k, t in enumerate(links.get(r, ())) if t and dist.get(t, -9) == d - 1)
             for r, d in dist.items()}
    return dist, exits


def _toward_exits(exits: tuple[int, ...], x: int, y: int) -> float:
    """Fracción recorrida hacia los bordes de salida (promedio si hay varios), en [0, 1]."""
    if not exits:
        return 0.0
    fx = min(1.0, max(0.0, (x - X0) / (X1 - X0)))
    fy = min(1.0, max(0.0, (y - Y0) / (Y1 - Y0)))
    axis = {0: 1.0 - fx, 1: fx, 2: 1.0 - fy, 3: fy}
    return sum(axis[e] for e in exits) / len(exits)


# Enlaces que una reja cierra para siempre desde el lado de llegada: al entrar al nivel 1 se cierra la reja 5·c9
# (frontera 5|1, docs/auditoria_consistencia.md § 0.2), así que «sala 1 → izquierda → sala 5» no es un camino.
BLOQUEADOS = {1: {(1, 5)}}


def _open_links(links: dict, blocked=()) -> dict:
    """Enlaces del nivel sin los pares (sala, destino) de `blocked`."""
    blocked = set(blocked)
    return {r: tuple(0 if (r, t) in blocked else t for t in ts) for r, ts in links.items()}


def _closeness(x: int, y: int, xy) -> float:
    gx, gy = xy
    return min(1.0, max(0.0, 1.0 - 0.5 * (abs(x - gx) / (X1 - X0) + abs(y - gy) / (Y1 - Y0))))


def _xy(obj) -> tuple[int, int]:
    """Centro de la baldosa (columna, fila) de un objeto del nivel, en coordenadas del príncipe."""
    return X0 + 14 * obj.col + 7, (Y0, 118, Y1)[obj.row]


class _EspadaTracker:
    """Meta 1: recoger la espada (lo que hacía el agente desde el principio)."""

    done_reason = "sword"

    def __init__(self, mapa: Mapa):
        self.mapa, self.best_room = mapa, None

    def observe(self, fr) -> tuple[float, float, bool]:
        st, sword = State.from_frame(fr), fr.world.has_sword
        if self.best_room is None or self.mapa.stage(st.room, False) > self.mapa.stage(self.best_room, False):
            self.best_room = int(st.room)
        return self.mapa.progress(st.room, st.x, st.y, sword), self.mapa.stage(st.room, sword), bool(sword)

    def info(self) -> dict:
        d = self.mapa.dist.get(self.best_room)
        return {"room_best": self.best_room, "rooms_left": d,
                "label": f"sala {self.best_room} (faltan {d})" if d else f"sala {self.best_room}"}


ETAPAS = ("espada", "guardia", "salida", "puerta", "nivel completo")


@dataclass(frozen=True)
class MetaNivel:
    """Completar el nivel por etapas: 0 espada → 1 matar al guardia → 2 placa de la salida (la puerta empieza a
    abrirse) → 3 entrar por la puerta → 4 `end == level_complete`.

    progreso = 1000·etapa + avance dentro de la etapa (< 1000). Dentro de cada etapa: salas ganadas hacia la
    sala de la etapa (×100) y avance en la sala; con el guardia, además acercarse (×50) y cada punto de vida
    que pierde (×60); con la puerta abriéndose, cuánto se abrió (×200) y acercarse a ella (×500).
    """

    espada: Mapa
    guardia: Mapa
    salida: Mapa
    guard_room: int
    exit_room: int
    door_slot: int  # índice de baldosa de la puerta de salida: su valor bg crece al abrirse (0 … 43)
    door_xy: tuple[int, int]

    done_reason = "level_complete"

    @classmethod
    def from_level(cls, lv, blocked=()) -> "MetaNivel":
        links = _open_links(lv.links, blocked)
        sword = next(o for o in lv.objects if o.kind == "espada")
        door = next(o for o in lv.objects if o.kind == "puerta_salida_izq")
        door_slot = (door.room - 1) * 30 + door.row * 10 + door.col
        plates = [o for o in lv.objects if o.kind == "placa_abre" and o.room == door.room]
        opens = [o for o in plates if (door.room, door_slot % 30) in lv.plates.get((o.room, o.row * 10 + o.col), ())]
        plate = (opens or plates or [door])[0]
        to_exit, _ = room_distances(links, (door.room,))
        guard_room = min(lv.guards, key=lambda r: to_exit.get(r, 99))  # el guardia que cierra el paso a la salida
        return cls(Mapa.from_links(links, lv.start_room, sword.room, _xy(sword)),
                   Mapa.from_links(links, sword.room, guard_room),
                   Mapa.from_links(links, sword.room, door.room, _xy(plate)),
                   guard_room, door.room, door_slot, (X0 + 14 * door.col + 14, (Y0, 118, Y1)[door.row]))

    def tracker(self) -> "_NivelTracker":
        return _NivelTracker(self)


class _NivelTracker:
    done_reason = MetaNivel.done_reason

    def __init__(self, meta: MetaNivel):
        self.m, self.etapa, self.hp_lost, self.door = meta, 0, 0, 0

    def observe(self, fr) -> tuple[float, float, bool]:
        m, st, w = self.m, State.from_frame(fr), fr.world
        self.door = w.modifier(m.exit_room, m.door_slot % 30)
        if self.etapa == 0 and w.has_sword:
            self.etapa = 1
        if self.etapa == 1 and w.guard_room == m.guard_room:
            if w.guard_alive >= 0:
                self.etapa = 2
            elif 0 < w.guard_hp_max < 100:
                self.hp_lost = max(self.hp_lost, min(w.guard_hp_max, max(0, w.guard_hp_max - w.guard_hp)))
        if self.etapa == 2 and self.door > 0:
            self.etapa = 3
        if fr.end == "level_complete":
            self.etapa = 4
        room, x, y = st.room, st.x, st.y
        if self.etapa == 0:
            inside, coarse = m.espada.progress(room, x, y, False), m.espada.stage(room, False)
        elif self.etapa == 1:
            inside, coarse = m.guardia.progress(room, x, y, False), m.guardia.stage(room, False)
            if room == m.guard_room and w.guard_room == m.guard_room:
                inside += 50.0 * min(1.0, max(0.0, 1.0 - abs(x - w.guard_x) / (X1 - X0)))
            inside += 60.0 * self.hp_lost
            coarse += 60.0 * self.hp_lost  # cada golpe que acierta es un hito: se puede congelar ahí
        elif self.etapa == 2:
            inside, coarse = m.salida.progress(room, x, y, False), m.salida.stage(room, False)
        elif self.etapa == 3:
            near = _closeness(x, y, m.door_xy) if room == m.exit_room else 0.0
            inside, coarse = 200.0 * min(1.0, self.door / 43) + 500.0 * near, 0.0
        else:
            inside, coarse = 0.0, 0.0
        base = 1000.0 * self.etapa
        return base + min(999.0, max(0.0, inside)), base + min(999.0, max(0.0, coarse)), self.etapa == 4

    def info(self) -> dict:
        extra = f" (guardia −{self.hp_lost})" if self.etapa == 1 and self.hp_lost else ""
        return {"etapa": self.etapa, "etapa_nombre": ETAPAS[self.etapa], "guardia_hp_perdidos": self.hp_lost,
                "puerta": self.door, "label": ETAPAS[self.etapa] + extra}


@dataclass(frozen=True)
class MetaPociones:
    """Beber pociones y volver a entrar a la sala donde se bebió cada una (persistencia para el modelo).

    progreso = 300·bebidas + 200·regresos (uno por poción) + guía < 200: 15·(10 − salas hasta el objetivo más
    cercano) + 15·avance en la sala. Objetivos: pociones sin beber; la sala de una poción bebida de la que ya se
    salió; y, recién bebida, las salas vecinas (para salir).
    """

    links: dict
    potions: tuple  # ((sala, índice de baldosa en el nivel, (x, y)), …)

    done_reason = "pociones"

    @classmethod
    def from_level(cls, lv, blocked=()) -> "MetaPociones":
        pots = tuple((o.room, (o.room - 1) * 30 + o.row * 10 + o.col, _xy(o))
                     for o in sorted(lv.objects, key=lambda o: (o.room, o.row, o.col)) if o.kind == "pocion")
        return cls(_open_links(lv.links, blocked), pots)

    def tracker(self) -> "_PocionesTracker":
        return _PocionesTracker(self)


class _PocionesTracker:
    done_reason = MetaPociones.done_reason

    def __init__(self, meta: MetaPociones):
        self.m, self.drunk, self.left, self.back, self._cache = meta, set(), set(), set(), {}

    def _dist(self, targets: frozenset):
        if targets not in self._cache:
            self._cache[targets] = room_distances(self.m.links, tuple(sorted(targets)))
        return self._cache[targets]

    def observe(self, fr) -> tuple[float, float, bool]:
        st, w = State.from_frame(fr), fr.world
        room = int(st.room)
        for i, (r, slot, _) in enumerate(self.m.potions):
            if i not in self.drunk:
                if room == r and w.tiles[slot] & 0x1F != 10:  # la poción desapareció con el príncipe en su sala
                    self.drunk.add(i)
            elif i not in self.back:
                if room != r:
                    self.left.add(i)
                elif i in self.left:
                    self.back.add(i)
        events = 300.0 * len(self.drunk) + 200.0 * len(self.back)
        undrunk = [i for i in range(len(self.m.potions)) if i not in self.drunk]
        targets = {self.m.potions[i][0] for i in undrunk}
        for i in self.drunk - self.back:
            r = self.m.potions[i][0]
            targets |= {r} if i in self.left else {t for t in self.m.links.get(r, ()) if t}
        if not targets:
            return events + 165.0, events + 150.0, len(self.back) == len(self.m.potions)
        dist, exits = self._dist(frozenset(targets))
        d = min(dist.get(room, 10), 10)
        here = [self.m.potions[i][2] for i in undrunk if self.m.potions[i][0] == room]
        if here:
            inside = max(_closeness(st.x, st.y, xy) for xy in here)
        else:
            inside = _toward_exits(exits.get(room, ()), st.x, st.y)
        coarse = events + 15.0 * (10 - d)
        return coarse + 15.0 * inside, coarse, False

    def info(self) -> dict:
        return {"bebidas": len(self.drunk), "regresos": len(self.back),
                "salas_bebidas": sorted(self.m.potions[i][0] for i in self.drunk),
                "salas_regreso": sorted(self.m.potions[i][0] for i in self.back),
                "label": f"{len(self.drunk)} bebidas, {len(self.back)} regresos"}


def fitness(progress: float, t_best: int) -> float:
    """Más progreso es mejor; a igual progreso, llegar en menos pasos."""
    return float(progress) - 1e-4 * float(t_best)


def _level(engine, level: int):
    from popwm.agents.cells import level_file
    from popwm.game.level import Level

    return Level.from_bytes(level_file(engine, level).read_bytes())


def mapa_nivel(engine, level: int = 1) -> Mapa:
    """Mapa del nivel con la meta en la sala de la espada."""
    lv = _level(engine, level)
    sword = next(o for o in lv.objects if o.kind == "espada")
    return Mapa.from_links(lv.links, lv.start_room, sword.room, _xy(sword))


def meta_nivel(engine, level: int = 1) -> "MetaNivel":
    return MetaNivel.from_level(_level(engine, level), BLOQUEADOS.get(level, ()))


def meta_pociones(engine, level: int = 1) -> "MetaPociones":
    return MetaPociones.from_level(_level(engine, level), BLOQUEADOS.get(level, ()))


# ---------------------------------------------------------------- meta «salida»: cualquier nivel 1–14

# Salidas que no son una puerta (valores por defecto de `custom` en SDLPoP, data.h): nivel 6 = caer por el piso
# de la sala 1 (falling_exit_room); nivel 12 = entrar corriendo a la sala 23 (tbl_seamless_exit); nivel 14 = la
# princesa en la sala 5 (win_room, fin «victory»).
SALIDAS_ESPECIALES = {6: (1, "caida"), 12: (23, "sala"), 14: (5, "victoria")}
# Niveles cuya puerta de salida se abre al matar a un guardia (seg006: la muerte de Jaffar abre la del 13).
PUERTA_POR_GUARDIA = {13}
FINES_OK = ("level_complete", "victory")


def _reachable(links: dict, start: int) -> dict[int, int]:
    """Salas alcanzables desde `start` por los enlaces (BFS hacia adelante) → distancia."""
    seen, queue = {start: 0}, deque([start])
    while queue:
        r = queue.popleft()
        for t in links.get(r, ()):
            if t and t not in seen:
                seen[t] = seen[r] + 1
                queue.append(t)
    return seen


def exit_of(lv, level: int):
    """Sala de salida del nivel → (sala, tipo, objeto puerta o None).

    Tipos: «puerta» (la puerta de nivel que abre una placa, alcanzable desde la sala inicial; si ninguna la abre
    una placa, la primera que no está en la sala inicial, que es la de entrada), «caida», «sala» y «victoria»
    (SALIDAS_ESPECIALES) y «lejana» (sin puerta: la sala alcanzable más lejana del inicio, heurística).
    """
    if level in SALIDAS_ESPECIALES:
        room, kind = SALIDAS_ESPECIALES[level]
        return room, kind, None
    reach = _reachable(lv.links, lv.start_room)
    doors = [o for o in lv.objects if o.kind == "puerta_salida_izq" and o.room in reach]
    linked = {t for ts in lv.plates.values() for t in ts}
    cands = ([d for d in doors if (d.room, d.row * 10 + d.col) in linked]
             or [d for d in doors if d.room != lv.start_room] or doors)
    if not cands:
        return max(reach, key=lambda r: (reach[r], r)), "lejana", None
    return cands[0].room, "puerta", cands[0]


@dataclass(frozen=True)
class MetaSalida:
    """Completar cualquier nivel: llegar a la sala de salida y salir (`end` = level_complete o victory).

    progreso = 5000·nivel completo + 1000·espada + 1000·puerta abierta (si hay placa) + w·[(D0 − d) + 0,45·avance
    en la sala + 0,2·apertura de la puerta + 0,03·salas nuevas (tope 10)], con d = distancia en salas (BFS por
    los enlaces, sin rejas) hasta el objetivo de la etapa: la sala de la espada mientras no la tenga (si el nivel
    tiene espada y el príncipe empieza sin ella, lo que se ve en el primer cuadro; en la práctica solo el
    nivel 1); luego la sala de la placa que abre la puerta de salida, mientras la puerta siga cerrada (niveles
    2, 4, 11 y 13 la tienen en otra sala); luego la sala de salida. w = 100 (menos si D0 > 9, para que la fase quepa en < 1000). Lo que no es
    sala ganada suma < w: cambiar de sala siempre manda. En la sala de salida, el avance es acercarse a la
    puerta (o al piso, en la caída del nivel 6). Morir no resta: el agente usa el máximo sobre la trayectoria.
    """

    level: int
    links: dict
    start: int
    exit_room: int
    exit_kind: str
    door_slot: int  # baldosa de la puerta de salida en el nivel ((sala−1)·30 + fila·10 + col); −1 si no hay
    door_xy: tuple | None
    sword_room: int  # 0 = no hay espada que buscar
    sword_xy: tuple | None
    to_sword: tuple  # (dist, exits) hacia la sala de la espada
    to_exit: tuple  # (dist, exits) hacia la sala de salida
    plate_room: int  # sala de la placa que abre la puerta de salida; 0 = no hay
    plate_xy: tuple | None
    to_plate: tuple
    d0_sword: int
    d0_plate: int
    d0: int | None  # salas hasta la salida desde el inicio o desde la espada (la mayor); None = sin camino
    kill_room: int = 0  # con --mejoras en PUERTA_POR_GUARDIA: sala del guardia cuya muerte abre la puerta
    to_kill: tuple = ({}, {})
    d0_kill: int = 0
    mejoras: bool = False  # segunda ronda: placa con más peso, etapa «guardia» en el 13, cola de 60 pasos

    done_reason = "level_complete"

    @property
    def safe_guard(self) -> int:
        """Pasos descartados antes de morir a manos de un guardia de la misma sala (0 = como antes)."""
        return SAFE_GUARD if self.mejoras else 0

    @classmethod
    def from_level(cls, lv, level: int, blocked=(), mejoras: bool = False) -> "MetaSalida":
        links = _open_links(lv.links, blocked)
        room, kind, door = exit_of(lv, level)
        sword = next((o for o in lv.objects if o.kind == "espada"), None)
        to_exit = room_distances(links, (room,))
        to_sword = room_distances(links, (sword.room,)) if sword else ({}, {})
        slot = (door.room, door.row * 10 + door.col) if door else None
        plates = sorted((to_exit[0].get(r, 99), r, t) for (r, t), ts in lv.plates.items() if slot in ts)
        plate = type(door)(plates[0][1], plates[0][2] // 10, plates[0][2] % 10, "placa") if plates else None
        to_plate = room_distances(links, (plate.room,)) if plate else ({}, {})
        ds = [to_exit[0].get(r) for r in (lv.start_room, sword.room if sword else 0, plate.room if plate else 0)]
        ds = [d for d in ds if d is not None]
        dp = [to_plate[0].get(r) for r in (lv.start_room, sword.room if sword else 0)] if plate else []
        dp = [d for d in dp if d is not None]
        kill, to_kill, dk = 0, ({}, {}), 0
        if mejoras and level in PUERTA_POR_GUARDIA and lv.guards:
            kill = min(lv.guards, key=lambda r: (to_exit[0].get(r, 99), r))
            to_kill = room_distances(links, (kill,))
            dk = to_kill[0].get(lv.start_room, 0)
            plate, to_plate, dp = None, ({}, {}), []
        return cls(level, links, lv.start_room, room, kind,
                   (door.room - 1) * 30 + door.row * 10 + door.col if door else -1,
                   (X0 + 14 * door.col + 14, (Y0, 118, Y1)[door.row]) if door else None,
                   sword.room if sword else 0, _xy(sword) if sword else None, to_sword, to_exit,
                   plate.room if plate else 0, _xy(plate) if plate else None, to_plate,
                   to_sword[0].get(lv.start_room, 0) if sword else 0, max(dp) if dp else 0, max(ds) if ds else None,
                   kill, to_kill, dk, mejoras)

    def tracker(self) -> "_SalidaTracker":
        return _SalidaTracker(self)


class _SalidaTracker:
    done_reason = MetaSalida.done_reason

    def __init__(self, meta: MetaSalida):
        self.m, self.sword, self.visited, self.door, self.best_d, self.done = meta, None, set(), 0, None, False
        self.killed, self.hp_lost = False, 0

    def observe(self, fr) -> tuple[float, float, bool]:
        m, st, w = self.m, State.from_frame(fr), fr.world
        room, x, y = int(st.room), st.x, st.y
        if self.sword is None:
            self.sword = m.sword_room == 0 or bool(w.has_sword)
        self.sword = self.sword or bool(w.has_sword)
        self.visited.add(room)
        if m.door_slot >= 0:
            self.door = max(self.door, w.modifier(m.exit_room, m.door_slot % 30))
        d_exit = m.to_exit[0].get(room)
        if d_exit is not None and (self.best_d is None or d_exit < self.best_d):
            self.best_d = d_exit
        self.done = self.done or fr.end in FINES_OK
        if m.kill_room and w.guard_room == m.kill_room:
            if w.guard_alive >= 0:
                self.killed = True
            elif 0 < w.guard_hp_max < 100:
                self.hp_lost = max(self.hp_lost, min(w.guard_hp_max, max(0, w.guard_hp_max - w.guard_hp)))
        opened = (bool(m.plate_room) and self.door > 0) or (bool(m.kill_room) and (self.killed or self.door > 0))
        base = 1000.0 * self.sword + 1000.0 * opened
        if self.done:
            return 5000.0 + base + 999.0, 5000.0 + base + 999.0, True
        if not self.sword:
            (dist, exits), d0, target, goal_xy = m.to_sword, m.d0_sword, m.sword_room, m.sword_xy
        elif m.plate_room and not opened:
            (dist, exits), d0, target, goal_xy = m.to_plate, m.d0_plate, m.plate_room, m.plate_xy
        elif m.kill_room and not opened:
            (dist, exits), d0, target, goal_xy = m.to_kill, m.d0_kill, m.kill_room, None
        else:
            (dist, exits), d0, target, goal_xy = m.to_exit, m.d0 or 0, m.exit_room, m.door_xy
        wr = 100.0 if d0 <= 9 else 900.0 / d0
        d = dist.get(room)
        rooms = max(0, d0 - d) if d is not None else 0
        if room == target:
            if target == m.exit_room and m.exit_kind == "caida":
                inside = min(1.0, max(0.0, (y - Y0) / (Y1 - Y0)))
            else:
                inside = _closeness(x, y, goal_xy) if goal_xy else 0.0
        else:
            inside = _toward_exits(exits.get(room, ()), x, y)
        door = min(1.0, self.door / 43) if self.sword else 0.0
        explore = min(10, len(self.visited) - 1)
        coarse = base + min(999.0, wr * rooms)
        if m.mejoras and self.sword and not opened and target == m.kill_room and m.kill_room:
            near = 0.0
            if room == m.kill_room and w.guard_room == m.kill_room:
                near = min(1.0, max(0.0, 1.0 - abs(x - w.guard_x) / (X1 - X0)))
            extra = 0.4 * near + 0.1 * min(4, self.hp_lost) + 0.015 * explore
            coarse += min(999.0 - coarse + base, wr * 0.1 * min(4, self.hp_lost))  # cada golpe es un hito
        elif m.mejoras and self.sword and not opened and m.plate_room:
            extra = 0.75 * inside + 0.02 * explore  # la baldosa de la placa pesa más que el resto de la sala
        else:
            extra = 0.45 * inside + 0.2 * door + 0.03 * explore
        return base + min(999.0, wr * (rooms + extra)), coarse, False

    def info(self) -> dict:
        d = self.best_d
        return {"sala_salida": self.m.exit_room, "tipo_salida": self.m.exit_kind, "salas_faltan": d,
                "espada": bool(self.sword), "salas_visitadas": len(self.visited), "puerta": self.door,
                "completo": self.done,
                "label": "nivel completo" if self.done else
                (f"faltan {d} salas" if d is not None else "sin camino") + ("" if self.sword else " (sin espada)")}


def meta_salida(engine, level: int = 1, mejoras: bool = False) -> MetaSalida:
    return MetaSalida.from_level(_level(engine, level), level, BLOQUEADOS.get(level, ()), mejoras)


# ---------------------------------------------------------------- motor

def simulate(engine, masks, goal, level: int = 1, seed: int = 1) -> dict:
    """Juega las máscaras desde el inicio del nivel y mide el progreso hacia la meta `goal`.

    `goal.tracker()` da un objeto nuevo con `observe(cuadro) → (progreso, etapa gruesa, terminado)` e `info()`.
    Se detiene al morir (hp = 0, animación de muerte o fin «death»), al cumplir la meta, en cualquier otro fin
    del episodio o al acabar las teclas. Los pasos t cuentan teclas ejecutadas (t = 0 es el cuadro inicial).
    """
    from popwm.world import WorldGame

    tr = goal.tracker()
    prog, stage, rooms = [], [], []
    died, done, sword, end, guard_death = False, False, False, "playing", False
    with WorldGame(engine, level, seed) as game:
        fr = game.frame
        for t in range(len(masks) + 1):
            if t:
                fr = game.step(action_of(int(masks[t - 1])))
            st = State.from_frame(fr)
            sword = fr.world.has_sword
            if not rooms or rooms[-1] != st.room:
                rooms.append(int(st.room))
            p, s, done = tr.observe(fr)
            prog.append(p)
            stage.append(s)
            end = fr.end
            if done:
                break
            if fr.end == "death" or st.hp == 0 or fr.world.kid_dying:
                died = True
                guard_death = fr.world.guard_room == st.room and fr.world.guard_room > 0
                break
            if fr.end != "playing":
                break
    steps = len(prog) - 1
    tail = max(SAFE_STEPS, getattr(goal, "safe_guard", 0)) if guard_death else SAFE_STEPS
    valid = max(1, len(prog) - tail) if died else len(prog)  # sin los últimos pasos antes de morir
    t_best = int(np.argmax(prog[:valid]))
    t_stage = int(np.argmax(stage[:valid]))  # primer paso en la etapa gruesa más alta
    return {"progress": float(prog[t_best]), "stage": float(stage[t_stage]), "t_best": t_best,
            "t_stage": t_stage, "steps": steps, "done": bool(done), "sword": bool(sword), "died": died,
            "end": end, "rooms": rooms, "done_reason": tr.done_reason, "safe_tail": tail, **tr.info()}


def _simulate_job(job):
    engine, masks, goal, level, seed = job
    return simulate(engine, masks, goal, level, seed)


# ---------------------------------------------------------------- evolución

def _safe(r: dict, t: int, safe: int) -> bool:
    """¿Se puede congelar en el paso t? Si murió, solo con `safe` pasos de vida después de t; si se acabaron
    las teclas sin morir, basta un tercio (llegar a una sala justo al final del presupuesto no es peligro)."""
    if r.get("died", True):
        return r["steps"] - t >= max(safe, r.get("safe_tail", safe))
    return r["steps"] - t >= safe // 3


def evolve(evaluate, rng: np.random.Generator, *, pop_size: int = 64, generations: int = 100, n_genes: int = 40,
           elite: int = 4, tournament: int = 3, p_cross: float = 0.6, immigrants: float = 0.1,
           freeze_every: int = 10, min_gain: float = 3.0, safe: int = SAFE_STEPS, time_limit: float | None = None,
           on_generation=None, prefix=None, p: np.ndarray = ACTION_P, unfreeze_after: int | None = None) -> dict:
    """Algoritmo genético con congelamiento incremental del prefijo.

    `evaluate(prefijo, sufijos)` devuelve, por sufijo, un dict con progress, stage, t_best, t_stage, steps y
    done; los pasos son globales (prefijo incluido). `on_generation(registro, mejor)` se llama cada generación.
    `prefix`: teclas ya congeladas al empezar (p. ej. el camino hasta la espada); `p`: probabilidades de las
    acciones al crear o mutar genes (ACTION_P = 18 acciones; MACRO_P = además los macro-genes de combate).
    `unfreeze_after`: si el mejor de la generación no mejora en ese número de generaciones, se deshace el
    último congelamiento (vuelta atrás a la etapa anterior, población nueva). None = nunca (como antes).
    """
    t0 = time.monotonic()
    prefix = np.zeros(0, np.uint8) if prefix is None else np.asarray(prefix, np.uint8)
    pop = [random_genome(rng, n_genes, p) for _ in range(pop_size)]
    frozen_stage, frozen_progress, since_freeze = -np.inf, -np.inf, 0
    best, stages, history, total = None, [], [], 0
    saved, stall, gen_best, backtracks = [], 0, -np.inf, 0  # pila de (prefijo, etapa, progreso) para volver atrás
    for gen in range(generations):
        if time_limit is not None and time.monotonic() - t0 > time_limit:
            break
        suffixes = [decode(g) for g in pop]
        res = evaluate(prefix, suffixes)
        total += len(res)
        fit = np.array([fitness(r["progress"], r["t_best"]) for r in res])
        order = np.argsort(-fit, kind="stable")
        b, rb = int(order[0]), res[int(order[0])]
        masks_b = np.r_[prefix, suffixes[b]][: rb["steps"]].astype(np.uint8)
        if best is None or fit[b] > best["fitness"]:
            best = {"fitness": float(fit[b]), "masks": masks_b, "result": rb, "generation": gen}
        if not stages or rb["stage"] > stages[-1]["result"]["stage"]:
            stages.append({"fitness": float(fit[b]), "masks": masks_b, "result": rb, "generation": gen})
        # congelamiento: sala nueva (desde su primer paso) o estancamiento con avance dentro de la sala
        t_freeze = None
        if rb["stage"] > frozen_stage and rb["t_stage"] > len(prefix) and _safe(rb, rb["t_stage"], safe):
            t_freeze = rb["t_stage"]
        elif (since_freeze >= freeze_every and rb["progress"] > frozen_progress + min_gain
              and _safe(rb, rb["t_best"], safe)):
            t_freeze = max(rb["t_best"] - FREEZE_MARGIN, rb["t_stage"])
        frozen = t_freeze is not None and t_freeze > len(prefix)
        stall = 0 if (fit[b] > gen_best + 1e-6 or frozen) else stall + 1
        gen_best = max(gen_best, float(fit[b]))
        back = bool(unfreeze_after) and not frozen and stall >= unfreeze_after and bool(saved)
        rec = {"generation": gen, "best": float(fit[b]), "mean": float(fit.mean()), "progress": rb["progress"],
               "stage": rb["stage"], "rooms": rb.get("rooms"), "sword": bool(rb.get("sword", rb["done"])),
               "prefix_len": int(len(prefix)), "frozen": bool(frozen), "evaluations": len(res),
               "elapsed": round(time.monotonic() - t0, 2), "best_overall": best["fitness"], "label": rb.get("label"),
               "backtrack": back}
        history.append(rec)
        if on_generation:
            on_generation(rec, best)
        if rb["done"]:
            break
        if back:
            prefix, frozen_stage, frozen_progress = saved.pop()
            since_freeze, stall, gen_best, backtracks = 0, 0, -np.inf, backtracks + 1
            pop = [random_genome(rng, n_genes, p) for _ in range(pop_size)]
            continue
        if frozen:
            if unfreeze_after:
                saved.append((prefix, frozen_stage, frozen_progress))
            head, tail = split(pop[b], t_freeze - len(prefix))
            prefix = np.r_[prefix, decode(head)].astype(np.uint8)
            frozen_stage, frozen_progress, since_freeze = rb["stage"], rb["progress"], 0
            tail = tail or [random_gene(rng, p)]
            n_mut = pop_size // 2
            pop = [tail] + [mutate(tail, rng, p) for _ in range(n_mut)]
            pop += [random_genome(rng, n_genes, p) for _ in range(pop_size - len(pop))]
            continue
        since_freeze += 1

        def pick() -> int:
            idx = rng.integers(0, len(pop), tournament)
            return int(idx[np.argmax(fit[idx])])

        new = [list(pop[int(i)]) for i in order[:elite]]
        n_imm = int(round(immigrants * pop_size))
        while len(new) < pop_size - n_imm:
            child = crossover(pop[pick()], pop[pick()], rng) if rng.random() < p_cross else list(pop[pick()])
            new.append(mutate(child, rng, p))
        new += [random_genome(rng, n_genes, p) for _ in range(pop_size - len(new))]
        pop = new
    return {"best": best, "stages": stages, "history": history, "evaluations": total,
            "prefix_len": int(len(prefix)), "elapsed": time.monotonic() - t0, "backtracks": backtracks}


# ---------------------------------------------------------------- corrida real y registros

def _dump(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _summary(entry: dict, level: int, seed: int) -> dict:
    r = entry["result"]
    skip = ("progress", "stage", "t_best", "t_stage", "steps", "done_reason")
    return {"level": level, "seed": seed, "generation": entry["generation"], "fitness": entry["fitness"],
            "progress": r["progress"], "steps": int(len(entry["masks"])),
            **{k: v for k, v in r.items() if k not in skip}, "masks": entry["masks"].tolist()}


def _end_reason(r: dict) -> str:
    if r["done"]:
        return r["done_reason"]
    if r["died"]:
        return "death"
    return r["end"] if r["end"] != "playing" else "step_limit"


def write_registros(engine, out, episodes: list[dict], level: int, seed: int) -> Path:
    """Guarda trayectorias en el formato de popwm.data.export (semilla + teclas + md5 del motor --world)."""
    from popwm.data.export import FORMAT, regenerate_digest
    from popwm.world import WORLD_FIELDS

    cols = ",".join(WORLD_FIELDS)
    seqs = [np.asarray(e["masks"], np.uint8) for e in episodes]
    md5 = [regenerate_digest(engine, level, seed, 0, True, np.zeros(0, np.uint8), s, cols) for s in seqs]
    metas = [{"job": "genetico", "end_reason": e["end_reason"], "episode_id": e["episode_id"], "level": level,
              "seed": seed, "steps": int(len(s)), "group": "genetico", **e.get("extra", {})}
             for e, s in zip(episodes, seqs)]
    offsets = np.zeros(len(seqs) + 1, np.int64)
    offsets[1:] = np.cumsum([len(s) for s in seqs])
    n = len(seqs)
    data = {
        "episode_id": np.array([e["episode_id"] for e in episodes], dtype="U32"),
        "level": np.full(n, level, np.int16), "seed": np.full(n, seed, np.int64),
        "death_tail": np.zeros(n, np.int16), "prefix_len": np.zeros(n, np.int32),
        "steps": np.array([len(s) for s in seqs], np.int32), "has_world": np.ones(n, bool),
        "world_cols": np.array([cols] * n, dtype=str), "rel": np.array(["genetico"] * n, dtype=str),
        "md5": np.array(md5, dtype="U32").reshape(n, 4),
        "masks": np.concatenate(seqs) if seqs else np.zeros(0, np.uint8), "offsets": offsets,
        "manifests": np.array(json.dumps(metas, ensure_ascii=False)), "format": np.array(FORMAT),
    }
    out = Path(out)
    tmp = out.with_name(out.name + ".partial.npz")
    np.savez_compressed(tmp, **data)
    os.replace(tmp, out)
    return out


GOALS = {"espada": mapa_nivel, "nivel": meta_nivel, "pociones": meta_pociones, "salida": meta_salida}


def run(engine, out, minutes: float = 45, level: int = 1, seed: int = 1, pop_size: int = 80, workers: int = 16,
        max_suffix: int = 600, n_genes: int = 40, rng_seed: int = 0, freeze_every: int = 10,
        generations: int = 100000, goal: str = "espada", tag: str = "", prefix_from=None,
        macros: bool = False, mejoras: bool = False, unfreeze_after: int | None = None) -> dict:
    """Corrida completa: evoluciona, guarda curva{_tag}.json y mejor{_tag}_teclas.json en cada generación, y al
    final los registros de las trayectorias élite (una por etapa de mejora) verificados con el motor.

    goal: espada | nivel | pociones | salida (cualquier nivel). prefix_from: JSON con "masks" (p. ej. mejor_teclas.json de la espada) que
    se usa como prefijo congelado inicial. macros: agrega los macro-genes de combate (golpe, avanzar, bloquear).
    """
    from popwm.data.export import verify_logs

    engine, out = Path(engine).resolve(), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sfx = f"_{tag}" if tag else ""
    meta = meta_salida(engine, level, mejoras) if goal == "salida" else GOALS[goal](engine, level)
    if mejoras and unfreeze_after is None:
        unfreeze_after = 15
    prefix = (np.asarray(json.loads(Path(prefix_from).read_text(encoding="utf-8"))["masks"], np.uint8)
              if prefix_from else np.zeros(0, np.uint8))
    params = {"level": level, "seed": seed, "goal": goal, "pop_size": pop_size, "workers": workers,
              "max_suffix": max_suffix, "n_genes": n_genes, "rng_seed": rng_seed, "freeze_every": freeze_every,
              "minutes": minutes, "safe_steps": SAFE_STEPS, "max_duration": MAX_DURATION, "macros": macros,
              "prefix_from": str(prefix_from) if prefix_from else None, "prefix_len": int(len(prefix)),
              "mejoras": mejoras, "unfreeze_after": unfreeze_after}
    if isinstance(meta, Mapa):
        params.update({"d0": meta.d0, "goal_room": meta.goal,
                       "dist": {str(k): v for k, v in sorted(meta.dist.items())}})
    elif isinstance(meta, MetaSalida):
        params.update({"d0": meta.d0, "start_room": meta.start, "exit_room": meta.exit_room,
                       "exit_kind": meta.exit_kind, "sword_room": meta.sword_room,
                       "plate_room": meta.plate_room, "kill_room": meta.kill_room,
                       "dist": {str(k): v for k, v in sorted(meta.to_exit[0].items())}})
    curve: list[dict] = []
    t0 = time.monotonic()

    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        def evaluate(pre, suffixes):
            jobs = [(str(engine), np.r_[pre, s[:max_suffix]].astype(np.uint8), meta, level, seed) for s in suffixes]
            return list(pool.map(_simulate_job, jobs))

        def on_generation(rec, best):
            curve.append(rec)
            _dump(out / f"curva{sfx}.json", {"params": params, "generations": curve})
            if best["generation"] == rec["generation"]:
                _dump(out / f"mejor{sfx}_teclas.json", _summary(best, level, seed))
            print(f"gen {rec['generation']:4d} mejor {rec['best']:8.2f} media {rec['mean']:8.2f} "
                  f"[{rec['label']}] salas {rec['rooms']} prefijo {rec['prefix_len']} "
                  f"{'CONGELA' if rec['frozen'] else ''} {rec['elapsed']:.0f} s", flush=True)

        res = evolve(evaluate, np.random.default_rng(rng_seed), pop_size=pop_size, generations=generations,
                     n_genes=n_genes, freeze_every=freeze_every, time_limit=minutes * 60,
                     on_generation=on_generation, prefix=prefix, p=MACRO_P if macros else ACTION_P,
                     unfreeze_after=unfreeze_after)
    wall = time.monotonic() - t0
    best = res["best"]
    _dump(out / f"mejor{sfx}_teclas.json", _summary(best, level, seed))
    entries = list(res["stages"])
    if not any(e is best or e["fitness"] == best["fitness"] for e in entries):
        entries.append(best)
    episodes = []
    for i, e in enumerate(entries):
        r = e["result"]
        episodes.append({"masks": e["masks"], "episode_id": f"genetico{sfx}_{i:02d}_g{e['generation']:04d}",
                         "end_reason": _end_reason(r),
                         "extra": {"goal": goal, "generation": e["generation"], "fitness": e["fitness"],
                                   "rooms": r["rooms"], "label": r.get("label")}})
    reg = write_registros(engine, out / f"registros_genetico{sfx}.npz", episodes, level, seed)
    ver = verify_logs(reg, engine, indices=list(range(len(episodes))), workers=min(workers, len(episodes)))
    summary = {"params": params, "generations": len(res["history"]), "evaluations": res["evaluations"],
               "wall_s": round(wall, 1), "evals_per_s": round(res["evaluations"] / max(wall, 1e-9), 2),
               "best": {k: v for k, v in _summary(best, level, seed).items() if k != "masks"},
               "stages": [{"generation": e["generation"], "fitness": e["fitness"], "label": e["result"].get("label"),
                           "rooms": e["result"]["rooms"], "steps": int(len(e["masks"]))} for e in entries],
               "final_prefix_len": res["prefix_len"], "backtracks": res["backtracks"], "verify": ver}
    _dump(out / f"resumen{sfx}.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "params"}, ensure_ascii=False), flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(prog="popwm.agents.genetico", description="Agente genético (niveles 1–14)")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("engine", type=Path)
    r.add_argument("out", type=Path)
    r.add_argument("--goal", choices=sorted(GOALS), default="espada")
    r.add_argument("--tag", default="", help="sufijo de los archivos de salida (curva_TAG.json, …)")
    r.add_argument("--prefix-from", type=Path, default=None, help="JSON con 'masks': prefijo congelado inicial")
    r.add_argument("--macros", action="store_true", help="macro-genes de combate (golpe, avanzar, bloquear)")
    r.add_argument("--level", type=int, default=1, help="nivel 1–14 (las metas nivel y pociones son del 1)")
    r.add_argument("--mejoras", action="store_true",
                   help="meta salida, 2.ª ronda: placa con más peso, guardia en el 13, cola de 60 pasos, vuelta atrás")
    r.add_argument("--unfreeze-after", type=int, default=None, help="generaciones sin mejora antes de volver atrás")
    r.add_argument("--minutes", type=float, default=45)
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--pop", type=int, default=80)
    r.add_argument("--workers", type=int, default=16)
    r.add_argument("--max-suffix", type=int, default=600)
    r.add_argument("--genes", type=int, default=40)
    r.add_argument("--rng", type=int, default=0)
    r.add_argument("--freeze-every", type=int, default=10)
    r.add_argument("--generations", type=int, default=100000)
    a = p.parse_args()
    run(a.engine, a.out, a.minutes, a.level, a.seed, a.pop, a.workers, a.max_suffix, a.genes, a.rng, a.freeze_every,
        a.generations, a.goal, a.tag, a.prefix_from, a.macros, a.mejoras, a.unfreeze_after)


if __name__ == "__main__":
    main()
