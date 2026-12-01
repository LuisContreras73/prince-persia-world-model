"""Capa 2: Go-Explore («primero vuelve, después explora», Ecoffet et al., Nature 2021).

El archivo guarda, para cada celda alcanzada, la secuencia de acciones MÁS CORTA que llega a ella
desde el inicio del nivel con una semilla fija. Como el motor es determinista, repetir esa secuencia
devuelve al príncipe exactamente al mismo estado; desde ahí un perfil de jugador explora y graba.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from popwm.actions import State, action_of
from popwm.agents.behaviors import BoundaryOscillation
from popwm.world import room_events
from popwm.agents.cells import Cell, cell_of
from popwm.agents.profiles import Profile
from popwm.agents.pulse import Pulse
from popwm.data.recorder import PrefixError, PrefixRecorder


def guard_goal_bonus(links: dict, guard_rooms: set, base: float = 2.0, horizon: int = 6):
    """Bono de selección hacia los guardias para celdas CON espada (celdas de mundo: cell[5] = tiene espada).

    Experimento E (30-11): con espada nunca se volvió a las salas de los guardias, así que el dataset no tenía
    combates armados (punto «Guardias» de la rúbrica). El bono es base^(horizon − distancia), con la distancia
    en el grafo de salas (búsqueda en anchura sin dirección desde las salas con guardia): la sala del guardia
    ×64, a 1 sala ×32, a 3 salas ×8. Sin espada, o sin mundo en la celda, el bono es 1.
    """
    adj: dict[int, set] = {}
    for room, targets in links.items():
        for t in targets:
            if t:
                adj.setdefault(room, set()).add(t)
                adj.setdefault(t, set()).add(room)
    dist = {r: 0 for r in guard_rooms}
    frontier = list(guard_rooms)
    while frontier:
        nxt = []
        for r in frontier:
            for t in adj.get(r, ()):
                if t not in dist:
                    dist[t] = dist[r] + 1
                    nxt.append(t)
        frontier = nxt

    def bonus(cell) -> float:
        if len(cell) <= 5 or cell[5] != 1 or cell[1] not in dist:
            return 1.0
        return float(base ** max(0, horizon - dist[cell[1]]))

    return bonus


QUICK_DEATH_STEPS = 60  # ~5 s: morir antes de esto desde una celda la marca como «condenada»
DEATH_PENALTY = 0.8  # el peso de una celda que siempre muere rápido baja a 0,2


class Archive:
    def __init__(self):
        self.entries: dict[Cell, dict] = {}

    @staticmethod
    def _new_entry(prefix, chosen=0, quick_deaths=0, found=0) -> dict:
        return {"prefix": np.asarray(prefix, np.uint8), "chosen": chosen, "quick_deaths": quick_deaths, "found": found}

    def record(self, cell: Cell, steps: int, end_reason: str | None, new_cells: int) -> None:
        """Anota el resultado de explorar desde `cell` (muertes rápidas y celdas nuevas encontradas)."""
        entry = self.entries.get(cell)
        if entry is None:
            return
        entry["found"] += new_cells
        if end_reason == "death" and steps < QUICK_DEATH_STEPS:
            entry["quick_deaths"] += 1

    def _weight(self, cell: Cell) -> float:
        e = self.entries[cell]
        death_rate = e["quick_deaths"] / max(1, e["chosen"])
        return (1 - DEATH_PENALTY * min(1.0, death_rate)) / np.sqrt(e["chosen"] + 1)

    @property
    def cells(self) -> set[Cell]:
        return set(self.entries)

    def prefix(self, cell: Cell) -> np.ndarray:
        return self.entries[cell]["prefix"]

    def add(self, cell: Cell, prefix: np.ndarray) -> bool:
        """Agrega la celda, o reemplaza su prefijo si el nuevo es más corto. True si cambió algo."""
        entry = self.entries.get(cell)
        if entry is None:
            self.entries[cell] = self._new_entry(prefix)
            return True
        if len(prefix) < len(entry["prefix"]):
            entry["prefix"] = np.asarray(prefix, np.uint8)
            return True
        return False

    def drop(self, cell: Cell) -> None:
        self.entries.pop(cell, None)

    def choose(self, rng: np.random.Generator, strategy: str = "celda", bonus=None) -> tuple[Cell, np.ndarray]:
        """Elige de dónde volver a explorar.

        'celda': celda ∝ 1/√(veces elegida + 1). Favorece celdas poco elegidas, pero una sala con 60 celdas
                 pesa 60 veces más que una sala recién descubierta con 1 celda.
        'sala':  primero la sala ∝ 1/√(veces elegida la sala + 1), luego la celda dentro de ella. Empuja hacia
                 la frontera: una sala nueva compite de igual a igual con las ya exploradas.
        En ambas, el peso de la celda se multiplica por (1 − 0,8 · tasa de muertes rápidas): el experimento
        del 30-11 mostró que sin esto se pierde el tiempo en salas mortales (guardia sin espada, pinchos).
        """
        if strategy not in ("celda", "sala"):
            raise ValueError(f"Estrategia desconocida: {strategy}")
        cells = list(self.entries)
        if strategy == "sala":
            # Grupo = (nivel, sala) y, con celdas de mundo, además «tiene espada»: la frontera de los estados
            # armados (dataset v1: con espada nunca se volvió a las salas de los guardias) pesa como un grupo más.
            rooms: dict[tuple[int, ...], list[Cell]] = {}
            for c in cells:
                rooms.setdefault(c[:2] + c[5:6], []).append(c)
            keys = list(rooms)
            room_w = np.array([1 / np.sqrt(sum(self.entries[c]["chosen"] for c in rooms[k]) + 1) for k in keys])
            cells = rooms[keys[rng.choice(len(keys), p=room_w / room_w.sum())]]
        w = np.array([self._weight(c) * (bonus(c) if bonus else 1.0) for c in cells])
        cell = cells[rng.choice(len(cells), p=w / w.sum())]
        self.entries[cell]["chosen"] += 1
        return cell, self.entries[cell]["prefix"]

    def rooms(self) -> set[tuple[int, int]]:
        return {c[:2] for c in self.entries}

    def to_dict(self) -> dict:
        return {"version": 2, "cells": [
            {"cell": list(c), "prefix": e["prefix"].tobytes().hex(), "chosen": e["chosen"],
             "quick_deaths": e["quick_deaths"], "found": e["found"]}
            for c, e in self.entries.items()]}

    @classmethod
    def load_dict(cls, data: dict) -> "Archive":
        arc = cls()
        for item in data["cells"]:  # la versión 1 no tenía quick_deaths/found
            arc.entries[tuple(item["cell"])] = cls._new_entry(
                np.frombuffer(bytes.fromhex(item["prefix"]), np.uint8).copy(), item["chosen"],
                item.get("quick_deaths", 0), item.get("found", 0))
        return arc

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.partial")
        tmp.write_text(json.dumps(self.to_dict()) + "\n", encoding="utf-8")
        os.replace(tmp, path)

    @classmethod
    def load(cls, path) -> "Archive":
        return cls.load_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def run_iteration(engine, output, group: str, level: int, seed: int, archive: Archive, profile: Profile,
                  rng: np.random.Generator, explore_steps: int, extra: dict | None = None,
                  strategy: str = "celda", world: bool = False, world_gates: list | None = None,
                  death_tail: int = 0, bonus=None, return_prob: float = 0.0) -> dict:
    """Vuelve a una celda elegida y explora `explore_steps` pasos con el perfil, grabando un episodio.

    world=True usa el motor --world y graba el estado del mundo; world_gates (lista de rejas) hace además
    que las celdas incluyan tener-la-espada y qué rejas están abiertas. death_tail=N graba N pasos de
    animación tras morir: durante esa cola el agente no pulsa teclas y no se registran celdas.
    return_prob: tras un evento en la sala (poción, baldosa, espada), probabilidad de salir y volver a ella
    (persistencia: el modelo debe ver la sala ANTES y DESPUÉS de irse).
    """
    cell, prefix = archive.choose(rng, strategy, bonus)
    pulse, masks, new = Pulse(profile.pulse, rng), [], 0
    if len(prefix):  # la «mano» sigue apretando lo último del prefijo: no se fuerza soltar al empezar
        pulse.last = action_of(int(prefix[-1]))
    meta = {"profile": profile.name, **(extra or {})}
    try:
        with PrefixRecorder(output, group, engine=engine, level=level, seed=seed, prefix=prefix,
                            max_steps=explore_steps, extra=meta, world=world, death_tail=death_tail) as rec:
            state, dying, returns = rec.state, False, 0
            prev_w = getattr(rec.frame, "world", None)
            while rec.end_reason is None:
                behavior = profile.pick(rng, state)
                while rec.end_reason is None and (intent := behavior.next_intent(state)) is not None:
                    for action in pulse.render(*intent, exact=behavior.exact):
                        frame = rec.step(() if dying else action)  # muriendo: sin teclas (no reiniciar)
                        masks.append(frame.mask)
                        state = State.from_frame(frame)
                        w = getattr(frame, "world", None)  # el Frame del motor del curso no trae .world
                        dying = state.hp == 0 or (w is not None and w.kid_dying)
                        event = return_prob and not dying and room_events(prev_w, w, state.room)
                        prev_w = w
                        if frame.end == "playing" and not dying:
                            c = cell_of(state, w, world_gates) if world_gates is not None else cell_of(state)
                            known = archive.entries.get(c)
                            # Solo se arma el prefijo (caro) si la celda es nueva o el camino es más corto.
                            if known is None or len(prefix) + len(masks) < len(known["prefix"]):
                                archive.add(c, np.r_[prefix, masks].astype(np.uint8))
                                new += known is None
                        if rec.end_reason:
                            break
                        if event and rng.random() < return_prob:  # ir y volver: persistencia en los datos
                            behavior, returns = BoundaryOscillation(rng, state, crossings=2, max_steps=300), returns + 1
                            break
    except PrefixError:
        archive.drop(cell)
        return {"steps": 0, "new_cells": 0, "end_reason": "prefix_error", "start_cell": cell}
    archive.record(cell, rec.steps, rec.end_reason, new)
    return {"steps": rec.steps, "new_cells": new, "end_reason": rec.end_reason, "start_cell": cell,
            "returns": returns}
