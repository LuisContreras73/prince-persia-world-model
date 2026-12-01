"""Capa 1: conductas con sentido de juego. Cada una produce intenciones (acción, pasos) según el estado.

El pulso (capa 0) convierte cada intención en teclas por paso con imperfecciones humanas. Todas las
conductas terminan (devuelven None) tras un número acotado de intenciones. Las «locuras» del catálogo
(oscilar en un borde, girar sin parar, chocar contra la pared, aporrear teclas) también están aquí.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from popwm.actions import ACTIONS, Action, State

Intent = tuple[Action, int]


def _facing(state: State) -> str:
    return "right" if state.direction == 0 else "left"


def _opposite(direction: str) -> str:
    return "left" if direction == "right" else "right"


def _pick_dir(rng, state: State, direction: str | None) -> str:
    if direction:
        return direction
    return _facing(state) if rng.random() < 0.7 else _opposite(_facing(state))


def _n(rng, low: int, high: int) -> int:
    return int(rng.integers(low, high + 1))


class Behavior:
    """Base: un guion de intenciones que se consume en orden.

    `exact = True` pide al pulso entregar las intenciones sin reacción, variación ni deslices.
    """

    exact = False

    def __init__(self, rng: np.random.Generator, state: State, **params):
        self.rng = rng
        self.queue: list[Intent] = self.plan(state, **params)

    def plan(self, state: State, **params) -> list[Intent]:
        return []

    def next_intent(self, state: State) -> Intent | None:
        return self.queue.pop(0) if self.queue else None


class Idle(Behavior):
    def plan(self, state, steps=(3, 40)):
        return [((), _n(self.rng, *steps))]


class Walk(Behavior):
    """Mantener una dirección: el príncipe arranca a correr."""

    def plan(self, state, direction=None, steps=(4, 30)):
        return [((_pick_dir(self.rng, state, direction),), _n(self.rng, *steps))]


class CarefulStep(Behavior):
    """Pasos cortos con Shift + dirección, como al acercarse a un borde."""

    def plan(self, state, direction=None, taps=(1, 4)):
        d = _pick_dir(self.rng, state, direction)
        out: list[Intent] = []
        for _ in range(_n(self.rng, *taps)):
            out += [((d, "shift"), 1), ((), _n(self.rng, 1, 3))]
        return out


class StandingJump(Behavior):
    def plan(self, state, direction=None):
        return [((_pick_dir(self.rng, state, direction), "up"), 2), ((), 6)]


class RunningJump(Behavior):
    def plan(self, state, direction=None):
        d = _pick_dir(self.rng, state, direction)
        return [((d,), _n(self.rng, 6, 10)), ((d, "up"), 2), ((d,), 3)]


class JumpUp(Behavior):
    """Saltar hacia arriba (se agarra de un borde si lo hay)."""

    def plan(self, state):
        return [(("up",), _n(self.rng, 2, 4)), ((), _n(self.rng, 4, 10))]


class Climb(Behavior):
    """Mantener arriba: si está colgado, trepa."""

    def plan(self, state):
        return [(("up",), _n(self.rng, 8, 20))]


class Descend(Behavior):
    """Agacharse o bajar de un borde."""

    def plan(self, state):
        return [(("down",), _n(self.rng, 2, 8)), ((), _n(self.rng, 1, 6))]


class HangDrop(Behavior):
    """Caminar al vacío agarrándose (Shift), colgar un rato y soltarse."""

    def plan(self, state, direction=None):
        d = _pick_dir(self.rng, state, direction)
        return [((d, "shift"), _n(self.rng, 3, 8)), (("shift",), _n(self.rng, 4, 20)), ((), _n(self.rng, 3, 8))]


class TurnSpam(Behavior):
    exact = True

    def plan(self, state, turns=(4, 16)):
        return [((("left",) if i % 2 else ("right",)), 1) for i in range(_n(self.rng, *turns))]


class CrouchSpam(Behavior):
    exact = True

    def plan(self, state, times=(3, 10)):
        out: list[Intent] = []
        for _ in range(_n(self.rng, *times)):
            out += [(("down",), 1), ((), 1)]
        return out


class JumpSpam(Behavior):
    exact = True

    def plan(self, state, times=(3, 10)):
        out: list[Intent] = []
        for _ in range(_n(self.rng, *times)):
            out += [(("up",), 1), ((), _n(self.rng, 1, 3))]
        return out


class WallBump(Behavior):
    """Insistir contra una pared (o simplemente correr mucho en una dirección)."""

    def plan(self, state, direction=None, steps=(20, 60)):
        return [((_pick_dir(self.rng, state, direction),), _n(self.rng, *steps))]


class Mash(Behavior):
    """Aporrear teclas al azar, incluidas combinaciones raras."""

    exact = True

    def plan(self, state, presses=(10, 40)):
        return [(ACTIONS[self.rng.integers(len(ACTIONS))], _n(self.rng, 1, 2)) for _ in range(_n(self.rng, *presses))]


class RandomHold(Behavior):
    def plan(self, state, holds=(1, 5)):
        return [(ACTIONS[self.rng.integers(len(ACTIONS))], int(self.rng.geometric(1 / 4))) for _ in range(_n(self.rng, *holds))]


class BoundaryOscillation(Behavior):
    """Cruzar el borde de una sala ida y vuelta: la prueba más dura para la memoria del world model."""

    def __init__(self, rng, state: State, direction: str | None = None, crossings: int = 4, max_steps: int = 400):
        self.rng, self.dir = rng, _pick_dir(rng, state, direction)
        self.room, self.crossed, self.target = state.room, 0, crossings
        self.budget = max_steps

    def next_intent(self, state: State) -> Intent | None:
        if state.room != self.room:
            self.room, self.crossed, self.dir = state.room, self.crossed + 1, _opposite(self.dir)
        if self.crossed >= self.target or self.budget <= 0:
            self.budget = 0
            return None
        self.budget -= 2
        return ((self.dir,), 2)


class Fight(Behavior):
    """Esgrima con la espada desenvainada: atacar, bloquear, avanzar, retroceder, a veces envainar."""

    MOVES = ("attack", "block", "advance", "retreat", "wait", "sheathe")
    WEIGHTS = (0.35, 0.25, 0.15, 0.12, 0.1, 0.03)

    def __init__(self, rng, state: State, moves: tuple[int, int] = (8, 30)):
        self.rng, self.left = rng, _n(rng, *moves)

    def next_intent(self, state: State) -> Intent | None:
        if state.sword != 2 or self.left <= 0:
            return None
        self.left -= 1
        move = self.MOVES[self.rng.choice(len(self.MOVES), p=self.WEIGHTS)]
        face = _facing(state)
        return {
            "attack": (("shift",), 1),
            "block": (("up",), 1),
            "advance": ((face,), _n(self.rng, 1, 2)),
            "retreat": ((_opposite(face),), _n(self.rng, 1, 2)),
            "wait": ((), _n(self.rng, 1, 3)),
            "sheathe": (("down",), 1),
        }[move]


BEHAVIORS: dict[str, Callable[..., Behavior]] = {
    cls.__name__: cls
    for cls in (Idle, Walk, CarefulStep, StandingJump, RunningJump, JumpUp, Climb, Descend, HangDrop,
                TurnSpam, CrouchSpam, JumpSpam, WallBump, Mash, RandomHold, BoundaryOscillation, Fight)
}
