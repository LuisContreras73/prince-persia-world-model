"""Espacio de acciones y estado del príncipe, alineados con el grabador del curso.

Las 18 acciones son {∅, izquierda, derecha} × {∅, arriba, abajo} × {∅, shift}. La máscara de bits y
la prioridad ante teclas opuestas (izquierda gana a derecha, arriba gana a abajo) son las del motor:
se reutiliza `sdlpop_recorder.engine.action_mask` para no duplicar la regla.
"""
from __future__ import annotations

from itertools import product
from typing import NamedTuple

from sdlpop_recorder.engine import BUTTONS, STATE_KEYS, action_mask

Action = tuple[str, ...]

ACTIONS: tuple[Action, ...] = tuple(
    h + v + s for h, v, s in product(((), ("left",), ("right",)), ((), ("up",), ("down",)), ((), ("shift",)))
)
_BY_MASK = {action_mask(a): a for a in ACTIONS}


def mask_of(action: Action) -> int:
    """Máscara de 5 bits que el motor recibe por stdin (orden de `BUTTONS`)."""
    return action_mask(action)


def action_of(mask: int) -> Action:
    """Acción canónica (una de las 18) para una máscara ya normalizada por el motor."""
    return _BY_MASK[action_mask(tuple(b for i, b in enumerate(BUTTONS) if mask >> i & 1))]


class State(NamedTuple):
    """Estado privilegiado que entrega el motor, en el orden de `STATE_KEYS`."""

    level: int
    room: int
    x: int
    y: int
    direction: int  # 0 = mira a la derecha, -1 = a la izquierda
    hp: int
    animation_frame: int
    sword: int  # 2 = desenvainada

    @classmethod
    def from_frame(cls, frame) -> "State":
        return cls(*frame.state)


assert State._fields == STATE_KEYS, "El orden de STATE_KEYS cambió en sdlpop_recorder"
